# Copyright 2026 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""hipDNN on ROCm: what runs convolutions, attention and layer norm.

XLA decides whether it uses hipDNN when it initializes, from
--xla_gpu_enable_hipdnn in XLA_FLAGS. So every configuration here runs in a
process of its own, with XLA_FLAGS set before JAX is imported.

Each test checks two things separately. The results must match the CPU backend.
And the library that produced them must be the expected one: a matching result
says nothing about that, so the tests read the log lines XLA's hipDNN backend
writes when it builds an execution plan and when it executes a graph.

Also covers jax._src.lib.rocm_versions, which reports the versions of the HIP
runtime and of the hipDNN that JAX found.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import types
from unittest import mock

from absl.testing import absltest

import jax
import jax.numpy as jnp
from jax._src import config
from jax._src import test_util as jtu
from jax._src.cudnn import fused_attention_stablehlo as fused_attention
from jax._src.lib import rocm_versions

config.parse_flags_with_absl()

# Runs one workload on the default (GPU) backend and on the CPU backend, and
# prints the largest relative difference of every result as JSON.
_WORKER = r"""
import json
import sys

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

cpu = jax.devices("cpu")[0]


def on_cpu(f, *args):
  return jax.jit(f)(*[jax.device_put(a, cpu) for a in args])


def error(ans, ref):
  ans = np.asarray(ans, dtype=np.float64)
  ref = np.asarray(ref, dtype=np.float64)
  assert ans.shape == ref.shape, (ans.shape, ref.shape)
  return float(np.max(np.abs(ans - ref)) / max(1.0, np.max(np.abs(ref))))


def check(results, name, f, *args, ref=None):
  ans = jax.jit(f)(*args)
  ref = on_cpu(ref or f, *args)
  if not isinstance(ans, (tuple, list)):
    ans, ref = (ans,), (ref,)
  for i, (a, r) in enumerate(zip(ans, ref)):
    results[f"{name}/{i}"] = error(a, r)


def normal(seed, shape, dtype=np.float32):
  return jnp.asarray(
      np.random.default_rng(seed).standard_normal(shape), dtype=dtype)


def conv(x, w, stride=1, padding="SAME", dilation=1, groups=1,
         dn=("NHWC", "HWIO", "NHWC")):
  nd = x.ndim - 2
  return lax.conv_general_dilated(
      x, w, (stride,) * nd, padding, rhs_dilation=(dilation,) * nd,
      dimension_numbers=dn, feature_group_count=groups)


def conv_workload(results):
  x = normal(0, (2, 8, 8, 3))
  w = normal(1, (3, 3, 3, 4))
  check(results, "forward", conv, x, w)
  # One forward convolution, its input gradient and its filter gradient.
  loss = lambda x, w: jnp.sum(conv(x, w) ** 2)
  check(results, "gradients", jax.grad(loss, argnums=(0, 1)), x, w)


def conv_fused_workload(results):
  x = normal(0, (2, 8, 8, 3))
  w = normal(1, (3, 3, 3, 4))
  b = normal(2, (4,))
  check(results, "bias_relu",
        lambda x, w, b: jax.nn.relu(conv(x, w) + b), x, w, b)
  check(results, "bias_relu6",
        lambda x, w, b: jax.nn.relu6(conv(x, w) + b), x, w, b)


def conv_variants_workload(results):
  for dtype in (np.float16, jnp.bfloat16):
    x = normal(0, (2, 8, 8, 3), dtype)
    w = normal(1, (3, 3, 3, 4), dtype)
    check(results, f"forward_{np.dtype(dtype).name}", conv, x, w)
  x = normal(0, (2, 8, 8, 4))
  check(results, "strided", lambda x, w: conv(x, w, stride=2), x,
        normal(1, (3, 3, 4, 4)))
  check(results, "valid", lambda x, w: conv(x, w, padding="VALID"), x,
        normal(1, (3, 3, 4, 4)))
  check(results, "dilated", lambda x, w: conv(x, w, dilation=2), x,
        normal(1, (3, 3, 4, 4)))
  check(results, "grouped", lambda x, w: conv(x, w, groups=2), x,
        normal(1, (3, 3, 2, 6)))
  check(results, "depthwise", lambda x, w: conv(x, w, groups=4), x,
        normal(1, (3, 3, 1, 4)))
  check(results, "channels_first",
        lambda x, w: conv(x, w, dn=("NCHW", "OIHW", "NCHW")),
        normal(0, (2, 4, 8, 8)), normal(1, (4, 4, 3, 3)))
  check(results, "one_dimensional",
        lambda x, w: conv(x, w, dn=("NWC", "WIO", "NWC")),
        normal(0, (2, 16, 4)), normal(1, (3, 4, 4)))
  check(results, "three_dimensional",
        lambda x, w: conv(x, w, dn=("NDHWC", "DHWIO", "NDHWC")),
        normal(0, (2, 6, 6, 6, 4)), normal(1, (3, 3, 3, 4, 4)))
  loss = lambda x, w: jnp.sum(conv(x, w, stride=2) ** 2)
  check(results, "strided_gradients", jax.grad(loss, argnums=(0, 1)), x,
        normal(1, (3, 3, 4, 4)))


def attention(implementation, **kwargs):
  return lambda q, k, v: jax.nn.dot_product_attention(
      q, k, v, implementation=implementation, **kwargs)


def attention_workload(results):
  q, k, v = (normal(i, (2, 64, 4, 32), jnp.bfloat16) for i in range(3))
  for name, kwargs in (("plain", {}), ("causal", {"is_causal": True})):
    check(results, name, attention("cudnn", **kwargs), q, k, v,
          ref=attention("xla", **kwargs))
    loss = lambda impl: lambda q, k, v: jnp.sum(
        attention(impl, **kwargs)(q, k, v).astype(jnp.float32) ** 2)
    check(results, f"{name}_gradients", jax.grad(loss("cudnn"), (0, 1, 2)),
          q, k, v, ref=jax.grad(loss("xla"), (0, 1, 2)))


def layer_norm_workload(results):
  def layer_norm(x, scale, bias):
    mean = jnp.mean(x, axis=-1, keepdims=True)
    variance = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
    return (x - mean) * lax.rsqrt(variance + 1e-3) * scale + bias
  check(results, "layer_norm", layer_norm, normal(0, (4, 16, 32)),
        normal(1, (32,)), normal(2, (32,)))


def hipdnn_is_loaded():
  with open("/proc/self/maps") as maps:
    return "libhipdnn_backend" in maps.read()


def versions_workload(results):
  from jax._src.lib import rocm_versions
  # Neither the backend nor the HIP versions need hipDNN...
  rocm_versions.hip_runtime_build_version()
  rocm_versions.hip_runtime_get_version()
  rocm_versions.hip_driver_get_version()
  rocm_versions.hip_device_count()
  info["loaded_before_the_query"] = hipdnn_is_loaded()
  # ... its own version does.
  info["hipdnn_version_string"] = rocm_versions.hipdnn_get_version_string()
  info["hipdnn_version"] = rocm_versions.hipdnn_get_version()
  info["loaded_after_the_query"] = hipdnn_is_loaded()


workload = sys.argv[1]
results = {}
info = {}
outcome = {"platform": jax.devices()[0].platform, "results": results,
           "info": info}
try:
  globals()[workload + "_workload"](results)
except Exception as e:  # pylint: disable=broad-exception-caught
  outcome["error"] = f"{type(e).__name__}: {e}"
# Whether the process ended up with hipDNN's backend library loaded.
outcome["hipdnn_loaded"] = hipdnn_is_loaded()
print("OUTCOME:" + json.dumps(outcome))
"""

_PLAN_RE = re.compile(r"hipDNN plan built: graph=(\S+) engine=(\S+)")
_EXECUTED_RE = re.compile(r"hipDNN graph executed: (\S+)")


class _Run:
  """What one worker process did."""

  def __init__(self, completed):
    self.returncode = completed.returncode
    self.log = completed.stderr
    outcome = None
    for line in completed.stdout.splitlines():
      if line.startswith("OUTCOME:"):
        outcome = json.loads(line[len("OUTCOME:"):])
    if outcome is None:
      raise AssertionError(
          f"The worker did not finish (exit code {completed.returncode}).\n"
          f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr[-4000:]}")
    self.platform = outcome["platform"]
    self.results = outcome["results"]
    self.info = outcome["info"]
    self.error = outcome.get("error")
    self.hipdnn_loaded = outcome["hipdnn_loaded"]
    # The graphs hipDNN built plans for, with their engines, and the graphs
    # it executed.
    self.plans = dict(_PLAN_RE.findall(self.log))
    self.executed = _EXECUTED_RE.findall(self.log)
    self.hipdnn_initialized = "hipDNN initialized:" in self.log


def _run_worker(workload, xla_flags, extra_env=None):
  env = dict(os.environ)
  env["XLA_FLAGS"] = xla_flags
  # The log lines of XLA's hipDNN backend: plans at level 1, executions at 3.
  env["TF_CPP_VMODULE"] = "rocm_hipdnn=3"
  env["TF_CPP_MIN_LOG_LEVEL"] = "0"
  env.update(extra_env or {})
  completed = subprocess.run(
      [sys.executable, "-c", _WORKER, workload], env=env, capture_output=True,
      text=True, check=False)
  return _Run(completed)


_ON = "--xla_gpu_enable_hipdnn=true"
_OFF = "--xla_gpu_enable_hipdnn=false"
# Without autotuning XLA does not time hipDNN's engines: every graph gets the
# engine hipDNN ranks first, and every epilogue hipDNN accepts is fused.
_ON_UNTIMED = _ON + " --xla_gpu_autotune_level=0"
# hipDNN's convolution engines. XLA takes the faster one of a graph.
_CONV_ENGINES = ("MIOPEN_ENGINE", "MIOPEN_ENGINE_DETERMINISTIC")


def _a_library_that_is_not_hipdnn():
  """Returns the path of the C library this process runs with, if it has one."""
  with open("/proc/self/maps") as maps:
    for line in maps:
      path = line.rstrip("\n").rpartition(" ")[2]
      if re.search(r"/libc\.so(\.\d+)*$", path):
        return path
  return None


class RocmHipDnnTest(jtu.JaxTestCase):

  _probe = None

  def setUp(self):
    super().setUp()
    if not jtu.is_device_rocm():
      self.skipTest("hipDNN is the DNN graph library of ROCm devices.")

  def _require_hipdnn(self, provider):
    """Skips unless hipDNN can run graphs of `provider` on this machine."""
    cls = type(self)
    if cls._probe is None:
      cls._probe = _run_worker("conv", _ON)
    probe = cls._probe
    if not probe.hipdnn_initialized:
      self.skipTest(
          "XLA did not load hipDNN (it was built without hipDNN support, or "
          "libhipdnn_backend.so is not installed):\n" + probe.log[-2000:])
    match = re.search(r"hipDNN initialized: (\S+)", probe.log)
    if provider not in match.group(1):
      self.skipTest(f"hipDNN has no {provider} engine plugin: {match.group(1)}")

  def assertResultsClose(self, run, tolerance):
    self.assertIsNone(run.error)
    self.assertNotEmpty(run.results)
    for name, err in run.results.items():
      self.assertLess(err, tolerance, msg=name)

  def test_convolutions_run_through_hipdnn_when_enabled(self):
    self._require_hipdnn("miopen")
    run = _run_worker("conv", _ON)
    self.assertResultsClose(run, 1e-3)
    # Selection: plans for the forward convolution and both gradients came
    # from hipDNN's convolution engines, and the graphs were executed.
    for graph in ("conv_fprop", "conv_dgrad", "conv_wgrad"):
      self.assertIn(run.plans.get(graph), _CONV_ENGINES, msg=graph)
      self.assertIn(graph, run.executed)
    # The engines were chosen by running them.
    self.assertIn("hipDNN plan measured: graph=conv_fprop", run.log)
    self.assertTrue(run.hipdnn_loaded)

  def test_convolutions_get_hipdnns_first_engine_without_autotuning(self):
    self._require_hipdnn("miopen")
    run = _run_worker("conv", _ON_UNTIMED)
    self.assertResultsClose(run, 1e-3)
    self.assertEqual(
        {graph: run.plans.get(graph)
         for graph in ("conv_fprop", "conv_dgrad", "conv_wgrad")},
        {"conv_fprop": "MIOPEN_ENGINE", "conv_dgrad": "MIOPEN_ENGINE",
         "conv_wgrad": "MIOPEN_ENGINE"})
    for graph in ("conv_fprop", "conv_dgrad", "conv_wgrad"):
      self.assertIn(graph, run.executed)
    self.assertNotIn("hipDNN plan measured", run.log)

  def test_measurements_are_kept_in_the_autotune_cache(self):
    self._require_hipdnn("miopen")
    graphs = ("conv_fprop", "conv_dgrad", "conv_wgrad")
    with tempfile.TemporaryDirectory() as cache_dir:
      flags = f"{_ON} --xla_autotune_cache_dir={cache_dir}"
      first = _run_worker("conv", flags)
      self.assertResultsClose(first, 1e-3)
      for graph in graphs:
        self.assertIn(f"hipDNN plan measured: graph={graph}", first.log)
      # One file per measured graph, in a directory of hipDNN's own.
      kept = sorted(os.listdir(os.path.join(cache_dir, "hipdnn")))
      for graph in graphs:
        self.assertLen(
            [name for name in kept if name.startswith(graph + "_")], 1,
            msg=kept)

      # The next process takes its engines from there and measures nothing.
      second = _run_worker("conv", flags)
      self.assertResultsClose(second, 1e-3)
      for graph in graphs:
        self.assertIn(
            f"hipDNN plan from the measurement cache: graph={graph}",
            second.log)
        self.assertIn(graph, second.executed)
      self.assertNotIn("hipDNN plan measured", second.log)
      self.assertEqual(second.plans, first.plans)
      self.assertEqual(
          sorted(os.listdir(os.path.join(cache_dir, "hipdnn"))), kept)

  def test_convolutions_keep_miopen_when_disabled(self):
    for flags in (_OFF, ""):
      with self.subTest(flags=flags):
        run = _run_worker("conv", flags)
        self.assertResultsClose(run, 1e-3)
        # hipDNN is not even loaded.
        self.assertFalse(run.hipdnn_loaded)
        self.assertFalse(run.hipdnn_initialized)
        self.assertEmpty(run.plans)
        self.assertEmpty(run.executed)
        self.assertNotIn("hipDNN", run.log)

  def test_fused_convolutions(self):
    self._require_hipdnn("miopen")
    run = _run_worker("conv_fused", _ON_UNTIMED)
    self.assertResultsClose(run, 1e-3)
    self.assertEqual(run.plans.get("conv_fprop_bias_relu"), "MIOPEN_ENGINE")
    self.assertIn("conv_fprop_bias_relu", run.executed)
    # With autotuning the bias and the activation run in hipDNN where that is
    # faster than a kernel of XLA's after the convolution alone. Which one it
    # is depends on the device; the results do not.
    run = _run_worker("conv_fused", _ON)
    self.assertResultsClose(run, 1e-3)
    self.assertLen(run.executed, 2)
    self.assertContainsSubset(
        set(run.executed), {"conv_fprop", "conv_fprop_bias_relu"})
    # Without the flag the same program runs without hipDNN.
    run = _run_worker("conv_fused", _OFF)
    self.assertResultsClose(run, 1e-3)
    self.assertNotIn("hipDNN", run.log)

  def test_convolution_variants(self):
    self._require_hipdnn("miopen")
    run = _run_worker("conv_variants", _ON)
    self.assertIsNone(run.error)
    for name, err in run.results.items():
      # Half precision results carry half precision rounding.
      tolerance = 5e-2 if "float16" in name else 1e-3
      self.assertLess(err, tolerance, msg=name)
    self.assertContainsSubset(set(run.plans.values()), set(_CONV_ENGINES))
    self.assertContainsSubset(
        {"conv_fprop", "conv_dgrad", "conv_wgrad"}, set(run.executed))
    # Ten programs with one convolution each, and one with a convolution and
    # its two gradients: none of them fell back.
    self.assertLen(run.executed, 13)

  def test_deterministic_ops_select_the_deterministic_engine(self):
    self._require_hipdnn("miopen")
    run = _run_worker("conv", _ON + " --xla_gpu_deterministic_ops=true")
    self.assertResultsClose(run, 1e-3)
    self.assertEqual(set(run.plans.values()), {"MIOPEN_ENGINE_DETERMINISTIC"})
    self.assertContainsSubset(
        {"conv_fprop", "conv_dgrad", "conv_wgrad"}, set(run.executed))

  def test_convolutions_fall_back_when_hipdnn_has_no_engines(self):
    self._require_hipdnn("miopen")
    # A plugin directory without plugins: hipDNN loads, but has no engine for
    # anything. Convolutions go back to MIOpen and still compute the right
    # thing.
    with tempfile.TemporaryDirectory() as empty:
      run = _run_worker("conv", _ON, {"HIPDNN_PLUGIN_DIR": empty})
    self.assertResultsClose(run, 1e-3)
    self.assertEmpty(run.plans)
    self.assertEmpty(run.executed)

  def test_attention_runs_through_hipdnn_when_enabled(self):
    self._require_hipdnn("hip_kernel_provider")
    run = _run_worker("attention", _ON)
    self.assertIsNone(run.error)
    for name, err in run.results.items():
      self.assertLess(err, 5e-2, msg=name)
    self.assertIn("sdpa_fwd", run.plans)
    self.assertIn("sdpa_bwd", run.plans)
    self.assertStartsWith(run.plans["sdpa_fwd"], "hipkernel:")
    self.assertStartsWith(run.plans["sdpa_bwd"], "hipkernel:")
    self.assertIn("sdpa_fwd", run.executed)
    self.assertIn("sdpa_bwd", run.executed)

  def test_attention_needs_the_flag(self):
    if reason := jtu.hipdnn_skip_reason(needs_xla_flag=False):
      self.skipTest(reason)
    # Fused attention has no other implementation on ROCm. Without the flag
    # the compilation fails with an error that names it.
    run = _run_worker("attention", _OFF)
    self.assertIsNotNone(run.error)
    self.assertIn("--xla_gpu_enable_hipdnn=true", run.error)
    # JAX loads hipDNN to ask for its version when the attention is traced.
    # XLA has not touched it.
    self.assertFalse(run.hipdnn_initialized)
    self.assertEmpty(run.executed)

  def test_attention_reports_a_hipdnn_without_engines(self):
    self._require_hipdnn("hip_kernel_provider")
    with tempfile.TemporaryDirectory() as empty:
      run = _run_worker("attention", _ON, {"HIPDNN_PLUGIN_DIR": empty})
    self.assertIsNotNone(run.error)
    self.assertIn("hipDNN", run.error)
    self.assertEmpty(run.executed)

  def test_layer_norm_runs_through_hipdnn_when_enabled(self):
    self._require_hipdnn("hip_kernel_provider")
    run = _run_worker(
        "layer_norm", _ON + " --xla_gpu_enable_cudnn_layer_norm=true")
    self.assertResultsClose(run, 1e-3)
    # The layer norm engine of hipDNN's kernel provider. It was
    # HIP_MLOPS_ENGINE before the provider had an engine per operation
    # (hipkernel:LayernormFwd).
    self.assertRegex(run.plans.get("layer_norm_infer", ""),
                     r"^(HIP_MLOPS_ENGINE|hipkernel:Layernorm\w*)$")
    self.assertIn("layer_norm_infer", run.executed)
    # Either flag alone leaves the layer norm to XLA's own kernels.
    for flags in (_ON, _OFF + " --xla_gpu_enable_cudnn_layer_norm=true"):
      with self.subTest(flags=flags):
        run = _run_worker("layer_norm", flags)
        self.assertResultsClose(run, 1e-3)
        self.assertNotIn("layer_norm_infer", run.plans)
        self.assertEmpty(run.executed)

  def test_versions_do_not_load_hipdnn_until_it_is_asked_for(self):
    if jtu.hipdnn_version() is None:
      self.skipTest("hipDNN is not detected.")
    run = _run_worker("versions", _OFF)
    self.assertIsNone(run.error)
    self.assertFalse(run.info["loaded_before_the_query"])
    self.assertTrue(run.info["loaded_after_the_query"])
    self.assertEqual(run.info["hipdnn_version"], jtu.hipdnn_version())
    # Asking for the version is all that happened to hipDNN.
    self.assertFalse(run.hipdnn_initialized)

  def test_a_library_that_is_not_hipdnn_is_not_detected(self):
    if rocm_versions is None:
      self.skipTest("The installed ROCm plugin has no _versions module.")
    other = _a_library_that_is_not_hipdnn()
    if other is None:
      self.skipTest("Needs a shared library to pass off as hipDNN.")
    # HIPDNN_BACKEND_LIBRARY_PATH names the directory hipDNN's backend library
    # is taken from. This one holds another library under its name.
    with tempfile.TemporaryDirectory() as directory:
      os.symlink(other, os.path.join(directory, "libhipdnn_backend.so"))
      env = {"HIPDNN_BACKEND_LIBRARY_PATH": directory}
      versions = _run_worker("versions", _OFF, env)
      attention = _run_worker("attention", _ON, env)
      conv = _run_worker("conv", _ON, env)
    self.assertIsNotNone(versions.error)
    self.assertStartsWith(versions.error, "RuntimeError: hipDNN not found")
    self.assertFalse(versions.info["loaded_before_the_query"])
    # JAX turns the fused attention down when it is traced.
    self.assertIsNotNone(attention.error)
    self.assertIn("hipDNN not found", attention.error)
    self.assertEmpty(attention.executed)
    # Convolutions do not depend on hipDNN: XLA cannot use this one either,
    # and leaves them to MIOpen.
    self.assertResultsClose(conv, 1e-3)
    self.assertFalse(conv.hipdnn_initialized)
    self.assertEmpty(conv.plans)
    self.assertEmpty(conv.executed)

  def test_jax_and_xla_report_the_same_hipdnn(self):
    self._require_hipdnn("miopen")
    # XLA logs "hipDNN initialized: hipdnn-<frontend>/<backend>[<plugins>]".
    match = re.search(r"hipDNN initialized: hipdnn-[^/\s]+/([^\[\s]+)\[",
                      type(self)._probe.log)
    self.assertIsNotNone(match)
    self.assertEqual(match.group(1), rocm_versions.hipdnn_get_version_string())


class RocmVersionsTest(jtu.JaxTestCase):
  """jax._src.lib.rocm_versions, from the ROCm plugin's _versions module."""

  def setUp(self):
    super().setUp()
    if not jtu.is_device_rocm():
      self.skipTest("rocm_versions describes ROCm devices.")
    if rocm_versions is None:
      self.skipTest("The installed ROCm plugin has no _versions module.")

  def _qkv(self):
    keys = jax.random.split(jax.random.key(0), 3)
    return [jax.random.normal(key, (2, 16, 4, 32), dtype=jnp.bfloat16)
            for key in keys]

  def test_hip_versions(self):
    self.assertGreater(rocm_versions.hip_runtime_build_version(), 0)
    self.assertGreater(rocm_versions.hip_runtime_get_version(), 0)
    self.assertGreater(rocm_versions.hip_driver_get_version(), 0)

  def test_hip_device_count(self):
    # At least the devices JAX runs on.
    self.assertGreaterEqual(rocm_versions.hip_device_count(),
                            len(jax.local_devices()))

  def test_hipdnn_version(self):
    if jtu.hipdnn_version() is None:
      self.skipTest("hipDNN is not detected.")
    version_string = rocm_versions.hipdnn_get_version_string()
    match = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", version_string)
    self.assertIsNotNone(match, msg=version_string)
    major, minor, patch = (int(part or 0) for part in match.groups())
    # Composed like a cuDNN version.
    version = major * 10000 + minor * 100 + patch
    self.assertEqual(rocm_versions.hipdnn_get_version(), version)
    self.assertEqual(jtu.hipdnn_version(), version)
    # It is what the capability checks of the fused attention see on ROCm.
    self.assertEqual(fused_attention.check_cudnn_version(), version)

  def test_fused_attention_needs_the_versions_module(self):
    # A ROCm plugin from before the _versions module.
    q, k, v = self._qkv()
    with mock.patch.object(fused_attention, "rocm_versions", None):
      with self.assertRaisesRegex(RuntimeError, "hipDNN is not detected"):
        fused_attention.dot_product_attention(q, k, v)

  def test_fused_attention_needs_hipdnn_0_5(self):
    q, k, v = self._qkv()
    old = types.SimpleNamespace(hipdnn_get_version=lambda: 400)
    with mock.patch.object(fused_attention, "rocm_versions", old):
      with self.assertRaisesRegex(
          NotImplementedError,
          r"hipDNN version >= 0\.5\.0, but found 0\.4\.0"):
        fused_attention.dot_product_attention(q, k, v)


class RocmFusedAttentionCapabilityTest(jtu.JaxTestCase):
  """The kinds of attention hipDNN does not run are turned down when traced.

  Whether a call is one of these only depends on the call, so the tests need
  neither the flag nor a process of their own. Head dims and combinations of
  masks are not among them: XLA asks hipDNN about those when it compiles a
  call (see HipdnnAttentionTest in fused_attention_stablehlo_test.py).
  """

  def setUp(self):
    super().setUp()
    if not jtu.is_device_rocm():
      self.skipTest("hipDNN is the DNN graph library of ROCm devices.")
    # Without a hipDNN the attention is turned down for that reason first.
    if reason := jtu.hipdnn_skip_reason(needs_xla_flag=False):
      self.skipTest(reason)

  def _qkv(self, head_dim=32, dtype=jnp.bfloat16):
    keys = jax.random.split(jax.random.key(0), 3)
    return [jax.random.normal(key, (2, 16, 4, head_dim), dtype=dtype)
            for key in keys]

  def test_score_modifier(self):
    q, k, v = self._qkv()
    with self.assertRaisesRegex(
        NotImplementedError, r"score_mod .* is not supported on ROCm"):
      fused_attention.dot_product_attention(
          q, k, v, score_mod=lambda score: 2 * score)

  def test_paged_attention(self):
    q, _, _ = self._qkv()
    blocks = jnp.zeros((4, 8, 4, 32), jnp.bfloat16)
    page_table = jnp.zeros((2, 1, 2, 1), jnp.int32)
    lengths = jnp.full((2,), 16, jnp.int32)
    with self.assertRaisesRegex(
        NotImplementedError, "Paged attention is not supported on ROCm"):
      fused_attention.paged_attention(
          q, blocks, blocks, q_seqlen=lengths, kv_seqlen=lengths,
          page_table_k=page_table, page_table_v=page_table)

  def test_fp8(self):
    q, k, v = (x.astype(jnp.float8_e4m3fn)
               for x in self._qkv(head_dim=128, dtype=jnp.float32))
    fp8_params = {name: jnp.ones((1, 1, 1, 1), jnp.float32)
                  for name in fused_attention.fp8_params_keys}
    with self.assertRaisesRegex(
        NotImplementedError, "FP8 attention is not supported on ROCm"):
      fused_attention.dot_product_attention(
          q, k, v, fp8_params=fp8_params, use_fp8=True)

  def test_packed_layout(self):
    q, k, v = self._qkv()
    # Two sequences of eight tokens in every batch entry.
    offsets = jnp.asarray([[0, 8, -1]] * 2, jnp.int32)
    lengths = jnp.full((2, 2), 8, jnp.int32)
    with self.assertRaisesRegex(
        NotImplementedError, "Packed layout is not supported on ROCm"):
      fused_attention.dot_product_attention(
          q, k, v, q_seqlen=lengths, kv_seqlen=lengths, q_offsets=offsets,
          kv_offsets=offsets)

  def test_head_dimension_is_not_checked_when_traced(self):
    # Not a multiple of 8, and larger than any head dim cuDNN takes.
    for head_dim in (20, 520):
      q, k, v = self._qkv(head_dim=head_dim)
      hlo = jax.jit(fused_attention.dot_product_attention).lower(
          q, k, v).as_text()
      self.assertIn("__cudnn$fmhaSoftmax", hlo)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
