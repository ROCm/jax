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

"""Tests of hipDNN on ROCm devices.

hipDNN is the graph-based DNN library of ROCm, and for XLA the counterpart of
the graph API of cuDNN. XLA uses it in the modules that it compiles with
--xla_gpu_enable_hipdnn, which is off by default:

  * a convolution that hipDNN supports becomes a cuDNN fusion, which hipDNN
    runs, instead of a custom call that MIOpen runs;
  * the fused attention custom calls of
    jax._src.cudnn.fused_attention_stablehlo are run by hipDNN. They have no
    other implementation on ROCm.

Most tests here enable hipDNN for the functions that they compile, with the
compiler option of that name, so they need nothing in the environment. What is
about a process as a whole (which libraries it loads, what XLA_FLAGS does) is
tested by running a program in a process of its own.
"""

from functools import partial
import json
import os
import re
import subprocess
import sys
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

import numpy as np

import jax
from jax import lax
import jax.numpy as jnp
from jax._src import config
from jax._src import test_util as jtu
from jax._src.cudnn.fused_attention_stablehlo import (
    check_cudnn_version,
    dot_product_attention,
    MaskType,
)
from jax._src.lib import rocm_versions

config.parse_flags_with_absl()

# Compiling with this option is what makes XLA use hipDNN.
HIPDNN_OPTION = "xla_gpu_enable_hipdnn"

NCHW = ("NCHW", "OIHW", "NCHW")
NHWC = ("NHWC", "HWIO", "NHWC")

# Tolerances of a result against a reference, by the type that is computed in.
TOLERANCE = {
    np.dtype(np.float32): 1e-4,
    np.dtype(np.float16): 2e-2,
    np.dtype(jnp.bfloat16): 2e-2,
}


def _skip_reason():
  """Returns why the tests of hipDNN cannot run, or None if they can."""
  if not jtu.test_device_matches(["rocm"]):
    return "hipDNN is a library of ROCm."
  return jtu.hipdnn_skip_reason(needs_xla_flag=False)


def _normal(seed, shape, dtype=np.float32):
  """Returns an array of normally distributed numbers of the given type."""
  return jax.random.normal(jax.random.key(seed), shape, dtype=dtype)


def _compile(fn, *args, hipdnn, **compiler_options):
  """Compiles `fn` for `args`, with or without hipDNN."""
  options = {HIPDNN_OPTION: hipdnn, **compiler_options}
  return jax.jit(fn).lower(*args).compile(options)


def _on_cpu(fn, *args):
  """Returns `fn(*args)` as the CPU backend computes it."""
  cpu = jax.devices("cpu")[0]
  return jax.jit(fn)(*(jax.device_put(arg, cpu) for arg in args))


def _cudnn_fusions(hlo_text):
  """Returns the computations of the cuDNN fusions of a compiled module.

  Args:
    hlo_text: the text of an optimized HLO module.

  Returns:
    The text of the fused computation of each cuDNN fusion of the module.
  """
  callees = re.findall(
      r'kind=kCustom, calls=(%[\w.\-]+),.*"kind":"__cudnn\$fusion"', hlo_text)
  computations = []
  for callee in callees:
    computation = re.search(
        "^" + re.escape(callee) + r" \(.*?^\}", hlo_text, re.M | re.S)
    assert computation is not None, callee
    computations.append(computation.group(0))
  return computations


def _dnn_custom_calls(hlo_text):
  """Returns the targets of the custom calls to a DNN library of a module."""
  return sorted(
      re.findall(r'custom_call_target="(__cudnn\$[^"]+)"', hlo_text))


def _conv(lhs, rhs, *, strides=None, padding="SAME",
          dimension_numbers=NCHW, **kwargs):
  """A convolution with a stride of one and the padding SAME by default."""
  strides = strides or (1,) * (lhs.ndim - 2)
  return lax.conv_general_dilated(
      lhs, rhs, strides, padding, dimension_numbers=dimension_numbers,
      **kwargs)


def _add_bias(x, bias):
  """Adds a bias with one element for each feature to an NCHW array."""
  return x + bias[None, :, None, None]


class HipdnnTestCase(jtu.JaxTestCase):
  """A test of what runs on a ROCm device that has hipDNN."""

  def setUp(self):
    super().setUp()
    if reason := _skip_reason():
      self.skipTest(reason)

  def assertAllCloseTo(self, reference, result, dtype, scale=1.0):
    """Asserts that `result` is `reference` within the tolerance of `dtype`.

    Both may be tuples of arrays. The tolerance is `scale` times the one of
    TOLERANCE, relative and absolute.
    """
    tolerance = scale * TOLERANCE[np.dtype(dtype)]
    results = result if isinstance(result, (tuple, list)) else (result,)
    references = (
        reference if isinstance(reference, (tuple, list)) else (reference,))
    self.assertLen(results, len(references))
    for actual, desired in zip(results, references):
      self.assertEqual(actual.shape, desired.shape)
      np.testing.assert_allclose(
          np.asarray(actual, dtype=np.float32),
          np.asarray(desired, dtype=np.float32),
          rtol=tolerance, atol=tolerance)


class HipdnnVersionsTest(jtu.JaxTestCase):
  """jax._src.lib.rocm_versions, the versions of hipDNN."""

  def setUp(self):
    super().setUp()
    if not jtu.test_device_matches(["rocm"]):
      self.skipTest("hipDNN is a library of ROCm.")
    if rocm_versions is None:
      self.skipTest("The ROCm plugin has no module of versions.")

  def test_build_version(self):
    # Zero for a plugin that was built with a ROCm that has no hipDNN.
    version = rocm_versions.hipdnn_build_version()
    self.assertIsInstance(version, int)
    self.assertGreaterEqual(version, 0)

  def test_runtime_version(self):
    try:
      version = rocm_versions.hipdnn_get_version()
    except RuntimeError as e:
      self.skipTest(str(e))
    self.assertIsInstance(version, int)
    self.assertGreater(version, 0)
    self.assertEqual(jtu.hipdnn_version(), version)
    # The fused attention goes by the version of the library that runs it.
    self.assertEqual(check_cudnn_version(), version)

  @parameterized.parameters(
      ("", False),
      ("--xla_gpu_enable_hipdnn", True),
      ("--xla_gpu_enable_hipdnn=true", True),
      ("--xla_gpu_enable_hipdnn=True", True),
      ("--xla_gpu_enable_hipdnn=1", True),
      ("--xla_gpu_enable_hipdnn=false", False),
      ("--xla_gpu_enable_hipdnn=0", False),
      ("--xla_gpu_autotune_level=0 --xla_gpu_enable_hipdnn=true", True),
      ("--xla_gpu_enable_hipdnn=true --xla_gpu_enable_hipdnn=false", False),
      ("--xla_gpu_enable_hipdnn=false --xla_gpu_enable_hipdnn", True),
      ("--xla_gpu_enable_hipdnn_too=true", False),
      ("xla_gpu_enable_hipdnn=true", False),
  )
  def test_is_hipdnn_enabled(self, xla_flags, expected):
    with mock.patch.dict(os.environ, {"XLA_FLAGS": xla_flags}):
      self.assertEqual(jtu.is_hipdnn_enabled(), expected)


class HipdnnConvolutionTest(HipdnnTestCase):
  """Convolutions, which hipDNN runs as cuDNN fusions."""

  @parameterized.product(
      dtype=[np.float32, np.float16, jnp.bfloat16],
      dimension_numbers=[NCHW, NHWC],
  )
  def test_convolution_is_a_cudnn_fusion(self, dtype, dimension_numbers):
    if dimension_numbers == NCHW:
      lhs_shape, rhs_shape = (2, 6, 12, 10), (8, 6, 3, 3)
    else:
      lhs_shape, rhs_shape = (2, 12, 10, 6), (3, 3, 6, 8)
    lhs, rhs = _normal(0, lhs_shape, dtype), _normal(1, rhs_shape, dtype)

    def conv(lhs, rhs):
      return _conv(lhs, rhs, dimension_numbers=dimension_numbers)

    with_miopen = _compile(conv, lhs, rhs, hipdnn=False)
    self.assertEqual(_dnn_custom_calls(with_miopen.as_text()),
                     ["__cudnn$convForward"])
    self.assertEmpty(_cudnn_fusions(with_miopen.as_text()))

    with_hipdnn = _compile(conv, lhs, rhs, hipdnn=True)
    self.assertEmpty(_dnn_custom_calls(with_hipdnn.as_text()))
    fusions = _cudnn_fusions(with_hipdnn.as_text())
    self.assertLen(fusions, 1)
    self.assertIn("convolution(", fusions[0])

    reference = _on_cpu(conv, lhs, rhs)
    self.assertAllCloseTo(reference, with_hipdnn(lhs, rhs), dtype)
    self.assertAllCloseTo(reference, with_miopen(lhs, rhs), dtype)

  @parameterized.named_parameters(
      ("_strides", dict(strides=(2, 3))),
      ("_valid_padding", dict(padding="VALID")),
      ("_asymmetric_padding", dict(padding=((0, 2), (1, 0)))),
      ("_negative_padding", dict(padding=((-1, 1), (0, -1)))),
      ("_rhs_dilation", dict(rhs_dilation=(2, 2))),
      ("_lhs_dilation", dict(padding=((1, 1), (1, 1)), lhs_dilation=(2, 2))),
      ("_window_of_one", dict(), (8, 6, 1, 1)),
      ("_feature_groups", dict(feature_group_count=2), (8, 3, 3, 3)),
      ("_depthwise", dict(feature_group_count=6), (12, 1, 3, 3)),
      ("_batch_groups", dict(batch_group_count=2), (8, 6, 3, 3)),
  )
  def test_convolution_variant(self, kwargs, rhs_shape=(8, 6, 3, 3)):
    lhs, rhs = _normal(0, (2, 6, 12, 10)), _normal(1, rhs_shape)

    def conv(lhs, rhs):
      return _conv(lhs, rhs, **kwargs)

    with_hipdnn = _compile(conv, lhs, rhs, hipdnn=True)
    self.assertEmpty(_dnn_custom_calls(with_hipdnn.as_text()))
    self.assertLen(_cudnn_fusions(with_hipdnn.as_text()), 1)
    self.assertAllCloseTo(
        _on_cpu(conv, lhs, rhs), with_hipdnn(lhs, rhs), np.float32)

  @parameterized.named_parameters(
      ("_1d", ("NCH", "OIH", "NCH"), (2, 6, 12), (8, 6, 3)),
      ("_3d", ("NCDHW", "OIDHW", "NCDHW"), (2, 6, 6, 7, 5), (8, 6, 3, 3, 3)),
  )
  def test_convolution_rank(self, dimension_numbers, lhs_shape, rhs_shape):
    lhs, rhs = _normal(0, lhs_shape), _normal(1, rhs_shape)

    def conv(lhs, rhs):
      return _conv(lhs, rhs, dimension_numbers=dimension_numbers)

    with_hipdnn = _compile(conv, lhs, rhs, hipdnn=True)
    self.assertEmpty(_dnn_custom_calls(with_hipdnn.as_text()))
    self.assertLen(_cudnn_fusions(with_hipdnn.as_text()), 1)
    self.assertAllCloseTo(
        _on_cpu(conv, lhs, rhs), with_hipdnn(lhs, rhs), np.float32)

  @parameterized.named_parameters(
      ("", dict()),
      ("_strides", dict(strides=(2, 2))),
      ("_feature_groups", dict(feature_group_count=2), (8, 3, 3, 3)),
  )
  def test_convolution_gradients(self, kwargs, rhs_shape=(8, 6, 3, 3)):
    # The gradients of a convolution are a convolution over the input and one
    # over the filter, which hipDNN runs as well.
    lhs, rhs = _normal(0, (2, 6, 12, 10)), _normal(1, rhs_shape)

    def loss(lhs, rhs):
      return jnp.sum(_conv(lhs, rhs, **kwargs) ** 2)

    gradients = jax.grad(loss, argnums=(0, 1))
    with_miopen = _compile(gradients, lhs, rhs, hipdnn=False)
    self.assertLen(_dnn_custom_calls(with_miopen.as_text()), 3)

    with_hipdnn = _compile(gradients, lhs, rhs, hipdnn=True)
    self.assertEmpty(_dnn_custom_calls(with_hipdnn.as_text()))
    self.assertLen(_cudnn_fusions(with_hipdnn.as_text()), 3)
    self.assertAllCloseTo(
        _on_cpu(gradients, lhs, rhs), with_hipdnn(lhs, rhs), np.float32,
        scale=10)

  def test_transposed_convolution(self):
    lhs, rhs = _normal(0, (2, 6, 12, 10)), _normal(1, (6, 8, 3, 3))

    def conv_transpose(lhs, rhs):
      return lax.conv_transpose(
          lhs, rhs, (2, 2), "SAME", dimension_numbers=NCHW,
          transpose_kernel=True)

    with_hipdnn = _compile(conv_transpose, lhs, rhs, hipdnn=True)
    self.assertEmpty(_dnn_custom_calls(with_hipdnn.as_text()))
    self.assertLen(_cudnn_fusions(with_hipdnn.as_text()), 1)
    self.assertAllCloseTo(
        _on_cpu(conv_transpose, lhs, rhs), with_hipdnn(lhs, rhs), np.float32)

  @parameterized.product(
      dtype=[np.float32, np.float16],
      has_bias=[False, True],
  )
  def test_relu_is_fused_with_the_convolution(self, dtype, has_bias):
    # hipDNN runs `convolution -> [bias] -> ReLU` in one graph.
    def conv_relu(lhs, rhs, bias):
      out = _conv(lhs, rhs)
      return jax.nn.relu(_add_bias(out, bias) if has_bias else out)

    # Whether XLA has hipDNN run all of it, or the convolution alone, is up to
    # its search for the fastest way, which goes by measured times. Without
    # the search it is all of it. The shapes are those of no other
    # convolution here: XLA remembers what it found for a convolution.
    lhs = _normal(0, (3, 5, 9, 7), dtype)
    rhs = _normal(1, (4, 5, 3, 3), dtype)
    bias = _normal(2, (4,), dtype)
    with_hipdnn = _compile(conv_relu, lhs, rhs, bias, hipdnn=True,
                           xla_gpu_autotune_level=0)
    fusions = _cudnn_fusions(with_hipdnn.as_text())
    self.assertLen(fusions, 1)
    self.assertIn("convolution(", fusions[0])
    self.assertIn("maximum(", fusions[0])
    self.assertEqual("add(" in fusions[0], has_bias)
    self.assertAllCloseTo(
        _on_cpu(conv_relu, lhs, rhs, bias), with_hipdnn(lhs, rhs, bias), dtype)

    # With the search, the result is the same either way.
    lhs = _normal(0, (2, 6, 12, 10), dtype)
    rhs = _normal(1, (8, 6, 3, 3), dtype)
    bias = _normal(2, (8,), dtype)
    with_hipdnn = _compile(conv_relu, lhs, rhs, bias, hipdnn=True)
    self.assertEmpty(_dnn_custom_calls(with_hipdnn.as_text()))
    self.assertLen(_cudnn_fusions(with_hipdnn.as_text()), 1)
    self.assertAllCloseTo(
        _on_cpu(conv_relu, lhs, rhs, bias), with_hipdnn(lhs, rhs, bias), dtype)

  @parameterized.named_parameters(
      ("_bias_alone", lambda x: x),
      ("_tanh", jnp.tanh),
      ("_leaky_relu", jax.nn.leaky_relu),
  )
  def test_other_epilogues_are_not_fused(self, activation):
    # What hipDNN does not run with a convolution is left to XLA.
    lhs, rhs = _normal(0, (2, 6, 12, 10)), _normal(1, (8, 6, 3, 3))
    bias = _normal(2, (8,))

    def conv_bias_activation(lhs, rhs, bias):
      return activation(_add_bias(_conv(lhs, rhs), bias))

    with_hipdnn = _compile(conv_bias_activation, lhs, rhs, bias, hipdnn=True)
    fusions = _cudnn_fusions(with_hipdnn.as_text())
    self.assertLen(fusions, 1)
    self.assertNotIn("add(", fusions[0])
    self.assertAllCloseTo(
        _on_cpu(conv_bias_activation, lhs, rhs, bias),
        with_hipdnn(lhs, rhs, bias), np.float32)

  def test_network_of_convolutions(self):
    lhs = _normal(0, (2, 6, 12, 10))
    filters = [_normal(1, (8, 6, 3, 3)), _normal(2, (8, 8, 3, 3)),
               _normal(3, (4, 8, 1, 1))]
    biases = [_normal(4, (8,)), _normal(5, (8,)), _normal(6, (4,))]

    def network(lhs, filters, biases):
      out = lhs
      for rhs, bias in zip(filters, biases):
        out = jax.nn.relu(_add_bias(_conv(out, rhs), bias))
      return out

    with_hipdnn = _compile(network, lhs, filters, biases, hipdnn=True)
    self.assertEmpty(_dnn_custom_calls(with_hipdnn.as_text()))
    self.assertLen(_cudnn_fusions(with_hipdnn.as_text()), 3)
    self.assertAllCloseTo(
        _on_cpu(network, lhs, filters, biases),
        with_hipdnn(lhs, filters, biases), np.float32)

    # Training it: the gradients with respect to the filters and the biases.
    def loss(filters, biases):
      return jnp.sum(network(lhs, filters, biases) ** 2)

    gradients = jax.jit(jax.grad(loss, argnums=(0, 1)),
                        compiler_options={HIPDNN_OPTION: True})
    reference = _on_cpu(jax.grad(loss, argnums=(0, 1)), filters, biases)
    result = gradients(filters, biases)
    for actual, desired in zip(jax.tree.leaves(result),
                               jax.tree.leaves(reference)):
      scale = float(jnp.max(jnp.abs(desired)))
      self.assertAllCloseTo(desired / scale, actual / scale, np.float32)

  def test_vmap_of_convolution(self):
    lhs, rhs = _normal(0, (3, 2, 6, 12, 10)), _normal(1, (3, 8, 6, 3, 3))
    for in_axes in ((0, None), (None, 0), (0, 0)):
      with self.subTest(in_axes=in_axes):
        args = [arg if axis == 0 else arg[0]
                for arg, axis in zip((lhs, rhs), in_axes)]
        batched = jax.vmap(_conv, in_axes=in_axes)
        with_hipdnn = _compile(batched, *args, hipdnn=True)
        self.assertEmpty(_dnn_custom_calls(with_hipdnn.as_text()))
        self.assertNotEmpty(_cudnn_fusions(with_hipdnn.as_text()))
        self.assertAllCloseTo(
            _on_cpu(batched, *args), with_hipdnn(*args), np.float32)

  def test_convolution_in_a_loop(self):
    lhs, rhs = _normal(0, (2, 6, 12, 10)), _normal(1, (6, 6, 3, 3))

    def iterate(lhs, rhs):
      def body(carry, _):
        return jnp.tanh(_conv(carry, rhs)), ()
      return lax.scan(body, lhs, None, length=3)[0]

    with_hipdnn = _compile(iterate, lhs, rhs, hipdnn=True)
    self.assertEmpty(_dnn_custom_calls(with_hipdnn.as_text()))
    self.assertLen(_cudnn_fusions(with_hipdnn.as_text()), 1)
    self.assertAllCloseTo(
        _on_cpu(iterate, lhs, rhs), with_hipdnn(lhs, rhs), np.float32)

  def test_deterministic_ops(self):
    lhs, rhs = _normal(0, (2, 6, 12, 10)), _normal(1, (8, 6, 3, 3))

    def loss(lhs, rhs):
      return jnp.sum(_conv(lhs, rhs) ** 2)

    gradients = jax.grad(loss, argnums=(0, 1))
    with_hipdnn = _compile(gradients, lhs, rhs, hipdnn=True,
                           xla_gpu_deterministic_ops=True)
    self.assertLen(_cudnn_fusions(with_hipdnn.as_text()), 3)
    result = with_hipdnn(lhs, rhs)
    self.assertAllCloseTo(
        _on_cpu(gradients, lhs, rhs), result, np.float32, scale=10)
    for actual, desired in zip(with_hipdnn(lhs, rhs), result):
      self.assertArraysEqual(actual, desired)

  def test_jit_with_the_compiler_option(self):
    lhs, rhs = _normal(0, (2, 6, 12, 10)), _normal(1, (8, 6, 3, 3))
    conv = jax.jit(_conv, compiler_options={HIPDNN_OPTION: True})
    self.assertAllCloseTo(_on_cpu(_conv, lhs, rhs), conv(lhs, rhs), np.float32)

  def test_hipdnn_is_off_by_default(self):
    if jtu.is_hipdnn_enabled():
      self.skipTest("hipDNN is enabled for every function by XLA_FLAGS.")
    lhs, rhs = _normal(0, (2, 6, 12, 10)), _normal(1, (8, 6, 3, 3))
    # Without the search for the fastest algorithm, whose outcome is part of
    # the compiled module and can differ from one compilation to the next.
    options = {"xla_gpu_autotune_level": 0}
    by_default = jax.jit(_conv).lower(lhs, rhs).compile(options)
    self.assertEqual(_dnn_custom_calls(by_default.as_text()),
                     ["__cudnn$convForward"])
    self.assertEmpty(_cudnn_fusions(by_default.as_text()))
    self.assertEqual(
        by_default.as_text(),
        _compile(_conv, lhs, rhs, hipdnn=False, **options).as_text())


def _attention_reference(query, key, value, bias=None, *, scale,
                         is_causal=False, q_seqlen=None, kv_seqlen=None,
                         sliding_window_length=None):
  """Dot-product attention over BTNH arrays, computed in float32.

  Follows what the DNN libraries compute: a query attends to the keys up to
  itself with `is_causal`, to no more than the last `sliding_window_length` of
  them, and to the first `kv_seqlen` keys of its batch; the result of a query
  beyond `q_seqlen` is zero.

  Returns:
    The result, of the shape of `query` with the head dimension of `value`,
    and the logarithm of the sum of the exponentials of the logits, BNT as
    the fused attention returns it.
  """
  query, key, value = (x.astype(jnp.float32) for x in (query, key, value))
  groups = query.shape[2] // key.shape[2]
  key, value = (jnp.repeat(x, groups, axis=2) for x in (key, value))
  logits = jnp.einsum("bqhd,bkhd->bhqk", query, key) * scale
  if bias is not None:
    logits = logits + bias.astype(jnp.float32)
  seq_q, seq_kv = logits.shape[-2:]
  row = lax.broadcasted_iota(np.int32, (1, 1, seq_q, seq_kv), 2)
  col = lax.broadcasted_iota(np.int32, (1, 1, seq_q, seq_kv), 3)
  keep = jnp.ones((1, 1, seq_q, seq_kv), dtype=np.bool_)
  if is_causal:
    keep = keep & (col <= row)
  if sliding_window_length is not None:
    keep = keep & (col > row - sliding_window_length)
  if kv_seqlen is not None:
    keep = keep & (col < kv_seqlen[:, None, None, None])
  logits = jnp.where(keep, logits, -jnp.inf)
  residual = jax.nn.logsumexp(logits, axis=-1)
  out = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(logits, axis=-1), value)
  if q_seqlen is not None:
    position = lax.broadcasted_iota(np.int32, (1, seq_q, 1, 1), 1)
    out = jnp.where(position < q_seqlen[:, None, None, None], out, 0.)
  return out, residual


def _qkv(dtype, batch=2, seq_q=64, seq_kv=64, heads=4, head_dim=32,
         kv_heads=None, value_head_dim=None):
  """Returns a query, a key and a value, BTNH, and a cotangent of the result."""
  kv_heads = kv_heads or heads
  value_head_dim = value_head_dim or head_dim
  query = _normal(0, (batch, seq_q, heads, head_dim), dtype)
  key = _normal(1, (batch, seq_kv, kv_heads, head_dim), dtype)
  value = _normal(2, (batch, seq_kv, kv_heads, value_head_dim), dtype)
  cotangent = _normal(3, (batch, seq_q, heads, value_head_dim), dtype)
  return query, key, value, cotangent


def _with_hipdnn(fn):
  """Returns `fn` compiled with hipDNN."""
  return jax.jit(fn, compiler_options={HIPDNN_OPTION: True})


class HipdnnAttentionTest(HipdnnTestCase):
  """The fused attention, which hipDNN runs.

  The custom calls have no other implementation on ROCm: a function that
  returns a result computed it with hipDNN.
  """

  def _check_attention(self, dtype, query, key, value, cotangent, bias=None,
                       *, differentiate_bias=False, gradient_scale=5.0,
                       **kwargs):
    """Checks the fused attention and its gradients against the reference.

    Args:
      dtype: the type of the operands.
      query: the query, BTNH.
      key: the key, BSNH.
      value: the value, BSNH.
      cotangent: the cotangent of the result that the gradients are for.
      bias: an optional bias of the logits, BNTS.
      differentiate_bias: whether to check the gradient of the bias as well.
      gradient_scale: the tolerance of the gradients, as a multiple of the one
        of the result.
      **kwargs: the mask of the attention, as _attention_reference takes it.
    """
    scale = 1.0 / np.sqrt(query.shape[-1])
    is_causal = kwargs.get("is_causal", False)
    has_seqlen = kwargs.get("q_seqlen") is not None
    mask_type = {
        (False, False): MaskType.NO_MASK,
        (False, True): MaskType.PADDING,
        (True, False): MaskType.CAUSAL,
        (True, True): MaskType.PADDING_CAUSAL,
    }[(is_causal, has_seqlen)]

    def fused(query, key, value, bias):
      return dot_product_attention(
          query, key, value, bias, None, kwargs.get("q_seqlen"),
          kwargs.get("kv_seqlen"), scale=scale, mask_type=mask_type,
          sliding_window_length=kwargs.get("sliding_window_length"))

    def reference(query, key, value, bias):
      return _attention_reference(
          query, key, value, bias, scale=scale, **kwargs)[0]

    operands = (query, key, value, bias)
    self.assertAllCloseTo(
        jax.jit(reference)(*operands), _with_hipdnn(fused)(*operands), dtype)

    def gradients(fn, cotangent):
      def vjp(query, key, value, bias):
        if differentiate_bias:
          _, pullback = jax.vjp(fn, query, key, value, bias)
        else:
          _, pullback = jax.vjp(
              lambda query, key, value: fn(query, key, value, bias),
              query, key, value)
        return pullback(cotangent)
      return vjp

    self.assertAllCloseTo(
        jax.jit(gradients(reference, cotangent.astype(jnp.float32)))(*operands),
        _with_hipdnn(gradients(fused, cotangent))(*operands), dtype,
        scale=gradient_scale)

  @parameterized.product(
      dtype=[jnp.bfloat16, np.float16],
      is_causal=[False, True],
  )
  def test_attention(self, dtype, is_causal):
    self._check_attention(dtype, *_qkv(dtype), is_causal=is_causal)

  @parameterized.product(
      dtype=[jnp.bfloat16, np.float16],
      bias_shape=[(2, 4, 64, 64), (1, 4, 64, 64), (2, 1, 64, 64),
                  (1, 1, 64, 64)],
  )
  def test_attention_with_bias(self, dtype, bias_shape):
    self._check_attention(
        dtype, *_qkv(dtype), _normal(4, bias_shape, dtype),
        differentiate_bias=True)

  @parameterized.product(is_causal=[False, True])
  def test_attention_with_sequence_lengths(self, is_causal):
    dtype = jnp.bfloat16
    self._check_attention(
        dtype, *_qkv(dtype), is_causal=is_causal,
        q_seqlen=jnp.array([40, 64], dtype=np.int32),
        kv_seqlen=jnp.array([64, 24], dtype=np.int32))

  def test_attention_with_sliding_window(self):
    dtype = jnp.bfloat16
    self._check_attention(
        dtype, *_qkv(dtype), is_causal=True, sliding_window_length=5)

  @parameterized.named_parameters(
      ("_one_element", dict(batch=1, seq_q=1, seq_kv=1, heads=1)),
      ("_odd_lengths", dict(batch=3, seq_q=33, seq_kv=65, heads=3)),
      ("_longer_queries", dict(seq_q=128, seq_kv=16)),
      ("_longer_keys", dict(seq_q=16, seq_kv=128)),
      ("_long_sequences", dict(batch=1, seq_q=1024, seq_kv=1024, heads=2)),
      ("_head_dim_8", dict(head_dim=8)),
      ("_head_dim_128", dict(head_dim=128)),
      ("_head_dim_256", dict(head_dim=256)),
      ("_head_dim_512", dict(head_dim=512)),
      ("_grouped_query_attention", dict(heads=8, kv_heads=2)),
      ("_multi_query_attention", dict(heads=4, kv_heads=1)),
      ("_smaller_value_head_dim", dict(head_dim=64, value_head_dim=32)),
      ("_larger_value_head_dim", dict(head_dim=32, value_head_dim=64)),
  )
  def test_attention_shape(self, shape):
    dtype = jnp.bfloat16
    for is_causal in (False, True):
      with self.subTest(is_causal=is_causal):
        self._check_attention(dtype, *_qkv(dtype, **shape),
                              is_causal=is_causal, gradient_scale=10.0)

  def test_attention_inference_with_any_head_dim(self):
    # hipDNN has no engine for the gradient with a head dim that is not a
    # multiple of 8.
    dtype = jnp.bfloat16
    for head_dim in (1, 12, 30):
      with self.subTest(head_dim=head_dim):
        query, key, value, _ = _qkv(dtype, head_dim=head_dim)
        scale = 1.0 / np.sqrt(head_dim)
        out = _with_hipdnn(partial(dot_product_attention, scale=scale))(
            query, key, value)
        reference, _ = _attention_reference(query, key, value, scale=scale)
        self.assertAllCloseTo(reference, out, dtype)

  def test_attention_inference_with_bias_and_mask(self):
    # hipDNN has no engine for the gradient with a bias and a mask.
    dtype = jnp.bfloat16
    query, key, value, _ = _qkv(dtype)
    bias = _normal(4, (1, 4, 64, 64), dtype)
    scale = 1.0 / np.sqrt(query.shape[-1])
    q_seqlen = jnp.array([40, 64], dtype=np.int32)
    kv_seqlen = jnp.array([64, 24], dtype=np.int32)
    out = _with_hipdnn(partial(
        dot_product_attention, scale=scale,
        mask_type=MaskType.PADDING_CAUSAL))(
            query, key, value, bias, None, q_seqlen, kv_seqlen)
    reference, _ = _attention_reference(
        query, key, value, bias, scale=scale, is_causal=True,
        q_seqlen=q_seqlen, kv_seqlen=kv_seqlen)
    self.assertAllCloseTo(reference, out, dtype)

  def test_attention_layout(self):
    dtype = jnp.bfloat16
    query, key, value, cotangent = _qkv(dtype)
    scale = 1.0 / np.sqrt(query.shape[-1])
    to_bnth = lambda x: x.transpose((0, 2, 1, 3))

    def fused(query, key, value):
      return dot_product_attention(
          query, key, value, scale=scale, qkv_layout="BNTH")

    def vjp(query, key, value, cotangent):
      return jax.vjp(fused, query, key, value)[1](cotangent)

    operands = tuple(to_bnth(x) for x in (query, key, value))
    reference = lambda *qkv: _attention_reference(*qkv, scale=scale)[0]
    self.assertAllCloseTo(to_bnth(jax.jit(reference)(query, key, value)),
                          _with_hipdnn(fused)(*operands), dtype)
    reference_gradients = jax.jit(
        lambda *qkv: jax.vjp(reference, *qkv)[1](
            cotangent.astype(jnp.float32)))(query, key, value)
    self.assertAllCloseTo(
        tuple(to_bnth(x) for x in reference_gradients),
        _with_hipdnn(vjp)(*operands, to_bnth(cotangent)), dtype, scale=5.0)

  def test_attention_residual(self):
    dtype = jnp.bfloat16
    query, key, value, _ = _qkv(dtype)
    scale = 1.0 / np.sqrt(query.shape[-1])
    out, residual = _with_hipdnn(partial(
        dot_product_attention, scale=scale, return_residual=True))(
            query, key, value)
    reference = _attention_reference(query, key, value, scale=scale)
    self.assertAllCloseTo(reference, (out, residual), dtype)

  def test_attention_dropout(self):
    # hipDNN draws the dropout mask from a random stream of its own: the
    # result can only be compared with the one without dropout.
    dtype = jnp.bfloat16
    query, key, value, cotangent = _qkv(dtype)

    def fused(dropout_rate):
      def fn(query, key, value):
        out, pullback = jax.vjp(
            lambda *qkv: dot_product_attention(
                *qkv, scale=0.5, dropout_rate=dropout_rate),
            query, key, value)
        return out, pullback(cotangent)
      return _with_hipdnn(fn)(query, key, value)

    out, gradients = fused(0.2)
    out_without_dropout, _ = fused(0.)
    for x in (out, *gradients):
      self.assertTrue(bool(jnp.all(jnp.isfinite(x.astype(jnp.float32)))))
    self.assertFalse(bool(jnp.all(out == out_without_dropout)))
    # Dropout scales what it keeps, so that the mean is the same.
    self.assertAllClose(
        jnp.mean(out.astype(jnp.float32)),
        jnp.mean(out_without_dropout.astype(jnp.float32)), atol=5e-2)

  def test_vmap_of_attention(self):
    dtype = jnp.bfloat16
    query, key, value, _ = _qkv(dtype)
    scale = 1.0 / np.sqrt(query.shape[-1])
    queries = jnp.stack([query, query[::-1], -query])

    def fused(query, key, value):
      return dot_product_attention(query, key, value, scale=scale)

    out = _with_hipdnn(jax.vmap(fused, in_axes=(0, None, None)))(
        queries, key, value)
    reference = jnp.stack([
        _attention_reference(q, key, value, scale=scale)[0] for q in queries])
    self.assertAllCloseTo(reference, out, dtype)

  def test_nn_dot_product_attention(self):
    dtype = jnp.bfloat16
    query, key, value, cotangent = _qkv(dtype)
    scale = 1.0 / np.sqrt(query.shape[-1])

    def fused(query, key, value):
      return jax.nn.dot_product_attention(
          query, key, value, is_causal=True, implementation="cudnn")

    def vjp(query, key, value):
      return jax.vjp(fused, query, key, value)[1](cotangent)

    reference = lambda *qkv: _attention_reference(
        *qkv, scale=scale, is_causal=True)[0]
    operands = (query, key, value)
    self.assertAllCloseTo(
        jax.jit(reference)(*operands), _with_hipdnn(fused)(*operands), dtype)
    self.assertAllCloseTo(
        jax.jit(lambda *qkv: jax.vjp(reference, *qkv)[1](
            cotangent.astype(jnp.float32)))(*operands),
        _with_hipdnn(vjp)(*operands), dtype, scale=5.0)

  def test_attention_is_a_cudnn_custom_call(self):
    query, key, value, cotangent = _qkv(jnp.bfloat16)

    def vjp(query, key, value):
      return jax.vjp(dot_product_attention, query, key, value)[1](cotangent)

    forward = _compile(dot_product_attention, query, key, value, hipdnn=True)
    self.assertEqual(_dnn_custom_calls(forward.as_text()),
                     ["__cudnn$fmhaSoftmax"])
    backward = _compile(vjp, query, key, value, hipdnn=True)
    self.assertEqual(_dnn_custom_calls(backward.as_text()),
                     ["__cudnn$fmhaSoftmax", "__cudnn$fmhaSoftmaxBackward"])

  def test_attention_needs_hipdnn(self):
    if jtu.is_hipdnn_enabled():
      self.skipTest("hipDNN is enabled for every function by XLA_FLAGS.")
    query, key, value, _ = _qkv(jnp.bfloat16)
    # The error of XLA names the flag.
    with self.assertRaisesRegex(jax.errors.JaxRuntimeError,
                                "--xla_gpu_enable_hipdnn=true"):
      jax.jit(dot_product_attention)(query, key, value)

  def test_fp8_attention_is_not_supported(self):
    query, key, value, _ = _qkv(jnp.bfloat16)
    fp8_params = dict.fromkeys(
        ("amax_dQ", "amax_dK", "amax_dV", "amax_dP", "descale_q", "descale_k",
         "descale_v", "descale_s", "scale_s", "scale_o", "descale_o",
         "descale_dO", "descale_dP", "scale_dQ", "scale_dK", "scale_dV",
         "scale_dP"), 1.0)
    with self.assertRaisesRegex(NotImplementedError,
                                "FP8 attention is not supported on ROCm"):
      dot_product_attention(
          query, key, value, fp8_params=fp8_params, use_fp8=True)

  def test_score_mod_is_not_supported(self):
    query, key, value, _ = _qkv(jnp.bfloat16)
    with self.assertRaisesRegex(NotImplementedError,
                                "score_mod .* is not supported on ROCm"):
      dot_product_attention(query, key, value, score_mod=lambda score: score)


# What a process does with hipDNN: prints a line of JSON with
#   loaded_at_start: whether hipDNN is loaded once the backends are
#     initialized, before anything is compiled;
#   cudnn_fusions: the number of cuDNN fusions of a compiled convolution;
#   dnn_custom_calls: the custom calls to a DNN library of it;
#   convolution_error: the largest difference of its result to the CPU's;
#   loaded_after_convolution: whether hipDNN is loaded then;
#   attention_error: the largest difference of the fused attention to the
#     attention that XLA computes;
#   and, for what raises, the message of the exception as <name>_exception.
_PROGRAM = r"""
import json
import re

import ml_dtypes
import numpy as np


def hipdnn_is_loaded():
  with open("/proc/self/maps") as maps:
    return any(
        line.rstrip().rsplit("/", 1)[-1].startswith("libhipdnn_backend")
        for line in maps)


report = {}

import jax
from jax import lax

devices = jax.devices()
report["platform"] = devices[0].platform
report["loaded_at_start"] = hipdnn_is_loaded()

# The operands are NumPy arrays: nothing but what is reported is compiled.
rng = np.random.default_rng(0)
lhs = rng.standard_normal((2, 6, 12, 10), dtype=np.float32)
rhs = rng.standard_normal((8, 6, 3, 3), dtype=np.float32)


def conv(lhs, rhs):
  return lax.conv_general_dilated(
      lhs, rhs, (1, 1), "SAME", dimension_numbers=("NCHW", "OIHW", "NCHW"))


try:
  compiled = jax.jit(conv).lower(lhs, rhs).compile()
  text = compiled.as_text()
  report["cudnn_fusions"] = text.count('"kind":"__cudnn$fusion"')
  report["dnn_custom_calls"] = sorted(
      re.findall(r'custom_call_target="(__cudnn\$[^"]+)"', text))
  cpu = jax.devices("cpu")[0]
  reference = jax.jit(conv)(jax.device_put(lhs, cpu), jax.device_put(rhs, cpu))
  report["convolution_error"] = float(
      np.max(np.abs(np.asarray(compiled(lhs, rhs)) - np.asarray(reference))))
except Exception as e:
  report["convolution_exception"] = str(e)
report["loaded_after_convolution"] = hipdnn_is_loaded()

query, key, value = (
    rng.standard_normal((2, 32, 4, 32), dtype=np.float32).astype(
        ml_dtypes.bfloat16) for _ in range(3))


def attention(implementation):
  return jax.jit(lambda query, key, value: jax.nn.dot_product_attention(
      query, key, value, implementation=implementation))


try:
  out = attention("cudnn")(query, key, value)
  reference = attention(None)(query, key, value)
  report["attention_error"] = float(np.max(np.abs(
      np.asarray(out, dtype=np.float32) -
      np.asarray(reference, dtype=np.float32))))
except Exception as e:
  report["attention_exception"] = str(e)

print("REPORT:" + json.dumps(report))
"""


def _run_program(xla_flags=None, **environment):
  """Runs _PROGRAM in a process of its own and returns what it reports.

  Args:
    xla_flags: flags that XLA_FLAGS has in the process in addition to the ones
      of this process, of which the one for hipDNN is left out.
    **environment: environment variables of the process, in addition to the
      ones of this process.

  Returns:
    The report of the program, a dictionary.
  """
  flags = [flag for flag in os.environ.get("XLA_FLAGS", "").split()
           if not flag.startswith("--" + HIPDNN_OPTION)]
  if xla_flags:
    flags.append(xla_flags)
  env = {**os.environ, **environment, "XLA_FLAGS": " ".join(flags)}
  completed = subprocess.run(
      [sys.executable, "-c", _PROGRAM], env=env, capture_output=True,
      text=True, timeout=600, check=False)
  reports = [line for line in completed.stdout.splitlines()
             if line.startswith("REPORT:")]
  if completed.returncode != 0 or len(reports) != 1:
    raise AssertionError(
        f"The program failed with exit code {completed.returncode}.\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}")
  return json.loads(reports[0][len("REPORT:"):])


class HipdnnProcessTest(HipdnnTestCase):
  """What XLA_FLAGS and the environment make a process do with hipDNN."""

  @parameterized.parameters(None, "--xla_gpu_enable_hipdnn=false")
  def test_process_does_not_load_hipdnn_by_default(self, xla_flags):
    report = _run_program(xla_flags)
    self.assertEqual(report["platform"], "gpu")
    self.assertFalse(report["loaded_at_start"])
    self.assertEqual(report["cudnn_fusions"], 0)
    self.assertEqual(report["dnn_custom_calls"], ["__cudnn$convForward"])
    self.assertLess(report["convolution_error"], 1e-3)
    self.assertFalse(report["loaded_after_convolution"])
    # The fused attention needs hipDNN: the error of XLA names the flag.
    self.assertIn("--xla_gpu_enable_hipdnn=true",
                  report["attention_exception"])

  @parameterized.parameters("--xla_gpu_enable_hipdnn=true",
                            "--xla_gpu_enable_hipdnn")
  def test_xla_flags_enable_hipdnn(self, xla_flags):
    report = _run_program(xla_flags)
    self.assertEqual(report["platform"], "gpu")
    # XLA loads hipDNN when it first compiles something.
    self.assertFalse(report["loaded_at_start"])
    self.assertEqual(report["cudnn_fusions"], 1)
    self.assertEmpty(report["dnn_custom_calls"])
    self.assertLess(report["convolution_error"], 1e-3)
    self.assertTrue(report["loaded_after_convolution"])
    self.assertLess(report["attention_error"], 2e-2)

  def test_unusable_hipdnn_is_reported(self):
    # hipDNN is asked for, so a hipDNN that cannot be used is an error, which
    # says what is wrong, rather than a reason to do without it.
    directory = "/nonexistent/hipdnn"
    report = _run_program("--xla_gpu_enable_hipdnn=true",
                          HIPDNN_BACKEND_LIBRARY_PATH=directory)
    self.assertFalse(report["loaded_after_convolution"])
    for name in ("convolution_exception", "attention_exception"):
      self.assertIn("hipDNN", report[name])
      self.assertIn(directory, report[name])

    # Without the flag, the same process has no use for hipDNN.
    report = _run_program(HIPDNN_BACKEND_LIBRARY_PATH=directory)
    self.assertEqual(report["dnn_custom_calls"], ["__cudnn$convForward"])
    self.assertLess(report["convolution_error"], 1e-3)
    self.assertFalse(report["loaded_after_convolution"])


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
