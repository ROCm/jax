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

import re

from absl.testing import absltest, parameterized
import jax
from jax import lax
from jax._src import test_util as jtu
import jax.numpy as jnp
import numpy as np


jax.config.parse_flags_with_absl()

# How the optimized HLO tells which library runs a convolution. XLA wraps a
# convolution for hipDNN in a fusion of this kind, whose computation has the
# convolution, marked with what XLA found it to be (convolution_kind=fprop, or
# dgrad or wgrad for a gradient with respect to the input or the filter), and
# the bias and the activation that XLA fused with it. A convolution for MIOpen
# is a custom call to one of these targets. A convolution instruction anywhere
# else is one that XLA compiles itself.
_HIPDNN_FUSION = '"kind":"__cudnn$fusion"'
_MIOPEN_CONVOLUTION = 'custom_call_target="__cudnn$conv'
_COMPUTATION = re.compile(
    r"^(?:ENTRY )?%(\S+) \([^\n]*\) -> [^\n]* \{\n((?s:.*?))^\}", re.MULTILINE)

_DTYPES = [np.float16, jnp.bfloat16, np.float32]

# The operands of every test are integers of magnitude at most 2, and no
# convolution below, nor a gradient of it, adds up more than 32 non-zero
# products for one element of its result. All partial sums are therefore
# integers of magnitude at most 128, which bfloat16, the least precise of the
# three element types, holds exactly: a library that adds up the products of
# an element, in any order and in the element type or a wider one, returns
# the exact result. Keep it that way when adding a convolution.
_CONVOLUTIONS = [
    dict(
        testcase_name="_nchw",
        lhs_shape=(2, 3, 5, 6),
        rhs_shape=(4, 3, 2, 3),
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
    ),
    dict(
        testcase_name="_nhwc",
        lhs_shape=(2, 5, 6, 3),
        rhs_shape=(2, 3, 3, 4),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    ),
    dict(
        testcase_name="_same_padding",
        lhs_shape=(1, 5, 6, 3),
        rhs_shape=(2, 3, 3, 4),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        padding="SAME",
    ),
    dict(
        testcase_name="_asymmetric_padding",
        lhs_shape=(1, 3, 4, 5),
        rhs_shape=(4, 3, 2, 3),
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
        padding=((1, 2), (0, 1)),
    ),
    dict(
        testcase_name="_strides",
        lhs_shape=(2, 5, 6, 3),
        rhs_shape=(2, 3, 3, 4),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        window_strides=(2, 2),
        padding="SAME",
    ),
    dict(
        testcase_name="_rhs_dilation",
        lhs_shape=(2, 3, 5, 6),
        rhs_shape=(4, 3, 2, 3),
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
        rhs_dilation=(2, 1),
    ),
    dict(
        testcase_name="_lhs_dilation",
        lhs_shape=(1, 3, 4, 3),
        rhs_shape=(2, 3, 3, 4),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        padding=((1, 1), (2, 2)),
        lhs_dilation=(2, 2),
    ),
    dict(
        testcase_name="_feature_groups",
        lhs_shape=(2, 4, 5, 6),
        rhs_shape=(4, 2, 2, 3),
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
        feature_group_count=2,
    ),
    dict(
        testcase_name="_depthwise",
        lhs_shape=(2, 5, 6, 3),
        rhs_shape=(2, 3, 1, 6),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        feature_group_count=3,
    ),
    dict(
        testcase_name="_1d",
        lhs_shape=(2, 8, 3),
        rhs_shape=(3, 3, 4),
        dimension_numbers=("NWC", "WIO", "NWC"),
        window_strides=(2,),
        padding="SAME",
    ),
    dict(
        testcase_name="_3d",
        lhs_shape=(1, 3, 4, 5, 2),
        rhs_shape=(2, 2, 3, 2, 2),
        dimension_numbers=("NDHWC", "DHWIO", "NDHWC"),
    ),
]

# An activation and the operation that it is in the optimized HLO: XLA turns
# the minimum of a maximum, which relu6 is, into a clamp.
_ACTIVATIONS = [
    dict(testcase_name="_relu", activation=jax.nn.relu, hlo_op="maximum"),
    dict(testcase_name="_relu6", activation=jax.nn.relu6, hlo_op="clamp"),
]

# Compiler options under which what XLA fuses with a convolution does not
# depend on timing. By default XLA measures the ways it has to run a
# convolution that is followed by a bias and an activation, among them hipDNN
# for all three and hipDNN for the convolution alone, and takes the fastest.
# Without autotuning it takes the first that compiles, which is hipDNN for all
# three: `fused` is True. With deterministic operations it takes hipDNN for
# all three if hipDNN has a deterministic implementation of that, which
# depends on the convolution and on the element type, and for the convolution
# alone if not: `fused` is None. Each set names every option it depends on, so
# that XLA_FLAGS of the environment do not change what it stands for.
_OPTIONS = [
    dict(testcase_name="",
         options={"xla_gpu_autotune_level": 0,
                  "xla_gpu_deterministic_ops": False,
                  "xla_gpu_exclude_nondeterministic_ops": False},
         fused=True),
    dict(testcase_name="_deterministic",
         options={"xla_gpu_deterministic_ops": True}, fused=None),
]


def _named_product(*groups):
  """The product of lists of named parameters, with their names joined."""
  cases = [dict(testcase_name="")]
  for group in groups:
    cases = [
        {**case, **params,
         "testcase_name": case["testcase_name"] + params["testcase_name"]}
        for case in cases for params in group
    ]
  return cases


def _dtypes():
  return [dict(testcase_name=f"_{np.dtype(dtype).name}", dtype=dtype)
          for dtype in _DTYPES]


def _convolution(dimension_numbers, window_strides=None, padding="VALID",
                 lhs_dilation=None, rhs_dilation=None, feature_group_count=1):
  if window_strides is None:
    window_strides = (1,) * (len(dimension_numbers[0]) - 2)

  def convolution(lhs, rhs):
    return lax.conv_general_dilated(
        lhs, rhs, window_strides, padding, lhs_dilation=lhs_dilation,
        rhs_dilation=rhs_dilation, dimension_numbers=dimension_numbers,
        feature_group_count=feature_group_count)

  return convolution


def _convolutions(hlo):
  """Returns who runs the convolutions of an optimized HLO module.

  The result is the computations of the module's hipDNN fusions, as text, and
  the number of convolutions that hipDNN does not run."""
  computations = dict(_COMPUTATION.findall(hlo))
  fused = []
  for line in hlo.splitlines():
    if _HIPDNN_FUSION not in line:
      continue
    called = re.search(r"calls=%([^\s,]+)", line)
    if called is None:
      raise AssertionError(
          f"Expected calls=%<computation> in the hipDNN fusion: {line}")
    if called[1] not in computations:
      raise AssertionError(
          "Expected the computation of the hipDNN fusion in the module, as "
          f"'%{called[1]} (<parameters>) -> <type> {{ ... }}'")
    fused.append(called[1])
  others = hlo.count(_MIOPEN_CONVOLUTION) + sum(
      body.count(" convolution(") for name, body in computations.items()
      if name not in fused)
  return [computations[name] for name in fused], others


class HipdnnConvFusionTest(jtu.JaxTestCase):

  def setUp(self):
    if not jtu.test_device_matches(["rocm"]):
      self.skipTest("hipDNN is only used on AMD GPUs")
    if not jtu.is_hipdnn_available():
      self.skipTest("hipDNN is not available")
    super().setUp()

  def _operands(self, dtype, *shapes):
    rand = jtu.rand_int(self.rng(), -2, 3)
    return [rand(shape, dtype) for shape in shapes]

  def _check_hipdnn_against_miopen(self, fun, *args, kinds=("fprop",),
                                   options=None):
    """Checks that hipDNN runs the convolution of `fun`, and runs it right.

    `fun` is compiled for MIOpen and, with `options`, for hipDNN. Returns the
    computation of the hipDNN fusion, as text."""
    lowered = jax.jit(fun).lower(*args)
    with_miopen = lowered.compile({"xla_gpu_enable_hipdnn": False})
    with_hipdnn = lowered.compile(
        {"xla_gpu_enable_hipdnn": True, **(options or {})})

    fusions, others = _convolutions(with_miopen.as_text())
    self.assertEmpty(fusions)
    self.assertEqual(others, 1)
    fusions, others = _convolutions(with_hipdnn.as_text())
    self.assertLen(fusions, 1)
    self.assertEqual(others, 0)
    kind = re.search(r" convolution\(.*convolution_kind=(\w+)", fusions[0])
    self.assertIsNotNone(kind)
    self.assertIn(kind[1], kinds)

    # Neither library has anything to round, see _CONVOLUTIONS.
    self.assertArraysEqual(with_hipdnn(*args), with_miopen(*args))
    return fusions[0]

  @parameterized.named_parameters(_named_product(_CONVOLUTIONS, _dtypes()))
  def test_convolution(self, lhs_shape, rhs_shape, dtype, **kwargs):
    lhs, rhs = self._operands(dtype, lhs_shape, rhs_shape)
    self._check_hipdnn_against_miopen(_convolution(**kwargs), lhs, rhs)

  @parameterized.named_parameters(_named_product(
      _CONVOLUTIONS,
      [dict(testcase_name="_wrt_lhs", argnum=0, kind="dgrad"),
       dict(testcase_name="_wrt_rhs", argnum=1, kind="wgrad")],
      _dtypes()))
  def test_convolution_grad(self, lhs_shape, rhs_shape, argnum, kind, dtype,
                            **kwargs):
    convolution = _convolution(**kwargs)
    out_shape = jax.eval_shape(
        convolution, jax.ShapeDtypeStruct(lhs_shape, dtype),
        jax.ShapeDtypeStruct(rhs_shape, dtype)).shape
    lhs, rhs, weights = self._operands(dtype, lhs_shape, rhs_shape, out_shape)

    def loss(lhs, rhs, weights):
      return jnp.sum(convolution(lhs, rhs) * weights)

    # The gradient of a convolution is a convolution, which XLA hands to
    # hipDNN as the gradient that it is where it recognizes one, and as a
    # forward convolution otherwise.
    self._check_hipdnn_against_miopen(
        jax.grad(loss, argnums=argnum), lhs, rhs, weights,
        kinds=(kind, "fprop"))

  # XLA keeps the configuration that autotuning found for a fusion for as long
  # as the process lives, and uses it where autotuning is off as well. The
  # fusions of this test must therefore not be compiled with autotuning, here
  # or in another test of this file.
  @parameterized.named_parameters(_named_product(
      [case for case in _CONVOLUTIONS if case["testcase_name"] in
       ("_nchw", "_nhwc", "_feature_groups", "_1d")],
      _ACTIVATIONS, _OPTIONS, _dtypes()))
  def test_convolution_bias_activation(self, lhs_shape, rhs_shape, activation,
                                       hlo_op, options, fused, dtype,
                                       **kwargs):
    convolution = _convolution(**kwargs)
    _, rhs_spec, out_spec = kwargs["dimension_numbers"]
    feature_axis = out_spec.index("C")
    lhs, rhs, bias = self._operands(
        dtype, lhs_shape, rhs_shape, (rhs_shape[rhs_spec.index("O")],))

    def fun(lhs, rhs, bias):
      out = convolution(lhs, rhs)
      bias = jnp.expand_dims(
          bias, [axis for axis in range(out.ndim) if axis != feature_axis])
      return activation(out + bias)

    fusion = self._check_hipdnn_against_miopen(
        fun, lhs, rhs, bias, options=options)
    # XLA computes the sum and the activation of bfloat16 values in float32,
    # which is not what it fuses with a convolution: hipDNN runs the
    # convolution alone, under any options.
    expect_fused = False if dtype == jnp.bfloat16 else fused
    if expect_fused is not None:
      self.assertEqual(" add(" in fusion, expect_fused)
      self.assertEqual(f" {hlo_op}(" in fusion, expect_fused)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
