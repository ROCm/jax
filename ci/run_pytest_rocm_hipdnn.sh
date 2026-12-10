#!/bin/bash
# Copyright 2026 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# Runs the Pytest ROCm tests of what hipDNN runs, with hipDNN enabled in XLA.
# Requires the jaxlib and ROCm plugin wheels to be present inside
# $JAXCI_OUTPUT_DIR (../dist), and a ROCm that has hipDNN.
#
# hipDNN is the graph-based DNN library of ROCm. XLA uses it only where it is
# asked to (--xla_gpu_enable_hipdnn), and then runs the convolutions that
# hipDNN supports and the fused attention with it. ci/run_pytest_rocm.sh does
# not ask for it; this run does, for the tests of convolutions and of
# attention, which it selects by their names, and for the tests of hipDNN
# itself. To run every test with hipDNN instead, set
# JAXCI_ROCM_ENABLE_HIPDNN=1 for ci/run_pytest_rocm.sh.
#
# -e: abort script if one command fails
# -u: error if undefined variable used
# -x: log all commands
# -o history: record shell history
# -o allexport: export all functions and variables to be available to subscripts
set -exu -o history -o allexport

# Makes ci/utilities/rocm_test_env.sh add the flag to XLA_FLAGS.
JAXCI_ROCM_ENABLE_HIPDNN=1

source ./ci/utilities/prepare_rocm_tests.sh

# Running this script is a request for hipDNN, so a host without it fails
# instead of reporting success for tests that were all skipped.
"$JAXCI_PYTHON" -c "
import sys
from jax._src import test_util as jtu
reason = jtu.hipdnn_skip_reason()
sys.exit(f'The tests cannot use hipDNN: {reason}' if reason else 0)
"

# ==============================================================================
# Run tests
# ==============================================================================

echo "Running ROCm tests with hipDNN..."

# Don't abort the script if one command fails to ensure we run both test
# commands below.
set +e

# Run the single-accelerator tests in parallel.
"$JAXCI_PYTHON" -m pytest -n $num_processes --tb=short \
-o faulthandler_timeout=300 --durations=20 \
--json-report --json-report-file=${LOGS_DIR}/pytest_results_hipdnn_single.json \
--junitxml=test-artifacts/junit-hipdnn-single.xml \
-m "not multiaccelerator" \
-k "conv or correlate or attention or hipdnn" \
$rocm_pytest_deselect \
tests

first_cmd_retval=$?

# The attention tests that shard their operands over four devices are not
# among the multi-accelerator tests of ci/run_pytest_rocm_multi.sh. Run them
# across all GPUs without xdist, which gives each process one device.
if [[ $gpu_count -ge 4 ]]; then
  unset JAX_ENABLE_ROCM_XDIST

  "$JAXCI_PYTHON" -m pytest --tb=short \
  -o faulthandler_timeout=300 --durations=20 \
  --json-report --json-report-file=${LOGS_DIR}/pytest_results_hipdnn_multi.json \
  --junitxml=test-artifacts/junit-hipdnn-multi.xml \
  tests/fused_attention_stablehlo_multigpu_test.py

  second_cmd_retval=$?
else
  echo "Skipping the sharded attention tests (they need 4 GPUs, found $gpu_count)"
  second_cmd_retval=0
fi

# Exit with failure if either command fails.
if [[ $first_cmd_retval -ne 0 ]]; then
  exit $first_cmd_retval
elif [[ $second_cmd_retval -ne 0 ]]; then
  exit $second_cmd_retval
else
  exit 0
fi
