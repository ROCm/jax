/* Copyright 2026 The JAX Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef JAXLIB_ROCM_VERSIONS_HELPERS_H_
#define JAXLIB_ROCM_VERSIONS_HELPERS_H_

#include <string>

namespace jax::rocm {

int HipRuntimeGetVersion();
int HipDriverGetVersion();
int HipDeviceCount();

// The version of hipDNN, the library that runs the DNN graph Custom Calls on
// ROCm. hipDNN is an optional part of ROCm and nothing in JAX links against
// it: its backend library is loaded the first time one of these is called, the
// way XLA loads it when hipDNN is enabled. Both throw std::runtime_error if
// hipDNN is not installed.
//
// hipDNN only reports a version string, such as "0.5.0.597f2e3b". The integer
// form is assembled the way cuDNN's own macro does it, major * 10000 +
// minor * 100 + patch, to keep the two comparable in Python.
std::string HipdnnGetVersionString();
int HipdnnGetVersion();

}  // namespace jax::rocm

#endif  // JAXLIB_ROCM_VERSIONS_HELPERS_H_
