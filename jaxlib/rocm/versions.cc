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

#include <exception>

#include "nanobind/nanobind.h"
#include "nanobind/stl/string.h"  // IWYU pragma: keep
#include "jaxlib/gpu/vendor.h"
#include "jaxlib/rocm/versions_helpers.h"

namespace jax::rocm {
namespace {

namespace nb = nanobind;

// Wraps `fn` so that what it throws reaches Python as a RuntimeError.
//
// nanobind hands an exception it does not know to a translator that all
// extension modules of the process share: the one of the module that was
// imported first. Each JAX extension module links a C++ runtime of its own,
// so that translator cannot tell what an exception thrown here is, and Python
// would get a SystemError. nanobind's own exceptions never get that far: the
// code that catches them is part of this module.
template <typename Fn>
auto RaisesRuntimeError(Fn fn) {
  return [fn]() {
    try {
      return fn();
    } catch (const std::exception& e) {
      throw nb::builtin_exception(nb::exception_type::runtime_error, e.what());
    }
  };
}

NB_MODULE(_versions, m) {
  // Nanobind's leak checking sometimes returns false positives for this file.
  // The problem appears related to forming a closure of a nanobind function.
  nb::set_leak_warnings(false);

  // Build versions, i.e., what version of the headers was JAX compiled against?
  m.def("hip_runtime_build_version", []() { return HIP_VERSION; });

  m.def("hip_runtime_get_version", RaisesRuntimeError(&HipRuntimeGetVersion));
  m.def("hip_driver_get_version", RaisesRuntimeError(&HipDriverGetVersion));
  m.def("hip_device_count", RaisesRuntimeError(&HipDeviceCount));
  m.def("hipdnn_get_version_string",
        RaisesRuntimeError(&HipdnnGetVersionString));
  m.def("hipdnn_get_version", RaisesRuntimeError(&HipdnnGetVersion));
}

}  // namespace
}  // namespace jax::rocm
