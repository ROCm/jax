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

#include <dlfcn.h>

#include <cstdlib>
#include <optional>
#include <string>

#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h"  // IWYU pragma: keep
#include "nanobind/stl/string.h"  // IWYU pragma: keep
#include "rocm/rocm_config.h"

namespace jax::hip {
namespace {

// The version of the hipDNN headers that XLA was compiled against, as
// 10000 * major + 100 * minor + patch, or 0 if XLA was compiled without
// hipDNN. XLA's ROCm configuration defines TF_HIPDNN_VERSION, as 0 for a ROCm
// installation without hipDNN; a version of XLA that cannot use hipDNN does
// not define it at all.
int HipdnnBuildVersion() {
#ifdef TF_HIPDNN_VERSION
  return TF_HIPDNN_VERSION;
#else
  return 0;
#endif
}

// Loads the hipDNN backend library, the library XLA runs convolutions with
// when hipDNN is enabled, and returns its handle, or nullptr if there is none.
// hipDNN is an optional part of a ROCm installation and XLA loads it only when
// it is enabled, so this module does not link against it.
//
// The library is loaded from the directory named by
// HIPDNN_BACKEND_LIBRARY_PATH, hipDNN's variable for it, if that is an
// absolute path and the library loads from there, and by its name otherwise.
// By name, the dynamic loader returns a library that is already in the
// process, wherever it came from, and otherwise searches as for any library;
// the run path of this module names the same ROCm directories as that of the
// ROCm PJRT plugin. XLA has a step of its own before any of this: it loads
// the library from the directory of the HIP runtime or of MIOpen that the
// process has loaded.
void* LoadHipdnnBackend() {
  static constexpr char kLibrary[] = "libhipdnn_backend.so";
  const char* directory = std::getenv("HIPDNN_BACKEND_LIBRARY_PATH");
  if (directory != nullptr && directory[0] == '/') {
    const std::string path = std::string(directory) + "/" + kLibrary;
    if (void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
      return handle;
    }
  }
  return dlopen(kLibrary, RTLD_NOW | RTLD_LOCAL);
}

// The version the hipDNN backend library reports for itself, for example
// "0.5.0.20cf0822c", or nullopt if the library cannot be loaded. This is not
// HipdnnBuildVersion() in another form: a ROCm installation can ship the
// library in another version than the headers. The library stays loaded.
std::optional<std::string> HipdnnGetVersion() {
  void* handle = LoadHipdnnBackend();
  if (handle == nullptr) {
    return std::nullopt;
  }
  using VersionString = const char* (*)();
  auto version_string =
      reinterpret_cast<VersionString>(dlsym(handle, "hipdnnVersionString_ext"));
  const char* version = version_string != nullptr ? version_string() : nullptr;
  if (version == nullptr) {
    return std::nullopt;
  }
  return std::string(version);
}

NB_MODULE(_versions, m) {
  m.def("hipdnn_build_version", &HipdnnBuildVersion);
  m.def("hipdnn_get_version", &HipdnnGetVersion);
}

}  // namespace
}  // namespace jax::hip
