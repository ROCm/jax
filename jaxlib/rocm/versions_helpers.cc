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

#include "jaxlib/rocm/versions_helpers.h"

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "absl/base/dynamic_annotations.h"
#include "absl/synchronization/mutex.h"
#include "jaxlib/gpu/gpu_kernel_helpers.h"
#include "jaxlib/gpu/vendor.h"

namespace jax::rocm {

namespace {

constexpr char kHipdnnBackendLibrary[] = "libhipdnn_backend.so";

// Returns the directory the HIP runtime of this process was loaded from, or an
// empty string if that cannot be determined.
std::string HipRuntimeDirectory() {
  Dl_info info;
  if (dladdr(reinterpret_cast<const void*>(&hipRuntimeGetVersion), &info) ==
          0 ||
      info.dli_fname == nullptr) {
    return "";
  }
  const std::string path = info.dli_fname;
  const size_t slash = path.rfind('/');
  return slash == std::string::npos ? "" : path.substr(0, slash);
}

// Loads hipDNN's backend library and returns the version string it reports.
// The library stays loaded: it is the one XLA uses once hipDNN is enabled.
std::string LoadHipdnnVersionString() {
  // The backend library is looked for where hipDNN looks for it when XLA uses
  // it, in the same order: the directory named by HIPDNN_BACKEND_LIBRARY_PATH,
  // the directory of the HIP runtime, and the library search path, which
  // includes the RUNPATH of this module with the ROCm packages installed next
  // to it. hipDNN also looks next to the module that uses it; that is XLA's
  // plugin, which does not come with a hipDNN. Like hipDNN, this takes the
  // first candidate that loads.
  std::vector<std::string> candidates;
  if (const char* directory = std::getenv("HIPDNN_BACKEND_LIBRARY_PATH");
      directory != nullptr && directory[0] == '/') {
    candidates.push_back(std::string(directory) + "/" + kHipdnnBackendLibrary);
  }
  if (const std::string directory = HipRuntimeDirectory(); !directory.empty()) {
    candidates.push_back(directory + "/" + kHipdnnBackendLibrary);
  }
  candidates.push_back(kHipdnnBackendLibrary);

  void* library = nullptr;
  std::string loaded;
  std::string errors;
  for (const std::string& candidate : candidates) {
    library = dlopen(candidate.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (library != nullptr) {
      loaded = candidate;
      break;
    }
    const char* error = dlerror();
    errors += "\n  ";
    errors += error != nullptr ? error : (candidate + ": cannot be loaded");
  }
  if (library == nullptr) {
    throw std::runtime_error("hipDNN not found. Tried:" + errors);
  }

  using VersionStringFn = const char* (*)();
  const auto version_string = reinterpret_cast<VersionStringFn>(
      dlsym(library, "hipdnnVersionString_ext"));
  const char* version = version_string != nullptr ? version_string() : nullptr;
  if (version == nullptr || version[0] == '\0') {
    // Some other library under hipDNN's name. hipDNN does not look further
    // either.
    dlclose(library);
    throw std::runtime_error("hipDNN not found: " + loaded +
                             " does not report a hipDNN version.");
  }
  return version;
}

}  // namespace

int HipRuntimeGetVersion() {
  int version;
  JAX_THROW_IF_ERROR(JAX_AS_STATUS(hipRuntimeGetVersion(&version)));
  ABSL_ANNOTATE_MEMORY_IS_INITIALIZED(&version, sizeof version);
  return version;
}

int HipDriverGetVersion() {
  int version;
  JAX_THROW_IF_ERROR(JAX_AS_STATUS(hipDriverGetVersion(&version)));
  ABSL_ANNOTATE_MEMORY_IS_INITIALIZED(&version, sizeof version);
  return version;
}

int HipDeviceCount() {
  int device_count = 0;
  const hipError_t error = hipGetDeviceCount(&device_count);
  // HIP reports a machine without devices as an error instead of a count.
  if (error == hipErrorNoDevice) {
    return 0;
  }
  JAX_THROW_IF_ERROR(JAX_AS_STATUS(error));
  ABSL_ANNOTATE_MEMORY_IS_INITIALIZED(&device_count, sizeof device_count);
  return device_count;
}

std::string HipdnnGetVersionString() {
  static absl::Mutex mutex;
  // Only a version that was found is remembered, so that a hipDNN that could
  // not be found is looked for again.
  static const std::string* version = nullptr;
  absl::MutexLock lock(mutex);
  if (version == nullptr) {
    version = new std::string(LoadHipdnnVersionString());
  }
  return *version;
}

int HipdnnGetVersion() {
  const std::string version = HipdnnGetVersionString();
  int major = 0, minor = 0, patch = 0;
  if (std::sscanf(version.c_str(), "%d.%d.%d", &major, &minor, &patch) < 2) {
    throw std::runtime_error("Could not parse hipDNN version '" + version +
                             "'.");
  }
  return major * 10000 + minor * 100 + patch;
}

}  // namespace jax::rocm
