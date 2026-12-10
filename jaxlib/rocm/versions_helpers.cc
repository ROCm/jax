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

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "absl/synchronization/mutex.h"
#include "jaxlib/gpu/vendor.h"
#include "rocm/rocm_config.h"

namespace jax::rocm {

namespace {

constexpr char kHipdnnBackendLibrary[] = "libhipdnn_backend.so";

// Returns the directory of the shared library that is mapped into this
// process and whose file name starts with `library_name`, or an empty string
// if there is none.
std::string LoadedLibraryDirectory(const std::string& library_name) {
  std::ifstream maps("/proc/self/maps");
  for (std::string line; std::getline(maps, line);) {
    // The pathname of a mapped file is the last field of its line.
    const size_t path_begin = line.find('/');
    if (path_begin == std::string::npos) {
      continue;
    }
    const size_t name_begin = line.rfind('/') + 1;
    if (line.compare(name_begin, library_name.size(), library_name) == 0) {
      return line.substr(path_begin, name_begin - 1 - path_begin);
    }
  }
  return "";
}

// Returns the directory that the HIP runtime of this process was loaded from,
// or an empty string if that cannot be determined.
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

// Returns where to load the backend library of hipDNN from, in the order of
// preference.
//
// The library is looked for where XLA looks for it, so that the version that
// is reported is the one of the library that XLA uses: in the directory that
// HIPDNN_BACKEND_LIBRARY_PATH names and nowhere else, if it names one, and
// otherwise next to the MIOpen of this process, which hipDNN's engines for
// convolutions are built on. Without MIOpen in the process yet, the ROCm
// libraries that are there tell where ROCm is, and the library search path
// has the ROCm packages that are installed next to this module in it.
std::vector<std::string> HipdnnBackendLibraryCandidates() {
  // hipDNN takes absolute directories alone, and ignores other values.
  if (const char* directory = std::getenv("HIPDNN_BACKEND_LIBRARY_PATH");
      directory != nullptr && directory[0] == '/') {
    return {std::string(directory) + "/" + kHipdnnBackendLibrary};
  }
  std::vector<std::string> candidates;
  for (const std::string& directory :
       {LoadedLibraryDirectory("libMIOpen.so"), HipRuntimeDirectory()}) {
    if (!directory.empty()) {
      candidates.push_back(directory + "/" + kHipdnnBackendLibrary);
    }
  }
  candidates.push_back(kHipdnnBackendLibrary);
  return candidates;
}

// Loads the backend library of hipDNN and returns the version that it
// reports, as a string. The library stays loaded: it is the one that XLA uses
// once hipDNN is enabled. The first candidate that loads is taken.
std::string LoadHipdnnVersionString() {
  void* library = nullptr;
  std::string loaded;
  std::string errors;
  for (const std::string& candidate : HipdnnBackendLibraryCandidates()) {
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
    // Some other library under the name of hipDNN's.
    dlclose(library);
    throw std::runtime_error("hipDNN not found: " + loaded +
                             " does not report a hipDNN version.");
  }
  return version;
}

}  // namespace

int HipdnnBuildVersion() {
#ifdef TF_HIPDNN_VERSION
  return TF_HIPDNN_VERSION;
#else
  return 0;
#endif
}

int HipdnnGetVersion() {
  static absl::Mutex mutex;
  // Only a version that was found is remembered, so that a hipDNN that could
  // not be found is looked for again.
  static const std::string* version_string = nullptr;
  std::string version;
  {
    absl::MutexLock lock(mutex);
    if (version_string == nullptr) {
      version_string = new std::string(LoadHipdnnVersionString());
    }
    version = *version_string;
  }
  // hipDNN reports its version as a string, such as "0.6.0.8e58f5929".
  int major = 0, minor = 0, patch = 0;
  if (std::sscanf(version.c_str(), "%d.%d.%d", &major, &minor, &patch) < 2) {
    throw std::runtime_error("Could not parse hipDNN version '" + version +
                             "'.");
  }
  return major * 10000 + minor * 100 + patch;
}

}  // namespace jax::rocm
