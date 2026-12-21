#pragma once
#include <cstddef>
#include <stdexcept>

// Only the runtime prefix differs for these calls. Kernels keep their native
// execution primitives and stream types.
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(WALTZ_USE_HIP)
#define WALTZ_HIP 1
#include <hip/hip_runtime.h>
#define WALTZ_GPU(name) hip##name
#else
#define WALTZ_HIP 0
#include <cuda_runtime.h>
#define WALTZ_GPU(name) cuda##name
#endif

namespace WALTZ { struct Config; }

namespace WALTZ::gpu {
using Stream = WALTZ_GPU(Stream_t);
using Event = WALTZ_GPU(Event_t);
using Error = WALTZ_GPU(Error_t);

inline void check(Error status) {
    if (status != WALTZ_GPU(Success))
        throw std::runtime_error(WALTZ_GPU(GetErrorString)(status));
}

// Internal path for archives already validated in host memory by the CLI.
template<class T>
size_t decompress_impl(char* archive, T* output, const Config& config, Stream stream);
} // namespace WALTZ::gpu
