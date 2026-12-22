#pragma once
#include <stdexcept>

#if defined(__HIPCC__)
#define WALTZ_HIP 1
#define WALTZ_GPU_API(name) Waltz_hip_##name
#include <hip/hip_runtime.h>
#ifndef WALTZ_DCU_TUNED
#define WALTZ_DCU_TUNED 1
#endif
#define WALTZ_GPU(name) hip##name
#else
#define WALTZ_HIP 0
#define WALTZ_GPU_API(name) Waltz_cuda_##name
#include <cuda_runtime.h>
#define WALTZ_GPU(name) cuda##name
#endif

struct WaltzConfig;

namespace WALTZ::gpu {
using Stream = WALTZ_GPU(Stream_t);
using Event = WALTZ_GPU(Event_t);
using Error = WALTZ_GPU(Error_t);

// The CLI can reuse the host archive it validated before upload.
template<class T>
size_t decompress(const WaltzConfig& config, const char* d_comp_data, size_t bytes,
                  T* d_decomp_data, Stream stream, const void* host_archive = nullptr);

inline void check(Error status) {
    if (status != WALTZ_GPU(Success))
        throw std::runtime_error(WALTZ_GPU(GetErrorString)(status));
}

struct Timer {
    Event beg, end;
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
    Timer() {
        check(WALTZ_GPU(EventCreate)(&beg));
        const auto status = WALTZ_GPU(EventCreate)(&end);
        if (status != WALTZ_GPU(Success)) {
            (void)WALTZ_GPU(EventDestroy)(beg);
            check(status);
        }
    }
    ~Timer() {
        (void)WALTZ_GPU(EventDestroy)(beg);
        (void)WALTZ_GPU(EventDestroy)(end);
    }
    void start(Stream stream) {
        check(WALTZ_GPU(EventRecord)(beg, stream));
    }
    void record_stop(Stream stream) {
        check(WALTZ_GPU(EventRecord)(end, stream));
    }
    double elapsed_ready() {
        float ms;
        check(WALTZ_GPU(EventElapsedTime)(&ms, beg, end));
        return ms;
    }
};
} // namespace WALTZ::gpu
