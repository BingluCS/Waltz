#pragma once

#include "gpu_compat.cuh"
#include "utils/Statistics.hpp"
#include <chrono>
#include <cstdlib>

struct GPUTimer {
    WALTZ::gpu::Event beg, end;
    GPUTimer() {
        WALTZ::gpu::check(WALTZ_GPU(EventCreate)(&beg));
        const auto status = WALTZ_GPU(EventCreate)(&end);
        if (status != WALTZ_GPU(Success)) {
            (void)WALTZ_GPU(EventDestroy)(beg);
            WALTZ::gpu::check(status);
        }
    }
    ~GPUTimer() {
        (void)WALTZ_GPU(EventDestroy)(beg);
        (void)WALTZ_GPU(EventDestroy)(end);
    }
    void start(void* stream) {
        WALTZ::gpu::check(WALTZ_GPU(EventRecord)(beg, (WALTZ::gpu::Stream)stream));
    }
    void record_stop(void* stream) {
        WALTZ::gpu::check(WALTZ_GPU(EventRecord)(end, (WALTZ::gpu::Stream)stream));
    }
    double elapsed_ready() {
        float ms;
        WALTZ::gpu::check(WALTZ_GPU(EventElapsedTime)(&ms, beg, end));
        return ms;
    }

};

// Reuse event handles across completed API calls on the same thread/device.
// Event records and interval boundaries remain exactly where the caller puts them.
template <unsigned Count>
class GPUTimerCache {
    GPUTimer* timers = nullptr;
    int device = -1;

    void release() {
        if (timers == nullptr)
            return;
        int previous = 0;
        if (WALTZ_GPU(GetDevice)(&previous) == WALTZ_GPU(Success)) {
            (void)WALTZ_GPU(SetDevice)(device);
            delete[] timers;
            (void)WALTZ_GPU(SetDevice)(previous);
        }
        timers = nullptr;
    }

  public:
    GPUTimerCache() = default;
    GPUTimerCache(const GPUTimerCache&) = delete;
    GPUTimerCache& operator=(const GPUTimerCache&) = delete;
    ~GPUTimerCache() { release(); }
    GPUTimer* get() {
        int current = 0;
        WALTZ::gpu::check(WALTZ_GPU(GetDevice)(&current));
        if (timers == nullptr || device != current) {
            release();
            device = current;
            timers = new GPUTimer[Count];
        }
        return timers;
    }
};

namespace WALTZ {

class WaltzE2ETimer {
    const bool enabled = std::getenv("WALTZ_REPORT_CE2E") != nullptr;
    const std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();

  public:
    void report(const char* operation, size_t bytes, void* stream) const {
        if (!enabled)
            return;
        WALTZ::gpu::check(WALTZ_GPU(StreamSynchronize)(reinterpret_cast<WALTZ::gpu::Stream>(stream)));
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - begin).count();
        std::printf("  [WALTZ-CE2E] %s_ms=%.6f throughput_GBs=%.6f\n", operation, ms, Waltz_throughput(bytes, ms));
    }
};

} // namespace WALTZ
