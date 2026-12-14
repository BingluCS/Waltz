#pragma once

#include "HipError.hpp"

struct GPUTimer {
    hipEvent_t beg, end;
    GPUTimer() {
        WALTZ::check_hip(hipEventCreate(&beg));
        const auto status = hipEventCreate(&end);
        if (status != hipSuccess) {
            (void)hipEventDestroy(beg);
            WALTZ::check_hip(status);
        }
    }
    ~GPUTimer() {
        (void)hipEventDestroy(beg);
        (void)hipEventDestroy(end);
    }
    void start(void* stream) {
        WALTZ::check_hip(hipEventRecord(beg, (hipStream_t)stream));
    }
    void record_stop(void* stream) {
        WALTZ::check_hip(hipEventRecord(end, (hipStream_t)stream));
    }
    double elapsed_ready() {
        float ms;
        WALTZ::check_hip(hipEventElapsedTime(&ms, beg, end));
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
        if (hipGetDevice(&previous) == hipSuccess) {
            (void)hipSetDevice(device);
            delete[] timers;
            (void)hipSetDevice(previous);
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
        WALTZ::check_hip(hipGetDevice(&current));
        if (timers == nullptr || device != current) {
            release();
            device = current;
            timers = new GPUTimer[Count];
        }
        return timers;
    }
};
