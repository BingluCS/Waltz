#pragma once

#include <hip/hip_runtime.h>

struct GPUTimer {
    hipEvent_t beg, end;
    GPUTimer() {
        hipEventCreate(&beg);
        hipEventCreate(&end);
    }
    ~GPUTimer() {
        hipEventDestroy(beg);
        hipEventDestroy(end);
    }
    void start(void* stream) {
        hipEventRecord(beg, (hipStream_t)stream);
    }
    void record_stop(void* stream) {
        hipEventRecord(end, (hipStream_t)stream);
    }
    double elapsed_ready() {
        float ms;
        hipEventElapsedTime(&ms, beg, end);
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
            hipSetDevice(device);
            delete[] timers;
            hipSetDevice(previous);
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
        hipGetDevice(&current);
        if (timers == nullptr || device != current) {
            release();
            device = current;
            timers = new GPUTimer[Count];
        }
        return timers;
    }
};
