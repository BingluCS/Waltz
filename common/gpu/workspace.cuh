#pragma once

#include "runtime.cuh"
#include <cstdint>

namespace WALTZ {

inline constexpr uint32_t max_pwe_count = 1u << 22;
inline constexpr uint32_t max_quant_outliers = 1u << 20;

// Reuse only temporary storage, never coefficients or results. Calls already
// synchronize before returning; the next call overwrites all required contents.
class CompressionWorkspace {
    const unsigned timer_count;
    char* data = nullptr;
    size_t capacity = 0;
    int device = -1;

    void release() {
        if (data == nullptr)
            return;
        int previous = 0;
        if (WALTZ_GPU(GetDevice)(&previous) == WALTZ_GPU(Success)) {
            (void)WALTZ_GPU(SetDevice)(device);
            delete[] timers;
            (void)WALTZ_GPU(Free)(data);
            (void)WALTZ_GPU(SetDevice)(previous);
        }
        timers = nullptr;
        data = nullptr;
        capacity = 0;
    }

  public:
    gpu::Timer* timers = nullptr;
    // Dimensions of the rank or offset table stored at the start of this buffer.
    dim3 dims{0, 0, 0};
    uint32_t bz = 0;

    explicit CompressionWorkspace(unsigned count = 0) : timer_count(count) {}
    CompressionWorkspace(const CompressionWorkspace&) = delete;
    CompressionWorkspace& operator=(const CompressionWorkspace&) = delete;
    ~CompressionWorkspace() { release(); }

    char* reserve(size_t bytes) {
        int current = 0;
        gpu::check(WALTZ_GPU(GetDevice)(&current));
        if (device != current || capacity < bytes) {
            release();
            bz = 0;
            device = current;
            gpu::check(WALTZ_GPU(Malloc)(reinterpret_cast<void**>(&data), bytes));
            capacity = bytes;
        }
        if (timer_count && !timers) timers = new gpu::Timer[timer_count];
        return data;
    }
};

static thread_local CompressionWorkspace compression_workspace(WALTZ_HIP ? 3 : 2);

// The API joins this stream before returning. Reusing its handles does not
// cache reconstruction or coefficients, and avoids per-call create/destroy.
struct CompressionOverlap {
    gpu::Stream stream=nullptr;
    gpu::Event begin=nullptr, done=nullptr;
    int device=-1;
    void release() {
        if(device<0) return;
        int previous=0;
        if(WALTZ_GPU(GetDevice)(&previous)==WALTZ_GPU(Success)) {
            (void)WALTZ_GPU(SetDevice)(device);
            if(begin) (void)WALTZ_GPU(EventDestroy)(begin);
            if(done) (void)WALTZ_GPU(EventDestroy)(done);
            if(stream) (void)WALTZ_GPU(StreamDestroy)(stream);
            (void)WALTZ_GPU(SetDevice)(previous);
        }
        stream=nullptr;begin=nullptr;done=nullptr;device=-1;
    }
    ~CompressionOverlap(){release();}
    void ensure() {
        int current=-1;gpu::check(WALTZ_GPU(GetDevice)(&current));
        if(current==device && stream && begin && done) return;
        release();device=current;
        gpu::check(WALTZ_GPU(StreamCreateWithFlags)(&stream,WALTZ_GPU(StreamNonBlocking)));
        gpu::check(WALTZ_GPU(EventCreate)(&begin));
        gpu::check(WALTZ_GPU(EventCreate)(&done));
    }
};
static thread_local CompressionOverlap compression_overlap;


} // namespace WALTZ
