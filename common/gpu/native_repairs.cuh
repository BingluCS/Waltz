#pragma once
#include "device.cuh"
#include <type_traits>
#if WALTZ_HIP
#include <hipcub/hipcub.hpp>
#else
#include <cub/device/device_radix_sort.cuh>
#include <cub/block/block_radix_sort.cuh>
#endif
#include <cmath>
#include <cstdint>

namespace WALTZ::native_repairs {
#if WALTZ_HIP
namespace radix = hipcub;
#else
namespace radix = cub;
#endif

// Slow only for errors on the rounding boundary. Compare the exact difference
// of the represented values, including the low part of a rounded tie.
__device__ inline bool within(double a, double b, double bound) {
    const double hi = gpu::sub(a, b);
    if (!isfinite(hi) || fabs(hi) > bound) return false;
    if (fabs(hi) < bound) return true;
    const double bv = gpu::sub(a, hi);
    const double lo = gpu::add(gpu::sub(a, gpu::add(hi, bv)), gpu::sub(bv, b));
    return !((hi > 0 && lo > 0) || (hi < 0 && lo < 0));
}

// Final lifting output: record exactly the CPU's native residual. Check the
// value the decoder will return here, while the sample is still in registers.
template<class T> struct Emit {
    const T* original;
    double bound;
    T native_bound;
    unsigned* count;
    uint32_t* indices;
    T* errors;
    unsigned capacity;
    unsigned* invalid;
    __device__ void operator()(T value, size_t i) const {
        check(value, original[i], i);
    }
    __device__ void pair(T left, T right, size_t i) const {
        if constexpr (std::is_same_v<T,float>) {
            if ((reinterpret_cast<uintptr_t>(original+i)&7u)==0) {
                const float2 refs=*reinterpret_cast<const float2*>(original+i);
                check(left,refs.x,i);
                check(right,refs.y,i+1);
                return;
            }
        }
        check(left,original[i],i);
        check(right,original[i+1],i+1);
    }
    __device__ void check(T value, T ref, size_t i) const {
        const T err = value - ref;
        const T mag = fabs(err);
        if (mag < native_bound) return;
        // A native-width tie can still exceed the caller's double bound.
        // Store the usual signed residual in that case, after checking the
        // exact sample the decoder obtains by subtracting it.
        if (mag == native_bound && within(double(value), double(ref), bound)) return;
        if (!isfinite(err) || !within(double(value - err), double(ref), bound)) {
            atomicOr(invalid, 1U);
            return;
        }
        const unsigned slot = atomicAdd(count, 1U);
        if (slot < capacity) { indices[slot] = uint32_t(i); errors[slot] = err; }
    }
};

// Sort slot indices so the same CTA kernel serves all repair value types.
static __global__ void sort_tile(const uint32_t* keys, const void* values, uint32_t count,
                                 uint32_t* out_keys, void* out_values, unsigned value_bytes,
                                 int end_bit) {
    constexpr int threads = 128, per_thread = 8;
    using Sort = radix::BlockRadixSort<uint32_t, threads, per_thread, uint32_t>;
    __shared__ typename Sort::TempStorage storage;
    uint32_t local[per_thread], slots[per_thread];
    #pragma unroll
    for (int j = 0; j < per_thread; ++j) {
        const unsigned i = threadIdx.x * per_thread + j;
        slots[j] = i;
        local[j] = i < count ? keys[i] : UINT32_MAX;
    }
    // Padding follows all real slots, including ties in the active key bits.
    Sort(storage).SortBlockedToStriped(local, slots, 0, end_bit);
    #pragma unroll
    for (int j = 0; j < per_thread; ++j) {
        const unsigned out = j * threads + threadIdx.x;
        if (out < count) {
            out_keys[out] = local[j];
            const auto* from = static_cast<const unsigned char*>(values) + size_t(slots[j]) * value_bytes;
            auto* to = static_cast<unsigned char*>(out_values) + size_t(out) * value_bytes;
            if (value_bytes == 8) memcpy(to, from, 8); else memcpy(to, from, 4);
        }
    }
}

// For a single warp every unique point index can rank itself directly.
template<class T> __global__ void sort_warp(const uint32_t* keys, const T* values,
    uint32_t count, uint32_t* out_keys, T* out_values) {
    const unsigned lane = threadIdx.x;
    const uint32_t key = lane < count ? keys[lane] : UINT32_MAX;
    unsigned rank = 0;
    for (unsigned i = 0; i < count; ++i) {
        const uint32_t other = gpu::shuffle(key, i);
        rank += other < key || (other == key && i < lane);
    }
    if (lane < count) {
        out_keys[rank] = key;
        out_values[rank] = values[lane];
    }
}

// Sort only the atomic side records, directly into their final archive spans.
// WZP already writes in logical order by group lookback.
template<class T, class Workspace> WALTZ::gpu::Error write_pairs(
    const uint32_t* keys, const T* vals, uint32_t count, uint32_t element_count, unsigned char* key_dst,
    unsigned char* val_dst, Workspace& workspace, WALTZ::gpu::Stream stream) {
    auto* out_keys = reinterpret_cast<uint32_t*>(key_dst);
    auto* out_vals = reinterpret_cast<T*>(val_dst);
    // Indices lie in [0, element_count). The caller only sorts two or more records.
    const int end_bit = element_count > 1 ? 32 - __builtin_clz(element_count - 1U) : 1;
    using gpu::lanes;
    if (count <= lanes) {
        sort_warp<<<1, lanes, 0, stream>>>(keys, vals, count, out_keys, out_vals);
        return WALTZ_GPU(GetLastError)();
    }
    if (count <= 1024) {
        sort_tile<<<1, 128, 0, stream>>>(keys, vals, count, out_keys, out_vals, sizeof(T), end_bit);
        return WALTZ_GPU(GetLastError)();
    }
    size_t bytes = 0;
    auto run = [&](void* scratch) {
        return radix::DeviceRadixSort::SortPairs(scratch, bytes, keys, out_keys,
                                               vals, out_vals, count, 0, end_bit, stream);
    };
    auto e = run(nullptr);
    return e == WALTZ_GPU(Success) ? run(workspace.reserve(bytes)) : e;
}
} // namespace WALTZ::native_repairs
