#pragma once

#include "runtime.cuh"
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace WALTZ::gpu {

// Negative IEEE-754 values have reversed unsigned bit order.
template<class T>
__device__ inline void atomicMinFp(T* addr, T value) {
    using I = std::conditional_t<sizeof(T) == 4, int, long long>;
    using U = std::make_unsigned_t<I>;
    if (signbit(value))
        atomicMax(reinterpret_cast<U*>(addr), *reinterpret_cast<U*>(&value));
    else
        atomicMin(reinterpret_cast<I*>(addr), *reinterpret_cast<I*>(&value));
}

template<class T>
__device__ inline void atomicMaxFp(T* addr, T value) {
    using I = std::conditional_t<sizeof(T) == 4, int, long long>;
    using U = std::make_unsigned_t<I>;
    if (signbit(value))
        atomicMin(reinterpret_cast<U*>(addr), *reinterpret_cast<U*>(&value));
    else
        atomicMax(reinterpret_cast<I*>(addr), *reinterpret_cast<I*>(&value));
}

template <typename T>
__global__
#if WALTZ_HIP
__launch_bounds__(512)
#endif
void extrema_kernel(const T* in, uint64_t len, T* minel, T* maxel, int R) {
    __shared__ T shared_minv, shared_maxv;
    const T failsafe = in[0];
    const uint64_t entry =
        static_cast<uint64_t>(blockDim.x) * static_cast<uint64_t>(R) * blockIdx.x + threadIdx.x;
    T tp_minv = failsafe, tp_maxv = failsafe;
    bool has_nan = false;
    if (threadIdx.x == 0) {
        shared_minv = failsafe;
        shared_maxv = failsafe;
    }
    __syncthreads();
    for (int r = 0; r < R; ++r) {
        const uint64_t idx = entry + static_cast<uint64_t>(r) * blockDim.x;
        if (idx < len) {
            const T v = in[idx];
            has_nan |= isnan(v);
            tp_minv = min(tp_minv, v);
            tp_maxv = max(tp_maxv, v);
        }
    }
    __syncthreads();
    // Make an unordered sample visible even when min/max ignore it.
    atomicMinFp<T>(&shared_minv, has_nan ? -std::numeric_limits<T>::infinity() : tp_minv);
    atomicMaxFp<T>(&shared_maxv, tp_maxv);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicMinFp<T>(minel, shared_minv);
        atomicMaxFp<T>(maxel, shared_maxv);
    }
}

// Compute min/max of d_in[0..len) on the GPU.  result is a host array of 2: {min, max}.
template <typename T>
inline void extrema_scan(const T* d_in, uint64_t len, T* result, Stream stream) {
    constexpr int nworker = 512;
    constexpr uint64_t chunk = 32768;
    constexpr int R = static_cast<int>(chunk / nworker); // elements per thread
    const uint64_t grid64 = (len - 1) / chunk + 1;
    if (grid64 > std::numeric_limits<uint32_t>::max())
        throw std::length_error("Extrema grid exceeds uint32 capacity");
    const uint32_t grid = static_cast<uint32_t>(grid64);

    T* d_minel = nullptr;
    check(WALTZ_GPU(Malloc)(reinterpret_cast<void**>(&d_minel), 2U * sizeof(T)));
    T* d_maxel = d_minel + 1;
    check(WALTZ_GPU(MemcpyAsync)(d_minel, d_in, sizeof(T), WALTZ_GPU(MemcpyDeviceToDevice), stream));
    check(WALTZ_GPU(MemcpyAsync)(d_maxel, d_in, sizeof(T), WALTZ_GPU(MemcpyDeviceToDevice), stream));
    extrema_kernel<T>
        <<<grid, nworker, 0, stream>>>(d_in, len, d_minel, d_maxel, R);
    check(WALTZ_GPU(MemcpyAsync)(result, d_minel, 2U * sizeof(T), WALTZ_GPU(MemcpyDeviceToHost), stream));
    check(WALTZ_GPU(StreamSynchronize)(stream));
    check(WALTZ_GPU(Free)(d_minel));
}

} // namespace WALTZ::gpu
