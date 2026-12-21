#pragma once

#include "gpu_compat.cuh"
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace waltz {
namespace detail {

template <int BW> struct matchby;
template <> struct matchby<4> {
    using utype = unsigned int;
    using itype = int;
};
template <> struct matchby<8> {
    using utype = unsigned long long;
    using itype = long long;
};

template <typename T> __device__ __forceinline__ T atomicMinFp(T* addr, T value) {
    using itype = typename matchby<sizeof(T)>::itype;
    using utype = typename matchby<sizeof(T)>::utype;
    if (!signbit(value)) {
        itype old = atomicMin(reinterpret_cast<itype*>(addr), *reinterpret_cast<itype*>(&value));
        return *reinterpret_cast<T*>(&old);
    }
    utype old = atomicMax(reinterpret_cast<utype*>(addr), *reinterpret_cast<utype*>(&value));
    return *reinterpret_cast<T*>(&old);
}

template <typename T> __device__ __forceinline__ T atomicMaxFp(T* addr, T value) {
    using itype = typename matchby<sizeof(T)>::itype;
    using utype = typename matchby<sizeof(T)>::utype;
    if (!signbit(value)) {
        itype old = atomicMax(reinterpret_cast<itype*>(addr), *reinterpret_cast<itype*>(&value));
        return *reinterpret_cast<T*>(&old);
    }
    utype old = atomicMin(reinterpret_cast<utype*>(addr), *reinterpret_cast<utype*>(&value));
    return *reinterpret_cast<T*>(&old);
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

} // namespace detail

// Compute min/max of d_in[0..len) on the GPU.  result is a host array of 2: {min, max}.
template <typename T>
inline void extrema_scan(const T* d_in, uint64_t len, T* result, WALTZ::gpu::Stream stream = 0) {
    if (len == 0)
        throw std::invalid_argument("extrema_scan requires at least one element");
    constexpr int nworker = 512;
    constexpr uint64_t chunk = 32768;
    constexpr int R = static_cast<int>(chunk / nworker); // elements per thread
    const uint64_t grid64 = (len - 1) / chunk + 1;
    if (grid64 > std::numeric_limits<uint32_t>::max())
        throw std::length_error("extrema_scan CUDA grid exceeds uint32 capacity");
    const uint32_t grid = static_cast<uint32_t>(grid64);

    T* d_minel = nullptr;
    WALTZ::gpu::check(WALTZ_GPU(Malloc)(reinterpret_cast<void**>(&d_minel), 2U * sizeof(T)));
    T* d_maxel = d_minel + 1;
    WALTZ::gpu::check(WALTZ_GPU(MemcpyAsync)(d_minel, d_in, sizeof(T), WALTZ_GPU(MemcpyDeviceToDevice), stream));
    WALTZ::gpu::check(WALTZ_GPU(MemcpyAsync)(d_maxel, d_in, sizeof(T), WALTZ_GPU(MemcpyDeviceToDevice), stream));
    detail::extrema_kernel<T>
        <<<grid, nworker, 0, stream>>>(d_in, len, d_minel, d_maxel, R);
    WALTZ::gpu::check(WALTZ_GPU(MemcpyAsync)(result, d_minel, 2U * sizeof(T), WALTZ_GPU(MemcpyDeviceToHost), stream));
    WALTZ::gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
    WALTZ::gpu::check(WALTZ_GPU(Free)(d_minel));
}

} // namespace waltz
