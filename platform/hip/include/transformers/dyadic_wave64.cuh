#pragma once
#include "halo3d.cuh"

namespace WALTZ::allhalo::wave64 {

// The launch guarantees an axis longer than a strip plus its halo, so one
// reflection suffices. Even and odd samples occupy the low and high subbands.
__device__ __forceinline__ unsigned synthesis_index(int sample, int length) {
    const int positive = sample < 0 ? -sample : sample;
    const int reflected = positive < length ? positive : 2 * length - 2 - positive;
    return unsigned(reflected >> 1) + ((sample & 1) ? unsigned((length + 1) >> 1) : 0u);
}

template<bool Up>
__device__ __forceinline__ float neighbor(float value) {
    const unsigned shifted = __builtin_amdgcn_mov_dpp(
        __float_as_uint(value), Up ? 0x138 : 0x130, 15, 15, false);
    return (threadIdx.x & 63u) == (Up ? 0u : 63u) ? value : __uint_as_float(shifted);
}

__device__ __forceinline__ void synthesize_x(float& even, float& odd) {
    using C = warp97::Constants<float>;
    even *= C::IK;
    odd *= -C::K;
    even = warp97::madd(-C::D, odd + neighbor<true>(odd), even);
    odd = warp97::madd(-C::G, even + neighbor<false>(even), odd);
    even = warp97::madd(-C::B, odd + neighbor<true>(odd), even);
    odd = warp97::madd(-C::A, even + neighbor<false>(even), odd);
}

// A lane owns two neighboring X columns. Both columns use the same reflected
// Z indices. Every float2 access is aligned by the finest-level dispatcher.
static __global__ void inverse_zpairs(const float* input, dim3 n, float* stage) {
    const unsigned x = 2u * (blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= n.x) return;
    const unsigned index = (blockIdx.y * n.x + x) / 2;
    const unsigned stride = n.x * n.y / 2;
    const auto* in = reinterpret_cast<const float2*>(input) + index;
    auto* out = reinterpret_cast<float2*>(stage) + index;
    const int z0 = int(blockIdx.z) * 16 - 4;
    float even[12], odd[12], next_even[12], next_odd[12];
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        const float2 a = in[synthesis_index(z0 + 2*j, n.z) * stride];
        const float2 b = in[synthesis_index(z0 + 2*j + 1, n.z) * stride];
        even[j] = a.x; next_even[j] = a.y;
        odd[j] = b.x; next_odd[j] = b.y;
    }
    halo3d::sz(even, odd);
    halo3d::sz(next_even, next_odd);
    #pragma unroll
    for (int j = 2; j < 10; ++j) {
        const unsigned z = unsigned(z0 + 2*j);
        if (z < n.z) out[z * stride] = make_float2(even[j], next_even[j]);
        if (z + 1 < n.z) out[(z+1) * stride] = make_float2(odd[j], next_odd[j]);
    }
}

// Four waves cover four planes. Each wave synthesizes 120 output samples
// across eight rows. The two halo lane pairs at each end are never emitted.
template<class Emit>
__global__ void inverse_xy_pairs(const float* input, dim3 n, Emit emit) {
    const unsigned lane = threadIdx.x & 63u;
    const unsigned z = blockIdx.z * 4 + threadIdx.x / 64;
    if (z >= n.z) return;
    const int x = int(blockIdx.x) * 120 - 4 + 2*int(lane);
    const int y0 = int(blockIdx.y) * 8 - 4;
    const unsigned lo = synthesis_index(x,n.x), hi = synthesis_index(x+1,n.x);
    const unsigned plane = z * n.y * n.x;
    float even[8], odd[8], next_even[8], next_odd[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float* a = input + plane + synthesis_index(y0+2*j,n.y) * n.x;
        const float* b = input + plane + synthesis_index(y0+2*j+1,n.y) * n.x;
        even[j] = a[lo]; next_even[j] = a[hi];
        odd[j] = b[lo]; next_odd[j] = b[hi];
        synthesize_x(even[j], next_even[j]);
        synthesize_x(odd[j], next_odd[j]);
    }
    halo3d::sz(even, odd);
    halo3d::sz(next_even, next_odd);
    #pragma unroll
    for (int j = 2; j < 6; ++j) {
        const unsigned y = unsigned(y0+2*j);
        if (lane >= 2 && lane < 62 && unsigned(x) < n.x && y < n.y) {
            const unsigned at = plane + y*n.x + unsigned(x);
            emit.pair(even[j], next_even[j], at);
            if (y+1 < n.y) emit.pair(odd[j], next_odd[j], at+n.x);
        }
    }
}
} // namespace WALTZ::allhalo::wave64
