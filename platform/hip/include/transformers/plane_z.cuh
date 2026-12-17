#pragma once
#include "quant_params.cuh"
#include "warp97.cuh"

namespace WALTZ::allhalo::plane_z {

inline constexpr int threads = 128;

// A streaming column cannot be split across Z blocks. Keep the tiled kernels
// unless XY alone can fill the device and leave more columns queued.
inline bool use_pipeline(dim3 n, int levels) {
    const size_t columns = size_t(n.x) * n.y;
    // Reject grids smaller than a workgroup before querying the runtime.
    if (!WALTZ_DCU_TUNED || levels < 2 || columns < threads) return false;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess) return false;
    static thread_local int cached_device = -1;
    static thread_local size_t capacity = 0;
    if (device != cached_device) {
        int units = 0, lanes = 0;
        if (hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess ||
            hipDeviceGetAttribute(&lanes, hipDeviceAttributeMaxThreadsPerMultiProcessor, device) != hipSuccess ||
            units <= 0 || lanes <= 0)
            return false;
        capacity = size_t(units) * lanes;
        cached_device = device;
    }
    return columns > capacity;
}

// At time 2i+4 the rightmost input needed by pair i has arrived. Emit its
// detail and feed the low sample to the next level without storing it.
template<class T, int Depth> struct Analysis {
    using C = warp97::Constants<T>;
    T even, odd, a, b, g;
    Analysis<T, Depth-1> next;

    __device__ __forceinline__ void step(T sample, int t, int n, int levels, T* dst, size_t pitch) {
        using warp97::madd;
        if (t & 1) { odd = sample; return; }
        if (!t) { even = sample; return; }
        const int i = t/2 - 2, lo = (n+1)/2;
        T low = T(0);
        if (i < lo) {
            // Mirror at the appropriate lifting step for even and odd tails.
            const T e = t < n ? sample : even;
            const T an = t == n+1 ? a : madd(C::A, even+e, odd);
            const T bn = t == n+2 ? b : madd(C::B, (t == 2 ? an : a)+an, even);
            const T gn = t == n+3 ? g : madd(C::G, b+bn, a);
            low = madd(C::D, (t == 4 ? gn : g)+gn, b) * C::K;
            even = e; a = an; b = bn; g = gn;
            if (i < 0) return;
            if (i < n/2) dst[(i+lo)*pitch] = gn * (-C::IK);
            if (levels == 1) { dst[i*pitch] = low; return; }
        }
        // Continue the clock past the last real sample to drain coarser levels.
        if constexpr (Depth > 1)
            if (levels > 1) next.step(low, i, lo, levels-1, dst, pitch);
    }
};
template<class T> struct Analysis<T, 0> {};

template<class T>
__global__ void forward(const T* src, dim3 shape, int levels, T* dst) {
    const size_t col = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const size_t pitch = size_t(shape.x)*shape.y;
    if (col >= pitch) return;
    Analysis<T, CDF97_MAX_LEVELS> stage{};
    const int n = shape.z;
    // Compose t -> 2t+4 starting from the last low index at the coarsest level.
    const int end = (((n-1) >> levels) << levels) + 4*((1 << levels)-1);
    #pragma unroll 1
    for (int t = 0; t <= end; ++t)
        stage.step(t < n ? src[t*pitch+col] : T(0), t, n, levels, dst+col, pitch);
}

template<class T> struct Input {
    const T *bands, *low;
    int cutoff;
    size_t pitch;

    __device__ __forceinline__ T load(int i) const {
        return (i < cutoff ? low : bands)[i*pitch];
    }
};

// Pull only two levels at a time to bound live register state. Each call
// consumes the next sample in order, caching the odd output of each pair.
template<class T, int Depth> struct Synthesis {
    using C = warp97::Constants<T>;
    T l0, l1, l2, l3, h0, h1, h2, h3, h4;
    T even, g, b, odd;
    Synthesis<T, Depth-1> coarse;

    __device__ __forceinline__ T get(const Input<T>& src, int n, int i) {
        using warp97::madd;
        if (i & 1) return odd;
        const int j = i/2, lo = (n+1)/2;
        // Window in band coordinates: L[j-1..j+2], H[j-2..j+2].
        #pragma unroll 1
        for (int t = j ? j+2 : 0; t <= j+2; ++t) {
            T l;
            if (t < lo) l = coarse.get(src, lo, t);
            else if (t == lo) l = (n & 1) ? l2 : l3;
            else l = (n & 1) ? l0 : l1;
            const int u = 2*t+1;
            const T h = src.load(lo + (u < n ? u : 2*(n-1)-u)/2);
            l0 = l1; l1 = l2; l2 = l3; l3 = l;
            h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h;
        }
        if (!j) { l0 = l2; h0 = h3; h1 = h2; }

        // Preserve the two folded endpoint FMAs of halo3d::sz. A new
        // numerical tile must rebuild its left edge, even within a column.
        constexpr int Z = sizeof(T) == 4 ? 16 : 8;
        if (i % Z == 0) {
            const T em = madd(-C::D, madd(-C::K, h0, h1*(-C::K)), l0*C::IK);
            const T e0 = madd(-C::D, h1*(-C::K)+h2*(-C::K), l1*C::IK);
            even = madd(-C::D, h2*(-C::K)+h3*(-C::K), l2*C::IK);
            const T gm = madd(-C::G, em+e0, h1*(-C::K));
            g = madd(-C::G, e0+even, h2*(-C::K));
            b = madd(-C::B, gm+g, e0);
        }
        const T sum = i % Z == Z-2 ? madd(-C::K, h4, h3*(-C::K)) : h3*(-C::K)+h4*(-C::K);
        const T en = madd(-C::D, sum, l3*C::IK);
        const T gn = madd(-C::G, even+en, h3*(-C::K));
        const T bn = madd(-C::B, g+gn, even);
        const T value = b;
        odd = madd(-C::A, b+bn, g);
        even = en; g = gn; b = bn;
        return value;
    }
};
template<class T> struct Synthesis<T, 0> {
    __device__ __forceinline__ T get(const Input<T>& src, int, int i) { return src.load(i); }
};

template<class T, class Emit>
__global__ void inverse_pair(const T* bands, const T* low, dim3 shape, Emit emit) {
    const size_t col = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const size_t pitch = size_t(shape.x)*shape.y;
    if (col >= pitch) return;
    const Input<T> src{bands+col, low+col, int((shape.z+3)/4), pitch};
    Synthesis<T, 2> stage{};
    #pragma unroll 1
    for (int i = 0; i < int(shape.z); ++i)
        emit(stage.get(src, shape.z, i), i*pitch+col);
}

} // namespace WALTZ::allhalo::plane_z
