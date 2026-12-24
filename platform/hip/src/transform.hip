#include "transform.cuh"
#include "quantize.cuh"
#include "pwe.cuh"
#include <type_traits>

// Wave64 inverse and the column pipeline for Plane Z.

namespace WALTZ::allhalo::wave64 {

// The launch guarantees an axis longer than a strip plus its halo, so one
// reflection suffices. Even and odd samples occupy the low and high subbands.
__device__ __forceinline__ unsigned synthesis_index(int sample, int length) {
    const int positive = sample < 0 ? -sample : sample;
    const int reflected = positive < length ? positive : 2 * length - 2 - positive;
    return unsigned(reflected >> 1) + ((sample & 1) ? unsigned((length + 1) >> 1) : 0u);
}

template <bool Up> __device__ __forceinline__ float neighbor(float value) {
    const unsigned shifted = __builtin_amdgcn_mov_dpp(__float_as_uint(value), Up ? 0x138 : 0x130, 15, 15, false);
    return (threadIdx.x & 63u) == (Up ? 0u : 63u) ? value : __uint_as_float(shifted);
}

__device__ __forceinline__ void synthesize_x(float& even, float& odd) {
    even *= CDF97::inv_scale<float>;
    odd *= -CDF97::scale<float>;
    even = warp97::madd(-CDF97::delta<float>, odd + neighbor<true>(odd), even);
    odd = warp97::madd(-CDF97::gamma<float>, even + neighbor<false>(even), odd);
    even = warp97::madd(-CDF97::beta<float>, odd + neighbor<true>(odd), even);
    odd = warp97::madd(-CDF97::alpha<float>, even + neighbor<false>(even), odd);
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
        const float2 a = in[synthesis_index(z0 + 2 * j, n.z) * stride];
        const float2 b = in[synthesis_index(z0 + 2 * j + 1, n.z) * stride];
        even[j] = a.x;
        next_even[j] = a.y;
        odd[j] = b.x;
        next_odd[j] = b.y;
    }
    warp97::lift_inverse(even, odd);
    warp97::lift_inverse(next_even, next_odd);
#pragma unroll
    for (int j = 2; j < 10; ++j) {
        const unsigned z = unsigned(z0 + 2 * j);
        if (z < n.z) out[z * stride] = make_float2(even[j], next_even[j]);
        if (z + 1 < n.z) out[(z + 1) * stride] = make_float2(odd[j], next_odd[j]);
    }
}

// Four waves cover four planes. Each wave synthesizes 120 output samples
// across eight rows. The two halo lane pairs at each end are never emitted.
template <class Emit> __global__ void inverse_xy_pairs(const float* input, dim3 n, Emit emit) {
    const unsigned lane = threadIdx.x & 63u;
    const unsigned z = blockIdx.z * 4 + threadIdx.x / 64;
    if (z >= n.z) return;
    const int x = int(blockIdx.x) * 120 - 4 + 2 * int(lane);
    const int y0 = int(blockIdx.y) * 8 - 4;
    const unsigned lo = synthesis_index(x, n.x), hi = synthesis_index(x + 1, n.x);
    const unsigned plane = z * n.y * n.x;
    float even[8], odd[8], next_even[8], next_odd[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float* a = input + plane + synthesis_index(y0 + 2 * j, n.y) * n.x;
        const float* b = input + plane + synthesis_index(y0 + 2 * j + 1, n.y) * n.x;
        even[j] = a[lo];
        next_even[j] = a[hi];
        odd[j] = b[lo];
        next_odd[j] = b[hi];
        synthesize_x(even[j], next_even[j]);
        synthesize_x(odd[j], next_odd[j]);
    }
    warp97::lift_inverse(even, odd);
    warp97::lift_inverse(next_even, next_odd);
#pragma unroll
    for (int j = 2; j < 6; ++j) {
        const unsigned y = unsigned(y0 + 2 * j);
        if (lane >= 2 && lane < 62 && unsigned(x) < n.x && y < n.y) {
            const unsigned at = plane + y * n.x + unsigned(x);
            emit.pair(even[j], next_even[j], at);
            if (y + 1 < n.y) emit.pair(odd[j], next_odd[j], at + n.x);
        }
    }
}
} // namespace WALTZ::allhalo::wave64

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
template <int Level, class T>
__device__ __forceinline__ void forward_z_step(T (&state)[CDF97_MAX_LEVELS][5], T sample, int t, int n, int levels,
                                               T* dst, size_t pitch) {
    auto& [even, odd, a, b, g] = state[Level];
    using warp97::madd;
    if (t & 1) {
        odd = sample;
        return;
    }
    if (!t) {
        even = sample;
        return;
    }
    const int i = t / 2 - 2, lo = (n + 1) / 2;
    T low = T(0);
    if (i < lo) {
        // Mirror at the appropriate lifting step for even and odd tails.
        const T e = t < n ? sample : even;
        const T an = t == n + 1 ? a : madd(CDF97::alpha<T>, even + e, odd);
        const T bn = t == n + 2 ? b : madd(CDF97::beta<T>, (t == 2 ? an : a) + an, even);
        const T gn = t == n + 3 ? g : madd(CDF97::gamma<T>, b + bn, a);
        low = madd(CDF97::delta<T>, (t == 4 ? gn : g) + gn, b) * CDF97::scale<T>;
        even = e;
        a = an;
        b = bn;
        g = gn;
        if (i < 0) return;
        if (i < n / 2) dst[(i + lo) * pitch] = gn * (-CDF97::inv_scale<T>);
        if (levels == 1) {
            dst[i * pitch] = low;
            return;
        }
    }
    // Continue the clock past the last real sample to drain coarser levels.
    if constexpr (Level + 1 < CDF97_MAX_LEVELS) {
        if (levels > 1) forward_z_step<Level + 1>(state, low, i, lo, levels - 1, dst, pitch);
    }
}

template <class T> __global__ void forward(const T* src, dim3 shape, int levels, T* dst) {
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t pitch = size_t(shape.x) * shape.y;
    if (col >= pitch) return;
    T state[CDF97_MAX_LEVELS][5]{};
    const int n = shape.z;
    // Compose t -> 2t+4 starting from the last low index at the coarsest level.
    const int end = (((n - 1) >> levels) << levels) + 4 * ((1 << levels) - 1);
#pragma unroll 1
    for (int t = 0; t <= end; ++t)
        forward_z_step<0>(state, t < n ? src[t * pitch + col] : T(0), t, n, levels, dst + col, pitch);
}

// Pull only two levels at a time to bound live register state. Each call
// consumes the next sample in order, caching the odd output of each pair.
template <int Level, class T, class Load>
__device__ __forceinline__ T inverse_z_step(T (&state)[2][4 + 5 + 4], const Load& load, int n, int i) {
    // Four low samples, five high samples and four values carried between pairs.
    auto& [l0, l1, l2, l3, h0, h1, h2, h3, h4, even, g, b, odd] = state[Level];
    using warp97::madd;
    if (i & 1) return odd;
    const int j = i / 2, lo = (n + 1) / 2;
    // Window in band coordinates: L[j-1..j+2], H[j-2..j+2].
#pragma unroll 1
    for (int t = j ? j + 2 : 0; t <= j + 2; ++t) {
        T l;
        if (t < lo) {
            if constexpr (Level == 1)
                l = load(t);
            else
                l = inverse_z_step<Level + 1>(state, load, lo, t);
        } else if (t == lo)
            l = (n & 1) ? l2 : l3;
        else
            l = (n & 1) ? l0 : l1;
        const int u = 2 * t + 1;
        const T h = load(lo + (u < n ? u : 2 * (n - 1) - u) / 2);
        l0 = l1;
        l1 = l2;
        l2 = l3;
        l3 = l;
        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = h4;
        h4 = h;
    }
    if (!j) {
        l0 = l2;
        h0 = h3;
        h1 = h2;
    }

    // Preserve the two folded endpoint FMAs of lift_inverse. A new
    // numerical tile must rebuild its left edge, even within a column.
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    if (i % Z == 0) {
        const T em =
            madd(-CDF97::delta<T>, madd(-CDF97::scale<T>, h0, h1 * (-CDF97::scale<T>)), l0 * CDF97::inv_scale<T>);
        const T e0 =
            madd(-CDF97::delta<T>, h1 * (-CDF97::scale<T>) + h2 * (-CDF97::scale<T>), l1 * CDF97::inv_scale<T>);
        even = madd(-CDF97::delta<T>, h2 * (-CDF97::scale<T>) + h3 * (-CDF97::scale<T>), l2 * CDF97::inv_scale<T>);
        const T gm = madd(-CDF97::gamma<T>, em + e0, h1 * (-CDF97::scale<T>));
        g = madd(-CDF97::gamma<T>, e0 + even, h2 * (-CDF97::scale<T>));
        b = madd(-CDF97::beta<T>, gm + g, e0);
    }
    const T sum = i % Z == Z - 2 ? madd(-CDF97::scale<T>, h4, h3 * (-CDF97::scale<T>))
                                 : h3 * (-CDF97::scale<T>) + h4 * (-CDF97::scale<T>);
    const T en = madd(-CDF97::delta<T>, sum, l3 * CDF97::inv_scale<T>);
    const T gn = madd(-CDF97::gamma<T>, even + en, h3 * (-CDF97::scale<T>));
    const T bn = madd(-CDF97::beta<T>, g + gn, even);
    const T value = b;
    odd = madd(-CDF97::alpha<T>, b + bn, g);
    even = en;
    g = gn;
    b = bn;
    return value;
}

template <class T, class Emit> __global__ void inverse_pair(const T* bands, const T* low, dim3 shape, Emit emit) {
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t pitch = size_t(shape.x) * shape.y;
    if (col >= pitch) return;
    // Read the coarsest low band from low and both detail bands from bands.
    const int low_end = (shape.z + 3) / 4;
    const auto load = [bands = bands + col, low = low + col, low_end, pitch](int z) {
        return (z < low_end ? low : bands)[z * pitch];
    };
    T state[2][4 + 5 + 4]{};
#pragma unroll 1
    for (int i = 0; i < int(shape.z); ++i) emit(inverse_z_step<0>(state, load, shape.z, i), i * pitch + col);
}

} // namespace WALTZ::allhalo::plane_z

namespace WALTZ::allhalo {

// One warp covers a plane tile. Linearize very tall planes when their tile
// count exceeds the grid.y limit, keeping the usual 3D warp mapping intact.
template <bool Inverse, class T, class Emit>
inline void dwt_xy(Read<T> source, dim3 n, Emit emit, hipStream_t stream) {
    const unsigned columns = (n.x + 55) / 56, rows = (n.y + 7) / 8;
#if WALTZ_DCU_TUNED
    if (n.z == 1) {
        const unsigned pairs = (columns + 1) / 2;
        if (rows > 65535)
            xy<T, Inverse, Emit, true><<<pairs * rows, 64, 0, stream>>>(source, n, emit);
        else
            xy<T, Inverse><<<dim3(pairs, rows), 64, 0, stream>>>(source, n, emit);
        return;
    }
#endif
    if (n.z == 1 && rows > 65535) {
        xy<T, Inverse, Emit, true><<<columns * rows, 32, 0, stream>>>(source, n, emit);
        return;
    }
    const unsigned warps = n.z == 1 ? 1 : 4;
    xy<T, Inverse><<<dim3(columns, rows, (n.z + warps - 1) / warps), 32 * warps, 0, stream>>>(source, n, emit);
}

// The split Z and XY passes exchange their intermediate values through
// a spare volume buffer. The column and strip kernels use no LDS.
namespace split_wave {
using namespace warp97;
using U = unsigned;
using Stream = hipStream_t;

template <bool Rev> __device__ __forceinline__ int idx(int p, int n) {
    int a = p < 0 ? -p : p;
    int j = a < n ? a : 2 * n - 2 - a;
    if constexpr (Rev) return (j >> 1) + ((p & 1) ? (n + 1) / 2 : 0);
    return j;
}

template <class T, bool Rev, class Emit>
__global__ void depth(const T* __restrict__ input, dim3 n, Emit dst, int steps) {
    constexpr int Z = (std::is_same_v<T, float> ? 8 : 4) * (Rev ? 2 : 1);
    constexpr int P = Z / 2 + 4;
    constexpr int Width = 1;
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    U plane = n.x * n.y;
    if (i * Width >= plane) return;
    U x = (i * Width) % n.x, y = (i * Width) / n.x;
    T keepE[Width][4], keepO[Width][4];
#pragma unroll 1
    for (int slice = 0; slice < steps; slice++) {
        const int z0 = (int(blockIdx.y) * steps + slice) * Z - 4;
        if (z0 + 4 >= int(n.z)) break;
        T e[Width][P], o[Width][P];
#pragma unroll
        for (int j = 0; j < P; j++) {
            if (j < 4 && slice) {
#pragma unroll
                for (int b = 0; b < Width; b++) {
                    e[b][j] = keepE[b][j];
                    o[b][j] = keepO[b][j];
                }
            } else {
                const U a = idx<Rev>(z0 + 2 * j, n.z) * plane + i * Width;
                const U b = idx<Rev>(z0 + 2 * j + 1, n.z) * plane + i * Width;
                e[0][j] = input[a];
                o[0][j] = input[b];
            }
        }
#pragma unroll
        for (int b = 0; b < Width; b++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                keepE[b][j] = e[b][P - 4 + j];
                keepO[b][j] = o[b][P - 4 + j];
            }
            if constexpr (Rev)
                warp97::lift_inverse(e[b], o[b]);
            else
                warp97::analysis_z(e[b], o[b]);
        }
#pragma unroll
        for (int j = 2; j < P - 2; j++) {
            const U z = z0 + 2 * j;
            {
#pragma unroll
                for (int b = 0; b < Width; b++) {
                    const U at = i * Width + b;
                    if constexpr (Rev) {
                        if (z < n.z) dst(e[b][j], z * plane + at);
                        if (z + 1 < n.z) dst(o[b][j], (z + 1) * plane + at);
                    } else {
                        const U a = z / 2, h = a + (n.z + 1) / 2;
                        if (z < n.z) dst(e[b][j], a * plane + at, x + b, y, a);
                        if (z + 1 < n.z) dst(o[b][j], h * plane + at, x + b, y, h);
                    }
                }
            }
        }
    }
}

template <int W, bool Up, class T> __device__ __forceinline__ T shift(T x) {
    if constexpr (std::is_same_v<T, float>) {
        const U r = __builtin_amdgcn_mov_dpp(__float_as_uint(x), Up ? 0x138 : 0x130, 15, 15, false);
        return (threadIdx.x & (W - 1)) == (Up ? 0 : W - 1) ? x : __uint_as_float(r);
    } else if constexpr (Up)
        return __shfl_up(x, 1, W);
    else
        return __shfl_down(x, 1, W);
}

template <int W, bool Rev, int M, class T> __device__ __forceinline__ void horizontal(T (&v)[2 * M]) {
    if constexpr (Rev) {
#pragma unroll
        for (int j = 0; j < M; j++) {
            v[2 * j] *= CDF97::inv_scale<T>;
            v[2 * j + 1] *= -CDF97::scale<T>;
        }
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const T q = Rev ? (k == 0   ? -CDF97::delta<T>
                           : k == 1 ? -CDF97::gamma<T>
                           : k == 2 ? -CDF97::beta<T>
                                    : -CDF97::alpha<T>)
                        : (k == 0   ? CDF97::alpha<T>
                           : k == 1 ? CDF97::beta<T>
                           : k == 2 ? CDF97::gamma<T>
                                    : CDF97::delta<T>);
        if (((k & 1) == 0) == Rev) {
            const T prev = shift<W, true>(v[2 * M - 1]);
#pragma unroll
            for (int j = 0; j < M; j++)
                v[2 * j] = madd(q, v[2 * j + 1] + (j ? v[2 * j - 1] : prev), v[2 * j]);
        } else {
            const T next = shift<W, false>(v[0]);
#pragma unroll
            for (int j = 0; j < M; j++)
                v[2 * j + 1] = madd(q, v[2 * j] + (j + 1 < M ? v[2 * j + 2] : next), v[2 * j + 1]);
        }
    }
    if constexpr (!Rev) {
#pragma unroll
        for (int j = 0; j < M; j++) {
            v[2 * j] *= CDF97::scale<T>;
            v[2 * j + 1] *= -CDF97::inv_scale<T>;
        }
    }
}

template <class T, bool Rev, class Emit> __global__ void strip(const T* __restrict__ in, dim3 n, Emit emit) {
    constexpr int W = 64, M = 1;
    constexpr int Core = 2 * M * W - 8;
    U lane = threadIdx.x % W;
    int x = int(blockIdx.x) * Core + int(lane) * 2 * M - 4;
    int y0 = int(blockIdx.y) * 8 - 4;
    U z = blockIdx.z * (blockDim.x / W) + threadIdx.x / W;
    if (z >= n.z) return;
    U base = z * n.x * n.y;
    T e[2 * M][8], o[2 * M][8];
    U columns[2 * M];
#pragma unroll
    for (int k = 0; k < 2 * M; k++) columns[k] = idx<Rev>(x + k, n.x);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        T ev[2 * M], od[2 * M];
        const T* lo = in + base + idx<Rev>(y0 + 2 * j, n.y) * n.x;
        const T* hi = in + base + idx<Rev>(y0 + 2 * j + 1, n.y) * n.x;
#pragma unroll
        for (int k = 0; k < 2 * M; k++) {
            ev[k] = j == 0 && Rev ? T(0) : lo[columns[k]];
            od[k] = hi[columns[k]];
        }
        if constexpr (Rev) {
            if (j) horizontal<W, true, M>(ev);
            horizontal<W, true, M>(od);
        }
#pragma unroll
        for (int k = 0; k < 2 * M; k++) {
            e[k][j] = ev[k];
            o[k][j] = od[k];
        }
    }
#pragma unroll
    for (int k = 0; k < 2 * M; k++) {
        if constexpr (Rev)
            warp97::lift_inverse(e[k], o[k]);
        else
            lift_forward(e[k], o[k]);
    }
#pragma unroll
    for (int j = 2; j < 6; j++) {
        U y = y0 + 2 * j;
        if constexpr (Rev) {
            if (lane >= 2 / M && lane < W - 2 / M && y < n.y) {
#pragma unroll
                for (int k = 0; k < 2 * M; k++)
                    if (U(x + k) < n.x) {
                        U off = base + y * n.x + x + k;
                        emit(e[k][j], off);
                        if (y + 1 < n.y) emit(o[k][j], off + n.x);
                    }
            }
        } else {
            T ev[2 * M], od[2 * M];
#pragma unroll
            for (int k = 0; k < 2 * M; k++) {
                ev[k] = e[k][j] * CDF97::scale<T>;
                od[k] = o[k][j] * (-CDF97::inv_scale<T>);
            }
            horizontal<W, false, M>(ev);
            horizontal<W, false, M>(od);
            if (lane >= 2 / M && lane < W - 2 / M && y < n.y) {
                U a = base + (y / 2) * n.x, b = a + ((n.y + 1) / 2) * n.x;
#pragma unroll
                for (int k = 0; k < 2 * M; k++)
                    if (U(x + k) < n.x) {
                        U col = (x + k) / 2 + (k & 1 ? (n.x + 1) / 2 : 0);
                        emit(ev[k], a + col);
                        if (y + 1 < n.y) emit(od[k], b + col);
                    }
            }
        }
    }
}

template <class T> inline bool valid(dim3 n, const T* src, T* tmp) {
    // A single reflection suffices at both boundaries, and the grid fits HIP.
    return n.x >= 128 && n.y >= 16 && n.z >= 64 && n.y <= 8 * 65535 && n.z <= 4 * 65535 && src != tmp && tmp;
}

template <class T, bool Rev, class Emit>
inline void split(const T* src, T* tmp, dim3 n, Emit out, Stream st, int steps) {
    constexpr int Z = (std::is_same_v<T, float> ? 8 : 4) * (Rev ? 2 : 1);
    constexpr int threads = 128;
    dim3 zg((n.x * n.y + threads - 1) / threads, (n.z + steps * Z - 1) / (steps * Z));
    dim3 grid((n.x + 119) / 120, (n.y + 7) / 8, (n.z + 3) / 4);
    if constexpr (Rev) {
        depth<T, true><<<zg, threads, 0, st>>>(src, n, Store<T>{tmp}, steps);
        strip<T, true><<<grid, 256, 0, st>>>(tmp, n, out);
    } else {
        strip<T, false><<<grid, 256, 0, st>>>(src, n, Store<T>{tmp});
        depth<T, false><<<zg, threads, 0, st>>>(tmp, n, out, steps);
    }
}
} // namespace split_wave

template <class T, class Emit> inline void idwt_halo(const T* src, dim3 n, Emit emit, hipStream_t stream) {
    // Tile depth is part of the endpoint rounding contract.
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    constexpr unsigned shared_bytes = Z * 16 * 64 * sizeof(T);
    const dim3 grid((n.x + 55) / 56, (n.y + 7) / 8, (n.z + Z - 1) / Z);
    if (n.x >= 64 && n.y >= 64 && n.z >= 64) {
        halo3d::inverse<Z, T, Emit, true>
            <<<grid, WALTZ_DCU_TUNED ? 512 : 256, shared_bytes, stream>>>(src, n.x, n.y, n.z, emit);
        return;
    }
    halo3d::inverse<Z, T, Emit><<<grid, WALTZ_DCU_TUNED ? 512 : 256, shared_bytes, stream>>>(src, n.x, n.y, n.z, emit);
}

template <class T, class Emit> inline void idwt_xyz(Read<T> src, dim3 n, Emit emit, hipStream_t stream) {
    // Tile depth is part of the endpoint rounding contract.
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    constexpr unsigned shared_bytes = Z * 16 * 64 * sizeof(T);
    const dim3 grid((n.x + 55) / 56, (n.y + 7) / 8, (n.z + Z - 1) / Z);
    if (n.x >= 64 && n.y >= 64 && n.z >= 64) {
        inverse_xyz<Z, T, Emit, true><<<grid, WALTZ_DCU_TUNED ? 512 : 256, shared_bytes, stream>>>(src, n, emit);
        return;
    }
    inverse_xyz<Z, T, Emit><<<grid, WALTZ_DCU_TUNED ? 512 : 256, shared_bytes, stream>>>(src, n, emit);
}

// Plane Z leaves every detail band in data and alternates the low-band destination.
template <class T>
static void dwt_z(const T* input, T* data, T* scratch, T* coefficients, dim3 full, int lz, gpu::Stream stream) {
    if (plane_z::use_pipeline(full, lz)) {
        constexpr int block = plane_z::threads;
        plane_z::forward<<<(full.x * full.y + block - 1) / block, block, 0, stream>>>(input, full, lz, data);
        return;
    }

    dim3 active = full;
    for (int level = 0; level < lz; ++level) {
        T* next = (level & 1) ? coefficients : scratch;
        constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
        constexpr int step = 32;
        constexpr int threads = std::is_same_v<T, float> ? 128 : 256;
        zline<Z, T, false, ZSplit<T>, step>
            <<<dim3((active.x * active.y + threads - 1) / threads, (active.z + step - 1) / step), threads, 0,
               stream>>>(Read<T>{input, nullptr, full, dim3(0, 0, 0)}, active,
                         ZSplit<T>{data, next, int((active.z + 1) / 2), level + 1 == lz});
        input = next;
        active = shrink(active, 1);
    }
}

template <class T, class Final>
static void idwt_z(T* zbase, T* aux, T* scratch, dim3 full, int lz, Final final, gpu::Stream stream) {
    dim3 sizes[CDF97_MAX_LEVELS];
    dim3 active = full;
    for (int level = 0; level < lz; ++level) {
        sizes[level] = active;
        active = shrink(active, 1);
    }
    const T* previous = nullptr;
    const bool pipeline = plane_z::use_pipeline(full, lz);
    for (int level = lz - 1; level >= 0; --level) {
        if (pipeline && level >= 1) {
            constexpr int block = plane_z::threads;
            const dim3 grid((full.x * full.y + block - 1) / block);
            const T* low = previous ? previous : zbase;
            if (level == 1) {
                plane_z::inverse_pair<<<grid, block, 0, stream>>>(zbase, low, sizes[level - 1], final);
            } else {
                // Count pairs from the output end: scratch may alias final.
                // The last intermediate must go to aux, including when
                // an odd number of levels leaves a single zline pass.
                T* dst = ((level / 2) & 1) ? aux : scratch;
                plane_z::inverse_pair<<<grid, block, 0, stream>>>(zbase, low, sizes[level - 1], Store<T>{dst});
                previous = dst;
            }
            --level;
            continue;
        }
        const Read<T> read{zbase, previous, full, level + 1 < lz ? sizes[level + 1] : dim3(0, 0, 0)};
        T* dst = (level & 1) ? aux : scratch;
        const dim3 n = sizes[level];
        constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
        constexpr int step = 32;
        constexpr int threads = std::is_same_v<T, float> ? 128 : 256;
        const dim3 grid((n.x * n.y + threads - 1) / threads, (n.z + step - 1) / step);
        if (level == 0)
            zline<Z, T, true, Final, step><<<grid, threads, 0, stream>>>(read, n, final);
        else
            zline<Z, T, true, Store<T>, step><<<grid, threads, 0, stream>>>(read, n, Store<T>{dst});
        previous = dst;
    }
}

template <CoefficientLayout Layout, class T, class Final>
static void idwt_finest(T* fine, T* stage, dim3 full, Final final, gpu::Stream stream) {
    if constexpr (Layout != CoefficientLayout::Contiguous) {
        // Leave the fast aligned FP32 baseline intact. The extra cost
        // of a temporary on FP64 is amortized only for the repair emitter.
        const bool native = std::is_same_v<T, float> && full.y >= 128 && !(full.x % 4);
        if (!native && split_wave::valid(full, fine, stage)) {
            if constexpr (Layout == CoefficientLayout::Compression) {
                constexpr int steps = std::is_same_v<T, float> ? 2 : 4;
                split_wave::split<T, true>(fine, stage, full, final, stream, steps);
                return;
            } else if constexpr (std::is_same_v<T, float>) {
                if (full.y >= 64 && full.z <= 65535 * 8) {
                    halo3d::slide_i<16>
                        <<<dim3((full.x + 55) / 56, (full.y + 23) / 24, (full.z + 15) / 16), 512, 65536, stream>>>(
                            fine, full.x, full.y, full.z, final, 3);
                    return;
                }
            }
        }
    }
    if constexpr (WALTZ_DCU_TUNED && std::is_same_v<T, float> && Layout != CoefficientLayout::Contiguous) {
        if (full.x >= 128 && full.y >= 128 && full.y <= 65535 && full.z >= 64 && (full.x & 3u) == 0 &&
            (full.z + 3u) / 4u <= 65535 &&
            ((reinterpret_cast<uintptr_t>(stage) | reinterpret_cast<uintptr_t>(fine)) & 7u) == 0) {
            wave64::inverse_zpairs<<<dim3((full.x + 255u) / 256u, full.y, (full.z + 15u) / 16u), 128, 0, stream>>>(
                fine, full, stage);
            wave64::inverse_xy_pairs<<<dim3((full.x + 119u) / 120u, (full.y + 7u) / 8u, (full.z + 3u) / 4u), 256, 0,
                                       stream>>>(stage, full, final);
            return;
        }
    }
    idwt_halo(fine, full, final, stream);
}

// Native 2D uses only XY levels. The last level still emits quantized coefficients.
template <class T, bool Regular>
void dwt2d(const T* input, T* data, T* scratch, dim3 full, int levels, gpu::Stream stream) {
    if (!levels) {
        identity<T, true><<<(size_t(full.x) * full.y + 255) / 256, 256, 0, stream>>>(
            Read<T>{input, nullptr, full, dim3(0, 0, 0)}, full, Quant<T, Regular>{nullptr, full, full, false, true});
        return;
    }
    dim3 active = full;
    for (int level = 0; level < levels; ++level) {
        T* next = (level & 1) ? data : scratch;
        dwt_xy<false>(Read<T>{input, nullptr, full, dim3(0, 0, 0)}, active,
                      Quant<T, Regular>{next, full, active, false, level + 1 == levels}, stream);
        input = next;
        active = shrink(active, 2);
    }
}

template <CoefficientLayout Layout, class T, class Final>
void idwt2d(T* coefficients, T* data, T* scratch, dim3 full, int levels, Final final, gpu::Stream stream) {
    if (!levels) {
        identity<T, false><<<(size_t(full.x) * full.y + 255) / 256, 256, 0, stream>>>(
            Read<T>{coefficients, nullptr, full, dim3(0, 0, 0)}, full, final);
        return;
    }
    dim3 sizes[CDF97_MAX_LEVELS];
    sizes[0] = full;
    for (int level = 1; level < levels; ++level)
        sizes[level] = shrink(sizes[level - 1], 2);

    Read<T> read{coefficients, nullptr, full, dim3(0, 0, 0)};
    for (int level = levels - 1; level > 0; --level) {
        T* dst = (level & 1) ? data : scratch;
        dwt_xy<true>(read, sizes[level], Store<T>{dst}, stream);
        read.low = dst;
        read.low_dims = sizes[level];
    }
    dwt_xy<true>(read, full, final, stream);
}

template <class T, bool Regular>
void dwt3d(const T* input, T* data, T* scratch, T* coefficients, dim3 full, int lxy, int lz, bool dyadic, gpu::Stream stream) {
    // Plane finishes Z first. Dyadic applies Z inside each XYZ level.
    if (!dyadic && lz) {
        dwt_z(input, data, scratch, coefficients, full, lz, stream);
        input = data;
    }
    if (!lxy) {
        identity<T, true><<<(size_t(full.x) * full.y * full.z + 255) / 256, 256, 0, stream>>>(
            Read<T>{input, nullptr, full, dim3(0, 0, 0)}, full, Quant<T, Regular>{nullptr, full, full, false, true});
        return;
    }

    if (dyadic) {
        dim3 active = full;
        for (int level = 0; level < lxy; ++level) {
            T* next = (level & 1) ? scratch : data;
            constexpr int Z = std::is_same_v<T, float> ? 8 : 4;
            const dim3 grid((active.x + 55) / 56, (active.y + 7) / 8, (active.z + Z - 1) / Z);
            const Quant<T, Regular> emit{next, full, active, true, level + 1 == lxy};
            if (level == 0 && lxy > 1) {
                // Fine detail coefficients and the working low band occupy disjoint octants.
                const Quant<T, Regular, true> fine{data, full, active, true, false};
                // Scalar columns avoid strided paired operations in Z. Each lane
                // processes a pair in X with native cross-wave-neighbor shifts.
                const int steps = (std::is_same_v<T, float> && !(active.x % 4)) ? 4 : 3;
                if (split_wave::valid(active, input, scratch))
                    split_wave::split<T, false>(input, scratch, active, fine, stream, steps);
                else
                    halo3d::forward<Z><<<grid, 256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(input, active.x, active.y,
                                                                                            active.z, fine);
            } else if (level == 0)
                halo3d::forward<Z>
                    <<<grid, 256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(input, active.x, active.y, active.z, emit);
            else
                forward_xyz<Z><<<grid, 256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(
                    Read<T>{input, nullptr, full, dim3(0, 0, 0)}, active, emit);
            input = next;
            active = shrink(active, 3);
        }
        return;
    }

    dim3 active = full;
    for (int level = 0; level < lxy; ++level) {
        T* next = (level & 1) ? data : scratch;
        dwt_xy<false>(Read<T>{input, nullptr, full, dim3(0, 0, 0)}, active,
                      Quant<T, Regular>{next, full, active, false, level + 1 == lxy}, stream);
        input = next;
        active = shrink(active, 2);
    }
}

// The last level writes the output or checks it against the input for PWE.
template <CoefficientLayout Layout, class T, class Final>
void idwt3d(T* coefficients, T* data, T* scratch, dim3 full, int lxy, int lz, bool dyadic, Final final, gpu::Stream stream) {
    if (!lxy && !lz) {
        identity<T, false><<<(size_t(full.x) * full.y * full.z + 255) / 256, 256, 0, stream>>>(
            Read<T>{coefficients, nullptr, full, dim3(0, 0, 0)}, full, final);
        return;
    }

    dim3 sizes[CDF97_MAX_LEVELS];
    dim3 active = full;
    for (int level = 0; level < lxy; ++level) {
        sizes[level] = active;
        active = shrink(active, dyadic ? 3 : 2);
    }
    const T* previous = nullptr;
    if (dyadic) {
        // Quantization and fused WZP decode place the fine details and the
        // coarser coefficients in separate existing workspaces. The penultimate
        // level can now write its full result directly to the fine low octant.
        T* fine = (Layout == CoefficientLayout::Compression && lxy > 1) ? data : coefficients;
        const T* coarse = Layout == CoefficientLayout::Compression ? coefficients : data;
        if constexpr (Layout == CoefficientLayout::Contiguous) {
            // A standalone transform may receive a single conventional coefficient
            // array. Stage its coarse octant before any synthesis writes to it.
            if (lxy > 1) {
                const dim3 low = sizes[1];
                const size_t row_bytes = size_t(full.x) * sizeof(T);
                hipMemcpy3DParms copy{};
                copy.srcPtr = make_hipPitchedPtr(coefficients, row_bytes, row_bytes, full.y);
                copy.dstPtr = make_hipPitchedPtr(data, row_bytes, row_bytes, full.y);
                copy.extent = make_hipExtent(size_t(low.x) * sizeof(T), low.y, low.z);
                copy.kind = hipMemcpyDeviceToDevice;
                const hipError_t status = hipMemcpy3DAsync(&copy, stream);
                if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
            }
        }
        for (int level = lxy - 1; level >= 1; --level) {
            const Read<T> read{coarse, previous, full, level + 1 < lxy ? sizes[level + 1] : dim3(0, 0, 0)};
            T* dst = (level & 1) ? fine : scratch;
            idwt_xyz(read, sizes[level], Store<T>{dst}, stream);
            previous = dst;
        }
        idwt_finest<Layout>(fine, fine == data ? coefficients : data, full, final, stream);
        return;
    }

    for (int level = lxy - 1; level >= 0; --level) {
        const Read<T> read{coefficients, previous, full, level + 1 < lxy ? sizes[level + 1] : dim3(0, 0, 0)};
        // When Z follows, keep its immutable full-volume input in data.
        T* dst = lz ? ((level & 1) ? scratch : data) : ((level & 1) ? data : scratch);
        const dim3 n = sizes[level];
        if (level == 0 && !lz)
            dwt_xy<true>(read, n, final, stream);
        else
            dwt_xy<true>(read, n, Store<T>{dst}, stream);
        previous = dst;
    }
    if (lz)
        idwt_z(lxy ? data : coefficients, lxy ? coefficients : data, scratch, full, lz, final, stream);
}

template void dwt2d<float, true>(const float*, float*, float*, dim3, int, gpu::Stream);
template void dwt3d<float, true>(const float*, float*, float*, float*, dim3, int, int, bool, gpu::Stream);
template void dwt2d<float, false>(const float*, float*, float*, dim3, int, gpu::Stream);
template void dwt3d<float, false>(const float*, float*, float*, float*, dim3, int, int, bool, gpu::Stream);
template void idwt2d<CoefficientLayout::Compression>(float*, float*, float*, dim3, int,
                                                   native_repairs::Emit<float>, gpu::Stream);
template void idwt3d<CoefficientLayout::Compression>(float*, float*, float*, dim3, int, int, bool,
                                                   native_repairs::Emit<float>, gpu::Stream);
template void idwt2d<CoefficientLayout::Decode>(float*, float*, float*, dim3, int, Store<float>, gpu::Stream);
template void idwt3d<CoefficientLayout::Decode>(float*, float*, float*, dim3, int, int, bool,
                                                   Store<float>, gpu::Stream);

template void dwt2d<double, true>(const double*, double*, double*, dim3, int, gpu::Stream);
template void dwt3d<double, true>(const double*, double*, double*, double*, dim3, int, int, bool, gpu::Stream);
template void dwt2d<double, false>(const double*, double*, double*, dim3, int, gpu::Stream);
template void dwt3d<double, false>(const double*, double*, double*, double*, dim3, int, int, bool, gpu::Stream);
template void idwt2d<CoefficientLayout::Compression>(double*, double*, double*, dim3, int,
                                                   native_repairs::Emit<double>, gpu::Stream);
template void idwt3d<CoefficientLayout::Compression>(double*, double*, double*, dim3, int, int, bool,
                                                   native_repairs::Emit<double>, gpu::Stream);
template void idwt2d<CoefficientLayout::Decode>(double*, double*, double*, dim3, int, Store<double>, gpu::Stream);
template void idwt3d<CoefficientLayout::Decode>(double*, double*, double*, dim3, int, int, bool, Store<double>,
                                              gpu::Stream);

} // namespace WALTZ::allhalo
