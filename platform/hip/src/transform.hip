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
    const unsigned pair_index = (blockIdx.y * n.x + x) / 2;
    const unsigned pair_plane_stride = n.x * n.y / 2;
    const auto* in = reinterpret_cast<const float2*>(input) + pair_index;
    auto* out = reinterpret_cast<float2*>(stage) + pair_index;
    const int halo_z = int(blockIdx.z) * 16 - 4;
    float even[12], odd[12], next_even[12], next_odd[12];
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const float2 even_pair = in[synthesis_index(halo_z + 2 * j, n.z) * pair_plane_stride];
        const float2 odd_pair = in[synthesis_index(halo_z + 2 * j + 1, n.z) * pair_plane_stride];
        even[j] = even_pair.x;
        next_even[j] = even_pair.y;
        odd[j] = odd_pair.x;
        next_odd[j] = odd_pair.y;
    }
    warp97::lift_inverse(even, odd);
    warp97::lift_inverse(next_even, next_odd);
#pragma unroll
    for (int j = 2; j < 10; ++j) {
        const unsigned z = unsigned(halo_z + 2 * j);
        if (z < n.z) out[z * pair_plane_stride] = make_float2(even[j], next_even[j]);
        if (z + 1 < n.z) out[(z + 1) * pair_plane_stride] = make_float2(odd[j], next_odd[j]);
    }
}

// Four waves cover four planes. Each wave synthesizes 120 output samples
// across eight rows. The two halo lane pairs at each end are never emitted.
template <class Emit> __global__ void inverse_xy_pairs(const float* input, dim3 n, Emit emit) {
    const unsigned lane = threadIdx.x & 63u;
    const unsigned z = blockIdx.z * 4 + threadIdx.x / 64;
    if (z >= n.z) return;
    const int x = int(blockIdx.x) * 120 - 4 + 2 * int(lane);
    const int halo_y = int(blockIdx.y) * 8 - 4;
    const unsigned low_x = synthesis_index(x, n.x), high_x = synthesis_index(x + 1, n.x);
    const unsigned plane_offset = z * n.y * n.x;
    float even[8], odd[8], next_even[8], next_odd[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float* even_row = input + plane_offset + synthesis_index(halo_y + 2 * j, n.y) * n.x;
        const float* odd_row = input + plane_offset + synthesis_index(halo_y + 2 * j + 1, n.y) * n.x;
        even[j] = even_row[low_x];
        next_even[j] = even_row[high_x];
        odd[j] = odd_row[low_x];
        next_odd[j] = odd_row[high_x];
        synthesize_x(even[j], next_even[j]);
        synthesize_x(odd[j], next_odd[j]);
    }
    warp97::lift_inverse(even, odd);
    warp97::lift_inverse(next_even, next_odd);
#pragma unroll
    for (int j = 2; j < 6; ++j) {
        const unsigned y = unsigned(halo_y + 2 * j);
        if (lane >= 2 && lane < 62 && unsigned(x) < n.x && y < n.y) {
            const unsigned at = plane_offset + y * n.x + unsigned(x);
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
inline bool use_pipeline(const dim3& n, int levels) {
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
                                               T* dst, size_t plane_stride) {
    auto& [even, odd, alpha_state, beta_state, gamma_state] = state[Level];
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
        const T next_even = t < n ? sample : even;
        const T next_alpha = t == n + 1 ? alpha_state
            : madd(CDF97::alpha<T>, even + next_even, odd);
        const T next_beta = t == n + 2 ? beta_state
            : madd(CDF97::beta<T>, (t == 2 ? next_alpha : alpha_state) + next_alpha, even);
        const T next_gamma = t == n + 3 ? gamma_state
            : madd(CDF97::gamma<T>, beta_state + next_beta, alpha_state);
        low = madd(CDF97::delta<T>, (t == 4 ? next_gamma : gamma_state) + next_gamma, beta_state)
              * CDF97::scale<T>;
        even = next_even;
        alpha_state = next_alpha;
        beta_state = next_beta;
        gamma_state = next_gamma;
        if (i < 0) return;
        if (i < n / 2) dst[(i + lo) * plane_stride] = next_gamma * (-CDF97::inv_scale<T>);
        if (levels == 1) {
            dst[i * plane_stride] = low;
            return;
        }
    }
    // Continue the clock past the last real sample to drain coarser levels.
    if constexpr (Level + 1 < CDF97_MAX_LEVELS) {
        if (levels > 1) forward_z_step<Level + 1>(state, low, i, lo, levels - 1, dst, plane_stride);
    }
}

template <class T> __global__ void forward(const T* src, dim3 shape, int levels, T* dst) {
    const size_t column = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t plane_stride = size_t(shape.x) * shape.y;
    if (column >= plane_stride) return;
    T state[CDF97_MAX_LEVELS][5]{};
    const int n = shape.z;
    // Compose t -> 2t+4 starting from the last low index at the coarsest level.
    const int end = (((n - 1) >> levels) << levels) + 4 * ((1 << levels) - 1);
#pragma unroll 1
    for (int t = 0; t <= end; ++t)
        forward_z_step<0>(state, t < n ? src[t * plane_stride + column] : T(0), t, n, levels,
                          dst + column, plane_stride);
}

// Pull only two levels at a time to bound live register state. Each call
// consumes the next sample in order, caching the odd output of each pair.
template <int Level, class T, class Load>
__device__ __forceinline__ T inverse_z_step(T (&state)[2][4 + 5 + 4], const Load& load, int n, int i) {
    // Four low samples, five high samples and four values carried between pairs.
    auto& [low0, low1, low2, low3, high0, high1, high2, high3, high4,
           delta_state, gamma_state, beta_state, odd_output] = state[Level];
    using warp97::madd;
    if (i & 1) return odd_output;
    const int j = i / 2, lo = (n + 1) / 2;
    // Window in band coordinates: L[j-1..j+2], H[j-2..j+2].
#pragma unroll 1
    for (int t = j ? j + 2 : 0; t <= j + 2; ++t) {
        T next_low;
        if (t < lo) {
            if constexpr (Level == 1)
                next_low = load(t);
            else
                next_low = inverse_z_step<Level + 1>(state, load, lo, t);
        } else if (t == lo)
            next_low = (n & 1) ? low2 : low3;
        else
            next_low = (n & 1) ? low0 : low1;
        const int u = 2 * t + 1;
        const T next_high = load(lo + (u < n ? u : 2 * (n - 1) - u) / 2);
        low0 = low1;
        low1 = low2;
        low2 = low3;
        low3 = next_low;
        high0 = high1;
        high1 = high2;
        high2 = high3;
        high3 = high4;
        high4 = next_high;
    }
    if (!j) {
        low0 = low2;
        high0 = high3;
        high1 = high2;
    }

    // Preserve the two folded endpoint FMAs of lift_inverse. A new
    // numerical tile must rebuild its left edge, even within a column.
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    if (i % Z == 0) {
        const T left_delta =
            madd(-CDF97::delta<T>, madd(-CDF97::scale<T>, high0, high1 * (-CDF97::scale<T>)),
                 low0 * CDF97::inv_scale<T>);
        const T center_delta =
            madd(-CDF97::delta<T>, high1 * (-CDF97::scale<T>) + high2 * (-CDF97::scale<T>),
                 low1 * CDF97::inv_scale<T>);
        delta_state =
            madd(-CDF97::delta<T>, high2 * (-CDF97::scale<T>) + high3 * (-CDF97::scale<T>),
                 low2 * CDF97::inv_scale<T>);
        const T left_gamma = madd(-CDF97::gamma<T>, left_delta + center_delta, high1 * (-CDF97::scale<T>));
        gamma_state = madd(-CDF97::gamma<T>, center_delta + delta_state, high2 * (-CDF97::scale<T>));
        beta_state = madd(-CDF97::beta<T>, left_gamma + gamma_state, center_delta);
    }
    const T high_sum = i % Z == Z - 2 ? madd(-CDF97::scale<T>, high4, high3 * (-CDF97::scale<T>))
                                      : high3 * (-CDF97::scale<T>) + high4 * (-CDF97::scale<T>);
    const T next_delta = madd(-CDF97::delta<T>, high_sum, low3 * CDF97::inv_scale<T>);
    const T next_gamma = madd(-CDF97::gamma<T>, delta_state + next_delta, high3 * (-CDF97::scale<T>));
    const T next_beta = madd(-CDF97::beta<T>, gamma_state + next_gamma, delta_state);
    const T even_output = beta_state;
    odd_output = madd(-CDF97::alpha<T>, beta_state + next_beta, gamma_state);
    delta_state = next_delta;
    gamma_state = next_gamma;
    beta_state = next_beta;
    return even_output;
}

template <class T, class Emit> __global__ void inverse_pair(const T* bands, const T* low, dim3 shape, Emit emit) {
    const size_t column = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t plane_stride = size_t(shape.x) * shape.y;
    if (column >= plane_stride) return;
    // Read the coarsest low band from low and both detail bands from bands.
    const int low_end = (shape.z + 3) / 4;
    const auto load = [bands = bands + column, low = low + column, low_end, plane_stride](int z) {
        return (z < low_end ? low : bands)[z * plane_stride];
    };
    T state[2][4 + 5 + 4]{};
#pragma unroll 1
    for (int i = 0; i < int(shape.z); ++i) emit(inverse_z_step<0>(state, load, shape.z, i), i * plane_stride + column);
}

} // namespace WALTZ::allhalo::plane_z

namespace WALTZ::allhalo {

// One warp covers a plane tile. Linearize very tall planes when their tile
// count exceeds the grid.y limit, keeping the usual 3D warp mapping intact.
template <bool Inverse, class T, class Emit>
inline void dwt_xy(const Read<T>& source, const dim3& n, const Emit& emit, hipStream_t stream) {
    const unsigned tiles_x = (n.x + 55) / 56, tiles_y = (n.y + 7) / 8;
#if WALTZ_DCU_TUNED
    if (n.z == 1) {
        const unsigned tile_pairs = (tiles_x + 1) / 2;
        if (tiles_y > 65535)
            xy<T, Inverse, Emit, true><<<tile_pairs * tiles_y, 64, 0, stream>>>(source, n, emit);
        else
            xy<T, Inverse><<<dim3(tile_pairs, tiles_y), 64, 0, stream>>>(source, n, emit);
        return;
    }
#endif
    if (n.z == 1 && tiles_y > 65535) {
        xy<T, Inverse, Emit, true><<<tiles_x * tiles_y, 32, 0, stream>>>(source, n, emit);
        return;
    }
    const unsigned warps_per_block = n.z == 1 ? 1 : 4;
    xy<T, Inverse><<<dim3(tiles_x, tiles_y, (n.z + warps_per_block - 1) / warps_per_block),
                      32 * warps_per_block, 0, stream>>>(source, n, emit);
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
    constexpr int tilez = (std::is_same_v<T, float> ? 8 : 4) * (Rev ? 2 : 1);
    constexpr int z_pairs = tilez / 2 + 4;
    constexpr int columns_per_thread = 1;
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    U plane_stride = n.x * n.y;
    if (i * columns_per_thread >= plane_stride) return;
    U x = (i * columns_per_thread) % n.x, y = (i * columns_per_thread) / n.x;
    T prev_even[columns_per_thread][4], prev_odd[columns_per_thread][4];
#pragma unroll 1
    for (int step = 0; step < steps; step++) {
        const int halo_z = (int(blockIdx.y) * steps + step) * tilez - 4;
        if (halo_z + 4 >= int(n.z)) break;
        T even_z[columns_per_thread][z_pairs], odd_z[columns_per_thread][z_pairs];
#pragma unroll
        for (int j = 0; j < z_pairs; j++) {
            if (j < 4 && step) {
#pragma unroll
                for (int column = 0; column < columns_per_thread; column++) {
                    even_z[column][j] = prev_even[column][j];
                    odd_z[column][j] = prev_odd[column][j];
                }
            } else {
                const U even_offset = idx<Rev>(halo_z + 2 * j, n.z) * plane_stride + i * columns_per_thread;
                const U odd_offset = idx<Rev>(halo_z + 2 * j + 1, n.z) * plane_stride + i * columns_per_thread;
                even_z[0][j] = input[even_offset];
                odd_z[0][j] = input[odd_offset];
            }
        }
#pragma unroll
        for (int column = 0; column < columns_per_thread; column++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                prev_even[column][j] = even_z[column][z_pairs - 4 + j];
                prev_odd[column][j] = odd_z[column][z_pairs - 4 + j];
            }
            if constexpr (Rev)
                warp97::lift_inverse(even_z[column], odd_z[column]);
            else
                warp97::analysis_z(even_z[column], odd_z[column]);
        }
#pragma unroll
        for (int j = 2; j < z_pairs - 2; j++) {
            const U z = halo_z + 2 * j;
            {
#pragma unroll
                for (int column = 0; column < columns_per_thread; column++) {
                    const U at = i * columns_per_thread + column;
                    if constexpr (Rev) {
                        if (z < n.z) dst(even_z[column][j], z * plane_stride + at);
                        if (z + 1 < n.z) dst(odd_z[column][j], (z + 1) * plane_stride + at);
                    } else {
                        const U low_z = z / 2, high_z = low_z + (n.z + 1) / 2;
                        if (z < n.z) dst(even_z[column][j], low_z * plane_stride + at, x + column, y, low_z);
                        if (z + 1 < n.z) dst(odd_z[column][j], high_z * plane_stride + at, x + column, y, high_z);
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

template <int W, bool Rev, int M, class T> __device__ __forceinline__ void horizontal(T (&samples)[2 * M]) {
    if constexpr (Rev) {
#pragma unroll
        for (int j = 0; j < M; j++) {
            samples[2 * j] *= CDF97::inv_scale<T>;
            samples[2 * j + 1] *= -CDF97::scale<T>;
        }
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const T coefficient = Rev ? (k == 0   ? -CDF97::delta<T>
                                     : k == 1 ? -CDF97::gamma<T>
                                     : k == 2 ? -CDF97::beta<T>
                                              : -CDF97::alpha<T>)
                                  : (k == 0   ? CDF97::alpha<T>
                                     : k == 1 ? CDF97::beta<T>
                                     : k == 2 ? CDF97::gamma<T>
                                              : CDF97::delta<T>);
        if (((k & 1) == 0) == Rev) {
            const T prev = shift<W, true>(samples[2 * M - 1]);
#pragma unroll
            for (int j = 0; j < M; j++)
                samples[2 * j] = madd(coefficient, samples[2 * j + 1] + (j ? samples[2 * j - 1] : prev),
                                      samples[2 * j]);
        } else {
            const T next = shift<W, false>(samples[0]);
#pragma unroll
            for (int j = 0; j < M; j++)
                samples[2 * j + 1] = madd(coefficient, samples[2 * j] + (j + 1 < M ? samples[2 * j + 2] : next),
                                          samples[2 * j + 1]);
        }
    }
    if constexpr (!Rev) {
#pragma unroll
        for (int j = 0; j < M; j++) {
            samples[2 * j] *= CDF97::scale<T>;
            samples[2 * j + 1] *= -CDF97::inv_scale<T>;
        }
    }
}

template <class T, bool Rev, class Emit> __global__ void strip(const T* __restrict__ in, dim3 n, Emit emit) {
    constexpr int wave_width = 64, pairs_per_lane = 1;
    constexpr int tilex = 2 * pairs_per_lane * wave_width - 8;
    U lane = threadIdx.x % wave_width;
    int x = int(blockIdx.x) * tilex + int(lane) * 2 * pairs_per_lane - 4;
    int halo_y = int(blockIdx.y) * 8 - 4;
    U z = blockIdx.z * (blockDim.x / wave_width) + threadIdx.x / wave_width;
    if (z >= n.z) return;
    U plane_offset = z * n.x * n.y;
    T even_y[2 * pairs_per_lane][8], odd_y[2 * pairs_per_lane][8];
    U x_indices[2 * pairs_per_lane];
#pragma unroll
    for (int k = 0; k < 2 * pairs_per_lane; k++) x_indices[k] = idx<Rev>(x + k, n.x);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        T ev[2 * pairs_per_lane], od[2 * pairs_per_lane];
        const T* even_row = in + plane_offset + idx<Rev>(halo_y + 2 * j, n.y) * n.x;
        const T* odd_row = in + plane_offset + idx<Rev>(halo_y + 2 * j + 1, n.y) * n.x;
#pragma unroll
        for (int k = 0; k < 2 * pairs_per_lane; k++) {
            ev[k] = j == 0 && Rev ? T(0) : even_row[x_indices[k]];
            od[k] = odd_row[x_indices[k]];
        }
        if constexpr (Rev) {
            if (j) horizontal<wave_width, true, pairs_per_lane>(ev);
            horizontal<wave_width, true, pairs_per_lane>(od);
        }
#pragma unroll
        for (int k = 0; k < 2 * pairs_per_lane; k++) {
            even_y[k][j] = ev[k];
            odd_y[k][j] = od[k];
        }
    }
#pragma unroll
    for (int k = 0; k < 2 * pairs_per_lane; k++) {
        if constexpr (Rev)
            warp97::lift_inverse(even_y[k], odd_y[k]);
        else
            lift_forward(even_y[k], odd_y[k]);
    }
#pragma unroll
    for (int j = 2; j < 6; j++) {
        U y = halo_y + 2 * j;
        if constexpr (Rev) {
            if (lane >= 2 / pairs_per_lane && lane < wave_width - 2 / pairs_per_lane && y < n.y) {
#pragma unroll
                for (int k = 0; k < 2 * pairs_per_lane; k++)
                    if (U(x + k) < n.x) {
                        U output_offset = plane_offset + y * n.x + x + k;
                        emit(even_y[k][j], output_offset);
                        if (y + 1 < n.y) emit(odd_y[k][j], output_offset + n.x);
                    }
            }
        } else {
            T ev[2 * pairs_per_lane], od[2 * pairs_per_lane];
#pragma unroll
            for (int k = 0; k < 2 * pairs_per_lane; k++) {
                ev[k] = even_y[k][j] * CDF97::scale<T>;
                od[k] = odd_y[k][j] * (-CDF97::inv_scale<T>);
            }
            horizontal<wave_width, false, pairs_per_lane>(ev);
            horizontal<wave_width, false, pairs_per_lane>(od);
            if (lane >= 2 / pairs_per_lane && lane < wave_width - 2 / pairs_per_lane && y < n.y) {
                U low_y_offset = plane_offset + (y / 2) * n.x, high_y_offset = low_y_offset + ((n.y + 1) / 2) * n.x;
#pragma unroll
                for (int k = 0; k < 2 * pairs_per_lane; k++)
                    if (U(x + k) < n.x) {
                        U band_x = (x + k) / 2 + (k & 1 ? (n.x + 1) / 2 : 0);
                        emit(ev[k], low_y_offset + band_x);
                        if (y + 1 < n.y) emit(od[k], high_y_offset + band_x);
                    }
            }
        }
    }
}

template <class T> inline bool valid(const dim3& n, const T* src, T* tmp) {
    // A single reflection suffices at both boundaries, and the grid fits HIP.
    return n.x >= 128 && n.y >= 16 && n.z >= 64 && n.y <= 8 * 65535 && n.z <= 4 * 65535 && src != tmp && tmp;
}

template <class T, bool Rev, class Emit>
inline void split(const T* src, T* scratch, const dim3& n, const Emit& out, Stream stream, int steps) {
    constexpr int tilez = (std::is_same_v<T, float> ? 8 : 4) * (Rev ? 2 : 1);
    constexpr int threads = 128;
    dim3 z_grid((n.x * n.y + threads - 1) / threads, (n.z + steps * tilez - 1) / (steps * tilez));
    dim3 xy_grid((n.x + 119) / 120, (n.y + 7) / 8, (n.z + 3) / 4);
    if constexpr (Rev) {
        depth<T, true><<<z_grid, threads, 0, stream>>>(src, n, Store<T>{scratch}, steps);
        strip<T, true><<<xy_grid, 256, 0, stream>>>(scratch, n, out);
    } else {
        strip<T, false><<<xy_grid, 256, 0, stream>>>(src, n, Store<T>{scratch});
        depth<T, false><<<z_grid, threads, 0, stream>>>(scratch, n, out, steps);
    }
}
} // namespace split_wave

template <class T, class Emit> inline void idwt_halo(const T* src, const dim3& n, const Emit& emit, hipStream_t stream) {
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

template <class T, class Emit> inline void idwt_xyz(const Read<T>& src, const dim3& n, const Emit& emit, hipStream_t stream) {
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
static void dwt_z(const T* input, T* data, T* scratch, T* coefficients, const dim3& full, int lz, gpu::Stream stream) {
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
static void idwt_z(T* zbase, T* aux, T* scratch, const dim3& full, int lz, const Final& final, gpu::Stream stream) {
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
        } else {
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
}

template <CoefficientLayout Layout, class T, class Final>
static void idwt_finest(T* fine, T* stage, const dim3& full, const Final& final, gpu::Stream stream) {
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
void dwt2d(const T* input, T* data, T* scratch, const dim3& full, int levels, gpu::Stream stream) {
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
void idwt2d(T* coefficients, T* data, T* scratch, const dim3& full, int levels, const Final& final, gpu::Stream stream) {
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
void dwt3d(const T* input, T* data, T* scratch, T* coefficients, const dim3& full, int lxy, int lz, bool dyadic, gpu::Stream stream) {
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
void idwt3d(T* coefficients, T* data, T* scratch, const dim3& full, int lxy, int lz, bool dyadic, const Final& final, gpu::Stream stream) {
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

template void dwt2d<float, true>(const float*, float*, float*, const dim3&, int, gpu::Stream);
template void dwt3d<float, true>(const float*, float*, float*, float*, const dim3&, int, int, bool, gpu::Stream);
template void dwt2d<float, false>(const float*, float*, float*, const dim3&, int, gpu::Stream);
template void dwt3d<float, false>(const float*, float*, float*, float*, const dim3&, int, int, bool, gpu::Stream);
template void idwt2d<CoefficientLayout::Compression>(float*, float*, float*, const dim3&, int,
                                                   const native_repairs::Emit<float>&, gpu::Stream);
template void idwt3d<CoefficientLayout::Compression>(float*, float*, float*, const dim3&, int, int, bool,
                                                   const native_repairs::Emit<float>&, gpu::Stream);
template void idwt2d<CoefficientLayout::Decode>(float*, float*, float*, const dim3&, int, const Store<float>&, gpu::Stream);
template void idwt3d<CoefficientLayout::Decode>(float*, float*, float*, const dim3&, int, int, bool,
                                                   const Store<float>&, gpu::Stream);

template void dwt2d<double, true>(const double*, double*, double*, const dim3&, int, gpu::Stream);
template void dwt3d<double, true>(const double*, double*, double*, double*, const dim3&, int, int, bool, gpu::Stream);
template void dwt2d<double, false>(const double*, double*, double*, const dim3&, int, gpu::Stream);
template void dwt3d<double, false>(const double*, double*, double*, double*, const dim3&, int, int, bool, gpu::Stream);
template void idwt2d<CoefficientLayout::Compression>(double*, double*, double*, const dim3&, int,
                                                   const native_repairs::Emit<double>&, gpu::Stream);
template void idwt3d<CoefficientLayout::Compression>(double*, double*, double*, const dim3&, int, int, bool,
                                                   const native_repairs::Emit<double>&, gpu::Stream);
template void idwt2d<CoefficientLayout::Decode>(double*, double*, double*, const dim3&, int, const Store<double>&, gpu::Stream);
template void idwt3d<CoefficientLayout::Decode>(double*, double*, double*, const dim3&, int, int, bool, const Store<double>&,
                                              gpu::Stream);

} // namespace WALTZ::allhalo
