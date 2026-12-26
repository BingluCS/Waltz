#include "transform.cuh"
#include "quantize.cuh"
#include "pwe.cuh"
#include <type_traits>

// Wave64 inverse and the streaming column pipeline for Plane Z.

namespace WALTZ::allhalo::wave64 {

__device__ __forceinline__ unsigned synthesis_index(int sample, int length) {
    const int positive = sample < 0 ? -sample : sample;
    const int reflected = positive < length ? positive : 2 * length - 2 - positive;
    return unsigned(reflected >> 1) + ((sample & 1) ? unsigned((length + 1) >> 1) : 0u);
}

template <bool Up>
__device__ __forceinline__ float neighbor(float value) {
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

// Each lane owns two neighboring X columns sharing reflected Z indices.
static __global__ void inverse_zpairs(const float* input, dim3 n, float* stage) {
    const unsigned x = 2u * (blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= n.x) return;
    const unsigned pair_index = (blockIdx.y * n.x + x) / 2;
    const unsigned pair_stridez = n.x * n.y / 2;
    const auto* in = reinterpret_cast<const float2*>(input) + pair_index;
    auto* out = reinterpret_cast<float2*>(stage) + pair_index;
    const int halo_z = int(blockIdx.z) * 16 - 4;
    float even[12], odd[12], next_even[12], next_odd[12];
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const float2 even_pair = in[synthesis_index(halo_z + 2 * j, n.z) * pair_stridez];
        const float2 odd_pair = in[synthesis_index(halo_z + 2 * j + 1, n.z) * pair_stridez];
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
        if (z < n.z) out[z * pair_stridez] = make_float2(even[j], next_even[j]);
        if (z + 1 < n.z) out[(z + 1) * pair_stridez] = make_float2(odd[j], next_odd[j]);
    }
}

// Four waves cover four Z slices; each wave synthesizes 120 X samples across 8 rows.
template <class Emit>
__global__ void inverse_xy_pairs(const float* input, dim3 n, Emit emit) {
    const unsigned lane = threadIdx.x & 63u;
    const unsigned z = blockIdx.z * 4 + threadIdx.x / 64;
    if (z >= n.z) return;
    const int x = int(blockIdx.x) * 120 - 4 + 2 * int(lane);
    const int halo_y = int(blockIdx.y) * 8 - 4;
    const unsigned low_x = synthesis_index(x, n.x);
    const unsigned high_x = synthesis_index(x + 1, n.x);
    const unsigned z_offset = z * n.y * n.x;
    float even[8], odd[8], next_even[8], next_odd[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float* even_row = input + z_offset + synthesis_index(halo_y + 2 * j, n.y) * n.x;
        const float* odd_row = input + z_offset + synthesis_index(halo_y + 2 * j + 1, n.y) * n.x;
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
            const unsigned at = z_offset + y * n.x + unsigned(x);
            emit.pair(even[j], next_even[j], at);
            if (y + 1 < n.y) emit.pair(odd[j], next_odd[j], at + n.x);
        }
    }
}

} // namespace WALTZ::allhalo::wave64

namespace WALTZ::allhalo::plane_z {

inline constexpr int threads = 128;

// Use streaming Z columns only when XY alone saturates the device with queued columns to spare.
inline bool use_pipeline(const dim3& n, int levels) {
    const size_t columns = size_t(n.x) * n.y;
    if (!WALTZ_DCU_TUNED || levels < 2 || columns < threads) return false;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess) return false;
    static thread_local int cached_device = -1;
    static thread_local size_t capacity = 0;
    if (device != cached_device) {
        int units = 0;
        int lanes = 0;
        if (hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess ||
            hipDeviceGetAttribute(&lanes, hipDeviceAttributeMaxThreadsPerMultiProcessor, device) != hipSuccess ||
            units <= 0 || lanes <= 0)
            return false;
        capacity = size_t(units) * lanes;
        cached_device = device;
    }
    return columns > capacity;
}

template <int Level, class T>
__device__ __forceinline__ void forward_z_step(T (&state)[CDF97_MAX_LEVELS][5], T sample, int t, int n, int levels,
                                               T* dst, size_t stridez) {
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
    const int i = t / 2 - 2;
    const int lo = (n + 1) / 2;
    T low = T(0);
    if (i < lo) {
        const T next_even = t < n ? sample : even;
        const T next_alpha = t == n + 1 ? alpha_state : madd(CDF97::alpha<T>, even + next_even, odd);
        const T next_beta = t == n + 2
            ? beta_state
            : madd(CDF97::beta<T>, (t == 2 ? next_alpha : alpha_state) + next_alpha, even);
        const T next_gamma = t == n + 3 ? gamma_state : madd(CDF97::gamma<T>, beta_state + next_beta, alpha_state);
        low = madd(CDF97::delta<T>, (t == 4 ? next_gamma : gamma_state) + next_gamma, beta_state) * CDF97::scale<T>;
        even = next_even;
        alpha_state = next_alpha;
        beta_state = next_beta;
        gamma_state = next_gamma;
        if (i < 0) return;
        if (i < n / 2) dst[(i + lo) * stridez] = next_gamma * (-CDF97::inv_scale<T>);
        if (levels == 1) {
            dst[i * stridez] = low;
            return;
        }
    }
    if constexpr (Level + 1 < CDF97_MAX_LEVELS) {
        if (levels > 1) forward_z_step<Level + 1>(state, low, i, lo, levels - 1, dst, stridez);
    }
}

template <class T>
__global__ void forward(const T* src, dim3 shape, int levels, T* dst) {
    const size_t column = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stridez = size_t(shape.x) * shape.y;
    if (column >= stridez) return;
    T state[CDF97_MAX_LEVELS][5]{};
    const int n = shape.z;
    const int end = (((n - 1) >> levels) << levels) + 4 * ((1 << levels) - 1);
#pragma unroll 1
    for (int t = 0; t <= end; ++t) {
        forward_z_step<0>(state, t < n ? src[t * stridez + column] : T(0), t, n, levels,
                          dst + column, stridez);
    }
}

// Pull two Z levels at a time to bound live register state.
template <int Level, class T, class Load>
__device__ __forceinline__ T inverse_z_step(T (&state)[2][4 + 3 + 4], const Load& load, int n, int i) {
    auto& [low0, low1, low2, low3, high0, high1, high2,
           delta_state, gamma_state, beta_state, odd_output] = state[Level];
    using warp97::madd;
    if (i & 1) return odd_output;
    const int j = i / 2;
    const int lo = (n + 1) / 2;

#pragma unroll 1
    for (int t = j ? j + 2 : 0; t <= j + 2; ++t) {
        T next_low;
        if (t < lo) {
            if constexpr (Level == 1)
                next_low = load(t);
            else
                next_low = inverse_z_step<Level + 1>(state, load, lo, t);
        } else if (t == lo) {
            next_low = (n & 1) ? low2 : low3;
        } else {
            next_low = (n & 1) ? low0 : low1;
        }
        const int u = 2 * t + 1;
        const T next_high = load(lo + (u < n ? u : 2 * (n - 1) - u) / 2);
        low0 = low1;
        low1 = low2;
        low2 = low3;
        low3 = next_low;
        high0 = high1;
        high1 = high2;
        high2 = next_high * (-CDF97::scale<T>);
    }
    if (!j) {
        const T center_delta = madd(-CDF97::delta<T>, high0 + high0, low1 * CDF97::inv_scale<T>);
        delta_state = madd(-CDF97::delta<T>, high0 + high1, low2 * CDF97::inv_scale<T>);
        gamma_state = madd(-CDF97::gamma<T>, center_delta + delta_state, high0);
        beta_state = madd(-CDF97::beta<T>, gamma_state + gamma_state, center_delta);
    }
    const T next_delta = madd(-CDF97::delta<T>, high1 + high2, low3 * CDF97::inv_scale<T>);
    const T next_gamma = madd(-CDF97::gamma<T>, delta_state + next_delta, high1);
    const T next_beta = madd(-CDF97::beta<T>, gamma_state + next_gamma, delta_state);
    const T even_output = beta_state;
    odd_output = madd(-CDF97::alpha<T>, beta_state + next_beta, gamma_state);
    delta_state = next_delta;
    gamma_state = next_gamma;
    beta_state = next_beta;
    return even_output;
}

template <class T, class Emit>
__global__ void inverse_pair(const T* bands, const T* low, dim3 shape, Emit emit) {
    const size_t column = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stridez = size_t(shape.x) * shape.y;
    if (column >= stridez) return;

    const int low_end = (shape.z + 3) / 4;
    const auto load = [bands = bands + column, low = low + column, low_end, stridez](int z) {
        return (z < low_end ? low : bands)[z * stridez];
    };
    T state[2][4 + 3 + 4]{};
#pragma unroll 1
    for (int i = 0; i < int(shape.z); ++i)
        emit(inverse_z_step<0>(state, load, shape.z, i), i * stridez + column);
}

} // namespace WALTZ::allhalo::plane_z

namespace WALTZ::allhalo {

template <bool Inverse, class T, class Emit>
inline void launch_xy(const Read<T>& source, const dim3& n, const Emit& emit, hipStream_t stream) {
    const unsigned tiles_x = (n.x + 55) / 56;
    const unsigned tiles_y = (n.y + 7) / 8;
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

template <class T, class Emit>
inline void dwt_xy(const Read<T>& source, const dim3& n, const Emit& emit, hipStream_t stream) {
    launch_xy<false>(source, n, emit, stream);
}

template <class T, class Emit>
inline void idwt_xy(const Read<T>& source, const dim3& n, const Emit& emit, hipStream_t stream) {
    launch_xy<true>(source, n, emit, stream);
}

// Split Z and XY passes exchanging intermediate volumes without LDS.
namespace split_wave {
using namespace warp97;

template <bool Inverse>
__device__ __forceinline__ int sample_index(int p, int n) {
    const int positive = p < 0 ? -p : p;
    const int reflected = positive < n ? positive : 2 * n - 2 - positive;
    if constexpr (Inverse) return (reflected >> 1) + ((p & 1) ? (n + 1) / 2 : 0);
    return reflected;
}

template <class T, bool Inverse, class Emit>
__global__ void depth(const T* __restrict__ input, dim3 n, Emit dst, int steps) {
    constexpr int tilez = (std::is_same_v<T, float> ? 8 : 4) * (Inverse ? 2 : 1);
    constexpr int z_pairs = tilez / 2 + 4;
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stridez = n.x * n.y;
    if (column >= stridez) return;

    const unsigned x = column % n.x;
    const unsigned y = column / n.x;
    T prev_even[4], prev_odd[4];

#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        const int halo_z = (int(blockIdx.y) * steps + step) * tilez - 4;
        if (halo_z + 4 >= int(n.z)) break;
        T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
        for (int j = 0; j < z_pairs; ++j) {
            if (j < 4 && step) {
                even_z[j] = prev_even[j];
                odd_z[j] = prev_odd[j];
            } else {
                const unsigned even_off = sample_index<Inverse>(halo_z + 2 * j, n.z) * stridez + column;
                const unsigned odd_off = sample_index<Inverse>(halo_z + 2 * j + 1, n.z) * stridez + column;
                even_z[j] = input[even_off];
                odd_z[j] = input[odd_off];
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            prev_even[j] = even_z[z_pairs - 4 + j];
            prev_odd[j] = odd_z[z_pairs - 4 + j];
        }
        if constexpr (Inverse)
            warp97::lift_inverse(even_z, odd_z);
        else
            warp97::analysis_z(even_z, odd_z);
#pragma unroll
        for (int j = 2; j < z_pairs - 2; ++j) {
            const unsigned z = halo_z + 2 * j;
            if constexpr (Inverse) {
                if (z < n.z) dst(even_z[j], z * stridez + column);
                if (z + 1 < n.z) dst(odd_z[j], (z + 1) * stridez + column);
            } else {
                const unsigned low_z = z / 2;
                const unsigned high_z = low_z + (n.z + 1) / 2;
                if (z < n.z) dst(even_z[j], low_z * stridez + column, x, y, low_z);
                if (z + 1 < n.z) dst(odd_z[j], high_z * stridez + column, x, y, high_z);
            }
        }
    }
}

template <int W, bool Up, class T>
__device__ __forceinline__ T shift(T x) {
    if constexpr (std::is_same_v<T, float>) {
        const unsigned r = __builtin_amdgcn_mov_dpp(__float_as_uint(x), Up ? 0x138 : 0x130, 15, 15, false);
        return (threadIdx.x & (W - 1)) == (Up ? 0 : W - 1) ? x : __uint_as_float(r);
    } else if constexpr (Up) {
        return __shfl_up(x, 1, W);
    } else {
        return __shfl_down(x, 1, W);
    }
}

template <int W, bool Inverse, int M, class T>
__device__ __forceinline__ void horizontal(T (&samples)[2 * M]) {
    if constexpr (Inverse) {
#pragma unroll
        for (int j = 0; j < M; ++j) {
            samples[2 * j] *= CDF97::inv_scale<T>;
            samples[2 * j + 1] *= -CDF97::scale<T>;
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const T coeff = Inverse ? (k == 0   ? -CDF97::delta<T>
                                   : k == 1 ? -CDF97::gamma<T>
                                   : k == 2 ? -CDF97::beta<T>
                                            : -CDF97::alpha<T>)
                                : (k == 0   ? CDF97::alpha<T>
                                   : k == 1 ? CDF97::beta<T>
                                   : k == 2 ? CDF97::gamma<T>
                                            : CDF97::delta<T>);
        if (((k & 1) == 0) == Inverse) {
            const T prev = shift<W, true>(samples[2 * M - 1]);
#pragma unroll
            for (int j = 0; j < M; ++j) {
                samples[2 * j] = madd(coeff, samples[2 * j + 1] + (j ? samples[2 * j - 1] : prev),
                                      samples[2 * j]);
            }
        } else {
            const T next = shift<W, false>(samples[0]);
#pragma unroll
            for (int j = 0; j < M; ++j) {
                samples[2 * j + 1] = madd(coeff, samples[2 * j] + (j + 1 < M ? samples[2 * j + 2] : next),
                                          samples[2 * j + 1]);
            }
        }
    }
    if constexpr (!Inverse) {
#pragma unroll
        for (int j = 0; j < M; ++j) {
            samples[2 * j] *= CDF97::scale<T>;
            samples[2 * j + 1] *= -CDF97::inv_scale<T>;
        }
    }
}

template <class T, bool Inverse, class Emit>
__global__ void strip(const T* __restrict__ in, dim3 n, Emit emit) {
    constexpr int wave_width = 64;
    constexpr int pairs_per_lane = 1;
    constexpr int tilex = 2 * pairs_per_lane * wave_width - 8;
    const unsigned lane = threadIdx.x % wave_width;
    const int x = int(blockIdx.x) * tilex + int(lane) * 2 * pairs_per_lane - 4;
    const int halo_y = int(blockIdx.y) * 8 - 4;
    const unsigned z = blockIdx.z * (blockDim.x / wave_width) + threadIdx.x / wave_width;
    if (z >= n.z) return;

    const unsigned z_offset = z * n.x * n.y;
    T even_y[2 * pairs_per_lane][8], odd_y[2 * pairs_per_lane][8];
    unsigned x_indices[2 * pairs_per_lane];
#pragma unroll
    for (int k = 0; k < 2 * pairs_per_lane; ++k)
        x_indices[k] = sample_index<Inverse>(x + k, n.x);

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        T ev[2 * pairs_per_lane], od[2 * pairs_per_lane];
        const T* even_row = in + z_offset + sample_index<Inverse>(halo_y + 2 * j, n.y) * n.x;
        const T* odd_row = in + z_offset + sample_index<Inverse>(halo_y + 2 * j + 1, n.y) * n.x;
#pragma unroll
        for (int k = 0; k < 2 * pairs_per_lane; ++k) {
            ev[k] = (j == 0 && Inverse) ? T(0) : even_row[x_indices[k]];
            od[k] = odd_row[x_indices[k]];
        }
        if constexpr (Inverse) {
            if (j) horizontal<wave_width, true, pairs_per_lane>(ev);
            horizontal<wave_width, true, pairs_per_lane>(od);
        }
#pragma unroll
        for (int k = 0; k < 2 * pairs_per_lane; ++k) {
            even_y[k][j] = ev[k];
            odd_y[k][j] = od[k];
        }
    }

#pragma unroll
    for (int k = 0; k < 2 * pairs_per_lane; ++k) {
        if constexpr (Inverse)
            warp97::lift_inverse(even_y[k], odd_y[k]);
        else
            lift_forward(even_y[k], odd_y[k]);
    }

#pragma unroll
    for (int j = 2; j < 6; ++j) {
        const unsigned y = halo_y + 2 * j;
        if constexpr (Inverse) {
            if (lane >= 2 / pairs_per_lane && lane < wave_width - 2 / pairs_per_lane && y < n.y) {
#pragma unroll
                for (int k = 0; k < 2 * pairs_per_lane; ++k) {
                    if (unsigned(x + k) < n.x) {
                        const unsigned output_offset = z_offset + y * n.x + x + k;
                        emit(even_y[k][j], output_offset);
                        if (y + 1 < n.y) emit(odd_y[k][j], output_offset + n.x);
                    }
                }
            }
        } else {
            T ev[2 * pairs_per_lane], od[2 * pairs_per_lane];
#pragma unroll
            for (int k = 0; k < 2 * pairs_per_lane; ++k) {
                ev[k] = even_y[k][j] * CDF97::scale<T>;
                od[k] = odd_y[k][j] * (-CDF97::inv_scale<T>);
            }
            horizontal<wave_width, false, pairs_per_lane>(ev);
            horizontal<wave_width, false, pairs_per_lane>(od);
            if (lane >= 2 / pairs_per_lane && lane < wave_width - 2 / pairs_per_lane && y < n.y) {
                const unsigned low_y_offset = z_offset + (y / 2) * n.x;
                const unsigned high_y_offset = low_y_offset + ((n.y + 1) / 2) * n.x;
#pragma unroll
                for (int k = 0; k < 2 * pairs_per_lane; ++k) {
                    if (unsigned(x + k) < n.x) {
                        const unsigned band_x = (x + k) / 2 + ((k & 1) ? (n.x + 1) / 2 : 0);
                        emit(ev[k], low_y_offset + band_x);
                        if (y + 1 < n.y) emit(od[k], high_y_offset + band_x);
                    }
                }
            }
        }
    }
}

template <class T>
inline bool valid(const dim3& n, const T* src, T* tmp) {
    return n.x >= 128 && n.y >= 16 && n.z >= 64 && n.y <= 8 * 65535 && n.z <= 4 * 65535 && src != tmp && tmp;
}

template <class T, bool Inverse, class Emit>
inline void split(const T* src, T* scratch, const dim3& n, const Emit& out, hipStream_t stream, int steps) {
    constexpr int tilez = (std::is_same_v<T, float> ? 8 : 4) * (Inverse ? 2 : 1);
    constexpr int threads = 128;
    const dim3 z_grid((n.x * n.y + threads - 1) / threads, (n.z + steps * tilez - 1) / (steps * tilez));
    const dim3 xy_grid((n.x + 119) / 120, (n.y + 7) / 8, (n.z + 3) / 4);
    if constexpr (Inverse) {
        depth<T, true><<<z_grid, threads, 0, stream>>>(src, n, Store<T>{scratch}, steps);
        strip<T, true><<<xy_grid, 256, 0, stream>>>(scratch, n, out);
    } else {
        strip<T, false><<<xy_grid, 256, 0, stream>>>(src, n, Store<T>{scratch});
        depth<T, false><<<z_grid, threads, 0, stream>>>(scratch, n, out, steps);
    }
}

} // namespace split_wave

template <class T, class Emit>
inline void idwt_halo(const T* src, const dim3& n, const Emit& emit, hipStream_t stream) {
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    constexpr unsigned shared_bytes = Z * 16 * 64 * sizeof(T);
    const dim3 grid((n.x + 55) / 56, (n.y + 7) / 8, (n.z + Z - 1) / Z);
    if (n.x >= 64 && n.y >= 64 && n.z >= 64) {
        halo3d::inverse<Z, T, Emit, true>
            <<<grid, WALTZ_DCU_TUNED ? 512 : 256, shared_bytes, stream>>>(src, n.x, n.y, n.z, emit);
        return;
    }
    halo3d::inverse<Z, T, Emit>
        <<<grid, WALTZ_DCU_TUNED ? 512 : 256, shared_bytes, stream>>>(src, n.x, n.y, n.z, emit);
}

template <class T, class Emit>
inline void idwt_xyz(const Read<T>& src, const dim3& n, const Emit& emit, hipStream_t stream) {
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    constexpr unsigned shared_bytes = Z * 16 * 64 * sizeof(T);
    const dim3 grid((n.x + 55) / 56, (n.y + 7) / 8, (n.z + Z - 1) / Z);
    if (n.x >= 64 && n.y >= 64 && n.z >= 64) {
        inverse_xyz<Z, T, Emit, true><<<grid, WALTZ_DCU_TUNED ? 512 : 256, shared_bytes, stream>>>(src, n, emit);
        return;
    }
    inverse_xyz<Z, T, Emit><<<grid, WALTZ_DCU_TUNED ? 512 : 256, shared_bytes, stream>>>(src, n, emit);
}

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
            <<<dim3((active.x * active.y + threads - 1) / threads, (active.z + step - 1) / step),
               threads, 0, stream>>>(Read<T>{input, nullptr, full, dim3(0, 0, 0)}, active,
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
        const bool native = std::is_same_v<T, float> && full.y >= 128 && !(full.x % 4);
        if (!native && split_wave::valid(full, fine, stage)) {
            if constexpr (Layout == CoefficientLayout::Compression) {
                constexpr int steps = std::is_same_v<T, float> ? 2 : 4;
                split_wave::split<T, true>(fine, stage, full, final, stream, steps);
                return;
            } else if constexpr (std::is_same_v<T, float>) {
                if (full.y >= 64 && full.z <= 65535 * 8) {
                    halo3d::slide_i<16><<<dim3((full.x + 55) / 56, (full.y + 23) / 24, (full.z + 15) / 16),
                                          512, 65536, stream>>>(fine, full.x, full.y, full.z, final, 3);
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
            wave64::inverse_xy_pairs<<<dim3((full.x + 119u) / 120u, (full.y + 7u) / 8u, (full.z + 3u) / 4u),
                                       256, 0, stream>>>(stage, full, final);
            return;
        }
    }
    idwt_halo(fine, full, final, stream);
}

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
        dwt_xy(Read<T>{input, nullptr, full, dim3(0, 0, 0)}, active,
               Quant<T, Regular>{next, full, active, false, level + 1 == levels}, stream);
        input = next;
        active = shrink(active, 2);
    }
}

template <CoefficientLayout Layout, class T, class Final>
void idwt2d(T* coefficients, T* data, T* scratch, const dim3& full, int levels,
            const Final& final, gpu::Stream stream,
            const uint32_t* active_blocks, uint32_t block_z) {
    (void)active_blocks;
    (void)block_z;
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
        idwt_xy(read, sizes[level], Store<T>{dst}, stream);
        read.low = dst;
        read.low_dims = sizes[level];
    }
    idwt_xy(read, full, final, stream);
}

template <class T, bool Regular>
void dwt3d(const T* input, T* data, T* scratch, T* coefficients, const dim3& full,
           int lxy, int lz, bool dyadic, gpu::Stream stream) {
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
                const Quant<T, Regular, true> fine{data, full, active, true, false};
                const int steps = (std::is_same_v<T, float> && !(active.x % 4)) ? 4 : 3;
                if (split_wave::valid(active, input, scratch))
                    split_wave::split<T, false>(input, scratch, active, fine, stream, steps);
                else
                    halo3d::forward<Z><<<grid, 256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(
                        input, active.x, active.y, active.z, fine);
            } else if (level == 0) {
                halo3d::forward<Z><<<grid, 256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(
                    input, active.x, active.y, active.z, emit);
            } else {
                forward_xyz<Z><<<grid, 256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(
                    Read<T>{input, nullptr, full, dim3(0, 0, 0)}, active, emit);
            }
            input = next;
            active = shrink(active, 3);
        }
        return;
    }

    dim3 active = full;
    for (int level = 0; level < lxy; ++level) {
        T* next = (level & 1) ? data : scratch;
        dwt_xy(Read<T>{input, nullptr, full, dim3(0, 0, 0)}, active,
               Quant<T, Regular>{next, full, active, false, level + 1 == lxy}, stream);
        input = next;
        active = shrink(active, 2);
    }
}

template <CoefficientLayout Layout, class T, class Final>
void idwt3d(T* coefficients, T* data, T* scratch, const dim3& full, int lxy, int lz, bool dyadic,
            const Final& final, gpu::Stream stream,
            const uint32_t* active_blocks, uint32_t block_z) {
    (void)active_blocks;
    (void)block_z;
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
        T* fine = (Layout == CoefficientLayout::Compression && lxy > 1) ? data : coefficients;
        const T* coarse = Layout == CoefficientLayout::Compression ? coefficients : data;
        if constexpr (Layout == CoefficientLayout::Contiguous) {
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
        T* dst = lz ? ((level & 1) ? scratch : data) : ((level & 1) ? data : scratch);
        const dim3 n = sizes[level];
        if (level == 0 && !lz)
            idwt_xy(read, n, final, stream);
        else
            idwt_xy(read, n, Store<T>{dst}, stream);
        previous = dst;
    }
    if (lz)
        idwt_z(lxy ? data : coefficients, lxy ? coefficients : data, scratch, full, lz, final, stream);
}

template void dwt2d<float, true>(const float*, float*, float*, const dim3&, int, gpu::Stream);
template void dwt3d<float, true>(const float*, float*, float*, float*, const dim3&, int, int, bool, gpu::Stream);
template void dwt2d<float, false>(const float*, float*, float*, const dim3&, int, gpu::Stream);
template void dwt3d<float, false>(const float*, float*, float*, float*, const dim3&, int, int, bool, gpu::Stream);
template void idwt2d<CoefficientLayout::Compression>(
    float*, float*, float*, const dim3&, int, const native_repairs::Emit<float>&, gpu::Stream,
    const uint32_t*, uint32_t);
template void idwt3d<CoefficientLayout::Compression>(
    float*, float*, float*, const dim3&, int, int, bool, const native_repairs::Emit<float>&, gpu::Stream,
    const uint32_t*, uint32_t);
template void idwt2d<CoefficientLayout::Decode>(
    float*, float*, float*, const dim3&, int, const Store<float>&, gpu::Stream, const uint32_t*, uint32_t);
template void idwt3d<CoefficientLayout::Decode>(
    float*, float*, float*, const dim3&, int, int, bool, const Store<float>&, gpu::Stream,
    const uint32_t*, uint32_t);

template void dwt2d<double, true>(const double*, double*, double*, const dim3&, int, gpu::Stream);
template void dwt3d<double, true>(const double*, double*, double*, double*, const dim3&, int, int, bool, gpu::Stream);
template void dwt2d<double, false>(const double*, double*, double*, const dim3&, int, gpu::Stream);
template void dwt3d<double, false>(const double*, double*, double*, double*, const dim3&, int, int, bool, gpu::Stream);
template void idwt2d<CoefficientLayout::Compression>(
    double*, double*, double*, const dim3&, int, const native_repairs::Emit<double>&, gpu::Stream,
    const uint32_t*, uint32_t);
template void idwt3d<CoefficientLayout::Compression>(
    double*, double*, double*, const dim3&, int, int, bool, const native_repairs::Emit<double>&, gpu::Stream,
    const uint32_t*, uint32_t);
template void idwt2d<CoefficientLayout::Decode>(
    double*, double*, double*, const dim3&, int, const Store<double>&, gpu::Stream, const uint32_t*, uint32_t);
template void idwt3d<CoefficientLayout::Decode>(
    double*, double*, double*, const dim3&, int, int, bool, const Store<double>&, gpu::Stream,
    const uint32_t*, uint32_t);

#ifdef WALTZ_BUILD_TESTS
template void idwt2d<CoefficientLayout::Contiguous>(
    float*, float*, float*, const dim3&, int, const Store<float>&, gpu::Stream, const uint32_t*, uint32_t);
template void idwt3d<CoefficientLayout::Contiguous>(
    float*, float*, float*, const dim3&, int, int, bool, const Store<float>&, gpu::Stream,
    const uint32_t*, uint32_t);
template void idwt2d<CoefficientLayout::Contiguous>(
    double*, double*, double*, const dim3&, int, const Store<double>&, gpu::Stream, const uint32_t*, uint32_t);
template void idwt3d<CoefficientLayout::Contiguous>(
    double*, double*, double*, const dim3&, int, int, bool, const Store<double>&, gpu::Stream,
    const uint32_t*, uint32_t);
#endif

} // namespace WALTZ::allhalo
