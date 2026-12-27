#include "transform.cuh"
#include "quantize.cuh"
#include "pwe.cuh"
#include <type_traits>

// CUDA slides the forward window in Z and reuses inverse work across Y.

namespace halo3d {

template <int tilez, class T, class Emit>
__global__ void __launch_bounds__(448, 2) slide_f(const T* __restrict__ src, int nx, int ny, int nz, Emit emit, int) {
    constexpr int z_steps = 4;
    static_assert(tilez >= 2 && tilez <= 64 && tilez % 2 == 0, "bounded even halo tile required");
    extern __shared__ __align__(16) unsigned char halo_storage[];
    T* z_buffer = reinterpret_cast<T*>(halo_storage);
    constexpr int z_pairs = tilez / 2 + 4;
    constexpr int tile_area = 56 * 8;

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int lane_x = int(blockIdx.x) * 56 + 2 * lane - 4;
    const int halo_y = int(blockIdx.y) * 8 - 4;
    const int first_halo_z = int(blockIdx.z) * tilez * z_steps - 4;
    const int x0 = mirror(lane_x, nx);
    const int x1 = mirror(lane_x + 1, nx);
    const size_t stridez = size_t(nx) * ny;

    __shared__ size_t y_offsets[16];
    __shared__ size_t z_offsets[4 * tilez + 8];
    if (threadIdx.x < 16)
        y_offsets[threadIdx.x] = size_t(mirror(halo_y + int(threadIdx.x), ny)) * nx;
    if (threadIdx.x < z_steps * tilez + 8)
        z_offsets[threadIdx.x] = size_t(mirror(first_halo_z + int(threadIdx.x), nz)) * stridez;
    __syncthreads();

    const int halo_x = int(blockIdx.x) * 56 - 4;
#pragma unroll 1
    for (int step = 0; step < z_steps; ++step) {
        const int halo_z = first_halo_z + step * tilez;
        if (halo_z + 4 >= nz) break;
        if (step) __syncthreads();

        const bool can_load_pair = halo_x >= 0 && halo_x + 64 <= nx && !(nx & 1) &&
                                   (reinterpret_cast<std::uintptr_t>(src) % (2 * sizeof(T)) == 0);
        for (int window_z = warp + (step ? 8 : 0); window_z < tilez + 8; window_z += blockDim.x / 32) {
            const size_t z_offset = z_offsets[step * tilez + window_z];
            T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
            if (can_load_pair) {
                using Pair = std::conditional_t<std::is_same_v<T, float>, float2, double2>;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const Pair even_pair = *reinterpret_cast<const Pair*>(src + z_offset + y_offsets[2 * j] + lane_x);
                    const Pair odd_pair = *reinterpret_cast<const Pair*>(src + z_offset + y_offsets[2 * j + 1] + lane_x);
                    even_y0[j] = even_pair.x;
                    even_y1[j] = even_pair.y;
                    odd_y0[j] = odd_pair.x;
                    odd_y1[j] = odd_pair.y;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const size_t even_offset = z_offset + y_offsets[2 * j];
                    const size_t odd_offset = z_offset + y_offsets[2 * j + 1];
                    even_y0[j] = src[even_offset + x0];
                    even_y1[j] = src[even_offset + x1];
                    odd_y0[j] = src[odd_offset + x0];
                    odd_y1[j] = src[odd_offset + x1];
                }
            }
            lift_forward(even_y0, odd_y0);
            lift_forward(even_y1, odd_y1);
#pragma unroll
            for (int j = 2; j < 6; ++j) {
                T ll = even_y0[j] * CDF97::scale<T>;
                T hl = even_y1[j] * CDF97::scale<T>;
                T lh = odd_y0[j] * (-CDF97::inv_scale<T>);
                T hh = odd_y1[j] * (-CDF97::inv_scale<T>);
                analysis_x(ll, hl);
                analysis_x(lh, hh);
                if (lane >= 2 && lane < 30) {
                    const int ring_z = (unsigned(step) * tilez + window_z) % (tilez + 8);
                    const int tile_offset = ring_z * tile_area + (j - 2) * 56 + lane - 2;
                    z_buffer[tile_offset] = ll;
                    z_buffer[tile_offset + 28] = hl;
                    z_buffer[tile_offset + 4 * 56] = lh;
                    z_buffer[tile_offset + 4 * 56 + 28] = hh;
                }
            }
        }
        __syncthreads();

        for (int column = threadIdx.x; column < tile_area; column += blockDim.x) {
            const int local_y = column / 56;
            const int local_x = column % 56;
            const int global_x = int(blockIdx.x) * 56 + 2 * (local_x % 28) + (local_x / 28);
            const int global_y = int(blockIdx.y) * 8 + 2 * (local_y % 4) + (local_y / 4);
            if (global_x < nx && global_y < ny) {
                const int band_x = global_x / 2 + (global_x % 2 ? (nx + 1) / 2 : 0);
                const int band_y = global_y / 2 + (global_y % 2 ? (ny + 1) / 2 : 0);
                const size_t band_offset = size_t(band_y) * nx + band_x;
                T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
                for (int j = 0; j < z_pairs; ++j) {
                    even_z[j] = z_buffer[((unsigned(step) * tilez + 2 * j) % (tilez + 8)) * tile_area + column];
                    odd_z[j] = z_buffer[((unsigned(step) * tilez + 2 * j + 1) % (tilez + 8)) * tile_area + column];
                }
                warp97::analysis_z(even_z, odd_z);
#pragma unroll
                for (int j = 2; j < z_pairs - 2; ++j) {
                    const int z = halo_z + 2 * j;
                    if (z < nz)
                        emit(even_z[j], size_t(z / 2) * stridez + band_offset, band_x, band_y, z / 2);
                    if (z + 1 < nz)
                        emit(odd_z[j], size_t((nz + 1) / 2 + z / 2) * stridez + band_offset,
                             band_x, band_y, (nz + 1) / 2 + z / 2);
                }
            }
        }
    }
}

// Each column carries four lifting values across the next eight-row boundary.
template <class T>
__device__ __forceinline__ void advance_y(T (&state)[4], T low, T high, T& even, T& odd) {
    auto& [high_state, delta_state, gamma_state, beta_state] = state;
    const T next_high = high * (-CDF97::scale<T>);
    const T next_delta = madd(-CDF97::delta<T>, high_state + next_high, low * CDF97::inv_scale<T>);
    const T next_gamma = madd(-CDF97::gamma<T>, delta_state + next_delta, high_state);
    const T next_beta = madd(-CDF97::beta<T>, gamma_state + next_gamma, delta_state);
    even = beta_state;
    odd = madd(-CDF97::alpha<T>, beta_state + next_beta, gamma_state);
    high_state = next_high;
    delta_state = next_delta;
    gamma_state = next_gamma;
    beta_state = next_beta;
}

// One warp per output Z: stage 8 fresh rows, synthesize X, and advance both interleaved Y columns.
template <int Z, int R, class T, class Emit>
__global__ void __launch_bounds__(32 * Z, 2) bridge(const T* __restrict__ src, int nx, int ny, int nz, Emit emit) {
    constexpr int z_pairs = Z / 2 + 4;
    constexpr int row_width = 64;
    constexpr int slice_size = 8 * row_width;
    __shared__ T z_output[slice_size * Z];
    __shared__ unsigned y_offsets[8 * (R + 1)];
    __shared__ unsigned z_offsets[Z + 8];

    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid & 31;
    const int halo_x = blockIdx.x * 56 - 4;
    const int halo_y = blockIdx.y * 8 * R - 4;
    const int halo_z = blockIdx.z * Z - 4;
    const unsigned stridez = unsigned(nx) * ny;

    if (tid < 8 * (R + 1)) y_offsets[tid] = unsigned(inverse_coeff<true>(halo_y + tid, ny)) * nx;
    if (tid < Z + 8) z_offsets[tid] = unsigned(inverse_coeff<true>(halo_z + tid, nz)) * stridez;
    const int input_x = inverse_coeff<true>(halo_x + 2 * lane + ((tid >> 5) & 1), nx);
    const int output_x = halo_x + lane * 2;
    const int output_z = halo_z + 4 + warp;
    T state_x0[4]{}, state_x1[4]{};

#pragma unroll 1
    for (int step = 0; step <= R; ++step) {
        if (step > 1 && halo_y + 8 * step - 4 >= ny) break;
        __syncthreads();

#pragma unroll
        for (int s = tid; s < slice_size; s += 32 * Z) {
            const unsigned xy_at = y_offsets[step * 8 + (s >> 6)] + input_x;
            T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
            for (int j = 0; j < z_pairs; ++j) {
                even_z[j] = src[z_offsets[2 * j] + xy_at];
                odd_z[j] = src[z_offsets[2 * j + 1] + xy_at];
            }
            warp97::lift_inverse(even_z, odd_z);
#pragma unroll
            for (int j = 2; j < z_pairs - 2; ++j) {
                z_output[(2 * j - 4) * slice_size + s] = even_z[j];
                z_output[(2 * j - 3) * slice_size + s] = odd_z[j];
            }
        }
        __syncthreads();

        if (warp < Z && output_z < nz) {
#pragma unroll 2
            for (int j = 0; j < 4; ++j) {
                const int off = warp * slice_size + 2 * j * row_width + lane;
                T low_y0 = z_output[off];
                T low_y1 = z_output[off + 32];
                T high_y0 = z_output[off + row_width];
                T high_y1 = z_output[off + row_width + 32];
                synthesis_x(low_y0, low_y1);
                synthesis_x(high_y0, high_y1);

                T even_y0, odd_y0, even_y1, odd_y1;
                advance_y(state_x0, low_y0, high_y0, even_y0, odd_y0);
                advance_y(state_x1, low_y1, high_y1, even_y1, odd_y1);
                const int y = halo_y + 8 * step - 4 + 2 * j;
                if (step && lane >= 2 && lane < 30 && output_x < nx) {
                    const unsigned pos = unsigned(output_z) * stridez + unsigned(y) * nx + output_x;
                    if (y < ny) {
                        emit(even_y0, pos);
                        if (output_x + 1 < nx) emit(even_y1, pos + 1);
                    }
                    if (y + 1 < ny) {
                        emit(odd_y0, pos + nx);
                        if (output_x + 1 < nx) emit(odd_y1, pos + nx + 1);
                    }
                }
            }
        }
    }
}

} // namespace halo3d

namespace WALTZ::sparse {

template <class T>
__device__ __forceinline__ void synth_low(T& even, T& odd) {
    using namespace warp97;
    even *= CDF97::inv_scale<T>;
    even = madd(-CDF97::delta<T>, -T(0), even);
    odd = madd(-CDF97::gamma<T>, even + __shfl_down_sync(0xffffffff, even, 1), -T(0));
    even = madd(-CDF97::beta<T>, odd + __shfl_up_sync(0xffffffff, odd, 1), even);
    odd = madd(-CDF97::alpha<T>, even + __shfl_down_sync(0xffffffff, even, 1), odd);
}

// Bound the reflected physical coordinates of all even or all odd samples within a subband.
__device__ __forceinline__ int2 subband_range(int start, int core, int n, int high) {
    const int halo_lo = start - 4;
    const int halo_hi = start + core + 3;
    const int lo = max(0, min(halo_lo, 2 * (n - 1) - halo_hi));
    const int hi = min(n - 1, max(-halo_lo, halo_hi));
    const int base = high ? (n + 1) / 2 : 0;
    return {(lo / 2) + base, min(hi / 2 + base, high ? n - 1 : (n - 1) / 2)};
}

template <bool Xyz>
__device__ __forceinline__ uint32_t active_subbands(
    const uint32_t* active_blocks, int nx, int ny, int block_depth,
    int x, int y, int z, int rows, int depth, int nz) {
    const int blocks_x = (nx + 15) / 16;
    const int blocks_y = (ny + 15) / 16;
    const int lane = threadIdx.x % 32;
    const int subband = lane & (Xyz ? 7 : 3);
    const int probe = lane / (Xyz ? 8 : 4);
    const int2 ix = subband_range(x, 56, nx, subband & 1);
    const int2 iy = subband_range(y, rows, ny, subband & 2);
    const int2 iz = Xyz ? subband_range(z, depth, nz, subband & 4) : make_int2(z, z);
    const int z0 = iz.x / block_depth;
    const int z1 = iz.y / block_depth;
    const int x0 = ix.x >> 4;
    const int x1 = ix.y >> 4;
    const int y0 = iy.x >> 4;
    const int y1 = iy.y >> 4;

    uint32_t active = 0;
    if constexpr (!Xyz) {
        const int bx = x0 + (probe & 3);
        const int by = y0 + (probe >> 2);
        if (x1 - x0 >= 4 || y1 - y0 >= 2)
            active = 1;
        else if (bx <= x1 && by <= y1)
            active = active_blocks[bx + blocks_x * (by + blocks_y * z0)];
    } else {
        for (int by = y0; by <= y1; ++by)
            for (int bz = z0; bz <= z1; ++bz)
                for (int bx = x0 + probe; bx <= x1; bx += 4)
                    active |= active_blocks[bx + blocks_x * (by + blocks_y * bz)];
    }

    uint32_t bits = __ballot_sync(0xffffffffu, active != 0);
    bits |= bits >> 16;
    bits |= bits >> 8;
    if constexpr (!Xyz) bits |= bits >> 4;
    return (bits & (Xyz ? 255u : 15u)) | 1u;
}

} // namespace WALTZ::sparse

namespace halo3d {

template <int Z, class T, class Emit, bool SingleFold = false>
__global__ void __launch_bounds__(512, 2) skip_i(
    const T* __restrict__ src, int nx, int ny, int nz, Emit emit, int count,
    const uint32_t* __restrict__ active_blocks, int block_depth) {
    static_assert(Z >= 2 && Z <= 64 && Z % 2 == 0, "bounded even halo tile required");
    extern __shared__ __align__(16) unsigned char halo_storage[];
    T* shared_mem = reinterpret_cast<T*>(halo_storage);
    constexpr int z_pairs = Z / 2 + 4;
    constexpr int ring_stride = 64 * 15;

    const int halo_x = int(blockIdx.x) * 56 - 4;
    const int first_halo_y = int(blockIdx.y) * 8 * count - 4;
    const int halo_z = int(blockIdx.z) * Z - 4;
    const size_t stridez = size_t(nx) * ny;

    auto* y_offsets = reinterpret_cast<unsigned*>(shared_mem + Z * ring_stride);
    auto* z_offsets = y_offsets + 4 * 8 + 8;
    auto* band_flags = y_offsets + 96;
    if (threadIdx.x < 32) {
        const uint32_t flags = WALTZ::sparse::active_subbands<true>(
            active_blocks, nx, ny, block_depth, halo_x + 4, first_halo_y + 4, halo_z + 4, 8 * count, Z, nz);
        if (threadIdx.x == 0) *band_flags = flags;
    }
    if (threadIdx.x < 8 * count + 8)
        y_offsets[threadIdx.x] = unsigned(inverse_coeff<true>(first_halo_y + threadIdx.x, ny)) * nx;
    if (threadIdx.x < Z + 8)
        z_offsets[threadIdx.x] = unsigned(inverse_coeff<true>(halo_z + threadIdx.x, nz)) * stridez;
    __syncthreads();

#pragma unroll 1
    for (int step = 0; step < count; ++step) {
        const int halo_y = first_halo_y + 8 * step;
        const unsigned flags = *band_flags;
        if (halo_y + 4 >= ny) break;
        if (step) __syncthreads();

        for (int col = threadIdx.x + (step ? 512 : 64); col < 1024; col += blockDim.x) {
            const int x = inverse_coeff<true>(halo_x + 2 * (col % 32) + (col % 64) / 32, nx);
            const unsigned xy_at = y_offsets[8 * step + col / 64] + x;
            const int ring_col = ((8 * step + col / 64 - 1) % 15) * 64 + col % 64;
            const unsigned mask = (flags >> ((col % 64) / 32 + 2 * ((col / 64) & 1))) & 17u;
            if (mask) {
                T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
                for (int j = 0; j < z_pairs; ++j) {
                    even_z[j] = (mask & 1u) ? src[z_offsets[2 * j] + xy_at] : T(0);
                    odd_z[j] = (mask & 16u) ? src[z_offsets[2 * j + 1] + xy_at] : T(0);
                }
                warp97::lift_inverse(even_z, odd_z);
#pragma unroll
                for (int j = 2; j < z_pairs - 2; ++j) {
                    shared_mem[(2 * j - 4) * ring_stride + ring_col] = even_z[j];
                    shared_mem[(2 * j - 3) * ring_stride + ring_col] = odd_z[j];
                }
            }
        }
        __syncthreads();

        const int lane = threadIdx.x % 32;
        const int warp = threadIdx.x / 32;
        const int out_x = halo_x + 2 * lane;
        for (int k = warp; k < Z && halo_z + 4 + k < nz; k += blockDim.x / 32) {
            T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
            const unsigned xy_mask = (flags | (flags >> 4)) & 15u;
            if (xy_mask == 1u || xy_mask == 15u) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int even_at = k * ring_stride + ((8 * step + 2 * j + 14) % 15) * 64 + lane;
                    const int odd_at = k * ring_stride + ((8 * step + 2 * j) % 15) * 64 + lane;
                    T low_y0 = j ? shared_mem[even_at] : T(0);
                    T low_y1 = T(0);
                    T high_y0 = T(0);
                    T high_y1 = T(0);
                    if (xy_mask == 15u) {
                        if (j) {
                            low_y1 = shared_mem[even_at + 32];
                            synthesis_x(low_y0, low_y1);
                        }
                        high_y0 = shared_mem[odd_at];
                        high_y1 = shared_mem[odd_at + 32];
                        synthesis_x(high_y0, high_y1);
                    } else if (j) {
                        WALTZ::sparse::synth_low(low_y0, low_y1);
                    }
                    even_y0[j] = low_y0;
                    even_y1[j] = low_y1;
                    odd_y0[j] = high_y0;
                    odd_y1[j] = high_y1;
                }
                warp97::lift_inverse(even_y0, odd_y0);
                warp97::lift_inverse(even_y1, odd_y1);
            } else if (xy_mask) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int even_at = k * ring_stride + ((8 * step + 2 * j + 14) % 15) * 64 + lane;
                    const int odd_at = k * ring_stride + ((8 * step + 2 * j) % 15) * 64 + lane;
                    T low_y0 = (xy_mask & 1u) && j ? shared_mem[even_at] : T(0);
                    T low_y1 = (xy_mask & 2u) && j ? shared_mem[even_at + 32] : T(0);
                    T high_y0 = (xy_mask & 4u) ? shared_mem[odd_at] : T(0);
                    T high_y1 = (xy_mask & 8u) ? shared_mem[odd_at + 32] : T(0);
                    if (j && (xy_mask & 3u)) synthesis_x(low_y0, low_y1);
                    if (xy_mask & 12u) synthesis_x(high_y0, high_y1);
                    even_y0[j] = low_y0;
                    even_y1[j] = low_y1;
                    odd_y0[j] = high_y0;
                    odd_y1[j] = high_y1;
                }
                warp97::lift_inverse(even_y0, odd_y0);
                warp97::lift_inverse(even_y1, odd_y1);
            }
#pragma unroll
            for (int j = 2; j < 6; ++j) {
                const int y = halo_y + 2 * j;
                const size_t at = size_t(halo_z + 4 + k) * stridez + size_t(y) * nx + out_x;
                if (lane >= 2 && lane < 30 && out_x < nx) {
                    if (y < ny) {
                        emit(xy_mask ? even_y0[j] : T(0), at);
                        if (out_x + 1 < nx) emit(xy_mask ? even_y1[j] : T(0), at + 1);
                    }
                    if (y + 1 < ny) {
                        emit(xy_mask ? odd_y0[j] : T(0), at + nx);
                        if (out_x + 1 < nx) emit(xy_mask ? odd_y1[j] : T(0), at + nx + 1);
                    }
                }
            }
        }
    }
}

} // namespace halo3d

namespace WALTZ::allhalo {

namespace xy2d {

// Four warps process adjacent 2D FP32 tiles; aligned forward interior tiles load float2 pairs directly.
template <bool Inverse, bool Fast, class Emit>
__device__ __forceinline__ void work(Read<float> src, dim3 active, Emit emit, unsigned tile_x, unsigned tile_y) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned stridey = src.dims.x;
    const int x = tile_x * 56 + 2 * lane - 4;
    const unsigned x0 = Fast ? (Inverse ? x / 2 : x) : plane_sample<64, Inverse>(x, active.x);
    const unsigned x1 = Fast ? (Inverse ? x / 2 + (active.x + 1) / 2 : x + 1) : plane_sample<64, Inverse>(x + 1, active.x);
    const float* base = src.base;
    const float* low = src.low ? src.low : base;
    const int halo_y = tile_y * 8 - 4;
    float even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned even_offset =
            Fast ? (Inverse ? (halo_y / 2 + j) * stridey : (halo_y + 2 * j) * stridey)
                 : plane_sample<16, Inverse>(halo_y + j * 2, active.y) * stridey;
        const unsigned odd_offset =
            Fast ? (Inverse ? (halo_y / 2 + j + (active.y + 1) / 2) * stridey : (halo_y + 2 * j + 1) * stridey)
                 : plane_sample<16, Inverse>(halo_y + j * 2 + 1, active.y) * stridey;
        if constexpr (Inverse) {
            float low_y0 = 0.0f;
            float low_y1 = 0.0f;
            if (j) {
                low_y0 = low[even_offset + x0];
                low_y1 = base[even_offset + x1];
                synthesis_x(low_y0, low_y1);
            }
            even_y0[j] = low_y0;
            even_y1[j] = low_y1;
            float high_y0 = base[odd_offset + x0];
            float high_y1 = base[odd_offset + x1];
            synthesis_x(high_y0, high_y1);
            odd_y0[j] = high_y0;
            odd_y1[j] = high_y1;
        } else {
            const unsigned even_index = even_offset + x0;
            const unsigned odd_index = odd_offset + x0;
            if constexpr (Fast) {
                const float2 even_pair = *reinterpret_cast<const float2*>(base + even_index);
                const float2 odd_pair = *reinterpret_cast<const float2*>(base + odd_index);
                even_y0[j] = even_pair.x;
                even_y1[j] = even_pair.y;
                odd_y0[j] = odd_pair.x;
                odd_y1[j] = odd_pair.y;
            } else {
                even_y0[j] = base[even_index];
                even_y1[j] = base[even_index - x0 + x1];
                odd_y0[j] = base[odd_index];
                odd_y1[j] = base[odd_index - x0 + x1];
            }
        }
    }
    if constexpr (Inverse) {
        warp97::lift_inverse(even_y0, odd_y0);
        warp97::lift_inverse(even_y1, odd_y1);
    } else {
        lift_forward(even_y0, odd_y0);
        lift_forward(even_y1, odd_y1);
    }

#pragma unroll
    for (int j = 2; j < 6; ++j) {
        const unsigned y = halo_y + 2 * j;
        if constexpr (Inverse) {
            if (lane >= 2 && lane < 30 && unsigned(x) < active.x) {
                if (y < active.y) {
                    emit(even_y0[j], y * stridey + x);
                    if (unsigned(x + 1) < active.x) emit(even_y1[j], y * stridey + x + 1);
                }
                if (y + 1 < active.y) {
                    emit(odd_y0[j], (y + 1) * stridey + x);
                    if (unsigned(x + 1) < active.x) emit(odd_y1[j], (y + 1) * stridey + x + 1);
                }
            }
        } else {
            float ll = even_y0[j] * CDF97::scale<float>;
            float hl = even_y1[j] * CDF97::scale<float>;
            float lh = odd_y0[j] * (-CDF97::inv_scale<float>);
            float hh = odd_y1[j] * (-CDF97::inv_scale<float>);
            analysis_x(ll, hl);
            analysis_x(lh, hh);
            if (lane >= 2 && lane < 30 && (Fast || unsigned(x) < active.x)) {
                const unsigned low_x = x / 2;
                const unsigned low_y = y / 2;
                const unsigned high_x = low_x + (active.x + 1) / 2;
                const unsigned high_y = low_y + (active.y + 1) / 2;
                if (Fast || y < active.y) {
                    emit(ll, low_y * stridey + low_x, low_x, low_y, 0);
                    if (Fast || unsigned(x + 1) < active.x) emit(hl, low_y * stridey + high_x, high_x, low_y, 0);
                }
                if (Fast || y + 1 < active.y) {
                    emit(lh, high_y * stridey + low_x, low_x, high_y, 0);
                    if (Fast || unsigned(x + 1) < active.x) emit(hh, high_y * stridey + high_x, high_x, high_y, 0);
                }
            }
        }
    }
}

template <bool Inverse, class Emit>
__global__ void tile(Read<float> src, dim3 active, Emit emit) {
    const unsigned tile_x = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned tile_y = blockIdx.y;
    if (tile_x * 56 >= active.x) return;
    if constexpr (!Inverse) {
        if (tile_x && tile_y && tile_x * 56 + 60 <= active.x && tile_y * 8 + 12 <= active.y && !(src.dims.x & 1)) {
            work<false, true>(src, active, emit, tile_x, tile_y);
            return;
        }
    }
    work<Inverse, false>(src, active, emit, tile_x, tile_y);
}

} // namespace xy2d

template <bool Inverse, class T, class Emit>
inline void launch_xy(const Read<T>& src, const dim3& active, const Emit& emit, cudaStream_t stream) {
    const unsigned tiles_x = (active.x + 55) / 56;
    const unsigned tiles_y = (active.y + 7) / 8;
    if constexpr (std::is_same_v<T, float>) {
        if (active.z == 1 && src.dims.z == 1 && tiles_y <= 65535 &&
            size_t(src.dims.x) * src.dims.y <= 0xffffffffu &&
            src.dims.x < 0x40000000u && !(size_t(src.base) & 7u)) {
            const dim3 grid((tiles_x + 3) / 4, tiles_y);
            xy2d::tile<Inverse><<<grid, 128, 0, stream>>>(src, active, emit);
            return;
        }
    }
    if (active.z == 1 && tiles_y > 65535) {
        xy<T, Inverse, Emit, true><<<tiles_x * tiles_y, 32, 0, stream>>>(src, active, emit);
        return;
    }
    const unsigned warps_per_block = active.z == 1 ? 1 : 4;
    xy<T, Inverse><<<dim3(tiles_x, tiles_y, (active.z + warps_per_block - 1) / warps_per_block),
                      32 * warps_per_block, 0, stream>>>(src, active, emit);
}

template <class T, class Emit>
inline void dwt_xy(const Read<T>& src, const dim3& active, const Emit& emit, cudaStream_t stream) {
    launch_xy<false>(src, active, emit, stream);
}

template <class T, class Emit>
inline void idwt_xy(const Read<T>& src, const dim3& active, const Emit& emit, cudaStream_t stream) {
    launch_xy<true>(src, active, emit, stream);
}

// One thread owns a complete vertical column across two Z levels without inter-thread rounding drift.
template <bool Inverse, int N, class T, class Emit>
__global__ void pairz(const T* base, const T* low, T* band, dim3 active, Emit emit) {
    __shared__ T cache[64][N];
    const unsigned column = blockIdx.x * N + threadIdx.x;
    const unsigned stridez = active.x * active.y;
    if (column >= stridez) return;

    constexpr int tilez = std::is_same_v<T, float> ? 16 : 8;
    constexpr int z_pairs = tilez / 2 + 4;
    const int height = active.z;
    const int mid = (height + 1) >> 1;

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int len = (Inverse != bool(pass)) ? mid : height;
#pragma unroll 1
        for (int start = 0; start < len; start += tilez) {
            T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
            for (int j = 0; j < z_pairs; ++j) {
                const int idx0 = plane_sample<tilez + 4, Inverse>(start - 4 + 2 * j, len);
                const int idx1 = plane_sample<tilez + 4, Inverse>(start - 3 + 2 * j, len);
                if constexpr (Inverse) {
                    even_z[j] = pass ? cache[idx0][threadIdx.x] : low[idx0 * stridez + column];
                    odd_z[j] = base[idx1 * stridez + column];
                } else {
                    even_z[j] = pass ? cache[idx0][threadIdx.x] : base[idx0 * stridez + column];
                    odd_z[j] = pass ? cache[idx1][threadIdx.x] : base[idx1 * stridez + column];
                }
            }
            if constexpr (Inverse)
                warp97::lift_inverse(even_z, odd_z);
            else
                warp97::analysis_z(even_z, odd_z);
#pragma unroll
            for (int j = 2; j < z_pairs - 2; ++j) {
                const int pos = start + 2 * j - 4;
                if constexpr (Inverse) {
                    if (pass) {
                        if (pos < len) emit(even_z[j], pos * stridez + column);
                        if (pos + 1 < len) emit(odd_z[j], (pos + 1) * stridez + column);
                    } else {
                        if (pos < len) cache[pos][threadIdx.x] = even_z[j];
                        if (pos + 1 < len) cache[pos + 1][threadIdx.x] = odd_z[j];
                    }
                } else {
                    const int lo = pos / 2;
                    const int hi = (len + 1) / 2 + lo;
                    if (pos < len) {
                        if (pass)
                            emit(even_z[j], lo * stridez + column, 0, 0, lo);
                        else
                            cache[lo][threadIdx.x] = even_z[j];
                    }
                    if (pos + 1 < len) band[hi * stridez + column] = odd_z[j];
                }
            }
        }
    }
}

template <class T>
inline bool on_chip_pyramid(int lz) {
    constexpr int levels_per_pass = std::is_same_v<T, float> ? 2 : 1;
    return lz > levels_per_pass && lz < CDF97_MAX_LEVELS;
}

inline size_t pyramid_elements(unsigned z) {
    return size_t(32) * ((z + 1) / 2 + (z + 3) / 4);
}

__device__ __forceinline__ int pyramid_mirror(int p, int length) {
    const int u = abs(p);
    return abs(min(u, 2 * (length - 1) - u));
}

template <bool Inverse, class T, class Emit>
__global__ void plane_pyramid(const T* __restrict__ input, dim3 dims, int lz, Emit emit) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto* low = reinterpret_cast<T(*)[32]>(storage);
    constexpr int tilez = std::is_same_v<T, float> ? 16 : 8;
    constexpr int z_pairs = tilez / 2 + 4;

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const unsigned stridez = dims.x * dims.y;
    const unsigned column = blockIdx.x * 32 + lane;
    const int depth = (dims.z + 1) / 2;

    for (int step = 0; step < lz; ++step) {
        const int level = Inverse ? lz - 1 - step : step;
        const int length = (dims.z + (1u << level) - 1) >> level;
        const int parent = (level & 1) ? 0 : depth;
        const int child = depth - parent;
        if (step) __syncthreads();

#pragma unroll 1
        for (int start = tilez * warp; column < stridez && start < length; start += tilez * 2) {
            T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
            for (int j = 0; j < z_pairs; ++j) {
                const int p = start + 2 * j - 4;
                const int z0 = pyramid_mirror(p, length);
                const int z1 = pyramid_mirror(p + 1, length);
                if constexpr (Inverse) {
                    even_z[j] = step ? low[child + z0 / 2][lane] : input[(z0 / 2) * stridez + column];
                    odd_z[j] = input[((length + 1) / 2 + z1 / 2) * stridez + column];
                } else {
                    even_z[j] = step ? low[parent + z0][lane] : input[z0 * stridez + column];
                    odd_z[j] = step ? low[parent + z1][lane] : input[z1 * stridez + column];
                }
            }
            if constexpr (Inverse)
                warp97::lift_inverse(even_z, odd_z);
            else
                warp97::analysis_z(even_z, odd_z);
#pragma unroll
            for (int j = 2; j < z_pairs - 2; ++j) {
                const int z = start + 2 * j - 4;
                if constexpr (Inverse) {
                    if (level == 0) {
                        if (z < length) emit(even_z[j], z * stridez + column);
                        if (z + 1 < length) emit(odd_z[j], (z + 1) * stridez + column);
                    } else {
                        if (z < length) low[parent + z][lane] = even_z[j];
                        if (z + 1 < length) low[parent + z + 1][lane] = odd_z[j];
                    }
                } else {
                    if (z < length) {
                        if (step + 1 == lz)
                            emit(even_z[j], (z / 2) * stridez + column);
                        else
                            low[child + z / 2][lane] = even_z[j];
                    }
                    if (z + 1 < length)
                        emit(odd_z[j], ((length + 1) / 2 + z / 2) * stridez + column);
                }
            }
        }
    }
}

template <class T, class Emit>
inline void idwt_halo(const T* src, const dim3& active, const Emit& emit, cudaStream_t stream) {
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    static thread_local int configured = -1;
    int device = -1;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    if (configured != device) {
        status = cudaFuncSetAttribute(halo3d::inverse<Z, T, Emit>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        if constexpr (std::is_same_v<T, double>) {
            status = cudaFuncSetAttribute(halo3d::inverse<Z, T, Emit, true>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }
        configured = device;
    }
    const dim3 grid((active.x + 55) / 56, (active.y + 7) / 8, (active.z + Z - 1) / Z);
    if constexpr (std::is_same_v<T, double>) {
        if (active.x >= 64 && active.y >= 64 && active.z >= 64) {
            halo3d::inverse<Z, T, Emit, true><<<grid, 256, 65536, stream>>>(src, active.x, active.y, active.z, emit);
            return;
        }
    }
    halo3d::inverse<Z, T, Emit><<<grid, 256, 65536, stream>>>(src, active.x, active.y, active.z, emit);
}

template <class T, class Emit>
inline void idwt_xyz(const Read<T>& src, const dim3& active, const Emit& emit, cudaStream_t stream) {
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    static thread_local int configured = -1;
    int device = -1;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    if (configured != device) {
        status = cudaFuncSetAttribute(inverse_xyz<Z, T, Emit>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        if constexpr (std::is_same_v<T, double>) {
            status = cudaFuncSetAttribute(inverse_xyz<Z, T, Emit, true>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }
        configured = device;
    }
    const dim3 grid((active.x + 55) / 56, (active.y + 7) / 8, (active.z + Z - 1) / Z);
    if constexpr (std::is_same_v<T, double>) {
        if (active.x >= 64 && active.y >= 64 && active.z >= 64) {
            inverse_xyz<Z, T, Emit, true><<<grid, 256, 65536, stream>>>(src, active, emit);
            return;
        }
    }
    inverse_xyz<Z, T, Emit><<<grid, 256, 65536, stream>>>(src, active, emit);
}

// Warp XY fused with column-resident Z pyramid in shared memory, avoiding a global XY-Z round-trip.
template <bool Inverse, class T, class Emit>
__global__ void __launch_bounds__(896, 1) cascade(Read<T> src, dim3 dims, int lz, Emit emit) {
    constexpr int tile_area = 56 * 8;
    constexpr int tilez = std::is_same_v<T, float> ? 16 : 8;
    constexpr int z_pairs = tilez / 2 + 4;
    extern __shared__ __align__(16) unsigned char memory[];
    T* tile = reinterpret_cast<T*>(memory);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int start_x = blockIdx.x * 56;
    const int start_y = blockIdx.y * 8;
    const int x = start_x + lane * 2 - 4;
    const int x0 = plane_sample<64, Inverse>(x, dims.x);
    const int x1 = plane_sample<64, Inverse>(x + 1, dims.x);
    const unsigned stridez = dims.x * dims.y;

    __shared__ unsigned y_offsets[16];
    if (tid < 16) y_offsets[tid] = plane_sample<16, Inverse>(start_y + tid - 4, dims.y) * dims.x;
    __syncthreads();

#pragma unroll 1
    for (int z = tid / 32; z < int(dims.z); z += blockDim.x / 32) {
        const T* base_slice = src.base + stridez * z;
        const T* low_slice = (Inverse && src.low) ? src.low + stridez * z : base_slice;
        T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned even_offset = y_offsets[2 * i];
            const unsigned odd_offset = y_offsets[2 * i + 1];
            even_y0[i] = (Inverse && !i) ? T(0) : low_slice[even_offset + x0];
            even_y1[i] = (Inverse && !i) ? T(0) : base_slice[even_offset + x1];
            odd_y0[i] = base_slice[odd_offset + x0];
            odd_y1[i] = base_slice[odd_offset + x1];
            if constexpr (Inverse) {
                synthesis_x(even_y0[i], even_y1[i]);
                synthesis_x(odd_y0[i], odd_y1[i]);
            }
        }
        int slot = z;
        if constexpr (Inverse) {
            slot = z << lz;
            for (int j = 0; j < lz; ++j) {
                const int low_len = (dims.z + (1u << (j + 1)) - 1) >> (j + 1);
                if (z >= low_len) {
                    slot = (2 * (z - low_len) + 1) << j;
                    break;
                }
            }
            warp97::lift_inverse(even_y0, odd_y0);
            warp97::lift_inverse(even_y1, odd_y1);
        } else {
            lift_forward(even_y0, odd_y0);
            lift_forward(even_y1, odd_y1);
        }
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            if constexpr (Inverse) {
                if (lane >= 2 && lane < 30) {
                    const int idx = slot * tile_area + (2 * j - 4) * 56 + 2 * (lane - 2);
                    tile[idx] = even_y0[j];
                    tile[idx + 1] = even_y1[j];
                    tile[idx + 56] = odd_y0[j];
                    tile[idx + 57] = odd_y1[j];
                }
            } else {
                T low_y0 = even_y0[j] * CDF97::scale<T>;
                T low_y1 = even_y1[j] * CDF97::scale<T>;
                T high_y0 = odd_y0[j] * (-CDF97::inv_scale<T>);
                T high_y1 = odd_y1[j] * (-CDF97::inv_scale<T>);
                analysis_x(low_y0, low_y1);
                analysis_x(high_y0, high_y1);
                if (lane >= 2 && lane < 30) {
                    const int idx = slot * tile_area + (j - 2) * 56 + lane - 2;
                    tile[idx] = low_y0;
                    tile[idx + 28] = low_y1;
                    tile[idx + 224] = high_y0;
                    tile[idx + 252] = high_y1;
                }
            }
        }
    }
    __syncthreads();

    const int col = tid % tile_area;
    const int team = tid / tile_area;
    const int local_x = col % 56;
    const int local_y = col / 56;
    const int global_x = Inverse ? start_x + local_x : start_x + 2 * (local_x % 28) + local_x / 28;
    const int global_y = Inverse ? start_y + local_y : start_y + 2 * (local_y % 4) + local_y / 4;
    const int out_x = Inverse ? global_x : global_x / 2 + (global_x % 2 ? (dims.x + 1) / 2 : 0);
    const int out_y = Inverse ? global_y : global_y / 2 + (global_y % 2 ? (dims.y + 1) / 2 : 0);
    const unsigned column = out_y * dims.x + out_x;
    const int quarter_z = (dims.z + 3) / 4;
    const bool in_bounds = global_x < dims.x && global_y < dims.y;

    auto run_level0 = [&]() {
        const int length = dims.z;
        const int split_z = 2 * quarter_z;
        if (!in_bounds) return;
        const int first = Inverse ? team * tilez : team * split_z;
        const int end = (Inverse || team) ? length : split_z;
#pragma unroll 1
        for (int start = first; start < end; start += Inverse ? 2 * tilez : tilez) {
            T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
            for (int j = 0; j < z_pairs; ++j) {
                const int z = start + 2 * j - 4;
                even_z[j] = tile[col + pyramid_mirror(Inverse ? z : min(z, end + 3), length) * tile_area];
                odd_z[j] = tile[col + pyramid_mirror(Inverse ? z + 1 : min(z + 1, end + 3), length) * tile_area];
            }
            if constexpr (Inverse)
                warp97::lift_inverse(even_z, odd_z);
            else
                warp97::analysis_z(even_z, odd_z);
#pragma unroll
            for (int j = 2; j < z_pairs - 2; ++j) {
                const int z = start + 2 * j - 4;
                if constexpr (Inverse) {
                    if (z < end) emit(even_z[j], z * stridez + column);
                    if (z + 1 < end) emit(odd_z[j], (z + 1) * stridez + column);
                } else {
                    const int high_z = (length + 1) / 2 + z / 2;
                    if (z < end) tile[col + (z / 2 + team * (quarter_z + 4)) * tile_area] = even_z[j];
                    if (z + 1 < end) emit(odd_z[j], high_z * stridez + column, out_x, out_y, high_z);
                }
            }
        }
    };

    if constexpr (!Inverse) {
        run_level0();
        __syncthreads();
    }
    if (in_bounds && !team) {
        for (int step = 0; step < lz - 1; ++step) {
            const int level = Inverse ? lz - step - 1 : step + 1;
            const int length = (dims.z + (1u << level) - 1) >> level;
            const int z_stride = Inverse ? tile_area << level : tile_area;
            T pending[4] = {};
#pragma unroll 1
            for (int start = 0; start < length; start += tilez) {
                T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
                for (int j = 0; j < z_pairs; ++j) {
                    const int z = start + 2 * j - 4;
                    int r0 = pyramid_mirror(z, length);
                    int r1 = pyramid_mirror(z + 1, length);
                    if constexpr (!Inverse) {
                        if (!step && r0 >= quarter_z) r0 += quarter_z + 4;
                        if (!step && r1 >= quarter_z) r1 += quarter_z + 4;
                    }
                    even_z[j] = tile[col + r0 * z_stride];
                    odd_z[j] = tile[col + r1 * z_stride];
                }
                if constexpr (Inverse) {
                    if (start) {
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            tile[col + (start - 4 + j) * z_stride] = pending[j];
                    }
                    warp97::lift_inverse(even_z, odd_z);
                } else {
                    warp97::analysis_z(even_z, odd_z);
                }
#pragma unroll
                for (int j = 2; j < z_pairs - 2; ++j) {
                    const int z = start + 2 * j - 4;
                    if constexpr (Inverse) {
                        if (j >= z_pairs - 4 && start + tilez < length) {
                            const int k = 2 * (j - z_pairs + 4);
                            if (k >= 0) {
                                pending[k] = even_z[j];
                                pending[k + 1] = odd_z[j];
                            }
                        } else {
                            if (z < length) tile[col + z * z_stride] = even_z[j];
                            if (z + 1 < length) tile[col + (z + 1) * z_stride] = odd_z[j];
                        }
                    } else {
                        const int high_z = (length + 1) / 2 + z / 2;
                        if (z < length) {
                            if (level + 1 == lz)
                                emit(even_z[j], (z / 2) * stridez + column, out_x, out_y, z / 2);
                            else
                                tile[col + (z / 2) * tile_area] = even_z[j];
                        }
                        if (z + 1 < length)
                            emit(odd_z[j], high_z * stridez + column, out_x, out_y, high_z);
                    }
                }
            }
        }
    }
    if constexpr (Inverse) {
        __syncthreads();
        run_level0();
    }
}

template <class T, class Emit>
static bool can_fuse_z(const dim3& dims, int lz) {
    if (!std::is_same_v<T, float> || !on_chip_pyramid<T>(lz) || dims.y > 8 * 65535u || dims.x < 2 || dims.y < 2)
        return false;

    const size_t bytes = size_t(56) * 8 * dims.z * sizeof(T);
    int device;
    cudaGetDevice(&device);
    static thread_local int configured = -1;
    static thread_local int cap = 0;
    static thread_local int units = 0;
    if (configured != device) {
        int shared = 0;
        if (cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, device) != cudaSuccess)
            return false;
        cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        cudaFuncAttributes attrs{};
        cudaFuncGetAttributes(&attrs, cascade<true, T, Emit>);
        cap = shared - int(attrs.sharedSizeBytes);
        if (attrs.maxThreadsPerBlock < 2 * 56 * 8) cap = 0;
        if (cap > 0) {
            const cudaError_t status = cudaFuncSetAttribute(
                cascade<true, T, Emit>, cudaFuncAttributeMaxDynamicSharedMemorySize, cap);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }
        configured = device;
    }
    if (cap <= 0 || bytes > size_t(cap)) return false;

    constexpr size_t useful = 56 * 8;
    constexpr size_t traffic = 64 * 16 + useful;
    const size_t blocks = ((size_t(dims.x) + 55) / 56) * ((size_t(dims.y) + 7) / 8);
    if (units <= 0 || blocks < size_t(units)) return false;
    const size_t scheduled = ((blocks + units - 1) / units) * units;
    return size_t(dims.x) * dims.y * (traffic + 2 * useful) >= scheduled * useful * traffic;
}

template <class T, class Emit>
__global__ void sparse_xy(Read<T> src, dim3 active, Emit emit,
                          const uint32_t* __restrict__ active_blocks, int block_depth) {
    using namespace warp97;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    int tile_x = blockIdx.x;
    int z = blockIdx.z;
    if (active.z == 1)
        tile_x = tile_x * (blockDim.x / 32) + warp;
    else
        z = z * (blockDim.x / 32) + warp;
    if (z >= int(active.z) || tile_x * 56 >= int(active.x)) return;

    const int start_x = tile_x * 56;
    const int start_y = int(blockIdx.y) * 8;
    const uint32_t bits = WALTZ::sparse::active_subbands<false>(
        active_blocks, active.x, active.y, block_depth, start_x, start_y, z, 8, 1, active.z);
    const int x = start_x + 2 * lane - 4;
    T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];

    if (bits) {
        const int x0 = plane_sample<64, true>(x, active.x);
        const int x1 = plane_sample<64, true>(x + 1, active.x);
        const size_t z_offset = size_t(z) * active.x * active.y;
        const T* base_slice = src.base + z_offset;
        const T* low_slice = src.low ? src.low + z_offset : base_slice;

        if (bits == 1u) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned even_row = plane_sample<16, true>(start_y + 2 * j - 4, active.y) * active.x;
                T low_y0 = j ? low_slice[even_row + x0] : T(0);
                T low_y1 = T(0);
                if (j) WALTZ::sparse::synth_low(low_y0, low_y1);
                even_y0[j] = low_y0;
                even_y1[j] = low_y1;
                odd_y0[j] = T(0);
                odd_y1[j] = T(0);
            }
        } else if (bits == 15u) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned even_row = plane_sample<16, true>(start_y + 2 * j - 4, active.y) * active.x;
                const unsigned odd_row = plane_sample<16, true>(start_y + 2 * j - 3, active.y) * active.x;
                T low_y0 = j ? low_slice[even_row + x0] : T(0);
                T low_y1 = j ? base_slice[even_row + x1] : T(0);
                T high_y0 = base_slice[odd_row + x0];
                T high_y1 = base_slice[odd_row + x1];
                if (j) synthesis_x(low_y0, low_y1);
                synthesis_x(high_y0, high_y1);
                even_y0[j] = low_y0;
                even_y1[j] = low_y1;
                odd_y0[j] = high_y0;
                odd_y1[j] = high_y1;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned even_row = plane_sample<16, true>(start_y + 2 * j - 4, active.y) * active.x;
                const unsigned odd_row = plane_sample<16, true>(start_y + 2 * j - 3, active.y) * active.x;
                T low_y0 = (bits & 1u) && j ? low_slice[even_row + x0] : T(0);
                T low_y1 = (bits & 2u) && j ? base_slice[even_row + x1] : T(0);
                T high_y0 = (bits & 4u) ? base_slice[odd_row + x0] : T(0);
                T high_y1 = (bits & 8u) ? base_slice[odd_row + x1] : T(0);
                if (j && (bits & 3u)) synthesis_x(low_y0, low_y1);
                if (bits & 12u) synthesis_x(high_y0, high_y1);
                even_y0[j] = low_y0;
                even_y1[j] = low_y1;
                odd_y0[j] = high_y0;
                odd_y1[j] = high_y1;
            }
        }
        warp97::lift_inverse(even_y0, odd_y0);
        warp97::lift_inverse(even_y1, odd_y1);
    }

    if (lane < 2 || lane >= 30 || x >= int(active.x)) return;
#pragma unroll
    for (int j = 2; j < 6; ++j) {
        const int y = start_y + 2 * j - 4;
        if (y < int(active.y)) {
            const size_t off = src.index(x, y, z);
            emit(bits ? even_y0[j] : T(0), off);
            if (x + 1 < int(active.x)) emit(bits ? even_y1[j] : T(0), off + 1);
            if (y + 1 < int(active.y)) {
                emit(bits ? odd_y0[j] : T(0), off + active.x);
                if (x + 1 < int(active.x)) emit(bits ? odd_y1[j] : T(0), off + active.x + 1);
            }
        }
    }
}

template <class T, class Emit, class Stream>
inline void idwt_sparse_xy(const Read<T>& src, const dim3& active, const Emit& emit, Stream stream,
                           const uint32_t* active_blocks, uint32_t block_depth) {
    const int warps = active.z == 1 ? 2 : 4;
    const dim3 grid(active.z == 1 ? (active.x + 56 * warps - 1) / (56 * warps) : (active.x + 55) / 56,
                    (active.y + 7) / 8,
                    (active.z + warps - 1) / warps);
    sparse_xy<T><<<grid, 32 * warps, 0, stream>>>(src, active, emit, active_blocks, int(block_depth));
}

template <class T>
static void dwt_z(const T* input, T* data, T* scratch, T* coefficients, const dim3& dims, int lz, gpu::Stream stream) {
    if (on_chip_pyramid<T>(lz)) {
        plane_pyramid<false><<<(dims.x * dims.y + 31) / 32, 64, pyramid_elements(dims.z) * sizeof(T), stream>>>(
            input, dims, lz, Store<T>{data});
        return;
    }

    dim3 active = dims;
    for (int level = 0; level < lz; ++level) {
        if (std::is_same_v<T, float> && level + 1 < lz && active.z <= 128 && active.z >= 4) {
            T* next_low = (level & 1) ? scratch : coefficients;
            pairz<false, 64, T><<<(active.x * active.y + 63) / 64, 64, 0, stream>>>(
                input, input, data, active, ZSplit<T>{data, next_low, int((active.z + 3) / 4), level + 2 == lz});
            active = shrink(shrink(active, 1), 1);
            input = next_low;
            ++level;
        } else {
            T* next_low = (level & 1) ? coefficients : scratch;
            constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
            zline<Z, T, false, ZSplit<T>, 32>
                <<<dim3((active.x * active.y + 255) / 256, (active.z + 31) / 32), 256, 0, stream>>>(
                    Read<T>{input, nullptr, dims, dim3(0, 0, 0)}, active,
                    ZSplit<T>{data, next_low, int((active.z + 1) / 2), level + 1 == lz});
            input = next_low;
            active = shrink(active, 1);
        }
    }
}

template <class T, class Final>
static void idwt_z(T* z_bands, T* z_scratch, T* scratch, const dim3& dims, int lz,
                   const Final& final, gpu::Stream stream) {
    if (on_chip_pyramid<T>(lz)) {
        plane_pyramid<true><<<(dims.x * dims.y + 31) / 32, 64, pyramid_elements(dims.z) * sizeof(T), stream>>>(
            z_bands, dims, lz, final);
        return;
    }

    dim3 sizes[CDF97_MAX_LEVELS];
    dim3 level_dims = dims;
    for (int level = 0; level < lz; ++level) {
        sizes[level] = level_dims;
        level_dims = shrink(level_dims, 1);
    }
    const T* previous_low = nullptr;
    for (int level = lz - 1; level >= 0; --level) {
        if (std::is_same_v<T, float> && level >= 1 && sizes[level].z <= 64 && sizes[level - 1].z >= 4) {
            T* dst = (level & 1) ? scratch : z_scratch;
            const T* low = previous_low ? previous_low : z_bands;
            if (level == 1)
                pairz<true, 64, T><<<(dims.x * dims.y + 63) / 64, 64, 0, stream>>>(
                    z_bands, low, z_bands, sizes[level - 1], final);
            else
                pairz<true, 64, T><<<(dims.x * dims.y + 63) / 64, 64, 0, stream>>>(
                    z_bands, low, z_bands, sizes[level - 1], Store<T>{dst});
            previous_low = dst;
            --level;
        } else {
            const Read<T> src{z_bands, previous_low, dims, level + 1 < lz ? sizes[level + 1] : dim3(0, 0, 0)};
            T* dst = (level & 1) ? z_scratch : scratch;
            const dim3 active = sizes[level];
            constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
            const dim3 grid((active.x * active.y + 255) / 256, (active.z + 31) / 32);
            if (level == 0)
                zline<Z, T, true, Final, 32><<<grid, 256, 0, stream>>>(src, active, final);
            else
                zline<Z, T, true, Store<T>, 32><<<grid, 256, 0, stream>>>(src, active, Store<T>{dst});
            previous_low = dst;
        }
    }
}

template <CoefficientLayout Layout, class T, class Final>
static void idwt_finest(T* fine, int lxy, const dim3& dims, const Final& final, gpu::Stream stream,
                        const uint32_t* active_blocks, uint32_t block_depth) {
    if constexpr (Layout == CoefficientLayout::Decode) {
        if (active_blocks && lxy > 1) {
            constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
            constexpr int step = std::is_same_v<T, float> ? 2 : 1;
            constexpr int bytes = 65536;
            static thread_local int configured = -1;
            int device;
            cudaGetDevice(&device);
            if (configured != device) {
                const cudaError_t status = cudaFuncSetAttribute(
                    halo3d::skip_i<Z, T, Final>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
                if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
                configured = device;
            }
            halo3d::skip_i<Z><<<dim3((dims.x + 55) / 56, (dims.y + step * 8 - 1) / (step * 8), (dims.z + Z - 1) / Z),
                                512, bytes, stream>>>(fine, dims.x, dims.y, dims.z, final, step,
                                                      active_blocks, int(block_depth));
            return;
        }
    }
    if constexpr (std::is_same_v<T, float>) {
        constexpr bool repair = Layout == CoefficientLayout::Compression;
        const bool slide = !repair || ((dims.x | dims.y) & 15u);
        if (slide && dims.x >= 64 && dims.y >= 64 && dims.z >= 64 && dims.y <= 65535 * 8 && dims.z <= 65535 * 8) {
            constexpr int Z = 16;
            constexpr int bytes = 65536;
            static thread_local int prev_gpu = -1;
            int gpu;
            cudaGetDevice(&gpu);
            if (prev_gpu != gpu) {
                const cudaError_t status = cudaFuncSetAttribute(
                    halo3d::slide_i<Z, T, Final>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
                if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
                prev_gpu = gpu;
            }
            halo3d::slide_i<Z><<<dim3((dims.x + 55) / 56, (dims.y + 15) / 16, (dims.z + Z - 1) / Z),
                                 512, bytes, stream>>>(fine, dims.x, dims.y, dims.z, final, 2);
            return;
        }
    }
    if constexpr (Layout == CoefficientLayout::Compression) {
        if (dims.x >= 64 && dims.y >= 64 && dims.z >= 64 && dims.y <= 65535 * 8 && dims.z <= 65535 * 8) {
            constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
            constexpr int R = 8;
            halo3d::bridge<Z, R><<<dim3((dims.x + 55) / 56, (dims.y + 8 * R - 1) / (8 * R), (dims.z + Z - 1) / Z),
                                   32 * Z, 0, stream>>>(fine, dims.x, dims.y, dims.z, final);
            return;
        }
    }
    idwt_halo(fine, dims, final, stream);
}

template <class T, bool Regular>
void dwt2d(const T* input, T* data, T* scratch, const dim3& dims, int lxy, gpu::Stream stream) {
    if (!lxy) {
        identity<T, true><<<(size_t(dims.x) * dims.y + 255) / 256, 256, 0, stream>>>(
            Read<T>{input, nullptr, dims, dim3(0, 0, 0)}, dims, Quant<T, Regular>{nullptr, dims, dims, false, true});
        return;
    }
    dim3 active = dims;
    for (int level = 0; level < lxy; ++level) {
        T* next_low = (level & 1) ? data : scratch;
        dwt_xy(Read<T>{input, nullptr, dims, dim3(0, 0, 0)}, active,
               Quant<T, Regular>{next_low, dims, active, false, level + 1 == lxy}, stream);
        input = next_low;
        active = shrink(active, 2);
    }
}

template <CoefficientLayout Layout, class T, class Final>
void idwt2d(T* coefficients, T* data, T* scratch, const dim3& dims, int lxy,
            const Final& final, gpu::Stream stream,
            const uint32_t* active_blocks, uint32_t block_depth) {
    if (!lxy) {
        identity<T, false><<<(size_t(dims.x) * dims.y + 255) / 256, 256, 0, stream>>>(
            Read<T>{coefficients, nullptr, dims, dim3(0, 0, 0)}, dims, final);
        return;
    }
    dim3 sizes[CDF97_MAX_LEVELS];
    sizes[0] = dims;
    for (int level = 1; level < lxy; ++level)
        sizes[level] = shrink(sizes[level - 1], 2);

    Read<T> src{coefficients, nullptr, dims, dim3(0, 0, 0)};
    for (int level = lxy - 1; level > 0; --level) {
        T* dst = (level & 1) ? data : scratch;
        idwt_xy(src, sizes[level], Store<T>{dst}, stream);
        src.low = dst;
        src.low_dims = sizes[level];
    }
    if (Layout == CoefficientLayout::Decode && active_blocks)
        idwt_sparse_xy(src, dims, final, stream, active_blocks, block_depth);
    else
        idwt_xy(src, dims, final, stream);
}

template <class T, bool Regular>
void dwt3d(const T* input, T* data, T* scratch, T* coefficients, const dim3& dims,
           int lxy, int lz, bool dyadic, gpu::Stream stream) {
    if (!dyadic && lz) {
        dwt_z(input, data, scratch, coefficients, dims, lz, stream);
        input = data;
    }
    if (!lxy) {
        identity<T, true><<<(size_t(dims.x) * dims.y * dims.z + 255) / 256, 256, 0, stream>>>(
            Read<T>{input, nullptr, dims, dim3(0, 0, 0)}, dims, Quant<T, Regular>{nullptr, dims, dims, false, true});
        return;
    }

    if (dyadic) {
        dim3 active = dims;
        for (int level = 0; level < lxy; ++level) {
            T* next_low = (level & 1) ? scratch : data;
            constexpr int Z = std::is_same_v<T, float> ? 8 : 4;
            const dim3 grid((active.x + 55) / 56, (active.y + 7) / 8, (active.z + Z - 1) / Z);
            const Quant<T, Regular> emit{next_low, dims, active, true, level + 1 == lxy};
            if (level == 0 && lxy > 1) {
                const Quant<T, Regular, true> fine{data, dims, active, true, false};
                if ((!Regular || std::is_same_v<T, double>) && active.x >= 64 && active.y >= 16 &&
                    active.z >= Z && active.z <= 65535u * Z && grid.y <= 65535)
                    halo3d::slide_f<Z><<<dim3(grid.x, grid.y, (grid.z + 3) / 4),
                                         256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(
                        input, active.x, active.y, active.z, fine, 4);
                else
                    halo3d::forward<Z><<<grid, 256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(
                        input, active.x, active.y, active.z, fine);
            } else if (level == 0) {
                halo3d::forward<Z><<<grid, 256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(
                    input, active.x, active.y, active.z, emit);
            } else {
                forward_xyz<Z><<<grid, 256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(
                    Read<T>{input, nullptr, dims, dim3(0, 0, 0)}, active, emit);
            }
            input = next_low;
            active = shrink(active, 3);
        }
        return;
    }

    dim3 active = dims;
    for (int level = 0; level < lxy; ++level) {
        T* next_low = (level & 1) ? data : scratch;
        dwt_xy(Read<T>{input, nullptr, dims, dim3(0, 0, 0)}, active,
               Quant<T, Regular>{next_low, dims, active, false, level + 1 == lxy}, stream);
        input = next_low;
        active = shrink(active, 2);
    }
}

template <CoefficientLayout Layout, class T, class Final>
void idwt3d(T* coefficients, T* data, T* scratch, const dim3& dims, int lxy, int lz, bool dyadic,
            const Final& final, gpu::Stream stream,
            const uint32_t* active_blocks, uint32_t block_depth) {
    if (!lxy && !lz) {
        identity<T, false><<<(size_t(dims.x) * dims.y * dims.z + 255) / 256, 256, 0, stream>>>(
            Read<T>{coefficients, nullptr, dims, dim3(0, 0, 0)}, dims, final);
        return;
    }

    dim3 sizes[CDF97_MAX_LEVELS];
    dim3 level_dims = dims;
    for (int level = 0; level < lxy; ++level) {
        sizes[level] = level_dims;
        level_dims = shrink(level_dims, dyadic ? 3 : 2);
    }
    const T* previous_low = nullptr;
    if (dyadic) {
        T* fine = (Layout == CoefficientLayout::Compression && lxy > 1) ? data : coefficients;
        const T* coarse = Layout == CoefficientLayout::Compression ? coefficients : data;
        if constexpr (Layout == CoefficientLayout::Contiguous) {
            if (lxy > 1) {
                const dim3 low = sizes[1];
                const size_t row_bytes = size_t(dims.x) * sizeof(T);
                cudaMemcpy3DParms copy{};
                copy.srcPtr = make_cudaPitchedPtr(coefficients, row_bytes, row_bytes, dims.y);
                copy.dstPtr = make_cudaPitchedPtr(data, row_bytes, row_bytes, dims.y);
                copy.extent = make_cudaExtent(size_t(low.x) * sizeof(T), low.y, low.z);
                copy.kind = cudaMemcpyDeviceToDevice;
                const cudaError_t status = cudaMemcpy3DAsync(&copy, stream);
                if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            }
        }
        for (int level = lxy - 1; level >= 1; --level) {
            const Read<T> src{coarse, previous_low, dims, level + 1 < lxy ? sizes[level + 1] : dim3(0, 0, 0)};
            T* dst = (level & 1) ? fine : scratch;
            idwt_xyz(src, sizes[level], Store<T>{dst}, stream);
            previous_low = dst;
        }
        idwt_finest<Layout>(fine, lxy, dims, final, stream, active_blocks, block_depth);
        return;
    }

    const bool fuse_z = lxy && can_fuse_z<T, Final>(dims, lz);
    for (int level = lxy - 1; level >= 0; --level) {
        const Read<T> src{coefficients, previous_low, dims, level + 1 < lxy ? sizes[level + 1] : dim3(0, 0, 0)};
        T* dst = (lz && !fuse_z) ? ((level & 1) ? scratch : data) : ((level & 1) ? data : scratch);
        const dim3 active = sizes[level];
        if (level == 0 && fuse_z) {
            const dim3 grid((active.x + 55) / 56, (active.y + 7) / 8);
            cascade<true><<<grid, 2 * 56 * 8, 56 * 8 * active.z * sizeof(T), stream>>>(src, active, lz, final);
            return;
        }
        if (Layout == CoefficientLayout::Decode && level == 0 && active_blocks) {
            if (!lz)
                idwt_sparse_xy(src, active, final, stream, active_blocks, block_depth);
            else
                idwt_sparse_xy(src, active, Store<T>{dst}, stream, active_blocks, block_depth);
        } else if (level == 0 && !lz) {
            idwt_xy(src, active, final, stream);
        } else {
            idwt_xy(src, active, Store<T>{dst}, stream);
        }
        previous_low = dst;
    }
    if (lz)
        idwt_z(lxy ? data : coefficients, lxy ? coefficients : data, scratch, dims, lz, final, stream);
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
