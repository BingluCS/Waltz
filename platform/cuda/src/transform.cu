#include "transform.cuh"
#include "quantize.cuh"
#include "pwe.cuh"
#include <type_traits>

// CUDA slides the forward window in Z and reuses the inverse work across Y.

namespace halo3d {

template <int tilez, class T, class Emit>
__global__ void __launch_bounds__(448, 2) slide_f(const T* __restrict__ src, int nx, int ny, int nz, Emit emit, int) {
    const int z_steps = 4;
    static_assert(tilez >= 2 && tilez <= 64 && tilez % 2 == 0, "bounded even halo tile required");
    extern __shared__ __align__(16) unsigned char halo_storage[];
    T* xy_planes = reinterpret_cast<T*>(halo_storage);
    constexpr int z_pairs = tilez / 2 + 4, tile_area = 56 * 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int lane_x = int(blockIdx.x) * 56 + 2 * lane - 4, halo_y = int(blockIdx.y) * 8 - 4;
    const int first_halo_z = int(blockIdx.z) * tilez * z_steps - 4;
    const int x0 = mirror(lane_x, nx), x1 = mirror(lane_x + 1, nx);
    const size_t plane_stride = size_t(nx) * ny;
    // Y and Z halo offsets are shared by all columns and warps in this CTA.
    __shared__ size_t y_offsets[16], z_offsets[4 * tilez + 8];
    if (threadIdx.x < 16) y_offsets[threadIdx.x] = size_t(mirror(halo_y + int(threadIdx.x), ny)) * nx;
    if (threadIdx.x < z_steps * tilez + 8)
        z_offsets[threadIdx.x] = size_t(mirror(first_halo_z + int(threadIdx.x), nz)) * plane_stride;
    __syncthreads();
    const int halo_x = int(blockIdx.x) * 56 - 4;
#pragma unroll 1
    for (int step = 0; step < z_steps; step++) {
        const int halo_z = first_halo_z + step * tilez;
        if (halo_z + 4 >= nz) break;
        if (step) __syncthreads();
        const bool can_load_pair = halo_x >= 0 && halo_x + 64 <= nx && !(nx & 1) &&
                                   (reinterpret_cast<std::uintptr_t>(src) % (2 * sizeof(T)) == 0);
        for (int window_z = warp + (step ? 8 : 0); window_z < tilez + 8; window_z += blockDim.x / 32) {
            const size_t plane_offset = z_offsets[step * tilez + window_z];
            T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
            if (can_load_pair) {
                using Pair = std::conditional_t<std::is_same_v<T, float>, float2, double2>;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const Pair even_pair =
                        *reinterpret_cast<const Pair*>(src + plane_offset + y_offsets[2 * j] + lane_x);
                    const Pair odd_pair =
                        *reinterpret_cast<const Pair*>(src + plane_offset + y_offsets[2 * j + 1] + lane_x);
                    even_y0[j] = even_pair.x;
                    even_y1[j] = even_pair.y;
                    odd_y0[j] = odd_pair.x;
                    odd_y1[j] = odd_pair.y;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const size_t even_offset = plane_offset + y_offsets[2 * j];
                    const size_t odd_offset = plane_offset + y_offsets[2 * j + 1];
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
                T ll = even_y0[j] * CDF97::scale<T>, hl = even_y1[j] * CDF97::scale<T>,
                  lh = odd_y0[j] * (-CDF97::inv_scale<T>),
                  hh = odd_y1[j] * (-CDF97::inv_scale<T>);
                analysis_x(ll, hl);
                analysis_x(lh, hh);
                if (lane >= 2 && lane < 30) {
                    const int tile_offset =
                        ((unsigned(step) * tilez + window_z) % (tilez + 8)) * tile_area + (j - 2) * 56 + lane - 2;
                    xy_planes[tile_offset] = ll;
                    xy_planes[tile_offset + 28] = hl;
                    xy_planes[tile_offset + 4 * 56] = lh;
                    xy_planes[tile_offset + 4 * 56 + 28] = hh;
                }
            }
        }
        __syncthreads();
        for (int column = threadIdx.x; column < tile_area; column += blockDim.x) {
            const int local_y = column / 56, local_x = column % 56;
            const int global_x = int(blockIdx.x) * 56 + 2 * (local_x % 28) + (local_x / 28);
            const int global_y = int(blockIdx.y) * 8 + 2 * (local_y % 4) + (local_y / 4);
            if (global_x < nx && global_y < ny) {
                const int band_x = global_x / 2 + (global_x % 2 ? (nx + 1) / 2 : 0),
                          band_y = global_y / 2 + (global_y % 2 ? (ny + 1) / 2 : 0);
                const size_t band_offset = size_t(band_y) * nx + band_x;
                T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
                for (int j = 0; j < z_pairs; ++j) {
                    even_z[j] = xy_planes[((unsigned(step) * tilez + 2 * j) % (tilez + 8)) * tile_area + column];
                    odd_z[j] = xy_planes[((unsigned(step) * tilez + 2 * j + 1) % (tilez + 8)) * tile_area + column];
                }
                warp97::analysis_z(even_z, odd_z);
#pragma unroll
                for (int j = 2; j < z_pairs - 2; ++j) {
                    const int z = halo_z + 2 * j;
                    if (z < nz) emit(even_z[j], size_t(z / 2) * plane_stride + band_offset, band_x, band_y, z / 2);
                    if (z + 1 < nz)
                        emit(odd_z[j], size_t((nz + 1) / 2 + z / 2) * plane_stride + band_offset,
                             band_x, band_y, (nz + 1) / 2 + z / 2);
                }
            }
        }
    }
}

// Each column carries four lifting values across the next eight-row boundary.
template <int J, class T>
__device__ __forceinline__ void advance_y(T (&state)[4], T low, T high, T& even, T& odd, T& edge_state) {
    auto& [high_state, delta_state, gamma_state, beta_state] = state;
    T scaled_low = low * CDF97::inv_scale<T>, next_high = high * (-CDF97::scale<T>);
    T next_delta = madd(-CDF97::delta<T>,
                        (J == 3 ? madd(-CDF97::scale<T>, high, high_state) : high_state + next_high),
                        scaled_low);
    T next_gamma = madd(-CDF97::gamma<T>, delta_state + next_delta, high_state);
    T next_beta = madd(-CDF97::beta<T>, gamma_state + next_gamma, delta_state);
    even = beta_state;
    odd = madd(-CDF97::alpha<T>, beta_state + next_beta, gamma_state);
    if constexpr (J == 0) edge_state = high;
    if constexpr (J == 1)
        edge_state = madd(-CDF97::delta<T>, madd(-CDF97::scale<T>, edge_state, next_high), scaled_low);
    if constexpr (J == 2) edge_state = madd(-CDF97::gamma<T>, edge_state + next_delta, high_state);
    if constexpr (J == 3) {
        next_delta = madd(-CDF97::delta<T>, high_state + next_high, scaled_low);
        next_gamma = madd(-CDF97::gamma<T>, delta_state + next_delta, high_state);
        next_beta = madd(-CDF97::beta<T>, edge_state + next_gamma, delta_state);
    }
    high_state = next_high;
    delta_state = next_delta;
    gamma_state = next_gamma;
    beta_state = next_beta;
}

// One warp per output z. Stage 8 fresh rows, compute X, then advance
// both interleaved Y columns. The two edge FMAs must remain distinct.
template <int Z, int R, class T, class Emit>
__global__ void __launch_bounds__(32 * Z, 2) bridge(const T* __restrict__ src, int nx, int ny, int nz, Emit emit) {
    constexpr int z_pairs = Z / 2 + 4, ROW = 64, SIZE = 8 * ROW;
    __shared__ T z_output[SIZE * Z];
    __shared__ unsigned y_offsets[8 * (R + 1)], z_offsets[Z + 8];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
    const int halo_x = blockIdx.x * 56 - 4, halo_y = blockIdx.y * 8 * R - 4,
              halo_z = blockIdx.z * Z - 4;
    const unsigned plane_stride = unsigned(nx) * ny;
    if (tid < 8 * (R + 1)) y_offsets[tid] = unsigned(inverse_coeff<true>(halo_y + tid, ny)) * nx;
    if (tid < Z + 8) z_offsets[tid] = unsigned(inverse_coeff<true>(halo_z + tid, nz)) * plane_stride;
    const int input_x = inverse_coeff<true>(halo_x + 2 * lane + ((tid >> 5) & 1), nx);
    const int output_x = halo_x + lane * 2, output_z = halo_z + 4 + warp;
    T state_x0[4]{}, state_x1[4]{};
#pragma unroll 1
    for (int r = 0; r <= R; r++) {
        if (r > 1 && halo_y + 8 * r - 4 >= ny) break;
        __syncthreads();
#pragma unroll
        for (int s = tid; s < SIZE; s += 32 * Z) {
            unsigned at = y_offsets[r * 8 + (s >> 6)] + input_x;
            T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
            for (int j = 0; j < z_pairs; ++j) {
                even_z[j] = src[z_offsets[2 * j] + at];
                odd_z[j] = src[z_offsets[2 * j + 1] + at];
            }
            warp97::lift_inverse(even_z, odd_z);
#pragma unroll
            for (int j = 2; j < z_pairs - 2; ++j) {
                z_output[(2 * j - 4) * SIZE + s] = even_z[j];
                z_output[(2 * j - 3) * SIZE + s] = odd_z[j];
            }
        }
        __syncthreads();
        if (warp < Z && output_z < nz) {
            T edge_x0{}, edge_x1{};
            auto pair = [&](auto jj) {
                constexpr int j = decltype(jj)::value;
                const int off = warp * SIZE + 2 * j * ROW + lane;
                T low_y0 = z_output[off], low_y1 = z_output[off + 32];
                T high_y0 = z_output[off + ROW], high_y1 = z_output[off + ROW + 32];
                synthesis_x(low_y0, low_y1);
                synthesis_x(high_y0, high_y1);
                T even_y0, odd_y0, even_y1, odd_y1;
                advance_y<j>(state_x0, low_y0, high_y0, even_y0, odd_y0, edge_x0);
                advance_y<j>(state_x1, low_y1, high_y1, even_y1, odd_y1, edge_x1);
                const int y = halo_y + 8 * r - 4 + 2 * j;
                if (r && lane >= 2 && lane < 30 && output_x < nx) {
                    const unsigned pos = unsigned(output_z) * plane_stride + unsigned(y) * nx + output_x;
                    if (y < ny) {
                        emit(even_y0, pos);
                        if (output_x + 1 < nx) emit(even_y1, pos + 1);
                    }
                    if (y + 1 < ny) {
                        emit(odd_y0, pos + nx);
                        if (output_x + 1 < nx) emit(odd_y1, pos + nx + 1);
                    }
                }
            };
            pair(std::integral_constant<int, 0>{});
            pair(std::integral_constant<int, 1>{});
            pair(std::integral_constant<int, 2>{});
            pair(std::integral_constant<int, 3>{});
        }
    }
}
} // namespace halo3d

// Sparse reconstruction uses a warp-wide test that covers the halo.

namespace WALTZ::sparse {

template <class T> __device__ __forceinline__ void synth_low(T& even, T& odd) {
    using namespace warp97;
    even *= CDF97::inv_scale<T>;
    even = madd(-CDF97::delta<T>, -T(0), even);
    odd = madd(-CDF97::gamma<T>, even + __shfl_down_sync(0xffffffff, even, 1), -T(0));
    even = madd(-CDF97::beta<T>, odd + __shfl_up_sync(0xffffffff, odd, 1), even);
    odd = madd(-CDF97::alpha<T>, even + __shfl_down_sync(0xffffffff, even, 1), odd);
}

// Bound the reflected physical coordinates of all even or all odd samples.
// Extend conservatively across parity at each end; never cross subbands.
__device__ __forceinline__ int2 range(int x, int core, int n, int high) {
    int a = x - 4, b = x + core + 3;
    int lo = max(0, min(a, 2 * (n - 1) - b)), hi = min(n - 1, max(-a, b));
    int base = high ? (n + 1) / 2 : 0;
    return {(lo / 2) + base, min(hi / 2 + base, high ? n - 1 : (n - 1) / 2)};
}

__device__ __forceinline__ U vote(bool v) {
    return __ballot_sync(0xffffffffu, v);
}

template <bool xyz> __device__ __forceinline__ U bands(const Map& m, int x, int y, int z, int rows, int depth, int nz) {
    int t = threadIdx.x % 32;
    int b = t & (xyz ? 7 : 3), r = t / (xyz ? 8 : 4);
    const int2 ix = range(x, 56, m.nx, b & 1), iy = range(y, rows, m.ny, b & 2);
    const int2 iz = xyz ? range(z, depth, nz, b & 4) : make_int2(z, z);
    int zz0 = iz.x / m.bz, zz1 = iz.y / m.bz;
    int xa = ix.x >> 4, xb = ix.y >> 4, ya = iy.x >> 4, yb = iy.y >> 4;
    U value = 0;
    if constexpr (!xyz) {
        int i = xa + (r & 3), j = ya + (r >> 2);
        if (xb - xa >= 4 || yb - ya >= 2)
            value = 1;
        else if (i <= xb && j <= yb)
            value = m.live[i + m.bx * (j + m.by * zz0)];
    } else {
        for (int j = ya; j <= yb; j++)
            for (int k = zz0; k <= zz1; k++)
                for (int i = xa + r; i <= xb; i += 4) value |= m.live[i + m.bx * (j + m.by * k)];
    }
    U bits = vote(value != 0);
    bits |= bits >> 16;
    bits |= bits >> 8;
    if constexpr (!xyz) bits |= bits >> 4;
    return (bits & (xyz ? 255u : 15u)) | 1u;
}
} // namespace WALTZ::sparse

namespace halo3d {
template <int Z, class T, class Emit, bool SingleFold = false>
__global__ void __launch_bounds__(512, 2)
    skip_i(const T* __restrict__ src, int nx, int ny, int nz, Emit emit, int count, WALTZ::sparse::Map proof) {
    static_assert(Z >= 2 && Z <= 64 && Z % 2 == 0, "bounded even halo tile required");
    extern __shared__ __align__(16) unsigned char halo_storage[];
    T* sm = reinterpret_cast<T*>(halo_storage);
    constexpr int P = Z / 2 + 4, XY = 64 * 15;
    const int halo_x = int(blockIdx.x) * 56 - 4, first_halo_y = int(blockIdx.y) * 8 * count - 4;
    const int halo_z = int(blockIdx.z) * Z - 4;
    const size_t plane_stride = size_t(nx) * ny;
    // Row zero cannot reach the retained synthesis pairs. Keep 15 live rows
    // per plane, and put the column-independent offsets outside this ring.
    auto* y_offsets = reinterpret_cast<unsigned*>(sm + Z * XY);
    auto* z_offsets = y_offsets + 4 * 8 + 8;
    auto* band = y_offsets + 96;
    if (threadIdx.x < 32) {
        unsigned f = WALTZ::sparse::bands<true>(proof, halo_x + 4, first_halo_y + 4, halo_z + 4, 8 * count, Z, nz);
        if (threadIdx.x == 0) *band = f;
    }
    if (threadIdx.x < 8 * count + 8)
        y_offsets[threadIdx.x] = unsigned(inverse_coeff<true>(first_halo_y + threadIdx.x, ny)) * nx;
    if (threadIdx.x < Z + 8)
        z_offsets[threadIdx.x] = unsigned(inverse_coeff<true>(halo_z + threadIdx.x, nz)) * plane_stride;
    __syncthreads();
#pragma unroll 1
    for (int r = 0; r < count; r++) {
        const int halo_y = first_halo_y + 8 * r;
        unsigned flags = *band;
        if (halo_y + 4 >= ny) break;
        if (r) __syncthreads();
        for (int nc = threadIdx.x + (r ? 512 : 64); nc < 1024; nc += blockDim.x) {
            const int x = inverse_coeff<true>(halo_x + 2 * (nc % 32) + (nc % 64) / 32, nx);
            const unsigned at = y_offsets[8 * r + nc / 64] + x;
            const int c = ((8 * r + nc / 64 - 1) % 15) * 64 + nc % 64;
            unsigned mask = (flags >> ((nc % 64) / 32 + 2 * ((nc / 64) & 1))) & 17;
            if (mask) {
                T even_z[P], odd_z[P];
#pragma unroll
                for (int j = 0; j < P; ++j) {
                    even_z[j] = (mask & 1) ? src[z_offsets[2 * j] + at] : T(0);
                    odd_z[j] = (mask & 16) ? src[z_offsets[2 * j + 1] + at] : T(0);
                }
                warp97::lift_inverse(even_z, odd_z);
#pragma unroll
                for (int j = 2; j < P - 2; ++j) {
                    sm[(2 * j - 4) * XY + c] = even_z[j];
                    sm[(2 * j - 3) * XY + c] = odd_z[j];
                }
            }
        }
        __syncthreads();
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        const int ix = halo_x + 2 * lane;
        for (int k = warp; k < Z && halo_z + 4 + k < nz; k += blockDim.x / 32) {
            T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
            unsigned xy = (flags | (flags >> 4)) & 15;
            if (xy == 1 || xy == 15) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int at = k * XY + ((8 * r + 2 * j + 14) % 15) * 64 + lane;
                    const int odd = k * XY + ((8 * r + 2 * j) % 15) * 64 + lane;
                    T low_y0 = j ? sm[at] : T(0), low_y1 = T(0), high_y0 = T(0), high_y1 = T(0);
                    if (xy == 15) {
                        if (j) {
                            low_y1 = sm[at + 32];
                            synthesis_x(low_y0, low_y1);
                        }
                        high_y0 = sm[odd];
                        high_y1 = sm[odd + 32];
                        synthesis_x(high_y0, high_y1);
                    } else if (j)
                        WALTZ::sparse::synth_low(low_y0, low_y1);
                    even_y0[j] = low_y0;
                    even_y1[j] = low_y1;
                    odd_y0[j] = high_y0;
                    odd_y1[j] = high_y1;
                }
                warp97::lift_inverse(even_y0, odd_y0);
                warp97::lift_inverse(even_y1, odd_y1);
            } else if (xy) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int at = k * XY + ((8 * r + 2 * j + 14) % 15) * 64 + lane;
                    const int odd = k * XY + ((8 * r + 2 * j) % 15) * 64 + lane;
                    T low_y0 = (xy & 1) && j ? sm[at] : T(0), low_y1 = (xy & 2) && j ? sm[at + 32] : T(0);
                    T high_y0 = (xy & 4) ? sm[odd] : T(0), high_y1 = (xy & 8) ? sm[odd + 32] : T(0);
                    if (j && (xy & 3)) synthesis_x(low_y0, low_y1);
                    if (xy & 12) synthesis_x(high_y0, high_y1);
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
                const size_t at = size_t(halo_z + 4 + k) * plane_stride + size_t(y) * nx + ix;
                if (lane >= 2 && lane < 30 && ix < nx) {
                    if (y < ny) {
                        emit(xy ? even_y0[j] : T(0), at);
                        if (ix + 1 < nx) emit(xy ? even_y1[j] : T(0), at + 1);
                    }
                    if (y + 1 < ny) {
                        emit(xy ? odd_y0[j] : T(0), at + nx);
                        if (ix + 1 < nx) emit(xy ? odd_y1[j] : T(0), at + nx + 1);
                    }
                }
            }
        }
    }
}
} // namespace halo3d

namespace WALTZ::allhalo {

// FP32 plane kernels group four adjacent tiles per block.
namespace xy2d {
using U = unsigned;

// Four warps process adjacent numerical tiles. Only the aligned
// forward interior can use a pair load without mirroring.
template <bool Inverse, bool Fast, class E>
__device__ __forceinline__ void work(Read<float> src, dim3 n, E emit, U tile_x, U tile_y) {
    U lane = threadIdx.x % 32, row_stride = src.full.x;
    int x = tile_x * 56 + 2 * lane - 4;
    U x0 = Fast ? (Inverse ? x / 2 : x) : plane_sample<64, Inverse>(x, n.x),
      x1 = Fast ? (Inverse ? x / 2 + (n.x + 1) / 2 : x + 1) : plane_sample<64, Inverse>(x + 1, n.x);
    const float* base = src.base;
    const float* low = src.low ? src.low : base;
    int halo_y = tile_y * 8 - 4;
    float even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        U even_offset =
            Fast ? (Inverse ? (halo_y / 2 + j) * row_stride : (halo_y + 2 * j) * row_stride)
                 : plane_sample<16, Inverse>(halo_y + j * 2, n.y) * row_stride;
        U odd_offset =
            Fast ? (Inverse ? (halo_y / 2 + j + (n.y + 1) / 2) * row_stride : (halo_y + 2 * j + 1) * row_stride)
                 : plane_sample<16, Inverse>(halo_y + j * 2 + 1, n.y) * row_stride;
        if constexpr (Inverse) {
            float u = 0, v = 0;
            if (j) {
                u = low[even_offset + x0];
                v = base[even_offset + x1];
                synthesis_x(u, v);
            }
            even_y0[j] = u;
            even_y1[j] = v;
            float g = base[odd_offset + x0], h = base[odd_offset + x1];
            synthesis_x(g, h);
            odd_y0[j] = g;
            odd_y1[j] = h;
        } else {
            const float* ptr = base;
            U even_index = even_offset + x0, odd_index = odd_offset + x0;
            if constexpr (Fast) {
                auto even_pair = *reinterpret_cast<const float2*>(ptr + even_index),
                     odd_pair = *reinterpret_cast<const float2*>(ptr + odd_index);
                even_y0[j] = even_pair.x;
                even_y1[j] = even_pair.y;
                odd_y0[j] = odd_pair.x;
                odd_y1[j] = odd_pair.y;
            } else {
                even_y0[j] = ptr[even_index];
                even_y1[j] = ptr[even_index - x0 + x1];
                odd_y0[j] = ptr[odd_index];
                odd_y1[j] = ptr[odd_index - x0 + x1];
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
        U y = halo_y + 2 * j;
        if constexpr (Inverse) {
            if (lane >= 2 && lane < 30 && x < n.x) {
                if (y < n.y) {
                    emit(even_y0[j], y * row_stride + x);
                    if (x + 1 < n.x) emit(even_y1[j], y * row_stride + x + 1);
                }
                if (y + 1 < n.y) {
                    emit(odd_y0[j], (y + 1) * row_stride + x);
                    if (x + 1 < n.x) emit(odd_y1[j], (y + 1) * row_stride + x + 1);
                }
            }
        } else {
            float ll = even_y0[j] * CDF97::scale<float>, hl = even_y1[j] * CDF97::scale<float>;
            float lh = odd_y0[j] * (-CDF97::inv_scale<float>), hh = odd_y1[j] * (-CDF97::inv_scale<float>);
            analysis_x(ll, hl);
            analysis_x(lh, hh);
            if (lane >= 2 && lane < 30 && (Fast || x < n.x)) {
                U low_x = x / 2, low_y = y / 2, high_x = low_x + (n.x + 1) / 2, high_y = low_y + (n.y + 1) / 2;
                if (Fast || y < n.y) {
                    emit(ll, low_y * row_stride + low_x, low_x, low_y, 0);
                    if (Fast || x + 1 < n.x) emit(hl, low_y * row_stride + high_x, high_x, low_y, 0);
                }
                if (Fast || y + 1 < n.y) {
                    emit(lh, high_y * row_stride + low_x, low_x, high_y, 0);
                    if (Fast || x + 1 < n.x) emit(hh, high_y * row_stride + high_x, high_x, high_y, 0);
                }
            }
        }
    }
}

template <bool Inverse, class E> __global__ void tile(Read<float> src, dim3 n, E emit) {
    U tile_x = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, tile_y = blockIdx.y;
    if (tile_x * 56 >= n.x) return;
    if constexpr (!Inverse) {
        if (tile_x && tile_y && tile_x * 56 + 60 <= n.x && tile_y * 8 + 12 <= n.y && !(src.full.x & 1)) {
            work<false, true>(src, n, emit, tile_x, tile_y);
            return;
        }
    }
    work<Inverse, false>(src, n, emit, tile_x, tile_y);
}

} // namespace xy2d

template <bool Inverse, class T, class Emit>
inline void dwt_xy(const Read<T>& source, const dim3& n, const Emit& emit, cudaStream_t stream) {
    const unsigned tiles_x = (n.x + 55) / 56, tiles_y = (n.y + 7) / 8;
    if constexpr (std::is_same_v<T, float>) {
        if (n.z == 1 && source.full.z == 1 && tiles_y <= 65535 &&
            size_t(source.full.x) * source.full.y <= 0xffffffffu &&
            source.full.x < 0x40000000u && !(size_t(source.base) & 7u)) {
            dim3 grid((tiles_x + 3) / 4, tiles_y);
            xy2d::tile<Inverse><<<grid, 128, 0, stream>>>(source, n, emit);
            return;
        }
    }
    if (n.z == 1 && tiles_y > 65535) {
        xy<T, Inverse, Emit, true><<<tiles_x * tiles_y, 32, 0, stream>>>(source, n, emit);
        return;
    }
    const unsigned warps_per_block = n.z == 1 ? 1 : 4;
    xy<T, Inverse><<<dim3(tiles_x, tiles_y, (n.z + warps_per_block - 1) / warps_per_block),
                      32 * warps_per_block, 0, stream>>>(source, n, emit);
}

// One thread owns a complete vertical column, including both numerical levels.
// No inter-thread exchange or round-off changes between the two levels.
template <bool Rev, int N, class T, class Emit>
__global__ void pairz(const T* base, const T* low, T* band, dim3 n, Emit emit) {
    __shared__ T cache[64][N];
    unsigned column = blockIdx.x * N + threadIdx.x;
    const unsigned plane_stride = n.x * n.y;
    if (column >= plane_stride) return;
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8, P = Z / 2 + 4;
    const int height = n.z, mid = (height + 1) >> 1;
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        int len = (Rev != bool(pass)) ? mid : height;
#pragma unroll 1
        for (int start = 0; start < len; start += Z) {
            T even_z[P], odd_z[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                int a = plane_sample<Z + 4, Rev>(start - 4 + 2 * j, len);
                int b = plane_sample<Z + 4, Rev>(start - 3 + 2 * j, len);
                if constexpr (Rev) {
                    even_z[j] = pass ? cache[a][threadIdx.x] : low[a * plane_stride + column];
                    odd_z[j] = base[b * plane_stride + column];
                } else {
                    even_z[j] = pass ? cache[a][threadIdx.x] : base[a * plane_stride + column];
                    odd_z[j] = pass ? cache[b][threadIdx.x] : base[b * plane_stride + column];
                }
            }
            if constexpr (Rev)
                warp97::lift_inverse(even_z, odd_z);
            else
                warp97::analysis_z(even_z, odd_z);
#pragma unroll
            for (int j = 2; j < P - 2; ++j) {
                int pos = start + 2 * j - 4;
                if constexpr (Rev) {
                    if (pass) {
                        if (pos < len) emit(even_z[j], pos * plane_stride + column);
                        if (pos + 1 < len) emit(odd_z[j], (pos + 1) * plane_stride + column);
                    } else {
                        if (pos < len) cache[pos][threadIdx.x] = even_z[j];
                        if (pos + 1 < len) cache[pos + 1][threadIdx.x] = odd_z[j];
                    }
                } else {
                    int lo = pos / 2, hi = (len + 1) / 2 + lo;
                    if (pos < len) {
                        if (pass)
                            emit(even_z[j], lo * plane_stride + column, 0, 0, lo);
                        else
                            cache[lo][threadIdx.x] = even_z[j];
                    }
                    if (pos + 1 < len) band[hi * plane_stride + column] = odd_z[j];
                }
            }
        }
    }
}

// A complete, uncapped Z pyramid fits in two alternating low-pass strips.
// Rows ceil(z/2) and ceil(z/4) suffice in either direction; terminal high
// bands go directly to their final indices. Capped pyramids can be arbitrarily
// long, so they retain the existing bounded-memory pair/line implementation.
template <class T> inline bool on_chip_pyramid(int levels) {
    // Only fuse if doing so removes a global low-pass round trip.
    // The existing FP32 path already fuses two levels per launch.
    constexpr int levels_per_pass = std::is_same_v<T, float> ? 2 : 1;
    return levels > levels_per_pass && levels < CDF97_MAX_LEVELS;
}

inline size_t pyramid_elements(unsigned z) {
    return size_t(32) * ((z + 1) / 2 + (z + 3) / 4);
}

// All active axes have length >= 9. The largest sample in a strip is at
// most length + 18. For lengths 9 and 10 it is at most 19, so in
// every case |p| <= 3*(length-1) and two folds suffice.
__device__ __forceinline__ int pyramid_mirror(int p, int length) {
    const int u = abs(p);
    return abs(min(u, 2 * (length - 1) - u));
}

template <bool Inverse, class T, class Emit>
__global__ void plane_pyramid(const T* __restrict__ input, dim3 n, int levels, Emit emit) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto* low = reinterpret_cast<T(*)[32]>(storage);
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    constexpr int P = Z / 2 + 4;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned plane_stride = n.x * n.y, column = blockIdx.x * 32 + lane;
    const int depth = (n.z + 1) / 2;
    for (int step = 0; step < levels; ++step) {
        const int level = Inverse ? levels - 1 - step : step;
        const int length = (n.z + (1u << level) - 1) >> level;
        const int parent = (level & 1) ? 0 : depth;
        const int child = depth - parent;
        // Inactive lanes still participate in the level barrier.
        if (step) __syncthreads();
#pragma unroll 1
        for (int start = Z * warp; column < plane_stride && start < length; start += Z * 2) {
            T even_z[P], odd_z[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                const int p = start + 2 * j - 4;
                const int a = pyramid_mirror(p, length);
                const int b = pyramid_mirror(p + 1, length);
                if constexpr (Inverse) {
                    even_z[j] = step ? low[child + a / 2][lane] : input[(a / 2) * plane_stride + column];
                    odd_z[j] = input[((length + 1) / 2 + b / 2) * plane_stride + column];
                } else {
                    even_z[j] = step ? low[parent + a][lane] : input[a * plane_stride + column];
                    odd_z[j] = step ? low[parent + b][lane] : input[b * plane_stride + column];
                }
            }
            if constexpr (Inverse)
                warp97::lift_inverse(even_z, odd_z);
            else
                warp97::analysis_z(even_z, odd_z);
#pragma unroll
            for (int j = 2; j < P - 2; ++j) {
                const int z = start + 2 * j - 4;
                if constexpr (Inverse) {
                    if (level == 0) {
                        if (z < length) emit(even_z[j], z * plane_stride + column);
                        if (z + 1 < length) emit(odd_z[j], (z + 1) * plane_stride + column);
                    } else {
                        if (z < length) low[parent + z][lane] = even_z[j];
                        if (z + 1 < length) low[parent + z + 1][lane] = odd_z[j];
                    }
                } else {
                    if (z < length) {
                        if (step + 1 == levels)
                            emit(even_z[j], (z / 2) * plane_stride + column);
                        else
                            low[child + z / 2][lane] = even_z[j];
                    }
                    if (z + 1 < length) emit(odd_z[j], ((length + 1) / 2 + z / 2) * plane_stride + column);
                }
            }
        }
    }
}

template <class T, class Emit> inline void idwt_halo(const T* src, const dim3& n, const Emit& emit, cudaStream_t stream) {
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    static thread_local int configured = -1;
    int device = -1;
    cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    if (configured != device) {
        e = cudaFuncSetAttribute(halo3d::inverse<Z, T, Emit>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        if constexpr (std::is_same_v<T, double>) {
            e = cudaFuncSetAttribute(halo3d::inverse<Z, T, Emit, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     65536);
            if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        }
        configured = device;
    }
    const dim3 grid((n.x + 55) / 56, (n.y + 7) / 8, (n.z + Z - 1) / Z);
    if constexpr (std::is_same_v<T, double>)
        if (n.x >= 64 && n.y >= 64 && n.z >= 64) {
            halo3d::inverse<Z, T, Emit, true><<<grid, 256, 65536, stream>>>(src, n.x, n.y, n.z, emit);
            return;
        }
    halo3d::inverse<Z, T, Emit><<<grid, 256, 65536, stream>>>(src, n.x, n.y, n.z, emit);
}

template <class T, class Emit> inline void idwt_xyz(const Read<T>& src, const dim3& n, const Emit& emit, cudaStream_t stream) {
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    static thread_local int configured = -1;
    int device = -1;
    cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    if (configured != device) {
        e = cudaFuncSetAttribute(inverse_xyz<Z, T, Emit>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        if constexpr (std::is_same_v<T, double>) {
            e = cudaFuncSetAttribute(inverse_xyz<Z, T, Emit, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        }
        configured = device;
    }
    const dim3 grid((n.x + 55) / 56, (n.y + 7) / 8, (n.z + Z - 1) / Z);
    if constexpr (std::is_same_v<T, double>) {
        if (n.x >= 64 && n.y >= 64 && n.z >= 64) {
            inverse_xyz<Z, T, Emit, true><<<grid, 256, 65536, stream>>>(src, n, emit);
            return;
        }
    }
    inverse_xyz<Z, T, Emit><<<grid, 256, 65536, stream>>>(src, n, emit);
}

// Warp XY, column-resident entire Z pyramid. No global XY-Z intermediate.
// Synthesis preserves the order of the split passes and their rounding sites.
template <bool I, class T, class Emit>
__global__ void __launch_bounds__(896, 1) cascade(Read<T> src, dim3 n, int levels, Emit emit) {
    constexpr int XY = 56 * 8, Z = std::is_same_v<T, float> ? 16 : 8, P = Z / 2 + 4;
    extern __shared__ __align__(16) unsigned char memory[];
    T* tile = reinterpret_cast<T*>(memory);
    const int tid = threadIdx.x, lane = tid & 31;
    const int bx = blockIdx.x * 56, by = blockIdx.y * 8;
    const int x = bx + lane * 2 - 4;
    const int x0 = plane_sample<64, I>(x, n.x), x1 = plane_sample<64, I>(x + 1, n.x);
    const unsigned plane_stride = n.x * n.y;
    __shared__ unsigned y_offsets[16];
    if (tid < 16) y_offsets[tid] = plane_sample<16, I>(by + tid - 4, n.y) * n.x;
    __syncthreads();
#pragma unroll 1
    for (int z = tid / 32; z < int(n.z); z += blockDim.x / 32) {
        const T *p = src.base + plane_stride * z, *q = I && src.low ? src.low + plane_stride * z : p;
        T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned a = y_offsets[2 * i], b = y_offsets[2 * i + 1];
            even_y0[i] = (I && !i) ? T(0) : q[a + x0];
            even_y1[i] = (I && !i) ? T(0) : p[a + x1];
            odd_y0[i] = p[b + x0];
            odd_y1[i] = p[b + x1];
            if constexpr (I) {
                synthesis_x(even_y0[i], even_y1[i]);
                synthesis_x(odd_y0[i], odd_y1[i]);
            }
        }
        int slot = z;
        if constexpr (I) {
            // A coefficient at scale j lives at an index with exactly j trailing zeros.
            slot = z << levels;
            for (int j = 0; j < levels; j++) {
                int low = (n.z + (1u << (j + 1)) - 1) >> (j + 1);
                if (z >= low) {
                    slot = (2 * (z - low) + 1) << j;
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
            if constexpr (I) {
                if (lane >= 2 && lane < 30) {
                    int i = slot * XY + (2 * j - 4) * 56 + 2 * (lane - 2);
                    tile[i] = even_y0[j];
                    tile[i + 1] = even_y1[j];
                    tile[i + 56] = odd_y0[j];
                    tile[i + 57] = odd_y1[j];
                }
            } else {
                T low_y0 = even_y0[j] * CDF97::scale<T>, low_y1 = even_y1[j] * CDF97::scale<T>;
                T high_y0 = odd_y0[j] * (-CDF97::inv_scale<T>), high_y1 = odd_y1[j] * (-CDF97::inv_scale<T>);
                analysis_x(low_y0, low_y1);
                analysis_x(high_y0, high_y1);
                if (lane >= 2 && lane < 30) {
                    int i = slot * XY + (j - 2) * 56 + lane - 2;
                    tile[i] = low_y0;
                    tile[i + 28] = low_y1;
                    tile[i + 224] = high_y0;
                    tile[i + 252] = high_y1;
                }
            }
        }
    }
    __syncthreads();
    // At level 0 split each column across two teams. For forward lifting
    // keep raw support of the left team immutable until it is exhausted.
    // Stage its low output in the first quarter, stage right output four
    // samples into its own half (past left halo), then join at level 1.
    int c = tid % XY, team = tid / XY;
    const int rx = c % 56, ry = c / 56;
    const int px = I ? bx + rx : bx + 2 * (rx % 28) + rx / 28;
    const int py = I ? by + ry : by + 2 * (ry % 4) + ry / 4;
    const int ox = I ? px : px / 2 + (px % 2 ? (n.x + 1) / 2 : 0);
    const int oy = I ? py : py / 2 + (py % 2 ? (n.y + 1) / 2 : 0);
    const unsigned column = oy * n.x + ox;
    const int m = (n.z + 3) / 4;
    const bool live = px < n.x && py < n.y;
    auto root = [&]() {
        const int length = n.z, cut = 2 * m;
        if (!live) return;
        const int first = I ? team * Z : team * cut;
        const int end = (I || team) ? length : cut;
#pragma unroll 1
        for (int start = first; start < end; start += I ? 2 * Z : Z) {
            T even_z[P], odd_z[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                const int z = start + 2 * j - 4;
                even_z[j] = tile[c + pyramid_mirror(I ? z : min(z, end + 3), length) * XY];
                odd_z[j] = tile[c + pyramid_mirror(I ? z + 1 : min(z + 1, end + 3), length) * XY];
            }
            if constexpr (I)
                warp97::lift_inverse(even_z, odd_z);
            else
                warp97::analysis_z(even_z, odd_z);
#pragma unroll
            for (int j = 2; j < P - 2; ++j) {
                const int z = start + 2 * j - 4;
                if constexpr (I) {
                    if (z < end) emit(even_z[j], z * plane_stride + column);
                    if (z + 1 < end) emit(odd_z[j], (z + 1) * plane_stride + column);
                } else {
                    const int h = (length + 1) / 2 + z / 2;
                    if (z < end) tile[c + (z / 2 + team * (m + 4)) * XY] = even_z[j];
                    if (z + 1 < end) emit(odd_z[j], h * plane_stride + column, ox, oy, h);
                }
            }
        }
    };
    if constexpr (!I) {
        root();
        __syncthreads();
    }
    if (live && !team)
        for (int step = 0; step < levels - 1; step++) {
            const int level = I ? levels - step - 1 : step + 1;
            const int length = (n.z + (1u << level) - 1) >> level;
            const int stride = I ? XY << level : XY;
            T pending[4] = {};
#pragma unroll 1
            for (int start = 0; start < length; start += Z) {
                T even_z[P], odd_z[P];
#pragma unroll
                for (int j = 0; j < P; ++j) {
                    const int z = start + 2 * j - 4;
                    auto idx = [&](int z) {
                        int r = pyramid_mirror(z, length);
                        if constexpr (!I)
                            if (!step && r >= m) r += m + 4;
                        return c + r * stride;
                    };
                    even_z[j] = tile[idx(z)];
                    odd_z[j] = tile[idx(z + 1)];
                }
                if constexpr (I) {
                    if (start) {
#pragma unroll
                        for (int j = 0; j < 4; j++) tile[c + (start - 4 + j) * stride] = pending[j];
                    }
                    warp97::lift_inverse(even_z, odd_z);
                } else
                    warp97::analysis_z(even_z, odd_z);
#pragma unroll
                for (int j = 2; j < P - 2; ++j) {
                    const int z = start + 2 * j - 4;
                    if constexpr (I) {
                        if (j >= P - 4 && start + Z < length) {
                            int k = 2 * (j - P + 4);
                            if (k >= 0) {
                                pending[k] = even_z[j];
                                pending[k + 1] = odd_z[j];
                            }
                        } else {
                            if (z < length) tile[c + z * stride] = even_z[j];
                            if (z + 1 < length) tile[c + (z + 1) * stride] = odd_z[j];
                        }
                    } else {
                        int h = (length + 1) / 2 + z / 2;
                        if (z < length) {
                            if (level + 1 == levels)
                                emit(even_z[j], z / 2 * plane_stride + column, ox, oy, z / 2);
                            else
                                tile[c + z / 2 * XY] = even_z[j];
                        }
                        if (z + 1 < length) emit(odd_z[j], h * plane_stride + column, ox, oy, h);
                    }
                }
            }
        }
    if constexpr (I) {
        __syncthreads();
        root();
    }
}

template <class T, class E>
static bool can_fuse_z(const dim3& n, int levels) {
    if (!std::is_same_v<T, float> || !on_chip_pyramid<T>(levels) || n.y > 8 * 65535u || n.x < 2 || n.y < 2) return false;
    // The uncapped depth test above implies 32 < Z <= 128 for float,
    // so mirror needs at most two folds even on the last strip.
    const size_t bytes = size_t(56) * 8 * n.z * sizeof(T);
    int device;
    cudaGetDevice(&device);
    static thread_local int configured = -1, cap = 0, units = 0;
    if (configured != device) {
        int shared = 0;
        if (cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return false;
        cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        cudaFuncAttributes a{};
        cudaFuncGetAttributes(&a, cascade<true, T, E>);
        cap = shared - int(a.sharedSizeBytes);
        if (a.maxThreadsPerBlock < 2 * 56 * 8) cap = 0;
        if (cap > 0) {
            auto status = cudaFuncSetAttribute(cascade<true, T, E>, cudaFuncAttributeMaxDynamicSharedMemorySize, cap);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }
        configured = device;
    }
    if (cap <= 0 || bytes > size_t(cap)) return false;
    // Coverage model. One full CTA wave must be available. Treat both
    // boundary columns and the final partial wave as empty output slots.
    // Compare nominal per-tile 64x16 loads + 56x8 stores to that traffic
    // plus a separate read and write of the Z intermediate. This is a
    // conservative dispatch heuristic, not a bound on hardware throughput.
    constexpr size_t useful = 56 * 8, traffic = 64 * 16 + useful;
    const size_t blocks = ((size_t(n.x) + 55) / 56) * ((size_t(n.y) + 7) / 8);
    if (units <= 0 || blocks < size_t(units)) return false;
    const size_t scheduled = ((blocks + units - 1) / units) * units;
    if (size_t(n.x) * n.y * (traffic + 2 * useful) < scheduled * useful * traffic) return false;
    return true;
}

template <class T, class Emit> __global__ void sparse_xy(Read<T> src, dim3 n, Emit dst, WALTZ::sparse::Map proof) {
    using namespace warp97;
    int lane = threadIdx.x % 32, w = threadIdx.x / 32;
    int tx = blockIdx.x, z = blockIdx.z;
    if (n.z == 1)
        tx = tx * (blockDim.x / 32) + w;
    else
        z = z * (blockDim.x / 32) + w;
    if (z >= n.z || tx * 56 >= n.x) return;
    int bx = tx * 56, by = int(blockIdx.y) * 8;
    unsigned bits = WALTZ::sparse::bands<false>(proof, bx, by, z, 8, 1, n.z);
    int x = bx + 2 * lane - 4;
    T e0[8], o0[8], e1[8], o1[8];
    if (bits) {
        int a = plane_sample<64, true>(x, n.x), b = plane_sample<64, true>(x + 1, n.x);
        size_t base = size_t(z) * n.x * n.y;
        auto h = src.base + base;
        auto l = src.low ? src.low + base : h;
        if (bits == 1) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned i = plane_sample<16, true>(by + 2 * j - 4, n.y) * n.x;
                T el = j ? l[i + a] : T(0), ol = T(0);
                if (j) WALTZ::sparse::synth_low(el, ol);
                e0[j] = el;
                e1[j] = ol;
                o0[j] = o1[j] = T(0);
            }
        } else if (bits == 15) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned i = plane_sample<16, true>(by + 2 * j - 4, n.y) * n.x;
                unsigned k = plane_sample<16, true>(by + 2 * j - 3, n.y) * n.x;
                T el = j ? l[i + a] : T(0), ol = j ? h[i + b] : T(0), eh = h[k + a], oh = h[k + b];
                if (j) synthesis_x(el, ol);
                synthesis_x(eh, oh);
                e0[j] = el;
                e1[j] = ol;
                o0[j] = eh;
                o1[j] = oh;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned i = plane_sample<16, true>(by + 2 * j - 4, n.y) * n.x;
                unsigned k = plane_sample<16, true>(by + 2 * j - 3, n.y) * n.x;
                T el = (bits & 1) && j ? l[i + a] : T(0), ol = (bits & 2) && j ? h[i + b] : T(0);
                T eh = (bits & 4) ? h[k + a] : T(0), oh = (bits & 8) ? h[k + b] : T(0);
                if (j && (bits & 3)) synthesis_x(el, ol);
                if (bits & 12) synthesis_x(eh, oh);
                e0[j] = el;
                e1[j] = ol;
                o0[j] = eh;
                o1[j] = oh;
            }
        }
        warp97::lift_inverse(e0, o0);
        warp97::lift_inverse(e1, o1);
    }
    if (lane < 2 || lane >= 30 || x >= n.x) return;
#pragma unroll
    for (int j = 2; j < 6; ++j) {
        int y = by + 2 * j - 4;
        if (y < n.y) {
            size_t off = src.index(x, y, z);
            dst(bits ? e0[j] : T(0), off);
            if (x + 1 < n.x) dst(bits ? e1[j] : T(0), off + 1);
            if (y + 1 < n.y) {
                dst(bits ? o0[j] : T(0), off + n.x);
                if (x + 1 < n.x) dst(bits ? o1[j] : T(0), off + n.x + 1);
            }
        }
    }
}

template <class T, class Emit, class Stream> inline void idwt_sparse_xy(const Read<T>& src, const dim3& n, const Emit& dst, Stream st) {
    const int w = n.z == 1 ? 2 : 4;
    dim3 g(n.z == 1 ? (n.x + 56 * w - 1) / (56 * w) : (n.x + 55) / 56, (n.y + 7) / 8, (n.z + w - 1) / w);
    sparse_xy<T><<<g, 32 * w, 0, st>>>(src, n, dst, WALTZ::sparse::input);
}

// Plane Z leaves every detail band in data and alternates the low-band destination.
template <class T>
static void dwt_z(const T* input, T* data, T* scratch, T* coefficients, const dim3& full, int lz, gpu::Stream stream) {
    if (on_chip_pyramid<T>(lz)) {
        plane_pyramid<false><<<(full.x * full.y + 31) / 32, 64, pyramid_elements(full.z) * sizeof(T), stream>>>(
            input, full, lz, Store<T>{data});
        return;
    }

    dim3 active = full;
    for (int level = 0; level < lz; ++level) {
        if (std::is_same_v<T, float> && level + 1 < lz && active.z <= 128 && active.z >= 4) {
            T* lo2 = (level & 1) ? scratch : coefficients;
            pairz<false, 64, T><<<(active.x * active.y + 63) / 64, 64, 0, stream>>>(
                input, input, data, active, ZSplit<T>{data, lo2, int((active.z + 3) / 4), level + 2 == lz});
            active = shrink(shrink(active, 1), 1);
            input = lo2;
            ++level;
        } else {
            T* next = (level & 1) ? coefficients : scratch;
            constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
            zline<Z, T, false, ZSplit<T>, 32>
                <<<dim3((active.x * active.y + 255) / 256, (active.z + 31) / 32), 256, 0, stream>>>(
                    Read<T>{input, nullptr, full, dim3(0, 0, 0)}, active,
                    ZSplit<T>{data, next, int((active.z + 1) / 2), level + 1 == lz});
            input = next;
            active = shrink(active, 1);
        }
    }
}

template <class T, class Final>
static void idwt_z(T* zbase, T* aux, T* scratch, const dim3& full, int lz, const Final& final, gpu::Stream stream) {
    if (on_chip_pyramid<T>(lz)) {
        plane_pyramid<true><<<(full.x * full.y + 31) / 32, 64, pyramid_elements(full.z) * sizeof(T), stream>>>(
            zbase, full, lz, final);
        return;
    }

    dim3 sizes[CDF97_MAX_LEVELS];
    dim3 active = full;
    for (int level = 0; level < lz; ++level) {
        sizes[level] = active;
        active = shrink(active, 1);
    }
    const T* previous = nullptr;
    for (int level = lz - 1; level >= 0; --level) {
        if (std::is_same_v<T, float> && level >= 1 && sizes[level].z <= 64 && sizes[level - 1].z >= 4) {
            T* out = (level & 1) ? scratch : aux;
            const T* low = previous ? previous : zbase;
            if (level == 1)
                pairz<true, 64, T>
                    <<<(full.x * full.y + 63) / 64, 64, 0, stream>>>(zbase, low, zbase, sizes[level - 1], final);
            else
                pairz<true, 64, T><<<(full.x * full.y + 63) / 64, 64, 0, stream>>>(zbase, low, zbase,
                                                                                   sizes[level - 1], Store<T>{out});
            previous = out;
            --level;
        } else {
            const Read<T> read{zbase, previous, full, level + 1 < lz ? sizes[level + 1] : dim3(0, 0, 0)};
            T* dst = (level & 1) ? aux : scratch;
            const dim3 n = sizes[level];
            constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
            const dim3 grid((n.x * n.y + 255) / 256, (n.z + 31) / 32);
            if (level == 0)
                zline<Z, T, true, Final, 32><<<grid, 256, 0, stream>>>(read, n, final);
            else
                zline<Z, T, true, Store<T>, 32><<<grid, 256, 0, stream>>>(read, n, Store<T>{dst});
            previous = dst;
        }
    }
}

template <CoefficientLayout Layout, class T, class Final>
static void idwt_finest(T* fine, int lxy, const dim3& full, const Final& final, gpu::Stream stream) {
    if constexpr (Layout == CoefficientLayout::Decode) {
        const WALTZ::sparse::Map proof = WALTZ::sparse::input;
        if (proof.live && lxy > 1) {
            constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
            constexpr int step = std::is_same_v<T, float> ? 2 : 1;
            constexpr int bytes = 65536;
            static thread_local int configured = -1;
            int id;
            cudaGetDevice(&id);
            if (configured != id) {
                const cudaError_t e = cudaFuncSetAttribute(halo3d::skip_i<Z, T, Final>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
                if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
                configured = id;
            }
            halo3d::skip_i<Z>
                <<<dim3((full.x + 55) / 56, (full.y + step * 8 - 1) / (step * 8), (full.z + Z - 1) / Z), 512, bytes,
                   stream>>>(fine, full.x, full.y, full.z, final, step, proof);
            return;
        }
    }
    if constexpr (std::is_same_v<T, float>) {
        // Avoid crowding out concurrent lossless work on complete XY
        // Morton blocks. The decoder has no concurrent encoder in this stage.
        constexpr bool repair = Layout == CoefficientLayout::Compression;
        const bool slide = !repair || ((full.x | full.y) & 15u);
        if (slide && full.x >= 64 && full.y >= 64 && full.z >= 64 && full.y <= 65535 * 8 &&
            full.z <= 65535 * 8) {
            constexpr int Z = 16, bytes = 65536;
            static thread_local int prev_gpu = -1;
            int gpu;
            cudaGetDevice(&gpu);
            if (prev_gpu != gpu) {
                const cudaError_t status = cudaFuncSetAttribute(halo3d::slide_i<Z, T, Final>,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
                if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
                prev_gpu = gpu;
            }
            halo3d::slide_i<Z>
                <<<dim3((full.x + 55) / 56, (full.y + 15) / 16, (full.z + Z - 1) / Z), 512, bytes, stream>>>(
                    fine, full.x, full.y, full.z, final, 2);
            return;
        }
    }
    if constexpr (Layout == CoefficientLayout::Compression) {
        if (full.x >= 64 && full.y >= 64 && full.z >= 64 && full.y <= 65535 * 8 && full.z <= 65535 * 8) {
            constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
            constexpr int R = 8;
            halo3d::bridge<Z, R><<<dim3((full.x + 55) / 56, (full.y + 8 * R - 1) / (8 * R), (full.z + Z - 1) / Z),
                                   32 * Z, 0, stream>>>(fine, full.x, full.y, full.z, final);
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
    if (Layout == CoefficientLayout::Decode && WALTZ::sparse::input.live)
        idwt_sparse_xy(read, full, final, stream);
    else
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
                // Keep the original coalesced, regular FP32 path. Reuse
                // eight XY planes on partial Morton blocks and on double precision.
                if ((!Regular || std::is_same_v<T, double>) && active.x >= 64 && active.y >= 16 && active.z >= Z &&
                    active.z <= 65535u * Z && grid.y <= 65535)
                    halo3d::slide_f<Z>
                        <<<dim3(grid.x, grid.y, (grid.z + 3) / 4), 256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(
                            input, active.x, active.y, active.z, fine, 4);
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
                cudaMemcpy3DParms copy{};
                copy.srcPtr = make_cudaPitchedPtr(coefficients, row_bytes, row_bytes, full.y);
                copy.dstPtr = make_cudaPitchedPtr(data, row_bytes, row_bytes, full.y);
                copy.extent = make_cudaExtent(size_t(low.x) * sizeof(T), low.y, low.z);
                copy.kind = cudaMemcpyDeviceToDevice;
                const cudaError_t status = cudaMemcpy3DAsync(&copy, stream);
                if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            }
        }
        for (int level = lxy - 1; level >= 1; --level) {
            const Read<T> read{coarse, previous, full, level + 1 < lxy ? sizes[level + 1] : dim3(0, 0, 0)};
            T* dst = (level & 1) ? fine : scratch;
            idwt_xyz(read, sizes[level], Store<T>{dst}, stream);
            previous = dst;
        }
        idwt_finest<Layout>(fine, lxy, full, final, stream);
        return;
    }

    const bool fuse_z = lxy && can_fuse_z<T, Final>(full, lz);
    for (int level = lxy - 1; level >= 0; --level) {
        const Read<T> read{coefficients, previous, full, level + 1 < lxy ? sizes[level + 1] : dim3(0, 0, 0)};
        // When Z follows, keep its immutable full-volume input in data.
        T* dst = (lz && !fuse_z) ? ((level & 1) ? scratch : data) : ((level & 1) ? data : scratch);
        const dim3 n = sizes[level];
        if (level == 0 && fuse_z) {
            const dim3 grid((n.x + 55) / 56, (n.y + 7) / 8);
            cascade<true><<<grid, 2 * 56 * 8, 56 * 8 * n.z * sizeof(T), stream>>>(read, n, lz, final);
            return;
        }
        if (Layout == CoefficientLayout::Decode && level == 0 && WALTZ::sparse::input.live) {
            if (!lz)
                idwt_sparse_xy(read, n, final, stream);
            else
                idwt_sparse_xy(read, n, Store<T>{dst}, stream);
        } else if (level == 0 && !lz)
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

#ifdef WALTZ_BUILD_TESTS
template void idwt2d<CoefficientLayout::Contiguous>(float*, float*, float*, const dim3&, int, const Store<float>&, gpu::Stream);
template void idwt3d<CoefficientLayout::Contiguous>(float*, float*, float*, const dim3&, int, int, bool, const Store<float>&,
                                                  gpu::Stream);
template void idwt2d<CoefficientLayout::Contiguous>(double*, double*, double*, const dim3&, int, const Store<double>&, gpu::Stream);
template void idwt3d<CoefficientLayout::Contiguous>(double*, double*, double*, const dim3&, int, int, bool, const Store<double>&,
                                                  gpu::Stream);
#endif

} // namespace WALTZ::allhalo
