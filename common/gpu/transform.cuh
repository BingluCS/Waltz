#pragma once

#include "runtime.cuh"
#include "format/Layout.hpp"
#include <cstdint>
#include <type_traits>

#define CDF97_MAX_LEVELS 5

namespace CDF97 {
template <typename T>
WALTZ::gpu::Error set_quant_params(uint16_t* qint_z, uint32_t* sign_bm, T* iquant, const uint16_t* rank_table,
                                   const dim3& dims, uint32_t q_bz, double q, uint32_t* qout_idx, int32_t* qout_val,
                                   unsigned int* qout_cnt, uint32_t qout_cap, WALTZ::gpu::Stream stream);
} // namespace CDF97

namespace WALTZ::allhalo {

enum class CoefficientLayout { Contiguous, Compression, Decode };

template <class T, bool Regular>
void dwt2d(const T* input, T* data, T* scratch, const dim3& full, int levels, gpu::Stream stream);

template <class T, bool Regular>
void dwt3d(const T* input, T* data, T* scratch, T* coefficients, const dim3& full, int lxy, int lz, bool dyadic, gpu::Stream stream);

template <CoefficientLayout Layout, class T, class Final>
void idwt2d(T* coefficients, T* data, T* scratch, const dim3& full, int levels, const Final& final, gpu::Stream stream);

template <CoefficientLayout Layout, class T, class Final>
void idwt3d(T* coefficients, T* data, T* scratch, const dim3& full, int lxy, int lz, bool dyadic, const Final& final, gpu::Stream stream);

template <class T> struct Read {
    const T* base;
    const T* low;
    dim3 full, low_dims;

    __device__ __forceinline__ size_t index(int x, int y, int z) const {
        // The archive stores indices in 32 bits and validates the element count.
#if WALTZ_HIP && WALTZ_DCU_TUNED
        return (unsigned(z) * full.y + unsigned(y)) * full.x + unsigned(x);
#else
        return (size_t(z) * full.y + y) * full.x + x;
#endif
    }

    __device__ __forceinline__ T get(int x, int y, int z) const {
        const size_t at = index(x, y, z);
        // The previous inverse level owns only this low-frequency rectangle.
        // Untouched high bands remain in the immutable coefficient array.
        if (low && x < int(low_dims.x) && y < int(low_dims.y) && z < int(low_dims.z)) return low[at];
        return base[at];
    }
};

template <class T> struct Store {
    T* output;
#if WALTZ_HIP
    __device__ __forceinline__ void pair(T left, T right, size_t at) const {
        if constexpr (std::is_same_v<T, float>) {
            if ((reinterpret_cast<uintptr_t>(output + at) & 7u) == 0) {
                *reinterpret_cast<float2*>(output + at) = make_float2(left, right);
                return;
            }
        }
        output[at] = left;
        output[at + 1] = right;
    }
#endif
    __device__ __forceinline__ void operator()(T v, size_t i) const { output[i] = v; }

    __device__ __forceinline__ void operator()(T v, size_t i, int, int, int) const { output[i] = v; }
};

template <class T> struct ZSplit {
    T* bands;
    T* low;
    int low_z;
    bool last;

    __device__ __forceinline__ void operator()(T v, size_t at, int, int, int z) const {
        if (last || z >= low_z)
            bands[at] = v;
        else
            low[at] = v;
    }
};

} // namespace WALTZ::allhalo

// Waltz uses its own normalization and high-band sign, with no level shift.
// X lifting exchanges neighboring lanes. Y and Z operate on local arrays.
// One logical group always owns 32 pairs, including on wave64 devices.
namespace warp97 {

#if WALTZ_HIP
inline constexpr bool use_wave64 = WALTZ_DCU_TUNED;

__device__ __forceinline__ float madd(float a, float b, float c) {
    return fmaf(a, b, c);
}

__device__ __forceinline__ double madd(double a, double b, double c) {
    return fma(a, b, c);
}
#else
inline constexpr bool use_wave64 = false;

__device__ __forceinline__ float madd(float a, float b, float c) {
    return __fmaf_rn(a, b, c);
}

__device__ __forceinline__ double madd(double a, double b, double c) {
    return __fma_rn(a, b, c);
}
#endif

template <bool Up, bool Native, class T> __device__ __forceinline__ T neighbor(T value) {
#if WALTZ_HIP
    if constexpr (use_wave64 && Native && std::is_same_v<T, float>) {
        // Keep the ends of each 32-lane group separate when using DPP.
        unsigned shifted = __builtin_amdgcn_mov_dpp(__float_as_uint(value), Up ? 0x138 : 0x130, 15, 15, false);
        return (threadIdx.x & 31u) == (Up ? 0u : 31u) ? value : __uint_as_float(shifted);
    }
    if constexpr (Up)
        return __shfl_up(value, 1, 32);
    else
        return __shfl_down(value, 1, 32);
#else
    if constexpr (Up)
        return __shfl_up_sync(0xffffffff, value, 1);
    else
        return __shfl_down_sync(0xffffffff, value, 1);
#endif
}

template <bool Native = false, class T> __device__ __forceinline__ void analysis_x(T& even, T& odd) {
    odd = madd(CDF97::alpha<T>, even + neighbor<false, Native>(even), odd);
    even = madd(CDF97::beta<T>, odd + neighbor<true, Native>(odd), even);
    odd = madd(CDF97::gamma<T>, even + neighbor<false, Native>(even), odd);
    even = madd(CDF97::delta<T>, odd + neighbor<true, Native>(odd), even);
    even *= CDF97::scale<T>;
    odd *= -CDF97::inv_scale<T>; // Waltz high-pass sign, unlike JPEG2000's convention.
}

template <bool Native = false, class T> __device__ __forceinline__ void synthesis_x(T& even, T& odd) {
    even *= CDF97::inv_scale<T>;
    odd *= -CDF97::scale<T>;
    even = madd(-CDF97::delta<T>, odd + neighbor<true, Native>(odd), even);
    odd = madd(-CDF97::gamma<T>, even + neighbor<false, Native>(even), odd);
    even = madd(-CDF97::beta<T>, odd + neighbor<true, Native>(odd), even);
    odd = madd(-CDF97::alpha<T>, even + neighbor<false, Native>(even), odd);
}

// XY applies the Y normalization when forming pairs for X. Z normalizes
// once the four lifting steps are complete.
template <int P, class T> __device__ __forceinline__ void lift_forward(T (&even)[P], T (&odd)[P]) {
#pragma unroll
    for (int j = 0; j < P - 1; ++j) odd[j] = madd(CDF97::alpha<T>, even[j] + even[j + 1], odd[j]);
#pragma unroll
    for (int j = 1; j < P - 1; ++j) even[j] = madd(CDF97::beta<T>, odd[j - 1] + odd[j], even[j]);
#pragma unroll
    for (int j = 1; j < P - 2; ++j) odd[j] = madd(CDF97::gamma<T>, even[j] + even[j + 1], odd[j]);
#pragma unroll
    for (int j = 2; j < P - 2; ++j) even[j] = madd(CDF97::delta<T>, odd[j - 1] + odd[j], even[j]);
}

template <int P, class T> __device__ __forceinline__ void analysis_z(T (&even)[P], T (&odd)[P]) {
    lift_forward(even, odd);
#pragma unroll
    for (int j = 2; j < P - 2; ++j) {
        even[j] *= CDF97::scale<T>;
        odd[j] *= -CDF97::inv_scale<T>;
    }
}

// The first and last sums use the original high samples. Keep the explicit
// FMA at both numerical tile endpoints to match the CPU rounding order.
template <int P, class T> __device__ __forceinline__ void lift_inverse(T (&even)[P], T (&odd)[P]) {
    const T first_high = odd[0], last_high = odd[P - 1];
#pragma unroll
    for (int j = 0; j < P; ++j) {
        even[j] *= CDF97::inv_scale<T>;
        odd[j] *= -CDF97::scale<T>;
    }
#pragma unroll
    for (int j = 1; j < P; ++j) {
        const T high_sum = j == 1       ? madd(first_high, -CDF97::scale<T>, odd[1])
                           : j == P - 1 ? madd(last_high, -CDF97::scale<T>, odd[P - 2])
                                        : odd[j - 1] + odd[j];
        even[j] = madd(-CDF97::delta<T>, high_sum, even[j]);
    }
#pragma unroll
    for (int j = 1; j < P - 1; ++j) odd[j] = madd(-CDF97::gamma<T>, even[j] + even[j + 1], odd[j]);
#pragma unroll
    for (int j = 2; j < P - 1; ++j) even[j] = madd(-CDF97::beta<T>, odd[j - 1] + odd[j], even[j]);
#pragma unroll
    for (int j = 2; j < P - 2; ++j) odd[j] = madd(-CDF97::alpha<T>, even[j] + even[j + 1], odd[j]);
}

} // namespace warp97

namespace halo3d {
using namespace warp97;

// HIP uses 32-bit offsets for FP64, within the archive's element limit.
template <class T> using HaloOffset = std::conditional_t<WALTZ_HIP && std::is_same_v<T, double>, uint32_t, size_t>;

__host__ __device__ inline int periodic_mirror(int p, int n) {
    if (n <= 1) return 0;
    int r = p % (2 * n - 2);
    if (r < 0) r += 2 * n - 2;
    return r < n ? r : 2 * n - 2 - r;
}

__host__ __device__ inline int mirror(int p, int n) {
    if (n <= 1) return 0;
    // Uniform fast path: the largest supported tile overreads by <128.
    // For n>=128 at most one reflection suffices; keep periodic tiny axes.
    if (n >= 128) {
        const int u = p < 0 ? -p : p;
        return u < n ? u : 2 * n - 2 - u;
    }
    return periodic_mirror(p, n);
}

__host__ __device__ inline int coeff(int p, int n) {
    // Inverse coefficient addressing deliberately uses the smaller periodic
    // expression. Adding the forward fast branch raises inverse live registers
    // and regresses short-Z cases in the isolated transform measurements.
    const int r = periodic_mirror(p, n);
    return r / 2 + (r % 2 ? (n + 1) / 2 : 0);
}

template <bool SingleFold> __host__ __device__ inline int inverse_coeff(int p, int n) {
    if constexpr (SingleFold) {
        // Host dispatch proves n >= 64 and the inverse tile overread < 64.
        // Reflection has even period, so it preserves sample parity.
        const int u = p < 0 ? -p : p;
        const int r = u < n ? u : 2 * n - 2 - u;
        return r / 2 + ((p & 1) ? (n + 1) / 2 : 0);
    } else
        return coeff(p, n);
}

// XY transforms of halo-expanded Z planes -> one CTA barrier -> Z lifting.
// Useful tile: 56 x 8 x Z. Input footprint: 64 x 16 x (Z+8).
// Shared memory holds only useful XY coefficients, not the full raw footprint.
template <int tilez, class T, class Emit>
__global__ void forward(const T* __restrict__ src, int nx, int ny, int nz, Emit emit) {
    static_assert(tilez >= 2 && tilez <= 64 && tilez % 2 == 0, "bounded even halo tile required");
    extern __shared__ __align__(16) unsigned char halo_storage[];
    T* xy_planes = reinterpret_cast<T*>(halo_storage);
    constexpr int z_pairs = tilez / 2 + 4, tile_area = 56 * 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int lane_x = int(blockIdx.x) * 56 + 2 * lane - 4, halo_y = int(blockIdx.y) * 8 - 4;
    const int halo_z = int(blockIdx.z) * tilez - 4;
    const int x0 = mirror(lane_x, nx), x1 = mirror(lane_x + 1, nx);
    const size_t plane_stride = size_t(nx) * ny;
    // Y and Z halo offsets are shared by all columns and warps in this CTA.
    __shared__ halo3d::HaloOffset<T> y_offsets[16], z_offsets[tilez + 8];
    if (threadIdx.x < 16) y_offsets[threadIdx.x] = size_t(mirror(halo_y + int(threadIdx.x), ny)) * nx;
    if (threadIdx.x < tilez + 8) z_offsets[threadIdx.x] = size_t(mirror(halo_z + int(threadIdx.x), nz)) * plane_stride;
    __syncthreads();
    const int halo_x = int(blockIdx.x) * 56 - 4;
    const bool can_load_pair = halo_x >= 0 && halo_x + 64 <= nx && halo_y >= 0 && halo_y + 16 <= ny && halo_z >= 0 &&
                              halo_z + tilez + 8 <= nz && !(nx & 1) &&
                              (reinterpret_cast<std::uintptr_t>(src) % (2 * sizeof(T)) == 0);
    for (int window_z = warp; window_z < tilez + 8; window_z += blockDim.x / 32) {
        const auto plane_offset = z_offsets[window_z];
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
                const auto even_offset = plane_offset + y_offsets[2 * j];
                const auto odd_offset = plane_offset + y_offsets[2 * j + 1];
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
            analysis_x<true>(ll, hl);
            analysis_x<true>(lh, hh);
            if (lane >= 2 && lane < 30) {
                const int tile_offset = window_z * tile_area + (j - 2) * 56 + lane - 2;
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
                even_z[j] = xy_planes[(2 * j) * tile_area + column];
                odd_z[j] = xy_planes[(2 * j + 1) * tile_area + column];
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

// Z inverse over the XY coefficient halo -> one CTA barrier -> XY inverse.
// Shared footprint: 64 x 16 x Z; no inter-CTA dependencies.
template <int Z, class T, class Emit, bool SingleFold = false>
__global__
#if WALTZ_HIP
__launch_bounds__(WALTZ_DCU_TUNED ? 512 : 256)
#endif
void inverse(const T* __restrict__ src, int nx, int ny, int nz, Emit emit) {
    static_assert(Z >= 2 && Z <= 64 && Z % 2 == 0, "bounded even halo tile required");
    extern __shared__ __align__(16) unsigned char halo_storage[];
    T* sm = reinterpret_cast<T*>(halo_storage);
    constexpr int P = Z / 2 + 4, XY = 64 * 16;
    const int halo_x = int(blockIdx.x) * 56 - 4, halo_y = int(blockIdx.y) * 8 - 4;
    const int halo_z = int(blockIdx.z) * Z - 4;
    const size_t plane_stride = size_t(nx) * ny;
    // Reflected row and plane offsets are common to the entire X tile.
    // Reuse the unconsumed first even Y row of each Z slice for addressing.
    auto* y_offsets = reinterpret_cast<halo3d::HaloOffset<T>*>(sm);
    auto plane_offset = [sm](unsigned i) -> halo3d::HaloOffset<T>& {
        return reinterpret_cast<halo3d::HaloOffset<T>*>(sm + (1 + i / 16) * XY)[i % 16];
    };
    if (threadIdx.x < 16)
        y_offsets[threadIdx.x] = size_t(inverse_coeff<SingleFold>(halo_y + int(threadIdx.x), ny)) * nx;
    if (threadIdx.x < Z + 8)
        plane_offset(threadIdx.x) = size_t(inverse_coeff<SingleFold>(halo_z + int(threadIdx.x), nz)) * plane_stride;
    __syncthreads();
    // Each warp reads a contiguous low-X or high-X row. Keep that layout
    // in shared memory so the XY shuffles load both bands at unit stride.
    // The first even Y coefficient cannot reach the four retained synthesis
    // pairs. Its adjacent odd row still feeds the first inverse lifting step.
    for (int c = threadIdx.x + 64; c < XY; c += blockDim.x) {
        const int x = inverse_coeff<SingleFold>(halo_x + 2 * (c % 32) + (c % 64) / 32, nx);
        const auto at = y_offsets[c / 64] + x;
        T even_z[P], odd_z[P];
#pragma unroll
        for (int j = 0; j < P; ++j) {
            even_z[j] = src[plane_offset(2 * j) + at];
            odd_z[j] = src[plane_offset(2 * j + 1) + at];
        }
        warp97::lift_inverse(even_z, odd_z);
#pragma unroll
        for (int j = 2; j < P - 2; ++j) {
            sm[(2 * j - 4) * XY + c] = even_z[j];
            sm[(2 * j - 3) * XY + c] = odd_z[j];
        }
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int ix = halo_x + 2 * lane;
    for (int k = warp; k < Z && halo_z + 4 + k < nz; k += blockDim.x / 32) {
        T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int at = k * XY + 2 * j * 64 + lane;
            T low_y0 = j ? sm[at] : T(0), low_y1 = j ? sm[at + 32] : T(0);
            T high_y0 = sm[at + 64], high_y1 = sm[at + 96];
            synthesis_x<true>(low_y0, low_y1);
            synthesis_x<true>(high_y0, high_y1);
            even_y0[j] = low_y0;
            even_y1[j] = low_y1;
            odd_y0[j] = high_y0;
            odd_y1[j] = high_y1;
        }
        warp97::lift_inverse(even_y0, odd_y0);
        warp97::lift_inverse(even_y1, odd_y1);
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            const int y = halo_y + 2 * j;
            const size_t at = size_t(halo_z + 4 + k) * plane_stride + size_t(y) * nx + ix;
            if (lane >= 2 && lane < 30 && ix < nx) {
                if (y < ny) {
                    emit(even_y0[j], at);
                    if (ix + 1 < nx) emit(even_y1[j], at + 1);
                }
                if (y + 1 < ny) {
                    emit(odd_y0[j], at + nx);
                    if (ix + 1 < nx) emit(odd_y1[j], at + nx + 1);
                }
            }
        }
    }
}

// Advance along Y, retaining the overlapping Z synthesis in shared memory.
template <int Z, class T, class Emit, bool SingleFold = false>
__global__
#if WALTZ_HIP
__launch_bounds__(WALTZ_DCU_TUNED ? 512 : 256)
#else
__launch_bounds__(512, 2)
#endif
void slide_i(const T* __restrict__ src, int nx, int ny, int nz, Emit emit, int count) {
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
    if (threadIdx.x < 8 * count + 8)
        y_offsets[threadIdx.x] = unsigned(inverse_coeff<true>(first_halo_y + threadIdx.x, ny)) * nx;
    if (threadIdx.x < Z + 8)
        z_offsets[threadIdx.x] = unsigned(inverse_coeff<true>(halo_z + threadIdx.x, nz)) * plane_stride;
    __syncthreads();
#pragma unroll 1
    for (int r = 0; r < count; r++) {
        const int halo_y = first_halo_y + 8 * r;
        if (halo_y + 4 >= ny) break;
        if (r) __syncthreads();
        for (int nc = threadIdx.x + (r ? 512 : 64); nc < 1024; nc += blockDim.x) {
            const int x = inverse_coeff<true>(halo_x + 2 * (nc % 32) + (nc % 64) / 32, nx);
            const unsigned at = y_offsets[8 * r + nc / 64] + x;
            const int c = ((8 * r + nc / 64 - 1) % 15) * 64 + nc % 64;
            T even_z[P], odd_z[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                even_z[j] = src[z_offsets[2 * j] + at];
                odd_z[j] = src[z_offsets[2 * j + 1] + at];
            }
            warp97::lift_inverse(even_z, odd_z);
#pragma unroll
            for (int j = 2; j < P - 2; ++j) {
                sm[(2 * j - 4) * XY + c] = even_z[j];
                sm[(2 * j - 3) * XY + c] = odd_z[j];
            }
        }
        __syncthreads();
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        const int ix = halo_x + 2 * lane;
        for (int k = warp; k < Z && halo_z + 4 + k < nz; k += blockDim.x / 32) {
            T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int at = k * XY + ((8 * r + 2 * j + 14) % 15) * 64 + lane;
                const int odd = k * XY + ((8 * r + 2 * j) % 15) * 64 + lane;
                T low_y0 = j ? sm[at] : T(0), low_y1 = j ? sm[at + 32] : T(0);
                T high_y0 = sm[odd], high_y1 = sm[odd + 32];
                synthesis_x<true>(low_y0, low_y1);
                synthesis_x<true>(high_y0, high_y1);
                even_y0[j] = low_y0;
                even_y1[j] = low_y1;
                odd_y0[j] = high_y0;
                odd_y1[j] = high_y1;
            }
            warp97::lift_inverse(even_y0, odd_y0);
            warp97::lift_inverse(even_y1, odd_y1);
#pragma unroll
            for (int j = 2; j < 6; ++j) {
                const int y = halo_y + 2 * j;
                const size_t at = size_t(halo_z + 4 + k) * plane_stride + size_t(y) * nx + ix;
                if (lane >= 2 && lane < 30 && ix < nx) {
                    if (y < ny) {
                        emit(even_y0[j], at);
                        if (ix + 1 < nx) emit(even_y1[j], at + 1);
                    }
                    if (y + 1 < ny) {
                        emit(odd_y0[j], at + nx);
                        if (ix + 1 < nx) emit(odd_y1[j], at + nx + 1);
                    }
                }
            }
        }
    }
}

} // namespace halo3d

// Coarse levels use the original volume pitch and read the previous low band.

namespace WALTZ::allhalo {
using namespace warp97;

template <int tilez, class T, class Emit> __global__ void forward_xyz(Read<T> src, dim3 n, Emit emit) {
    extern __shared__ __align__(16) unsigned char memory[];
    T* xy_planes = reinterpret_cast<T*>(memory);
    constexpr int z_pairs = tilez / 2 + 4, tile_area = 56 * 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int lane_x = int(blockIdx.x) * 56 + 2 * lane - 4, halo_y = int(blockIdx.y) * 8 - 4,
              halo_z = int(blockIdx.z) * tilez - 4;
    const int x0 = halo3d::mirror(lane_x, n.x), x1 = halo3d::mirror(lane_x + 1, n.x);
    for (int window_z = warp; window_z < tilez + 8; window_z += blockDim.x / 32) {
        const int z = halo3d::mirror(halo_z + window_z, n.z);
        T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int y0 = halo3d::mirror(halo_y + 2 * j, n.y), y1 = halo3d::mirror(halo_y + 2 * j + 1, n.y);
            even_y0[j] = src.get(x0, y0, z);
            even_y1[j] = src.get(x1, y0, z);
            odd_y0[j] = src.get(x0, y1, z);
            odd_y1[j] = src.get(x1, y1, z);
        }
        lift_forward(even_y0, odd_y0);
        lift_forward(even_y1, odd_y1);
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            T ll = even_y0[j] * CDF97::scale<T>, hl = even_y1[j] * CDF97::scale<T>;
            T lh = odd_y0[j] * (-CDF97::inv_scale<T>), hh = odd_y1[j] * (-CDF97::inv_scale<T>);
            analysis_x<true>(ll, hl);
            analysis_x<true>(lh, hh);
            if (lane >= 2 && lane < 30) {
                const int tile_offset = window_z * tile_area + (j - 2) * 56 + lane - 2;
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
        const int global_x = int(blockIdx.x) * 56 + 2 * (local_x % 28) + local_x / 28,
                  global_y = int(blockIdx.y) * 8 + 2 * (local_y % 4) + local_y / 4;
        if (global_x < n.x && global_y < n.y) {
            const int band_x = global_x / 2 + (global_x % 2 ? (n.x + 1) / 2 : 0),
                      band_y = global_y / 2 + (global_y % 2 ? (n.y + 1) / 2 : 0);
            T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
            for (int j = 0; j < z_pairs; ++j) {
                even_z[j] = xy_planes[2 * j * tile_area + column];
                odd_z[j] = xy_planes[(2 * j + 1) * tile_area + column];
            }
            warp97::analysis_z(even_z, odd_z);
#pragma unroll
            for (int j = 2; j < z_pairs - 2; ++j) {
                const int global_z = halo_z + 2 * j, low_z = global_z / 2, high_z = (n.z + 1) / 2 + low_z;
                if (global_z < n.z) emit(even_z[j], src.index(band_x, band_y, low_z), band_x, band_y, low_z);
                if (global_z + 1 < n.z) emit(odd_z[j], src.index(band_x, band_y, high_z), band_x, band_y, high_z);
            }
        }
    }
}

template <int Z, class T, class Emit, bool SingleFold = false>
__global__
#if WALTZ_HIP
__launch_bounds__(WALTZ_DCU_TUNED ? 512 : 256)
#endif
void inverse_xyz(Read<T> src, dim3 n, Emit emit) {
    extern __shared__ __align__(16) unsigned char memory[];
    T* sm = reinterpret_cast<T*>(memory);
    constexpr int P = Z / 2 + 4, XY = 64 * 16;
    const int halo_x = int(blockIdx.x) * 56 - 4, halo_y = int(blockIdx.y) * 8 - 4, halo_z = int(blockIdx.z) * Z - 4;
    const size_t plane_stride = size_t(src.full.x) * src.full.y;
    // Reuse the unconsumed first even Y row of each Z slice for addressing.
    auto* y_offsets = reinterpret_cast<halo3d::HaloOffset<T>*>(sm);
    auto plane_offset = [sm](unsigned i) -> halo3d::HaloOffset<T>& {
        return reinterpret_cast<halo3d::HaloOffset<T>*>(sm + (1 + i / 16) * XY)[i % 16];
    };
    if (threadIdx.x < 16)
        y_offsets[threadIdx.x] = size_t(halo3d::inverse_coeff<SingleFold>(halo_y + int(threadIdx.x), n.y)) * src.full.x;
    if (threadIdx.x < Z + 8)
        plane_offset(threadIdx.x) =
            size_t(halo3d::inverse_coeff<SingleFold>(halo_z + int(threadIdx.x), n.z)) * plane_stride;
    __syncthreads();
    // Each warp reads a contiguous low-X or high-X row. Keep that layout
    // in shared memory so the XY shuffles load both bands at unit stride.
    // The first even Y coefficient cannot reach the four retained synthesis
    // pairs. Its adjacent odd row still feeds the first inverse lifting step.
    for (int c = threadIdx.x + 64; c < XY; c += blockDim.x) {
        const int x = halo3d::inverse_coeff<SingleFold>(halo_x + 2 * (c % 32) + (c % 64) / 32, n.x);
        const auto row = y_offsets[c / 64];
        const auto at = row + x;
        const T* low_xy =
            src.low && x < int(src.low_dims.x) && row < size_t(src.low_dims.y) * src.full.x ? src.low : src.base;
        const size_t low_end = size_t(src.low_dims.z) * plane_stride;
        T even_z[P], odd_z[P];
#pragma unroll
        for (int j = 0; j < P; ++j) {
            const auto even = plane_offset(2 * j), odd = plane_offset(2 * j + 1);
            even_z[j] = (even < low_end ? low_xy : src.base)[even + at];
            odd_z[j] = (odd < low_end ? low_xy : src.base)[odd + at];
        }
        warp97::lift_inverse(even_z, odd_z);
#pragma unroll
        for (int j = 2; j < P - 2; ++j) {
            sm[(2 * j - 4) * XY + c] = even_z[j];
            sm[(2 * j - 3) * XY + c] = odd_z[j];
        }
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, x = halo_x + 2 * lane;
    for (int k = warp; k < Z && halo_z + 4 + k < n.z; k += blockDim.x / 32) {
        const int z = halo_z + 4 + k;
        T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int at = k * XY + 2 * j * 64 + lane;
            T low_y0 = j ? sm[at] : T(0), low_y1 = j ? sm[at + 32] : T(0);
            T high_y0 = sm[at + 64], high_y1 = sm[at + 96];
            synthesis_x<true>(low_y0, low_y1);
            synthesis_x<true>(high_y0, high_y1);
            even_y0[j] = low_y0;
            even_y1[j] = low_y1;
            odd_y0[j] = high_y0;
            odd_y1[j] = high_y1;
        }
        warp97::lift_inverse(even_y0, odd_y0);
        warp97::lift_inverse(even_y1, odd_y1);
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            const int y = halo_y + 2 * j;
            if (lane >= 2 && lane < 30 && x < n.x) {
                if (y < n.y) {
                    emit(even_y0[j], src.index(x, y, z));
                    if (x + 1 < n.x) emit(even_y1[j], src.index(x + 1, y, z));
                }
                if (y + 1 < n.y) {
                    emit(odd_y0[j], src.index(x, y + 1, z));
                    if (x + 1 < n.x) emit(odd_y1[j], src.index(x + 1, y + 1, z));
                }
            }
        }
    }
}

// The tile origin is inside the active axis and its halo is bounded by
// TileExtent. Short axes use periodic reflection for repeated folds.
template <int TileExtent, bool Inverse> __device__ __forceinline__ int plane_sample(int p, int n) {
    int r;
    if (n >= TileExtent) {
        const int u = abs(p);
        r = min(u, 2 * (n - 1) - u);
    } else {
        r = halo3d::periodic_mirror(p, n);
    }
    if constexpr (Inverse) return r / 2 + ((p & 1) ? (n + 1) / 2 : 0);
    return r;
}

template <class T, bool Inverse, class Emit, bool FlatGrid = false> __global__ void xy(Read<T> src, dim3 n, Emit emit) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int warps_per_block = blockDim.x / 32;
    int tile_x = blockIdx.x, tile_y = blockIdx.y;
    int z = int(blockIdx.z) * warps_per_block + warp;
    // Two adjacent XY tiles fill a physical wave when Z has only one plane.
    if (use_wave64 && n.z == 1) {
        const unsigned tile_pairs = ((n.x + 55) / 56 + 1) / 2;
        tile_x = 2 * int(FlatGrid ? blockIdx.x % tile_pairs : blockIdx.x) + warp;
        if constexpr (FlatGrid) tile_y = blockIdx.x / tile_pairs;
        z = 0;
    } else if constexpr (FlatGrid) {
        const unsigned tiles_x = (n.x + 55) / 56;
        tile_x = blockIdx.x % tiles_x;
        tile_y = blockIdx.x / tiles_x;
    } else if constexpr (!Inverse || use_wave64) {
        // Transpose the warp mapping inside complete axis-by-Z groups. Adjacent
        // warps read overlapping halo rows/columns. Partial groups retain the
        // original one-to-one mapping and the original legal grid dimensions.
        const int group = int(blockIdx.x) / warps_per_block * warps_per_block;
        const int first_z = int(blockIdx.z) * warps_per_block;
        if (group + warps_per_block <= int(gridDim.x) && first_z + warps_per_block <= int(n.z)) {
            tile_x = group + warp;
            z = first_z + int(blockIdx.x) - group;
        }
    }
    using Offset = std::conditional_t<use_wave64, uint32_t, size_t>;
    __shared__ Offset y_offsets[16];
    if constexpr (Inverse) {
        if (threadIdx.x < 16) {
            const int y = tile_y * 8 - 4 + int(threadIdx.x);
            y_offsets[threadIdx.x] = size_t(plane_sample<16, true>(y, n.y)) * src.full.x;
        }
        __syncthreads();
    }
    if (z >= int(n.z) || (WALTZ_HIP && tile_x * 56 >= int(n.x))) return;
    const int halo_x = tile_x * 56 - 4, halo_y = tile_y * 8 - 4, x = halo_x + 2 * lane;
    const int x0 = plane_sample<64, Inverse>(x, n.x), x1 = plane_sample<64, Inverse>(x + 1, n.x);
    const size_t plane_offset = size_t(z) * src.full.x * src.full.y;
    const T* input_plane = src.base + plane_offset;
    // XY lifting keeps Z fixed. Only even X / even Y reads belong to the
    // previous low quadrant, including after parity-preserving reflection.
    const T* low_plane = Inverse && src.low ? src.low + plane_offset : input_plane;
    // Forward row loads share a contiguous, aligned pair in every interior tile.
    const bool can_load_pair = use_wave64 && !Inverse && halo_x >= 0 && halo_x + 64 <= int(n.x) && !(src.full.x & 1) &&
                               !(reinterpret_cast<uintptr_t>(input_plane) % (2 * sizeof(T)));
    T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const Offset even_offset =
            Inverse ? y_offsets[2 * j] : size_t(plane_sample<16, Inverse>(halo_y + 2 * j, n.y)) * src.full.x;
        const Offset odd_offset =
            Inverse ? y_offsets[2 * j + 1] : size_t(plane_sample<16, Inverse>(halo_y + 2 * j + 1, n.y)) * src.full.x;
        if (can_load_pair) {
            using Pair = std::conditional_t<std::is_same_v<T, float>, float2, double2>;
            const Pair even_pair =
                *reinterpret_cast<const Pair*>(input_plane + even_offset + x);
            const Pair odd_pair =
                *reinterpret_cast<const Pair*>(input_plane + odd_offset + x);
            even_y0[j] = even_pair.x;
            even_y1[j] = even_pair.y;
            odd_y0[j] = odd_pair.x;
            odd_y1[j] = odd_pair.y;
        } else {
            even_y0[j] = low_plane[even_offset + x0];
            even_y1[j] = input_plane[even_offset + x1];
            odd_y0[j] = input_plane[odd_offset + x0];
            odd_y1[j] = input_plane[odd_offset + x1];
        }
        if constexpr (Inverse) {
            synthesis_x(even_y0[j], even_y1[j]);
            synthesis_x(odd_y0[j], odd_y1[j]);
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
        const int y = halo_y + 2 * j;
        if constexpr (Inverse) {
            if (lane >= 2 && lane < 30 && x < n.x) {
                if (y < n.y) {
                    emit(even_y0[j], src.index(x, y, z));
                    if (x + 1 < n.x) emit(even_y1[j], src.index(x + 1, y, z));
                }
                if (y + 1 < n.y) {
                    emit(odd_y0[j], src.index(x, y + 1, z));
                    if (x + 1 < n.x) emit(odd_y1[j], src.index(x + 1, y + 1, z));
                }
            }
        } else {
            T ll = even_y0[j] * CDF97::scale<T>, hl = even_y1[j] * CDF97::scale<T>;
            T lh = odd_y0[j] * (-CDF97::inv_scale<T>), hh = odd_y1[j] * (-CDF97::inv_scale<T>);
            analysis_x(ll, hl);
            analysis_x(lh, hh);
            if (lane >= 2 && lane < 30 && x < n.x) {
                const int low_x = x / 2, high_x = (n.x + 1) / 2 + low_x, low_y = y / 2, high_y = (n.y + 1) / 2 + low_y;
                if (y < n.y) {
                    emit(ll, src.index(low_x, low_y, z), low_x, low_y, z);
                    if (x + 1 < n.x) emit(hl, src.index(high_x, low_y, z), high_x, low_y, z);
                }
                if (y + 1 < n.y) {
                    emit(lh, src.index(low_x, high_y, z), low_x, high_y, z);
                    if (x + 1 < n.x) emit(hh, src.index(high_x, high_y, z), high_x, high_y, z);
                }
            }
        }
    }
}

template <int tilez, class T, bool Inverse, class Emit, int Step = tilez>
__global__ void zline(Read<T> src, dim3 n, Emit emit) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t plane_stride = size_t(n.x) * n.y;
    // All columns in a CTA reference the same reflected Z planes.
    using Offset = std::conditional_t<use_wave64, uint32_t, size_t>;
    __shared__ Offset even_z_offsets[Step / 2 + 4], odd_z_offsets[Step / 2 + 4];
    if (threadIdx.x < Step / 2 + 4) {
        const int input_z = int(blockIdx.y) * Step - 4 + 2 * threadIdx.x;
        even_z_offsets[threadIdx.x] = size_t(plane_sample<Step + 4, Inverse>(input_z, n.z)) * plane_stride;
        odd_z_offsets[threadIdx.x] = size_t(plane_sample<Step + 4, Inverse>(input_z + 1, n.z)) * plane_stride;
    }
    __syncthreads();
    if (column >= plane_stride) return;
    const int x = column % n.x, y = column / n.x;
    // Plane Z passes always cover the full XY grid. A reflected even sample
    // addresses the low Z band, and an odd sample always addresses the base.
    const T* low = Inverse && src.low ? src.low : src.base;
    constexpr int z_pairs = tilez / 2 + 4;
    // Adjacent lifting microtiles share the four pairs of input halo.
    static_assert(Step % tilez == 0);
    T prev_even[4], prev_odd[4];
#pragma unroll 1
    for (int step = 0; step < Step / tilez; ++step) {
        const int start_z = int(blockIdx.y) * Step + step * tilez;
        if (start_z >= n.z) break;
        const int halo_z = start_z - 4;
        T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
        for (int j = 0; j < z_pairs; ++j) {
            if (j < 4 && step) {
                even_z[j] = prev_even[j];
                odd_z[j] = prev_odd[j];
            } else {
                const int pair = step * (tilez / 2) + j;
                even_z[j] = low[even_z_offsets[pair] + column];
                odd_z[j] = src.base[odd_z_offsets[pair] + column];
            }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            prev_even[t] = even_z[z_pairs - 4 + t];
            prev_odd[t] = odd_z[z_pairs - 4 + t];
        }
        if constexpr (Inverse)
            warp97::lift_inverse(even_z, odd_z);
        else
            warp97::analysis_z(even_z, odd_z);
#pragma unroll
        for (int j = 2; j < z_pairs - 2; ++j) {
            const int z = halo_z + 2 * j;
            if constexpr (Inverse) {
                if (z < n.z) emit(even_z[j], size_t(z) * plane_stride + column);
                if (z + 1 < n.z) emit(odd_z[j], size_t(z + 1) * plane_stride + column);
            } else {
                const int low_z = z / 2, high_z = (n.z + 1) / 2 + low_z;
                if (z < n.z) emit(even_z[j], size_t(low_z) * plane_stride + column, x, y, low_z);
                if (z + 1 < n.z) emit(odd_z[j], size_t(high_z) * plane_stride + column, x, y, high_z);
            }
        }
    }
}

template <class T, bool Forward, class Emit> __global__ void identity(Read<T> src, dim3 n, Emit emit) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(n.x) * n.y * n.z) return;
    const int x = i % n.x, y = (i / n.x) % n.y, z = i / (size_t(n.x) * n.y);
    if constexpr (Forward)
        emit(src.get(x, y, z), src.index(x, y, z), x, y, z);
    else
        emit(src.get(x, y, z), src.index(x, y, z));
}

inline dim3 shrink(dim3 d, int axes) {
    if (axes != 1) {
        d.x = (d.x + 1) / 2;
        d.y = (d.y + 1) / 2;
    }
    if (axes != 2) d.z = (d.z + 1) / 2;
    return d;
}

} // namespace WALTZ::allhalo

#if !WALTZ_HIP
// CUDA lossless decoding marks active Morton blocks for sparse synthesis.
namespace WALTZ::sparse {
using U = unsigned;

struct Map {
    U* live;
    U nx, ny, bx, by, bz;

    // For a clipped Morton block the linear origin includes the last slab/row
    // extents. A 256-symbol subchunk can straddle multiple such Morton blocks.
    __device__ __forceinline__ U morton_block_index(U p, U nz) const {
        U plane = nx * ny, zb = (p / plane) / bz, dz = min(bz, nz - zb * bz);
        p -= zb * bz * plane;
        U yb = (p / (nx * dz)) / 16, dy = min(16u, ny - yb * 16);
        p -= yb * 16 * nx * dz;
        return (zb * by + yb) * bx + p / (16 * dy * dz);
    }

    __device__ __forceinline__ void unpack(U p, U end, U nz) const {
        if (((nx | ny) & 15u) == 0 && nz % bz == 0) {
            U i = (p >> 8) / bz;
            atomicOr(live + i, 1u);
            return;
        }
        U a = morton_block_index(p, nz), b = morton_block_index(end, nz);
        for (U i = a; i <= b; i++) atomicOr(live + i, 1u);
    }
};

inline thread_local Map input{};

struct ScopedMap {
    explicit ScopedMap(const Map& map) { input = map; }

    ~ScopedMap() { input = {}; }
};
} // namespace WALTZ::sparse
#endif
