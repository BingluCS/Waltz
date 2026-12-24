#pragma once

#include "runtime.cuh"
#include "format/Layout.hpp"
#include <cstdint>
#include <type_traits>

#define CDF97_MAX_LEVELS 5

namespace CDF97 {
template <typename T>
WALTZ::gpu::Error set_quant_params(uint16_t* qint_z, uint32_t* sign_bm, T* iquant, const uint16_t* rank_table,
                                   dim3 dims, uint32_t q_bz, double q, uint32_t* qout_idx, int32_t* qout_val,
                                   unsigned int* qout_cnt, uint32_t qout_cap, WALTZ::gpu::Stream stream);
} // namespace CDF97

namespace WALTZ::allhalo {

enum class CoefficientLayout { Contiguous, Compression, Decode };

template <class T, bool Regular>
void dwt2d(const T* input, T* data, T* scratch, dim3 full, int levels, gpu::Stream stream);

template <class T, bool Regular>
void dwt3d(const T* input, T* data, T* scratch, T* coefficients, dim3 full, int lxy, int lz, bool dyadic, gpu::Stream stream);

template <CoefficientLayout Layout, class T, class Final>
void idwt2d(T* coefficients, T* data, T* scratch, dim3 full, int levels, Final final, gpu::Stream stream);

template <CoefficientLayout Layout, class T, class Final>
void idwt3d(T* coefficients, T* data, T* scratch, dim3 full, int lxy, int lz, bool dyadic, Final final, gpu::Stream stream);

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

template <bool Native = false, class T> __device__ __forceinline__ void analysis_x(T& e, T& o) {
    o = madd(CDF97::alpha<T>, e + neighbor<false, Native>(e), o);
    e = madd(CDF97::beta<T>, o + neighbor<true, Native>(o), e);
    o = madd(CDF97::gamma<T>, e + neighbor<false, Native>(e), o);
    e = madd(CDF97::delta<T>, o + neighbor<true, Native>(o), e);
    e *= CDF97::scale<T>;
    o *= -CDF97::inv_scale<T>; // Waltz high-pass sign, unlike JPEG2000's convention.
}

template <bool Native = false, class T> __device__ __forceinline__ void synthesis_x(T& e, T& o) {
    e *= CDF97::inv_scale<T>;
    o *= -CDF97::scale<T>;
    e = madd(-CDF97::delta<T>, o + neighbor<true, Native>(o), e);
    o = madd(-CDF97::gamma<T>, e + neighbor<false, Native>(e), o);
    e = madd(-CDF97::beta<T>, o + neighbor<true, Native>(o), e);
    o = madd(-CDF97::alpha<T>, e + neighbor<false, Native>(e), o);
}

// XY applies the Y normalization when forming pairs for X. Z normalizes
// once the four lifting steps are complete.
template <int P, class T> __device__ __forceinline__ void lift_forward(T (&e)[P], T (&o)[P]) {
#pragma unroll
    for (int j = 0; j < P - 1; ++j) o[j] = madd(CDF97::alpha<T>, e[j] + e[j + 1], o[j]);
#pragma unroll
    for (int j = 1; j < P - 1; ++j) e[j] = madd(CDF97::beta<T>, o[j - 1] + o[j], e[j]);
#pragma unroll
    for (int j = 1; j < P - 2; ++j) o[j] = madd(CDF97::gamma<T>, e[j] + e[j + 1], o[j]);
#pragma unroll
    for (int j = 2; j < P - 2; ++j) e[j] = madd(CDF97::delta<T>, o[j - 1] + o[j], e[j]);
}

template <int P, class T> __device__ __forceinline__ void analysis_z(T (&e)[P], T (&o)[P]) {
    lift_forward(e, o);
#pragma unroll
    for (int j = 2; j < P - 2; ++j) {
        e[j] *= CDF97::scale<T>;
        o[j] *= -CDF97::inv_scale<T>;
    }
}

// The first and last sums use the original high samples. Keep the explicit
// FMA at both numerical tile endpoints to match the CPU rounding order.
template <int P, class T> __device__ __forceinline__ void lift_inverse(T (&e)[P], T (&o)[P]) {
    const T first = o[0], last = o[P - 1];
#pragma unroll
    for (int j = 0; j < P; ++j) {
        e[j] *= CDF97::inv_scale<T>;
        o[j] *= -CDF97::scale<T>;
    }
#pragma unroll
    for (int j = 1; j < P; ++j) {
        const T sum = j == 1       ? madd(first, -CDF97::scale<T>, o[1])
                      : j == P - 1 ? madd(last, -CDF97::scale<T>, o[P - 2])
                                   : o[j - 1] + o[j];
        e[j] = madd(-CDF97::delta<T>, sum, e[j]);
    }
#pragma unroll
    for (int j = 1; j < P - 1; ++j) o[j] = madd(-CDF97::gamma<T>, e[j] + e[j + 1], o[j]);
#pragma unroll
    for (int j = 2; j < P - 1; ++j) e[j] = madd(-CDF97::beta<T>, o[j - 1] + o[j], e[j]);
#pragma unroll
    for (int j = 2; j < P - 2; ++j) o[j] = madd(-CDF97::alpha<T>, e[j] + e[j + 1], o[j]);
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
template <int Z, class T, class Emit>
__global__ void forward(const T* __restrict__ src, int nx, int ny, int nz, Emit emit) {
    static_assert(Z >= 2 && Z <= 64 && Z % 2 == 0, "bounded even halo tile required");
    extern __shared__ __align__(16) unsigned char halo_storage[];
    T* sm = reinterpret_cast<T*>(halo_storage);
    constexpr int P = Z / 2 + 4, XY = 56 * 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int ix = int(blockIdx.x) * 56 + 2 * lane - 4, iy = int(blockIdx.y) * 8 - 4;
    const int z0 = int(blockIdx.z) * Z - 4;
    const int x0 = mirror(ix, nx), x1 = mirror(ix + 1, nx);
    const size_t plane = size_t(nx) * ny;
    // Y and Z halo offsets are shared by all columns and warps in this CTA.
    __shared__ halo3d::HaloOffset<T> row_offset[16], plane_offset[Z + 8];
    if (threadIdx.x < 16) row_offset[threadIdx.x] = size_t(mirror(iy + int(threadIdx.x), ny)) * nx;
    if (threadIdx.x < Z + 8) plane_offset[threadIdx.x] = size_t(mirror(z0 + int(threadIdx.x), nz)) * plane;
    __syncthreads();
    const int first_x = int(blockIdx.x) * 56 - 4;
    const bool adjacent = first_x >= 0 && first_x + 64 <= nx && iy >= 0 && iy + 16 <= ny && z0 >= 0 &&
                          z0 + Z + 8 <= nz && !(nx & 1) &&
                          (reinterpret_cast<std::uintptr_t>(src) % (2 * sizeof(T)) == 0);
    for (int k = warp; k < Z + 8; k += blockDim.x / 32) {
        const auto zo = plane_offset[k];
        T e0[8], o0[8], e1[8], o1[8];
        if (adjacent) {
            using Pair = std::conditional_t<std::is_same_v<T, float>, float2, double2>;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const Pair a = *reinterpret_cast<const Pair*>(src + zo + row_offset[2 * j] + ix);
                const Pair b = *reinterpret_cast<const Pair*>(src + zo + row_offset[2 * j + 1] + ix);
                e0[j] = a.x;
                e1[j] = a.y;
                o0[j] = b.x;
                o1[j] = b.y;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const auto a = zo + row_offset[2 * j];
                const auto b = zo + row_offset[2 * j + 1];
                e0[j] = src[a + x0];
                e1[j] = src[a + x1];
                o0[j] = src[b + x0];
                o1[j] = src[b + x1];
            }
        }
        lift_forward(e0, o0);
        lift_forward(e1, o1);
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            T ll = e0[j] * CDF97::scale<T>, hl = e1[j] * CDF97::scale<T>, lh = o0[j] * (-CDF97::inv_scale<T>),
              hh = o1[j] * (-CDF97::inv_scale<T>);
            analysis_x<true>(ll, hl);
            analysis_x<true>(lh, hh);
            if (lane >= 2 && lane < 30) {
                const int at = k * XY + (j - 2) * 56 + lane - 2;
                sm[at] = ll;
                sm[at + 28] = hl;
                sm[at + 4 * 56] = lh;
                sm[at + 4 * 56 + 28] = hh;
            }
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < XY; c += blockDim.x) {
        const int ry = c / 56, rx = c % 56;
        const int px = int(blockIdx.x) * 56 + 2 * (rx % 28) + (rx / 28);
        const int py = int(blockIdx.y) * 8 + 2 * (ry % 4) + (ry / 4);
        if (px >= nx || py >= ny) continue;
        const int ox = px / 2 + (px % 2 ? (nx + 1) / 2 : 0), oy = py / 2 + (py % 2 ? (ny + 1) / 2 : 0);
        const size_t out = size_t(oy) * nx + ox;
        T e[P], o[P];
#pragma unroll
        for (int j = 0; j < P; ++j) {
            e[j] = sm[(2 * j) * XY + c];
            o[j] = sm[(2 * j + 1) * XY + c];
        }
        warp97::analysis_z(e, o);
#pragma unroll
        for (int j = 2; j < P - 2; ++j) {
            const int z = z0 + 2 * j;
            if (z < nz) emit(e[j], size_t(z / 2) * plane + out, ox, oy, z / 2);
            if (z + 1 < nz) emit(o[j], size_t((nz + 1) / 2 + z / 2) * plane + out, ox, oy, (nz + 1) / 2 + z / 2);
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
    const int xbase = int(blockIdx.x) * 56 - 4, ybase = int(blockIdx.y) * 8 - 4;
    const int z0 = int(blockIdx.z) * Z - 4;
    const size_t plane = size_t(nx) * ny;
    // Reflected row and plane offsets are common to the entire X tile.
    // Reuse the unconsumed first even Y row of each Z slice for addressing.
    auto* rows = reinterpret_cast<halo3d::HaloOffset<T>*>(sm);
    auto plane_offset = [sm](unsigned i) -> halo3d::HaloOffset<T>& {
        return reinterpret_cast<halo3d::HaloOffset<T>*>(sm + (1 + i / 16) * XY)[i % 16];
    };
    if (threadIdx.x < 16) rows[threadIdx.x] = size_t(inverse_coeff<SingleFold>(ybase + int(threadIdx.x), ny)) * nx;
    if (threadIdx.x < Z + 8)
        plane_offset(threadIdx.x) = size_t(inverse_coeff<SingleFold>(z0 + int(threadIdx.x), nz)) * plane;
    __syncthreads();
    // Each warp reads a contiguous low-X or high-X row. Keep that layout
    // in shared memory so the XY shuffles load both bands at unit stride.
    // The first even Y coefficient cannot reach the four retained synthesis
    // pairs. Its adjacent odd row still feeds the first inverse lifting step.
    for (int c = threadIdx.x + 64; c < XY; c += blockDim.x) {
        const int x = inverse_coeff<SingleFold>(xbase + 2 * (c % 32) + (c % 64) / 32, nx);
        const auto at = rows[c / 64] + x;
        T e[P], o[P];
#pragma unroll
        for (int j = 0; j < P; ++j) {
            e[j] = src[plane_offset(2 * j) + at];
            o[j] = src[plane_offset(2 * j + 1) + at];
        }
        warp97::lift_inverse(e, o);
#pragma unroll
        for (int j = 2; j < P - 2; ++j) {
            sm[(2 * j - 4) * XY + c] = e[j];
            sm[(2 * j - 3) * XY + c] = o[j];
        }
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int ix = xbase + 2 * lane;
    for (int k = warp; k < Z; k += blockDim.x / 32) {
        if (z0 + 4 + k >= nz) continue; // Warp uniform.
        T e0[8], o0[8], e1[8], o1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int at = k * XY + 2 * j * 64 + lane;
            T el = j ? sm[at] : T(0), ol = j ? sm[at + 32] : T(0);
            T eh = sm[at + 64], oh = sm[at + 96];
            synthesis_x<true>(el, ol);
            synthesis_x<true>(eh, oh);
            e0[j] = el;
            e1[j] = ol;
            o0[j] = eh;
            o1[j] = oh;
        }
        warp97::lift_inverse(e0, o0);
        warp97::lift_inverse(e1, o1);
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            const int y = ybase + 2 * j;
            const size_t at = size_t(z0 + 4 + k) * plane + size_t(y) * nx + ix;
            if (lane >= 2 && lane < 30 && ix < nx) {
                if (y < ny) {
                    emit(e0[j], at);
                    if (ix + 1 < nx) emit(e1[j], at + 1);
                }
                if (y + 1 < ny) {
                    emit(o0[j], at + nx);
                    if (ix + 1 < nx) emit(o1[j], at + nx + 1);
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
    const int xbase = int(blockIdx.x) * 56 - 4, yb = int(blockIdx.y) * 8 * count - 4;
    const int z0 = int(blockIdx.z) * Z - 4;
    const size_t plane = size_t(nx) * ny;
    // Row zero cannot reach the retained synthesis pairs. Keep 15 live rows
    // per plane, and put the column-independent offsets outside this ring.
    auto* rows = reinterpret_cast<unsigned*>(sm + Z * XY);
    auto* po = rows + 4 * 8 + 8;
    if (threadIdx.x < 8 * count + 8) rows[threadIdx.x] = unsigned(inverse_coeff<true>(yb + threadIdx.x, ny)) * nx;
    if (threadIdx.x < Z + 8) po[threadIdx.x] = unsigned(inverse_coeff<true>(z0 + threadIdx.x, nz)) * plane;
    __syncthreads();
#pragma unroll 1
    for (int r = 0; r < count; r++) {
        const int ybase = yb + 8 * r;
        if (ybase + 4 >= ny) break;
        if (r) __syncthreads();
        for (int nc = threadIdx.x + (r ? 512 : 64); nc < 1024; nc += blockDim.x) {
            const int x = inverse_coeff<true>(xbase + 2 * (nc % 32) + (nc % 64) / 32, nx);
            const unsigned at = rows[8 * r + nc / 64] + x;
            const int c = ((8 * r + nc / 64 - 1) % 15) * 64 + nc % 64;
            T e[P], o[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                e[j] = src[po[2 * j] + at];
                o[j] = src[po[2 * j + 1] + at];
            }
            warp97::lift_inverse(e, o);
#pragma unroll
            for (int j = 2; j < P - 2; ++j) {
                sm[(2 * j - 4) * XY + c] = e[j];
                sm[(2 * j - 3) * XY + c] = o[j];
            }
        }
        __syncthreads();
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        const int ix = xbase + 2 * lane;
        for (int k = warp; k < Z; k += blockDim.x / 32) {
            if (z0 + 4 + k >= nz) continue; // Warp uniform.
            T e0[8], o0[8], e1[8], o1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int at = k * XY + ((8 * r + 2 * j + 14) % 15) * 64 + lane;
                const int odd = k * XY + ((8 * r + 2 * j) % 15) * 64 + lane;
                T el = j ? sm[at] : T(0), ol = j ? sm[at + 32] : T(0);
                T eh = sm[odd], oh = sm[odd + 32];
                synthesis_x<true>(el, ol);
                synthesis_x<true>(eh, oh);
                e0[j] = el;
                e1[j] = ol;
                o0[j] = eh;
                o1[j] = oh;
            }
            warp97::lift_inverse(e0, o0);
            warp97::lift_inverse(e1, o1);
#pragma unroll
            for (int j = 2; j < 6; ++j) {
                const int y = ybase + 2 * j;
                const size_t at = size_t(z0 + 4 + k) * plane + size_t(y) * nx + ix;
                if (lane >= 2 && lane < 30 && ix < nx) {
                    if (y < ny) {
                        emit(e0[j], at);
                        if (ix + 1 < nx) emit(e1[j], at + 1);
                    }
                    if (y + 1 < ny) {
                        emit(o0[j], at + nx);
                        if (ix + 1 < nx) emit(o1[j], at + nx + 1);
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

template <int Z, class T, class Emit> __global__ void forward_xyz(Read<T> src, dim3 n, Emit emit) {
    extern __shared__ __align__(16) unsigned char memory[];
    T* sm = reinterpret_cast<T*>(memory);
    constexpr int P = Z / 2 + 4, XY = 56 * 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int ix = int(blockIdx.x) * 56 + 2 * lane - 4, iy = int(blockIdx.y) * 8 - 4, z0 = int(blockIdx.z) * Z - 4;
    const int x0 = halo3d::mirror(ix, n.x), x1 = halo3d::mirror(ix + 1, n.x);
    for (int k = warp; k < Z + 8; k += blockDim.x / 32) {
        const int z = halo3d::mirror(z0 + k, n.z);
        T e0[8], o0[8], e1[8], o1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int y0 = halo3d::mirror(iy + 2 * j, n.y), y1 = halo3d::mirror(iy + 2 * j + 1, n.y);
            e0[j] = src.get(x0, y0, z);
            e1[j] = src.get(x1, y0, z);
            o0[j] = src.get(x0, y1, z);
            o1[j] = src.get(x1, y1, z);
        }
        lift_forward(e0, o0);
        lift_forward(e1, o1);
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            T ll = e0[j] * CDF97::scale<T>, hl = e1[j] * CDF97::scale<T>;
            T lh = o0[j] * (-CDF97::inv_scale<T>), hh = o1[j] * (-CDF97::inv_scale<T>);
            analysis_x<true>(ll, hl);
            analysis_x<true>(lh, hh);
            if (lane >= 2 && lane < 30) {
                const int at = k * XY + (j - 2) * 56 + lane - 2;
                sm[at] = ll;
                sm[at + 28] = hl;
                sm[at + 4 * 56] = lh;
                sm[at + 4 * 56 + 28] = hh;
            }
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < XY; c += blockDim.x) {
        const int ry = c / 56, rx = c % 56;
        const int px = int(blockIdx.x) * 56 + 2 * (rx % 28) + rx / 28, py = int(blockIdx.y) * 8 + 2 * (ry % 4) + ry / 4;
        if (px >= n.x || py >= n.y) continue;
        const int x = px / 2 + (px % 2 ? (n.x + 1) / 2 : 0), y = py / 2 + (py % 2 ? (n.y + 1) / 2 : 0);
        T e[P], o[P];
#pragma unroll
        for (int j = 0; j < P; ++j) {
            e[j] = sm[2 * j * XY + c];
            o[j] = sm[(2 * j + 1) * XY + c];
        }
        warp97::analysis_z(e, o);
#pragma unroll
        for (int j = 2; j < P - 2; ++j) {
            const int p = z0 + 2 * j, z = p / 2, zh = (n.z + 1) / 2 + z;
            if (p < n.z) emit(e[j], src.index(x, y, z), x, y, z);
            if (p + 1 < n.z) emit(o[j], src.index(x, y, zh), x, y, zh);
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
    const int xb = int(blockIdx.x) * 56 - 4, yb = int(blockIdx.y) * 8 - 4, zb = int(blockIdx.z) * Z - 4;
    const size_t plane = size_t(src.full.x) * src.full.y;
    // Reuse the unconsumed first even Y row of each Z slice for addressing.
    auto* rows = reinterpret_cast<halo3d::HaloOffset<T>*>(sm);
    auto plane_offset = [sm](unsigned i) -> halo3d::HaloOffset<T>& {
        return reinterpret_cast<halo3d::HaloOffset<T>*>(sm + (1 + i / 16) * XY)[i % 16];
    };
    if (threadIdx.x < 16)
        rows[threadIdx.x] = size_t(halo3d::inverse_coeff<SingleFold>(yb + int(threadIdx.x), n.y)) * src.full.x;
    if (threadIdx.x < Z + 8)
        plane_offset(threadIdx.x) = size_t(halo3d::inverse_coeff<SingleFold>(zb + int(threadIdx.x), n.z)) * plane;
    __syncthreads();
    // Each warp reads a contiguous low-X or high-X row. Keep that layout
    // in shared memory so the XY shuffles load both bands at unit stride.
    // The first even Y coefficient cannot reach the four retained synthesis
    // pairs. Its adjacent odd row still feeds the first inverse lifting step.
    for (int c = threadIdx.x + 64; c < XY; c += blockDim.x) {
        const int x = halo3d::inverse_coeff<SingleFold>(xb + 2 * (c % 32) + (c % 64) / 32, n.x);
        const auto row = rows[c / 64];
        const auto at = row + x;
        const T* low_xy =
            src.low && x < int(src.low_dims.x) && row < size_t(src.low_dims.y) * src.full.x ? src.low : src.base;
        const size_t low_end = size_t(src.low_dims.z) * plane;
        T e[P], o[P];
#pragma unroll
        for (int j = 0; j < P; ++j) {
            const auto even = plane_offset(2 * j), odd = plane_offset(2 * j + 1);
            e[j] = (even < low_end ? low_xy : src.base)[even + at];
            o[j] = (odd < low_end ? low_xy : src.base)[odd + at];
        }
        warp97::lift_inverse(e, o);
#pragma unroll
        for (int j = 2; j < P - 2; ++j) {
            sm[(2 * j - 4) * XY + c] = e[j];
            sm[(2 * j - 3) * XY + c] = o[j];
        }
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, x = xb + 2 * lane;
    for (int k = warp; k < Z; k += blockDim.x / 32) {
        const int z = zb + 4 + k;
        if (z >= n.z) continue;
        T e0[8], o0[8], e1[8], o1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int at = k * XY + 2 * j * 64 + lane;
            T el = j ? sm[at] : T(0), ol = j ? sm[at + 32] : T(0);
            T eh = sm[at + 64], oh = sm[at + 96];
            synthesis_x<true>(el, ol);
            synthesis_x<true>(eh, oh);
            e0[j] = el;
            e1[j] = ol;
            o0[j] = eh;
            o1[j] = oh;
        }
        warp97::lift_inverse(e0, o0);
        warp97::lift_inverse(e1, o1);
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            const int y = yb + 2 * j;
            if (lane >= 2 && lane < 30 && x < n.x) {
                if (y < n.y) {
                    emit(e0[j], src.index(x, y, z));
                    if (x + 1 < n.x) emit(e1[j], src.index(x + 1, y, z));
                }
                if (y + 1 < n.y) {
                    emit(o0[j], src.index(x, y + 1, z));
                    if (x + 1 < n.x) emit(o1[j], src.index(x + 1, y + 1, z));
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
    const int warps = blockDim.x / 32;
    int tile_x = blockIdx.x, tile_y = blockIdx.y;
    int z = int(blockIdx.z) * warps + warp;
    // Two adjacent XY tiles fill a physical wave when Z has only one plane.
    if (use_wave64 && n.z == 1) {
        const unsigned pairs = ((n.x + 55) / 56 + 1) / 2;
        tile_x = 2 * int(FlatGrid ? blockIdx.x % pairs : blockIdx.x) + warp;
        if constexpr (FlatGrid) tile_y = blockIdx.x / pairs;
        z = 0;
    } else if constexpr (FlatGrid) {
        const unsigned columns = (n.x + 55) / 56;
        tile_x = blockIdx.x % columns;
        tile_y = blockIdx.x / columns;
    } else if constexpr (!Inverse || use_wave64) {
        // Transpose the warp mapping inside complete axis-by-Z groups. Adjacent
        // warps read overlapping halo rows/columns. Partial groups retain the
        // original one-to-one mapping and the original legal grid dimensions.
        const int group = int(blockIdx.x) / warps * warps;
        const int first_z = int(blockIdx.z) * warps;
        if (group + warps <= int(gridDim.x) && first_z + warps <= int(n.z)) {
            tile_x = group + warp;
            z = first_z + int(blockIdx.x) - group;
        }
    }
    using Offset = std::conditional_t<use_wave64, uint32_t, size_t>;
    __shared__ Offset inverse_rows[16];
    if constexpr (Inverse) {
        if (threadIdx.x < 16) {
            const int y = tile_y * 8 - 4 + int(threadIdx.x);
            inverse_rows[threadIdx.x] = size_t(plane_sample<16, true>(y, n.y)) * src.full.x;
        }
        __syncthreads();
    }
    if (z >= int(n.z) || (WALTZ_HIP && tile_x * 56 >= int(n.x))) return;
    const int xb = tile_x * 56 - 4, yb = tile_y * 8 - 4, x = xb + 2 * lane;
    const int x0 = plane_sample<64, Inverse>(x, n.x), x1 = plane_sample<64, Inverse>(x + 1, n.x);
    const size_t offset = size_t(z) * src.full.x * src.full.y;
    const T* base = src.base + offset;
    // XY lifting keeps Z fixed. Only even X / even Y reads belong to the
    // previous low quadrant, including after parity-preserving reflection.
    const T* low = Inverse && src.low ? src.low + offset : base;
    // Forward row loads share a contiguous, aligned pair in every interior tile.
    const bool paired = use_wave64 && !Inverse && xb >= 0 && xb + 64 <= int(n.x) && !(src.full.x & 1) &&
                        !(reinterpret_cast<uintptr_t>(base) % (2 * sizeof(T)));
    T e0[8], o0[8], e1[8], o1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const Offset row0 =
            Inverse ? inverse_rows[2 * j] : size_t(plane_sample<16, Inverse>(yb + 2 * j, n.y)) * src.full.x;
        const Offset row1 =
            Inverse ? inverse_rows[2 * j + 1] : size_t(plane_sample<16, Inverse>(yb + 2 * j + 1, n.y)) * src.full.x;
        if (paired) {
            using Pair = std::conditional_t<std::is_same_v<T, float>, float2, double2>;
            const Pair a = *reinterpret_cast<const Pair*>(base + row0 + x);
            const Pair b = *reinterpret_cast<const Pair*>(base + row1 + x);
            e0[j] = a.x;
            e1[j] = a.y;
            o0[j] = b.x;
            o1[j] = b.y;
        } else {
            e0[j] = low[row0 + x0];
            e1[j] = base[row0 + x1];
            o0[j] = base[row1 + x0];
            o1[j] = base[row1 + x1];
        }
        if constexpr (Inverse) {
            synthesis_x(e0[j], e1[j]);
            synthesis_x(o0[j], o1[j]);
        }
    }
    if constexpr (Inverse) {
        warp97::lift_inverse(e0, o0);
        warp97::lift_inverse(e1, o1);
    } else {
        lift_forward(e0, o0);
        lift_forward(e1, o1);
    }
#pragma unroll
    for (int j = 2; j < 6; ++j) {
        const int y = yb + 2 * j;
        if constexpr (Inverse) {
            if (lane >= 2 && lane < 30 && x < n.x) {
                if (y < n.y) {
                    emit(e0[j], src.index(x, y, z));
                    if (x + 1 < n.x) emit(e1[j], src.index(x + 1, y, z));
                }
                if (y + 1 < n.y) {
                    emit(o0[j], src.index(x, y + 1, z));
                    if (x + 1 < n.x) emit(o1[j], src.index(x + 1, y + 1, z));
                }
            }
        } else {
            T ll = e0[j] * CDF97::scale<T>, hl = e1[j] * CDF97::scale<T>;
            T lh = o0[j] * (-CDF97::inv_scale<T>), hh = o1[j] * (-CDF97::inv_scale<T>);
            analysis_x(ll, hl);
            analysis_x(lh, hh);
            if (lane >= 2 && lane < 30 && x < n.x) {
                const int ox = x / 2, hx = (n.x + 1) / 2 + ox, oy = y / 2, hy = (n.y + 1) / 2 + oy;
                if (y < n.y) {
                    emit(ll, src.index(ox, oy, z), ox, oy, z);
                    if (x + 1 < n.x) emit(hl, src.index(hx, oy, z), hx, oy, z);
                }
                if (y + 1 < n.y) {
                    emit(lh, src.index(ox, hy, z), ox, hy, z);
                    if (x + 1 < n.x) emit(hh, src.index(hx, hy, z), hx, hy, z);
                }
            }
        }
    }
}

template <int Z, class T, bool Inverse, class Emit, int Step = Z>
__global__ void zline(Read<T> src, dim3 n, Emit emit) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t plane = size_t(n.x) * n.y;
    // All columns in a CTA reference the same reflected Z planes.
    using Offset = std::conditional_t<use_wave64, uint32_t, size_t>;
    __shared__ Offset even_plane[Step / 2 + 4], odd_plane[Step / 2 + 4];
    if (threadIdx.x < Step / 2 + 4) {
        const int sample = int(blockIdx.y) * Step - 4 + 2 * threadIdx.x;
        even_plane[threadIdx.x] = size_t(plane_sample<Step + 4, Inverse>(sample, n.z)) * plane;
        odd_plane[threadIdx.x] = size_t(plane_sample<Step + 4, Inverse>(sample + 1, n.z)) * plane;
    }
    __syncthreads();
    if (col >= plane) return;
    const int x = col % n.x, y = col / n.x;
    // Plane Z passes always cover the full XY grid. A reflected even sample
    // addresses the low Z band, and an odd sample always addresses the base.
    const T* low = Inverse && src.low ? src.low : src.base;
    constexpr int P = Z / 2 + 4;
    // Adjacent lifting microtiles share the four pairs of input halo.
    static_assert(Step % Z == 0);
    T carry_e[4], carry_o[4];
#pragma unroll 1
    for (int slice = 0; slice < Step / Z; ++slice) {
        const int start = int(blockIdx.y) * Step + slice * Z;
        if (start >= n.z) break;
        const int zb = start - 4;
        T e[P], o[P];
#pragma unroll
        for (int j = 0; j < P; ++j) {
            if (j < 4 && slice) {
                e[j] = carry_e[j];
                o[j] = carry_o[j];
                continue;
            }
            const int pair = slice * (Z / 2) + j;
            e[j] = low[even_plane[pair] + col];
            o[j] = src.base[odd_plane[pair] + col];
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            carry_e[t] = e[P - 4 + t];
            carry_o[t] = o[P - 4 + t];
        }
        if constexpr (Inverse)
            warp97::lift_inverse(e, o);
        else
            warp97::analysis_z(e, o);
#pragma unroll
        for (int j = 2; j < P - 2; ++j) {
            const int z = zb + 2 * j;
            if constexpr (Inverse) {
                if (z < n.z) emit(e[j], size_t(z) * plane + col);
                if (z + 1 < n.z) emit(o[j], size_t(z + 1) * plane + col);
            } else {
                const int l = z / 2, h = (n.z + 1) / 2 + l;
                if (z < n.z) emit(e[j], size_t(l) * plane + col, x, y, l);
                if (z + 1 < n.z) emit(o[j], size_t(h) * plane + col, x, y, h);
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
    explicit ScopedMap(Map map) { input = map; }

    ~ScopedMap() { input = {}; }
};
} // namespace WALTZ::sparse
#endif
