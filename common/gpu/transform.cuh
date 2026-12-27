#pragma once

#include "runtime.cuh"
#include "format/Layout.hpp"
#include <cstdint>
#include <type_traits>

#define CDF97_MAX_LEVELS 5

namespace CDF97 {
template <typename T>
WALTZ::gpu::Error set_quant_params(uint16_t* mag, uint32_t* signs, T* coefficients,
                                   const uint16_t* rank, const dim3& dims, uint32_t block_depth,
                                   double quantum, uint32_t* quant_index, int32_t* quant_value,
                                   unsigned int* num_quant_outliers, uint32_t quant_capacity,
                                   WALTZ::gpu::Stream stream);
} // namespace CDF97

namespace WALTZ::allhalo {

enum class CoefficientLayout { Contiguous, Compression, Decode };

template <class T, bool Regular>
void dwt2d(const T* input, T* data, T* scratch, const dim3& dims, int lxy, gpu::Stream stream);

template <class T, bool Regular>
void dwt3d(const T* input, T* data, T* scratch, T* coefficients, const dim3& dims,
           int lxy, int lz, bool dyadic, gpu::Stream stream);

template <CoefficientLayout Layout, class T, class Final>
void idwt2d(T* coefficients, T* data, T* scratch, const dim3& dims, int lxy,
            const Final& final, gpu::Stream stream,
            const uint32_t* active_blocks = nullptr, uint32_t block_depth = 1);

template <CoefficientLayout Layout, class T, class Final>
void idwt3d(T* coefficients, T* data, T* scratch, const dim3& dims, int lxy, int lz, bool dyadic,
            const Final& final, gpu::Stream stream,
            const uint32_t* active_blocks = nullptr, uint32_t block_depth = 1);

template <class T>
struct Read {
    const T* base;
    const T* low;
    dim3 dims;
    dim3 low_dims;

    __device__ __forceinline__ size_t index(int x, int y, int z) const {
#if WALTZ_HIP && WALTZ_DCU_TUNED
        return (unsigned(z) * dims.y + unsigned(y)) * dims.x + unsigned(x);
#else
        return (size_t(z) * dims.y + y) * dims.x + x;
#endif
    }

    __device__ __forceinline__ T get(int x, int y, int z) const {
        const size_t at = index(x, y, z);
        if (low && x < int(low_dims.x) && y < int(low_dims.y) && z < int(low_dims.z))
            return low[at];
        return base[at];
    }
};

template <class T>
struct Store {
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

template <class T>
struct ZSplit {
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

namespace warp97 {

#if WALTZ_HIP
inline constexpr bool use_wave64 = WALTZ_DCU_TUNED;

__device__ __forceinline__ float madd(float a, float b, float c) { return fmaf(a, b, c); }
__device__ __forceinline__ double madd(double a, double b, double c) { return fma(a, b, c); }
#else
inline constexpr bool use_wave64 = false;

__device__ __forceinline__ float madd(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ double madd(double a, double b, double c) { return __fma_rn(a, b, c); }
#endif

template <bool Up, bool Native, class T>
__device__ __forceinline__ T neighbor(T value) {
#if WALTZ_HIP
    if constexpr (use_wave64 && Native && std::is_same_v<T, float>) {
        const unsigned shifted = __builtin_amdgcn_mov_dpp(
            __float_as_uint(value), Up ? 0x138 : 0x130, 15, 15, false);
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

template <bool Native = false, class T>
__device__ __forceinline__ void analysis_x(T& even, T& odd) {
    odd = madd(CDF97::alpha<T>, even + neighbor<false, Native>(even), odd);
    even = madd(CDF97::beta<T>, odd + neighbor<true, Native>(odd), even);
    odd = madd(CDF97::gamma<T>, even + neighbor<false, Native>(even), odd);
    even = madd(CDF97::delta<T>, odd + neighbor<true, Native>(odd), even);
    even *= CDF97::scale<T>;
    odd *= -CDF97::inv_scale<T>;
}

template <bool Native = false, class T>
__device__ __forceinline__ void synthesis_x(T& even, T& odd) {
    even *= CDF97::inv_scale<T>;
    odd *= -CDF97::scale<T>;
    even = madd(-CDF97::delta<T>, odd + neighbor<true, Native>(odd), even);
    odd = madd(-CDF97::gamma<T>, even + neighbor<false, Native>(even), odd);
    even = madd(-CDF97::beta<T>, odd + neighbor<true, Native>(odd), even);
    odd = madd(-CDF97::alpha<T>, even + neighbor<false, Native>(even), odd);
}

template <int P, class T>
__device__ __forceinline__ void lift_forward(T (&even)[P], T (&odd)[P]) {
#pragma unroll
    for (int j = 0; j < P - 1; ++j) odd[j] = madd(CDF97::alpha<T>, even[j] + even[j + 1], odd[j]);
#pragma unroll
    for (int j = 1; j < P - 1; ++j) even[j] = madd(CDF97::beta<T>, odd[j - 1] + odd[j], even[j]);
#pragma unroll
    for (int j = 1; j < P - 2; ++j) odd[j] = madd(CDF97::gamma<T>, even[j] + even[j + 1], odd[j]);
#pragma unroll
    for (int j = 2; j < P - 2; ++j) even[j] = madd(CDF97::delta<T>, odd[j - 1] + odd[j], even[j]);
}

template <int P, class T>
__device__ __forceinline__ void analysis_z(T (&even)[P], T (&odd)[P]) {
    lift_forward(even, odd);
#pragma unroll
    for (int j = 2; j < P - 2; ++j) {
        even[j] *= CDF97::scale<T>;
        odd[j] *= -CDF97::inv_scale<T>;
    }
}

template <int P, class T>
__device__ __forceinline__ void lift_inverse(T (&even)[P], T (&odd)[P]) {
#pragma unroll
    for (int j = 0; j < P; ++j) {
        even[j] *= CDF97::inv_scale<T>;
        odd[j] *= -CDF97::scale<T>;
    }
#pragma unroll
    for (int j = 1; j < P; ++j) even[j] = madd(-CDF97::delta<T>, odd[j - 1] + odd[j], even[j]);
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

template <class T>
using HaloOffset = std::conditional_t<WALTZ_HIP && std::is_same_v<T, double>, uint32_t, size_t>;

__host__ __device__ inline int periodic_mirror(int p, int n) {
    if (n <= 1) return 0;
    int r = p % (2 * n - 2);
    if (r < 0) r += 2 * n - 2;
    return r < n ? r : 2 * n - 2 - r;
}

__host__ __device__ inline int mirror(int p, int n) {
    if (n <= 1) return 0;
    if (n >= 128) {
        const int u = p < 0 ? -p : p;
        return u < n ? u : 2 * n - 2 - u;
    }
    return periodic_mirror(p, n);
}

__host__ __device__ inline int coeff(int p, int n) {
    const int r = periodic_mirror(p, n);
    return r / 2 + (r % 2 ? (n + 1) / 2 : 0);
}

template <bool SingleFold>
__host__ __device__ inline int inverse_coeff(int p, int n) {
    if constexpr (SingleFold) {
        const int u = p < 0 ? -p : p;
        const int r = u < n ? u : 2 * n - 2 - u;
        return r / 2 + ((p & 1) ? (n + 1) / 2 : 0);
    } else {
        return coeff(p, n);
    }
}

// Store Z offsets in the unconsumed first even Y line (64 samples) of Z slices 1 and 2
// so 64 KiB dynamic-shared-memory inverse kernels need zero extra static shared memory.
template <int SliceStride, class T>
__device__ __forceinline__ HaloOffset<T>& shared_z_offset(T* shared_mem, unsigned index) {
    return reinterpret_cast<HaloOffset<T>*>(shared_mem + (1 + index / 16) * SliceStride)[index % 16];
}

// Pair a new odd sample and its right even neighbor with the previous four Y states.
template <class T>
__device__ __forceinline__ void advance_forward_y(T (&state)[4], T odd, T next_even, T& low, T& high) {
    auto& [even, alpha_state, beta_state, gamma_state] = state;
    const T next_alpha = madd(CDF97::alpha<T>, even + next_even, odd);
    const T next_beta = madd(CDF97::beta<T>, alpha_state + next_alpha, even);
    const T next_gamma = madd(CDF97::gamma<T>, beta_state + next_beta, alpha_state);
    low = madd(CDF97::delta<T>, gamma_state + next_gamma, beta_state) * CDF97::scale<T>;
    high = next_gamma * (-CDF97::inv_scale<T>);
    even = next_even;
    alpha_state = next_alpha;
    beta_state = next_beta;
    gamma_state = next_gamma;
}

template <class T, class Emit>
__device__ __forceinline__ void write_forward_xy(T low_even, T low_odd, T high_even, T high_odd,
                                                 int x, int y, int band_z, int nx, int ny,
                                                 size_t stridey, size_t stridez, Emit emit) {
    analysis_x<true>(low_even, low_odd);
    analysis_x<true>(high_even, high_odd);
    const int lane = threadIdx.x % 32;
    if (lane >= 2 && lane < 30 && x < nx && y < ny) {
        const int low_x = x / 2;
        const int high_x = low_x + (nx + 1) / 2;
        const int low_y = y / 2;
        const int high_y = low_y + (ny + 1) / 2;
        const size_t low_offset = band_z * stridez + low_y * stridey;
        const size_t high_offset = band_z * stridez + high_y * stridey;
        emit(low_even, low_offset + low_x, low_x, low_y, band_z);
        if (x + 1 < nx)
            emit(low_odd, low_offset + high_x, high_x, low_y, band_z);
        if (y + 1 < ny) {
            emit(high_even, high_offset + low_x, low_x, high_y, band_z);
            if (x + 1 < nx)
                emit(high_odd, high_offset + high_x, high_x, high_y, band_z);
        }
    }
}

// Coalesced input columns. Keep the even/odd X lanes in adjacent half-lines.
template <int tilez, class T, class Emit>
__device__ __forceinline__ void forward_tile(const T* input, T* z_buffer, int nx, int ny, int nz,
                                             size_t stridey, size_t stridez, Emit emit) {
    constexpr int pairs = tilez / 2 + 4;
    const int start_z = int(blockIdx.z) * tilez;
    const int start_y = int(blockIdx.y) * 8;
    const int start_x = int(blockIdx.x) * 56 - 4;
    // Pair 7 needs its even sample only. HIP omits the unused last Y row to keep two blocks resident.
    constexpr int window_y = WALTZ_HIP ? 15 : 16;
    __shared__ unsigned z_offsets[tilez + 8];
    __shared__ unsigned y_offsets[16];
    if (threadIdx.x < tilez + 8)
        z_offsets[threadIdx.x] = mirror(start_z + int(threadIdx.x) - 4, nz) * stridez;
    if (threadIdx.x < 16)
        y_offsets[threadIdx.x] = mirror(start_y + int(threadIdx.x) - 4, ny) * stridey;
    __syncthreads();
#if !WALTZ_HIP
#pragma unroll 1
#endif
    for (int column = threadIdx.x; column < window_y * 64; column += blockDim.x) {
        const int x = mirror(start_x + column % 64, nx);
        const T* input_z = input + y_offsets[column / 64] + x;
        T even_z[pairs], odd_z[pairs];
#pragma unroll
        for (int pair = 0; pair < pairs; ++pair) {
            even_z[pair] = input_z[z_offsets[2 * pair]];
            odd_z[pair] = input_z[z_offsets[2 * pair + 1]];
        }
        analysis_z(even_z, odd_z);
        const int offset = (column / 64) * 64 + (column & 1) * 32 + column % 64 / 2;
#pragma unroll
        for (int pair = 2; pair < pairs - 2; ++pair) {
            z_buffer[(2 * pair - 4) * (window_y * 64) + offset] = even_z[pair];
            z_buffer[(2 * pair - 3) * (window_y * 64) + offset] = odd_z[pair];
        }
    }
    __syncthreads();

    const int lane = threadIdx.x % 32;
    for (int z = threadIdx.x / 32; z < tilez && start_z + z < nz; z += blockDim.x / 32) {
        const int band_z = (start_z + z) / 2 + (z & 1 ? (nz + 1) / 2 : 0);
        const T* input_y = z_buffer + z * (window_y * 64) + lane;
        T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            even_y0[pair] = input_y[pair * 128];
            even_y1[pair] = input_y[pair * 128 + 32];
            odd_y0[pair] = 2 * pair + 1 < window_y ? input_y[pair * 128 + 64] : T(0);
            odd_y1[pair] = 2 * pair + 1 < window_y ? input_y[pair * 128 + 96] : T(0);
        }
        lift_forward(even_y0, odd_y0);
        lift_forward(even_y1, odd_y1);
#pragma unroll
        for (int pair = 2; pair < 6; ++pair) {
            write_forward_xy(even_y0[pair] * CDF97::scale<T>, even_y1[pair] * CDF97::scale<T>,
                             odd_y0[pair] * (-CDF97::inv_scale<T>), odd_y1[pair] * (-CDF97::inv_scale<T>),
                             start_x + 2 * lane, start_y + 2 * pair - 4, band_z, nx, ny, stridey, stridez, emit);
        }
    }
}

template <int tilez, class T, class Emit>
__global__
#if !WALTZ_HIP
__launch_bounds__(256, std::is_same_v<T, float> ? 4 : 3)
#endif
void forward(const T* __restrict__ src, int nx, int ny, int nz, Emit emit) {
    extern __shared__ __align__(16) unsigned char halo_storage[];
    forward_tile<tilez>(src, reinterpret_cast<T*>(halo_storage), nx, ny, nz, nx, size_t(nx) * ny, emit);
}

// Dyadic synthesis uses Z, then Y, then X on both the repair and decode paths.
// Only the four interior Y pairs need X shuffles. All lanes participate before stores.
template <int Z, class T, class Emit, bool SingleFold = false>
__global__
#if WALTZ_HIP
__launch_bounds__(WALTZ_DCU_TUNED ? 512 : 256)
#endif
void inverse(const T* __restrict__ src, int nx, int ny, int nz, Emit emit) {
    static_assert(Z >= 2 && Z <= 64 && Z % 2 == 0, "bounded even halo tile required");
    extern __shared__ __align__(16) unsigned char halo_storage[];
    T* shared_mem = reinterpret_cast<T*>(halo_storage);
    constexpr int z_pairs = Z / 2 + 4;
    constexpr int slice_stride = 64 * 16;

    const int halo_x = int(blockIdx.x) * 56 - 4;
    const int halo_y = int(blockIdx.y) * 8 - 4;
    const int halo_z = int(blockIdx.z) * Z - 4;
    const size_t stridez = size_t(nx) * ny;

    auto* y_offsets = reinterpret_cast<HaloOffset<T>*>(shared_mem);
    if (threadIdx.x < 16)
        y_offsets[threadIdx.x] = size_t(inverse_coeff<SingleFold>(halo_y + int(threadIdx.x), ny)) * nx;
    if (threadIdx.x < Z + 8)
        shared_z_offset<slice_stride>(shared_mem, threadIdx.x) =
            size_t(inverse_coeff<SingleFold>(halo_z + int(threadIdx.x), nz)) * stridez;
    __syncthreads();

    for (int col = threadIdx.x + 64; col < slice_stride; col += blockDim.x) {
        const int x = inverse_coeff<SingleFold>(halo_x + 2 * (col % 32) + (col % 64) / 32, nx);
        const auto xy_at = y_offsets[col / 64] + x;
        T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
        for (int j = 0; j < z_pairs; ++j) {
            even_z[j] = src[shared_z_offset<slice_stride>(shared_mem, 2 * j) + xy_at];
            odd_z[j] = src[shared_z_offset<slice_stride>(shared_mem, 2 * j + 1) + xy_at];
        }
        warp97::lift_inverse(even_z, odd_z);
#pragma unroll
        for (int j = 2; j < z_pairs - 2; ++j) {
            shared_mem[(2 * j - 4) * slice_stride + col] = even_z[j];
            shared_mem[(2 * j - 3) * slice_stride + col] = odd_z[j];
        }
    }
    __syncthreads();

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int out_x = halo_x + 2 * lane;
    for (int k = warp; k < Z && halo_z + 4 + k < nz; k += blockDim.x / 32) {
        T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int at = k * slice_stride + 2 * j * 64 + lane;
            even_y0[j] = j ? shared_mem[at] : T(0);
            even_y1[j] = j ? shared_mem[at + 32] : T(0);
            odd_y0[j] = shared_mem[at + 64];
            odd_y1[j] = shared_mem[at + 96];
        }
        warp97::lift_inverse(even_y0, odd_y0);
        warp97::lift_inverse(even_y1, odd_y1);
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            synthesis_x<true>(even_y0[j], even_y1[j]);
            synthesis_x<true>(odd_y0[j], odd_y1[j]);
        }
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            const int y = halo_y + 2 * j;
            const size_t at = size_t(halo_z + 4 + k) * stridez + size_t(y) * nx + out_x;
            if (lane >= 2 && lane < 30 && out_x < nx) {
                if (y < ny) {
                    emit(even_y0[j], at);
                    if (out_x + 1 < nx) emit(even_y1[j], at + 1);
                }
                if (y + 1 < ny) {
                    emit(odd_y0[j], at + nx);
                    if (out_x + 1 < nx) emit(odd_y1[j], at + nx + 1);
                }
            }
        }
    }
}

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
    T* shared_mem = reinterpret_cast<T*>(halo_storage);
    constexpr int z_pairs = Z / 2 + 4;
    constexpr int ring_stride = 64 * 15;

    const int halo_x = int(blockIdx.x) * 56 - 4;
    const int first_halo_y = int(blockIdx.y) * 8 * count - 4;
    const int halo_z = int(blockIdx.z) * Z - 4;
    const size_t stridez = size_t(nx) * ny;

    auto* y_offsets = reinterpret_cast<unsigned*>(shared_mem + Z * ring_stride);
    auto* z_offsets = y_offsets + 4 * 8 + 8;
    if (threadIdx.x < 8 * count + 8)
        y_offsets[threadIdx.x] = unsigned(inverse_coeff<true>(first_halo_y + threadIdx.x, ny)) * nx;
    if (threadIdx.x < Z + 8)
        z_offsets[threadIdx.x] = unsigned(inverse_coeff<true>(halo_z + threadIdx.x, nz)) * stridez;
    __syncthreads();

#pragma unroll 1
    for (int step = 0; step < count; ++step) {
        const int halo_y = first_halo_y + 8 * step;
        if (halo_y + 4 >= ny) break;
        if (step) __syncthreads();

        for (int col = threadIdx.x + (step ? 512 : 64); col < 1024; col += blockDim.x) {
            const int x = inverse_coeff<true>(halo_x + 2 * (col % 32) + (col % 64) / 32, nx);
            const unsigned xy_at = y_offsets[8 * step + col / 64] + x;
            const int ring_col = ((8 * step + col / 64 - 1) % 15) * 64 + col % 64;
            T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
            for (int j = 0; j < z_pairs; ++j) {
                even_z[j] = src[z_offsets[2 * j] + xy_at];
                odd_z[j] = src[z_offsets[2 * j + 1] + xy_at];
            }
            warp97::lift_inverse(even_z, odd_z);
#pragma unroll
            for (int j = 2; j < z_pairs - 2; ++j) {
                shared_mem[(2 * j - 4) * ring_stride + ring_col] = even_z[j];
                shared_mem[(2 * j - 3) * ring_stride + ring_col] = odd_z[j];
            }
        }
        __syncthreads();

        const int lane = threadIdx.x % 32;
        const int warp = threadIdx.x / 32;
        const int out_x = halo_x + 2 * lane;
        for (int k = warp; k < Z && halo_z + 4 + k < nz; k += blockDim.x / 32) {
            T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int even_at = k * ring_stride + ((8 * step + 2 * j + 14) % 15) * 64 + lane;
                const int odd_at = k * ring_stride + ((8 * step + 2 * j) % 15) * 64 + lane;
                even_y0[j] = j ? shared_mem[even_at] : T(0);
                even_y1[j] = j ? shared_mem[even_at + 32] : T(0);
                odd_y0[j] = shared_mem[odd_at];
                odd_y1[j] = shared_mem[odd_at + 32];
            }
            warp97::lift_inverse(even_y0, odd_y0);
            warp97::lift_inverse(even_y1, odd_y1);
#pragma unroll
            for (int j = 2; j < 6; ++j) {
                synthesis_x<true>(even_y0[j], even_y1[j]);
                synthesis_x<true>(odd_y0[j], odd_y1[j]);
            }
#pragma unroll
            for (int j = 2; j < 6; ++j) {
                const int y = halo_y + 2 * j;
                const size_t at = size_t(halo_z + 4 + k) * stridez + size_t(y) * nx + out_x;
                if (lane >= 2 && lane < 30 && out_x < nx) {
                    if (y < ny) {
                        emit(even_y0[j], at);
                        if (out_x + 1 < nx) emit(even_y1[j], at + 1);
                    }
                    if (y + 1 < ny) {
                        emit(odd_y0[j], at + nx);
                        if (out_x + 1 < nx) emit(odd_y1[j], at + nx + 1);
                    }
                }
            }
        }
    }
}

} // namespace halo3d

namespace WALTZ::allhalo {
using namespace warp97;

template <int tilez, class T, class Emit>
__global__
#if !WALTZ_HIP
__launch_bounds__(256, std::is_same_v<T, float> ? 4 : 3)
#endif
void forward_xyz(Read<T> src, dim3 active, Emit emit) {
    extern __shared__ __align__(16) unsigned char memory[];
    halo3d::forward_tile<tilez>(src.base, reinterpret_cast<T*>(memory), active.x, active.y, active.z,
                               src.dims.x, size_t(src.dims.x) * src.dims.y, emit);
}

template <int Z, class T, class Emit, bool SingleFold = false>
__global__
#if WALTZ_HIP
__launch_bounds__(WALTZ_DCU_TUNED ? 512 : 256)
#endif
void inverse_xyz(Read<T> src, dim3 active, Emit emit) {
    extern __shared__ __align__(16) unsigned char memory[];
    T* shared_mem = reinterpret_cast<T*>(memory);
    constexpr int z_pairs = Z / 2 + 4;
    constexpr int slice_stride = 64 * 16;

    const int halo_x = int(blockIdx.x) * 56 - 4;
    const int halo_y = int(blockIdx.y) * 8 - 4;
    const int halo_z = int(blockIdx.z) * Z - 4;
    const size_t stridez = size_t(src.dims.x) * src.dims.y;

    auto* y_offsets = reinterpret_cast<halo3d::HaloOffset<T>*>(shared_mem);
    if (threadIdx.x < 16)
        y_offsets[threadIdx.x] =
            size_t(halo3d::inverse_coeff<SingleFold>(halo_y + int(threadIdx.x), active.y)) * src.dims.x;
    if (threadIdx.x < Z + 8)
        halo3d::shared_z_offset<slice_stride>(shared_mem, threadIdx.x) =
            size_t(halo3d::inverse_coeff<SingleFold>(halo_z + int(threadIdx.x), active.z)) * stridez;
    __syncthreads();

    for (int col = threadIdx.x + 64; col < slice_stride; col += blockDim.x) {
        const int x = halo3d::inverse_coeff<SingleFold>(halo_x + 2 * (col % 32) + (col % 64) / 32, active.x);
        const auto y_offset = y_offsets[col / 64];
        const auto xy_at = y_offset + x;
        const T* low_xy = src.low && x < int(src.low_dims.x) && y_offset < size_t(src.low_dims.y) * src.dims.x
                              ? src.low : src.base;
        const size_t low_end = size_t(src.low_dims.z) * stridez;
        T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
        for (int j = 0; j < z_pairs; ++j) {
            const auto even_z_off = halo3d::shared_z_offset<slice_stride>(shared_mem, 2 * j);
            const auto odd_z_off = halo3d::shared_z_offset<slice_stride>(shared_mem, 2 * j + 1);
            even_z[j] = (even_z_off < low_end ? low_xy : src.base)[even_z_off + xy_at];
            odd_z[j] = (odd_z_off < low_end ? low_xy : src.base)[odd_z_off + xy_at];
        }
        warp97::lift_inverse(even_z, odd_z);
#pragma unroll
        for (int j = 2; j < z_pairs - 2; ++j) {
            shared_mem[(2 * j - 4) * slice_stride + col] = even_z[j];
            shared_mem[(2 * j - 3) * slice_stride + col] = odd_z[j];
        }
    }
    __syncthreads();

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int out_x = halo_x + 2 * lane;
    for (int k = warp; k < Z && halo_z + 4 + k < active.z; k += blockDim.x / 32) {
        const int z = halo_z + 4 + k;
        T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int at = k * slice_stride + 2 * j * 64 + lane;
            even_y0[j] = j ? shared_mem[at] : T(0);
            even_y1[j] = j ? shared_mem[at + 32] : T(0);
            odd_y0[j] = shared_mem[at + 64];
            odd_y1[j] = shared_mem[at + 96];
        }
        warp97::lift_inverse(even_y0, odd_y0);
        warp97::lift_inverse(even_y1, odd_y1);
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            synthesis_x<true>(even_y0[j], even_y1[j]);
            synthesis_x<true>(odd_y0[j], odd_y1[j]);
        }
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            const int y = halo_y + 2 * j;
            if (lane >= 2 && lane < 30 && out_x < active.x) {
                if (y < active.y) {
                    emit(even_y0[j], src.index(out_x, y, z));
                    if (out_x + 1 < active.x) emit(even_y1[j], src.index(out_x + 1, y, z));
                }
                if (y + 1 < active.y) {
                    emit(odd_y0[j], src.index(out_x, y + 1, z));
                    if (out_x + 1 < active.x) emit(odd_y1[j], src.index(out_x + 1, y + 1, z));
                }
            }
        }
    }
}

template <int TileExtent, bool Inverse>
__device__ __forceinline__ int plane_sample(int p, int length) {
    int r;
    if (length >= TileExtent) {
        const int u = abs(p);
        r = min(u, 2 * (length - 1) - u);
    } else {
        r = halo3d::periodic_mirror(p, length);
    }
    if constexpr (Inverse) return r / 2 + ((p & 1) ? (length + 1) / 2 : 0);
    return r;
}

#if WALTZ_HIP
template <class T>
__device__ __forceinline__ void synth_low(T& even, T& odd);
#endif

template <class T, class Emit, bool FlatGrid = false>
__global__ void transform_xy(Read<T> src, dim3 active, Emit emit) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int warps_per_block = blockDim.x / 32;
    int tile_x = blockIdx.x;
    int tile_y = blockIdx.y;
    int z = int(blockIdx.z) * warps_per_block + warp;

    if (use_wave64 && active.z == 1) {
        const unsigned tile_pairs = ((active.x + 55) / 56 + 1) / 2;
        tile_x = 2 * int(FlatGrid ? blockIdx.x % tile_pairs : blockIdx.x) + warp;
        if constexpr (FlatGrid) tile_y = blockIdx.x / tile_pairs;
        z = 0;
    } else if constexpr (FlatGrid) {
        const unsigned tiles_x = (active.x + 55) / 56;
        tile_x = blockIdx.x % tiles_x;
        tile_y = blockIdx.x / tiles_x;
    } else {
        const int group = int(blockIdx.x) / warps_per_block * warps_per_block;
        const int first_z = int(blockIdx.z) * warps_per_block;
        if (group + warps_per_block <= int(gridDim.x) && first_z + warps_per_block <= int(active.z)) {
            tile_x = group + warp;
            z = first_z + int(blockIdx.x) - group;
        }
    }

    using Offset = std::conditional_t<use_wave64, uint32_t, size_t>;
    if (z >= int(active.z) || (WALTZ_HIP && tile_x * 56 >= int(active.x))) return;

    const int halo_x = tile_x * 56 - 4;
    const int halo_y = tile_y * 8 - 4;
    const int x = halo_x + 2 * lane;
    const int x0 = plane_sample<64, false>(x, active.x);
    const int x1 = plane_sample<64, false>(x + 1, active.x);
    const size_t z_offset = size_t(z) * src.dims.x * src.dims.y;
    const T* base_slice = src.base + z_offset;
    const bool can_load_pair = use_wave64 && halo_x >= 0 && halo_x + 64 <= int(active.x) &&
                               !(src.dims.x & 1) &&
                               !(reinterpret_cast<uintptr_t>(base_slice) % (2 * sizeof(T)));

    T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const Offset even_offset = size_t(plane_sample<16, false>(halo_y + 2 * j, active.y)) * src.dims.x;
        const Offset odd_offset = size_t(plane_sample<16, false>(halo_y + 2 * j + 1, active.y)) * src.dims.x;
        if (can_load_pair) {
            using Pair = std::conditional_t<std::is_same_v<T, float>, float2, double2>;
            const Pair even_pair = *reinterpret_cast<const Pair*>(base_slice + even_offset + x);
            const Pair odd_pair = *reinterpret_cast<const Pair*>(base_slice + odd_offset + x);
            even_y0[j] = even_pair.x;
            even_y1[j] = even_pair.y;
            odd_y0[j] = odd_pair.x;
            odd_y1[j] = odd_pair.y;
        } else {
            even_y0[j] = base_slice[even_offset + x0];
            even_y1[j] = base_slice[even_offset + x1];
            odd_y0[j] = base_slice[odd_offset + x0];
            odd_y1[j] = base_slice[odd_offset + x1];
        }
    }
    lift_forward(even_y0, odd_y0);
    lift_forward(even_y1, odd_y1);
#pragma unroll
    for (int j = 2; j < 6; ++j) {
        const int y = halo_y + 2 * j;
        T ll = even_y0[j] * CDF97::scale<T>;
        T hl = even_y1[j] * CDF97::scale<T>;
        T lh = odd_y0[j] * (-CDF97::inv_scale<T>);
        T hh = odd_y1[j] * (-CDF97::inv_scale<T>);
        analysis_x(ll, hl);
        analysis_x(lh, hh);
        if (lane >= 2 && lane < 30 && x < active.x) {
            const int low_x = x / 2;
            const int high_x = (active.x + 1) / 2 + low_x;
            const int low_y = y / 2;
            const int high_y = (active.y + 1) / 2 + low_y;
            if (y < active.y) {
                emit(ll, src.index(low_x, low_y, z), low_x, low_y, z);
                if (x + 1 < active.x) emit(hl, src.index(high_x, low_y, z), high_x, low_y, z);
            }
            if (y + 1 < active.y) {
                emit(lh, src.index(low_x, high_y, z), low_x, high_y, z);
                if (x + 1 < active.x) emit(hh, src.index(high_x, high_y, z), high_x, high_y, z);
            }
        }
    }
}

template <class T, class Emit, bool FlatGrid = false>
__global__ void
#if !WALTZ_HIP
// Four warps per Plane block. Preserve the original FP32 and FP64 residency.
__launch_bounds__(128, std::is_same_v<T, float> ? 10 : 8)
#endif
itransform_xy(Read<T> src, dim3 active, Emit emit) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int warps_per_block = blockDim.x / 32;
    int tile_x = blockIdx.x;
    int tile_y = blockIdx.y;
    int z = int(blockIdx.z) * warps_per_block + warp;

    if (use_wave64 && active.z == 1) {
        const unsigned tile_pairs = ((active.x + 55) / 56 + 1) / 2;
        tile_x = 2 * int(FlatGrid ? blockIdx.x % tile_pairs : blockIdx.x) + warp;
        if constexpr (FlatGrid) tile_y = blockIdx.x / tile_pairs;
        z = 0;
    } else if constexpr (FlatGrid) {
        const unsigned tiles_x = (active.x + 55) / 56;
        tile_x = blockIdx.x % tiles_x;
        tile_y = blockIdx.x / tiles_x;
    } else if constexpr (use_wave64) {
        const int group = int(blockIdx.x) / warps_per_block * warps_per_block;
        const int first_z = int(blockIdx.z) * warps_per_block;
        if (group + warps_per_block <= int(gridDim.x) && first_z + warps_per_block <= int(active.z)) {
            tile_x = group + warp;
            z = first_z + int(blockIdx.x) - group;
        }
    }

    using Offset = std::conditional_t<use_wave64, uint32_t, size_t>;
    __shared__ Offset y_offsets[16];
    if (threadIdx.x < 16) {
        const int y = tile_y * 8 - 4 + int(threadIdx.x);
        y_offsets[threadIdx.x] = size_t(plane_sample<16, true>(y, active.y)) * src.dims.x;
    }
    __syncthreads();
    if (z >= int(active.z) || (WALTZ_HIP && tile_x * 56 >= int(active.x))) return;

    const int halo_x = tile_x * 56 - 4;
    const int halo_y = tile_y * 8 - 4;
    const int x = halo_x + 2 * lane;
    const int x0 = plane_sample<64, true>(x, active.x);
    const int x1 = plane_sample<64, true>(x + 1, active.x);
    const size_t z_offset = size_t(z) * src.dims.x * src.dims.y;
    const T* base_slice = src.base + z_offset;
    const T* low_slice = src.low ? src.low + z_offset : base_slice;

    T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const Offset even_offset = y_offsets[2 * j];
        const Offset odd_offset = y_offsets[2 * j + 1];
        even_y0[j] = j ? low_slice[even_offset + x0] : T(0);
        even_y1[j] = j ? base_slice[even_offset + x1] : T(0);
        odd_y0[j] = base_slice[odd_offset + x0];
        odd_y1[j] = base_slice[odd_offset + x1];
    }
#if WALTZ_HIP
    // HIP has no decoded activity map. Vote on the loaded X detail band.
    bool has_detail = false;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        has_detail |= (even_y1[j] != T(0)) | (odd_y1[j] != T(0));
    }
    const bool high_x_active = __any(has_detail);
#else
    constexpr bool high_x_active = true;
#endif
    // Synthesize Y first. Only four interior pairs need X shuffles.
    warp97::lift_inverse(even_y0, odd_y0);
    if (high_x_active) {
        warp97::lift_inverse(even_y1, odd_y1);
    }
#pragma unroll
    for (int j = 2; j < 6; ++j) {
        const int y = halo_y + 2 * j;
#if WALTZ_HIP
        if (!high_x_active) {
            synth_low(even_y0[j], even_y1[j]);
            synth_low(odd_y0[j], odd_y1[j]);
        } else
#endif
        {
            synthesis_x(even_y0[j], even_y1[j]);
            synthesis_x(odd_y0[j], odd_y1[j]);
        }
        if (lane >= 2 && lane < 30 && x < active.x) {
            if (y < active.y) {
                emit(even_y0[j], src.index(x, y, z));
                if (x + 1 < active.x) emit(even_y1[j], src.index(x + 1, y, z));
            }
            if (y + 1 < active.y) {
                emit(odd_y0[j], src.index(x, y + 1, z));
                if (x + 1 < active.x) emit(odd_y1[j], src.index(x + 1, y + 1, z));
            }
        }
    }
}

template <int tilez, class T, bool Inverse, class Emit, int Step = tilez>
__global__ void zline(Read<T> src, dim3 active, Emit emit) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stridez = size_t(active.x) * active.y;
    using Offset = std::conditional_t<use_wave64, uint32_t, size_t>;
    __shared__ Offset even_z_offsets[Step / 2 + 4];
    __shared__ Offset odd_z_offsets[Step / 2 + 4];
    if (threadIdx.x < Step / 2 + 4) {
        const int input_z = int(blockIdx.y) * Step - 4 + 2 * threadIdx.x;
        even_z_offsets[threadIdx.x] = size_t(plane_sample<Step + 4, Inverse>(input_z, active.z)) * stridez;
        odd_z_offsets[threadIdx.x] = size_t(plane_sample<Step + 4, Inverse>(input_z + 1, active.z)) * stridez;
    }
    __syncthreads();
    if (column >= stridez) return;

    const int x = column % active.x;
    const int y = column / active.x;
    const T* low = (Inverse && src.low) ? src.low : src.base;
    constexpr int z_pairs = tilez / 2 + 4;
    static_assert(Step % tilez == 0);
    T prev_even[4], prev_odd[4];

#pragma unroll 1
    for (int step = 0; step < Step / tilez; ++step) {
        const int start_z = int(blockIdx.y) * Step + step * tilez;
        if (start_z >= active.z) break;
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
                if (z < active.z) emit(even_z[j], size_t(z) * stridez + column);
                if (z + 1 < active.z) emit(odd_z[j], size_t(z + 1) * stridez + column);
            } else {
                const int low_z = z / 2;
                const int high_z = (active.z + 1) / 2 + low_z;
                if (z < active.z) emit(even_z[j], size_t(low_z) * stridez + column, x, y, low_z);
                if (z + 1 < active.z) emit(odd_z[j], size_t(high_z) * stridez + column, x, y, high_z);
            }
        }
    }
}

template <class T, bool Forward, class Emit>
__global__ void identity(Read<T> src, dim3 active, Emit emit) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(active.x) * active.y * active.z) return;
    const int x = i % active.x;
    const int y = (i / active.x) % active.y;
    const int z = i / (size_t(active.x) * active.y);
    if constexpr (Forward)
        emit(src.get(x, y, z), src.index(x, y, z), x, y, z);
    else
        emit(src.get(x, y, z), src.index(x, y, z));
}

inline dim3 shrink(dim3 active, int axes) {
    if (axes != 1) {
        active.x = (active.x + 1) / 2;
        active.y = (active.y + 1) / 2;
    }
    if (axes != 2) active.z = (active.z + 1) / 2;
    return active;
}

} // namespace WALTZ::allhalo
