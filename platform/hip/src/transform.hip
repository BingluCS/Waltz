#include "codec.cuh"
#include "format/Layout.hpp"

#include <cmath>
#include <type_traits>

#define CDF97_MAX_LEVELS 5

namespace CDF97 {

template <typename T>
struct DwtQuantParams {
    uint16_t* mag;
    uint32_t* signs;
    T* coefficients;
    const uint16_t* rank;
    uint32_t block_depth;
    uint32_t blocks_x;
    uint32_t blocks_y;
    uint32_t depth_shift;
    uint32_t block_elems;
    T inv_q;
    T q;
    uint32_t* quant_index;
    int32_t* quant_value;
    unsigned int* num_quant_outliers;
    uint32_t quant_capacity;
};

static __constant__ DwtQuantParams<double> double_quant_params;
static __constant__ DwtQuantParams<float> float_quant_params;

template <typename T>
WALTZ::gpu::Error set_quant_params(uint16_t* mag, uint32_t* signs, T* coefficients,
                                   const uint16_t* rank, const dim3& dims, uint32_t block_depth,
                                   double quantum, uint32_t* quant_index, int32_t* quant_value,
                                   unsigned int* num_quant_outliers, uint32_t quant_capacity,
                                   WALTZ::gpu::Stream stream) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "fused quantization supports float and double");
    const uint32_t depth_shift = static_cast<uint32_t>(__builtin_ctz(block_depth));
    const DwtQuantParams<T> params{
        mag, signs, coefficients, rank, block_depth,
        (dims.x + 15U) >> 4U, (dims.y + 15U) >> 4U,
        depth_shift, 16U * 16U * block_depth,
        static_cast<T>(1.0 / quantum), static_cast<T>(quantum),
        quant_index, quant_value, num_quant_outliers, quant_capacity};
    if constexpr (std::is_same_v<T, double>)
        return hipMemcpyToSymbolAsync(
            double_quant_params, &params, sizeof(params), 0, hipMemcpyHostToDevice, stream);
    else
        return hipMemcpyToSymbolAsync(
            float_quant_params, &params, sizeof(params), 0, hipMemcpyHostToDevice, stream);
}

template WALTZ::gpu::Error set_quant_params<float>(
    uint16_t*, uint32_t*, float*, const uint16_t*, const dim3&, uint32_t, double,
    uint32_t*, int32_t*, unsigned*, uint32_t, WALTZ::gpu::Stream);
template WALTZ::gpu::Error set_quant_params<double>(
    uint16_t*, uint32_t*, double*, const uint16_t*, const dim3&, uint32_t, double,
    uint32_t*, int32_t*, unsigned*, uint32_t, WALTZ::gpu::Stream);

template <bool RegularBlocks, typename T, bool ExplicitTarget = false>
__device__ __forceinline__ bool quantization(
    T value, size_t offset, uint32_t x, uint32_t y, uint32_t z,
    const dim3& dims, T* target = nullptr) {
    const DwtQuantParams<T>* params;
    if constexpr (std::is_same_v<T, float>)
        params = &float_quant_params;
    else
        params = &double_quant_params;

    T* const coefficients = ExplicitTarget ? target : params->coefficients;
    const T scaled = value * params->inv_q;
    long long rounded;
    if constexpr (std::is_same_v<T, float>)
        rounded = llrintf(scaled);
    else
        rounded = llrint(scaled);
    if (rounded == 0) {
        coefficients[offset] = T(0);
        return false;
    }

    const bool negative = rounded < 0;
    const int32_t mag = (rounded > INT32_MAX || rounded < -INT32_MAX)
                            ? INT32_MAX
                            : int32_t(negative ? -rounded : rounded);

    constexpr uint32_t Bx = 16U;
    constexpr uint32_t By = 16U;
    const uint32_t block_depth = params->block_depth;
    size_t morton_pos;
    if constexpr (RegularBlocks) {
        const uint32_t block = (x >> 4U) + params->blocks_x * (y >> 4U) +
                               params->blocks_x * params->blocks_y * (z >> params->depth_shift);
        const uint32_t local = (x & (Bx - 1U)) + (y & (By - 1U)) * Bx + (z & (block_depth - 1U)) * Bx * By;
        morton_pos = static_cast<size_t>(block) * params->block_elems + params->rank[local];
    } else {
        const uint32_t start_x = x & ~(Bx - 1U);
        const uint32_t start_y = y & ~(By - 1U);
        uint32_t start_z, local_z;
        if ((block_depth & (block_depth - 1U)) == 0U) {
            start_z = z & ~(block_depth - 1U);
            local_z = z & (block_depth - 1U);
        } else {
            start_z = (z / block_depth) * block_depth;
            local_z = z - start_z;
        }
        const bool full_block = start_x + Bx <= dims.x &&
                          start_y + By <= dims.y &&
                          start_z + block_depth <= dims.z;
        size_t block_base;
        size_t rank;
        if (full_block) {
            const uint32_t local = (x & (Bx - 1U)) + ((y & (By - 1U)) << 4U) + (local_z << 8U);
            block_base = static_cast<size_t>(dims.x) * dims.y * start_z +
                         static_cast<size_t>(dims.x) * block_depth * start_y +
                         static_cast<size_t>(Bx) * block_depth * start_x;
            rank = params->rank[local];
        } else {
            const uint32_t dx = min(Bx, dims.x - start_x);
            const uint32_t dy = min(By, dims.y - start_y);
            const uint32_t dz = min(block_depth, dims.z - start_z);
            block_base = static_cast<size_t>(dims.x) * dims.y * start_z +
                         static_cast<size_t>(dims.x) * dz * start_y +
                         static_cast<size_t>(dy) * dz * start_x;
            const size_t local = (x & (Bx - 1U)) + static_cast<size_t>(y & (By - 1U)) * dx +
                                 static_cast<size_t>(local_z) * dx * dy;
            const uint32_t shape_id = static_cast<uint32_t>(dx != Bx) |
                                      (static_cast<uint32_t>(dy != By) << 1U) |
                                      (static_cast<uint32_t>(dz != block_depth) << 2U);
            rank = params->rank[shape_id * params->block_elems + local];
        }
        morton_pos = block_base + rank;
    }

    params->mag[morton_pos] = static_cast<uint16_t>(mag > 65535 ? 65535 : mag);
    if (negative && mag != 0)
        atomicOr(params->signs + (morton_pos >> 5U), 1U << (morton_pos & 31U));
    coefficients[offset] = static_cast<T>(negative ? -mag : mag) * params->q;
    if (mag > 65535) {
        const unsigned int slot = atomicAdd(params->num_quant_outliers, 1U);
        if (slot < params->quant_capacity) {
            params->quant_index[slot] = static_cast<uint32_t>(offset);
            params->quant_value[slot] = mag;
        }
    }
    return true;
}

} // namespace CDF97

namespace WALTZ::allhalo {

template <class T, bool Regular, bool FineTarget = false>
struct Quant {
    T* low;
    dim3 dims;
    dim3 active;
    bool include_z;
    bool last;

    __device__ __forceinline__ void operator()(T value, size_t at, int x, int y, int z) const {
        if (last || x >= int((active.x + 1) / 2) || y >= int((active.y + 1) / 2) ||
            (include_z && z >= int((active.z + 1) / 2))) {
            CDF97::quantization<Regular, T, FineTarget>(value, at, x, y, z, dims, low);
        } else {
            low[at] = value;
        }
    }
};

} // namespace WALTZ::allhalo

namespace WALTZ::gpu {
__device__ inline double sub(double a, double b) { return a - b; }
__device__ inline double add(double a, double b) { return a + b; }
} // namespace WALTZ::gpu

namespace WALTZ::native_repairs {

// Exact TwoDiff error-bound check on rounding-boundary ties.
__device__ inline bool within(double a, double b, double bound) {
    const double hi = gpu::sub(a, b);
    if (!isfinite(hi) || fabs(hi) > bound) return false;
    if (fabs(hi) < bound) return true;
    const double bv = gpu::sub(a, hi);
    const double lo = gpu::add(gpu::sub(a, gpu::add(hi, bv)), gpu::sub(bv, b));
    return !((hi > 0 && lo > 0) || (hi < 0 && lo < 0));
}

template <class T>
__device__ __forceinline__ void Emit<T>::operator()(T value, size_t i) const {
    check(value, input[i], i);
}

template <class T>
__device__ __forceinline__ void Emit<T>::pair(T left, T right, size_t i) const {
    if constexpr (std::is_same_v<T, float>) {
        if ((reinterpret_cast<uintptr_t>(input + i) & 7u) == 0) {
            const float2 refs = *reinterpret_cast<const float2*>(input + i);
            check(left, refs.x, i);
            check(right, refs.y, i + 1);
            return;
        }
    }
    check(left, input[i], i);
    check(right, input[i + 1], i + 1);
}

template <class T>
__device__ __forceinline__ void Emit<T>::check(T value, T ref, size_t i) const {
    const T err = value - ref;
    const T mag = fabs(err);
    if (mag < native_bound) return;
    if (mag == native_bound && within(double(value), double(ref), bound)) return;
    if (!isfinite(err) || !within(double(value - err), double(ref), bound)) {
        atomicOr(invalid, 1U);
        return;
    }
    const unsigned slot = atomicAdd(num_pwe, 1U);
    if (slot < pwe_capacity) {
        pwe_index[slot] = uint32_t(i);
        pwe_error[slot] = err;
    }
}

} // namespace WALTZ::native_repairs

namespace WALTZ::allhalo {

template <class T>
struct Read {
    const T* base;
    const T* low;
    dim3 dims;
    dim3 low_dims;

    __device__ __forceinline__ size_t index(int x, int y, int z) const {
#if WALTZ_DCU_TUNED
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

inline constexpr bool use_wave64 = WALTZ_DCU_TUNED;

__device__ __forceinline__ float madd(float a, float b, float c) { return fmaf(a, b, c); }
__device__ __forceinline__ double madd(double a, double b, double c) { return fma(a, b, c); }

template <bool Up, bool Native, class T>
__device__ __forceinline__ T neighbor(T value) {
    if constexpr (use_wave64 && Native && std::is_same_v<T, float>) {
        const unsigned shifted = __builtin_amdgcn_mov_dpp(
            __float_as_uint(value), Up ? 0x138 : 0x130, 15, 15, false);
        return (threadIdx.x & 31u) == (Up ? 0u : 31u) ? value : __uint_as_float(shifted);
    }
    if constexpr (Up)
        return __shfl_up(value, 1, 32);
    else
        return __shfl_down(value, 1, 32);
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
using HaloOffset = std::conditional_t<std::is_same_v<T, double>, uint32_t, size_t>;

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
    constexpr int window_y = 15;
    __shared__ unsigned z_offsets[tilez + 8];
    __shared__ unsigned y_offsets[16];
    if (threadIdx.x < tilez + 8)
        z_offsets[threadIdx.x] = mirror(start_z + int(threadIdx.x) - 4, nz) * stridez;
    if (threadIdx.x < 16)
        y_offsets[threadIdx.x] = mirror(start_y + int(threadIdx.x) - 4, ny) * stridey;
    __syncthreads();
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
void forward(const T* __restrict__ src, int nx, int ny, int nz, Emit emit) {
    extern __shared__ __align__(16) unsigned char halo_storage[];
    forward_tile<tilez>(src, reinterpret_cast<T*>(halo_storage), nx, ny, nz, nx, size_t(nx) * ny, emit);
}

// Dyadic synthesis uses Z, then Y, then X on both the repair and decode paths.
// Only the four interior Y pairs need X shuffles. All lanes participate before stores.
template <int Z, class T, class Emit, bool SingleFold = false>
__global__
__launch_bounds__(WALTZ_DCU_TUNED ? 512 : 256)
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
__launch_bounds__(WALTZ_DCU_TUNED ? 512 : 256)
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
void forward_xyz(Read<T> src, dim3 active, Emit emit) {
    extern __shared__ __align__(16) unsigned char memory[];
    halo3d::forward_tile<tilez>(src.base, reinterpret_cast<T*>(memory), active.x, active.y, active.z,
                               src.dims.x, size_t(src.dims.x) * src.dims.y, emit);
}

template <int Z, class T, class Emit, bool SingleFold = false>
__global__
__launch_bounds__(WALTZ_DCU_TUNED ? 512 : 256)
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

template <class T>
__device__ __forceinline__ void synth_low(T& even, T& odd) {
    even *= CDF97::inv_scale<T>;
    even = madd(-CDF97::delta<T>, -T(0), even);
    odd = madd(-CDF97::gamma<T>, even + neighbor<false, false>(even), -T(0));
    even = madd(-CDF97::beta<T>, odd + neighbor<true, false>(odd), even);
    odd = madd(-CDF97::alpha<T>, even + neighbor<false, false>(even), odd);
}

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
    if (z >= int(active.z) || tile_x * 56 >= int(active.x)) return;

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
    if (z >= int(active.z) || tile_x * 56 >= int(active.x)) return;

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
    // HIP has no decoded activity map. Vote on the loaded X detail band.
    bool has_detail = false;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        has_detail |= (even_y1[j] != T(0)) | (odd_y1[j] != T(0));
    }
    const bool high_x_active = __any(has_detail);
    // Synthesize Y first. Only four interior pairs need X shuffles.
    warp97::lift_inverse(even_y0, odd_y0);
    if (high_x_active) {
        warp97::lift_inverse(even_y1, odd_y1);
    }
#pragma unroll
    for (int j = 2; j < 6; ++j) {
        const int y = halo_y + 2 * j;
        if (!high_x_active) {
            synth_low(even_y0[j], even_y1[j]);
            synth_low(odd_y0[j], odd_y1[j]);
        } else {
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

// After Z synthesis, each wave reduces 16 Y rows to 8 before synthesizing 120 X samples.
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
    }
    warp97::lift_inverse(even, odd);
    warp97::lift_inverse(next_even, next_odd);
#pragma unroll
    for (int j = 2; j < 6; ++j) {
        synthesize_x(even[j], next_even[j]);
        synthesize_x(odd[j], next_odd[j]);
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
inline bool use_pipeline(const dim3& dims, int lz) {
    const size_t columns = size_t(dims.x) * dims.y;
    if (!WALTZ_DCU_TUNED || lz < 2 || columns < threads) return false;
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
__device__ __forceinline__ void forward_z_step(T (&state)[CDF97_MAX_LEVELS][5], T sample, int t, int n, int lz,
                                               T* data, size_t stridez) {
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
        if (i < n / 2) data[(i + lo) * stridez] = next_gamma * (-CDF97::inv_scale<T>);
        if (lz == 1) {
            data[i * stridez] = low;
            return;
        }
    }
    if constexpr (Level + 1 < CDF97_MAX_LEVELS) {
        if (lz > 1) forward_z_step<Level + 1>(state, low, i, lo, lz - 1, data, stridez);
    }
}

template <class T>
__global__ void forward(const T* input, dim3 dims, int lz, T* data) {
    const size_t column = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stridez = size_t(dims.x) * dims.y;
    if (column >= stridez) return;
    T state[CDF97_MAX_LEVELS][5]{};
    const int n = dims.z;
    const int end = (((n - 1) >> lz) << lz) + 4 * ((1 << lz) - 1);
#pragma unroll 1
    for (int t = 0; t <= end; ++t) {
        forward_z_step<0>(state, t < n ? input[t * stridez + column] : T(0), t, n, lz,
                          data + column, stridez);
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
__global__ void inverse_pair(const T* z_bands, const T* low, dim3 active, Emit emit) {
    const size_t column = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stridez = size_t(active.x) * active.y;
    if (column >= stridez) return;

    const int low_end = (active.z + 3) / 4;
    const auto load = [z_bands = z_bands + column, low = low + column, low_end, stridez](int z) {
        return (z < low_end ? low : z_bands)[z * stridez];
    };
    T state[2][4 + 3 + 4]{};
#pragma unroll 1
    for (int i = 0; i < int(active.z); ++i)
        emit(inverse_z_step<0>(state, load, active.z, i), i * stridez + column);
}

} // namespace WALTZ::allhalo::plane_z

namespace WALTZ::allhalo {

template <class T, class Emit>
inline void dwt_xy(const Read<T>& src, const dim3& active, const Emit& emit, hipStream_t stream) {
    const unsigned tiles_x = (active.x + 55) / 56;
    const unsigned tiles_y = (active.y + 7) / 8;
#if WALTZ_DCU_TUNED
    if (active.z == 1) {
        const unsigned tile_pairs = (tiles_x + 1) / 2;
        if (tiles_y > 65535)
            transform_xy<T, Emit, true><<<tile_pairs * tiles_y, 64, 0, stream>>>(src, active, emit);
        else
            transform_xy<T><<<dim3(tile_pairs, tiles_y), 64, 0, stream>>>(src, active, emit);
        return;
    }
#endif
    if (active.z == 1 && tiles_y > 65535) {
        transform_xy<T, Emit, true><<<tiles_x * tiles_y, 32, 0, stream>>>(src, active, emit);
        return;
    }
    const unsigned warps_per_block = active.z == 1 ? 1 : 4;
    const dim3 grid(tiles_x, tiles_y, (active.z + warps_per_block - 1) / warps_per_block);
    transform_xy<T><<<grid, 32 * warps_per_block, 0, stream>>>(src, active, emit);
}

template <class T, class Emit>
inline void idwt_xy(const Read<T>& src, const dim3& active, const Emit& emit, hipStream_t stream) {
    const unsigned tiles_x = (active.x + 55) / 56;
    const unsigned tiles_y = (active.y + 7) / 8;
#if WALTZ_DCU_TUNED
    if (active.z == 1) {
        const unsigned tile_pairs = (tiles_x + 1) / 2;
        if (tiles_y > 65535)
            itransform_xy<T, Emit, true><<<tile_pairs * tiles_y, 64, 0, stream>>>(src, active, emit);
        else
            itransform_xy<T><<<dim3(tile_pairs, tiles_y), 64, 0, stream>>>(src, active, emit);
        return;
    }
#endif
    if (active.z == 1 && tiles_y > 65535) {
        itransform_xy<T, Emit, true><<<tiles_x * tiles_y, 32, 0, stream>>>(src, active, emit);
        return;
    }
    const unsigned warps_per_block = active.z == 1 ? 1 : 4;
    const dim3 grid(tiles_x, tiles_y, (active.z + warps_per_block - 1) / warps_per_block);
    itransform_xy<T><<<grid, 32 * warps_per_block, 0, stream>>>(src, active, emit);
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
__global__ void depth(const T* __restrict__ input, dim3 active, Emit emit, int steps) {
    constexpr int tilez = (std::is_same_v<T, float> ? 8 : 4) * (Inverse ? 2 : 1);
    constexpr int z_pairs = tilez / 2 + 4;
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stridez = active.x * active.y;
    if (column >= stridez) return;

    const unsigned x = column % active.x;
    const unsigned y = column / active.x;
    T prev_even[4], prev_odd[4];

#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        const int halo_z = (int(blockIdx.y) * steps + step) * tilez - 4;
        if (halo_z + 4 >= int(active.z)) break;
        T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
        for (int j = 0; j < z_pairs; ++j) {
            if (j < 4 && step) {
                even_z[j] = prev_even[j];
                odd_z[j] = prev_odd[j];
            } else {
                const unsigned even_off = sample_index<Inverse>(halo_z + 2 * j, active.z) * stridez + column;
                const unsigned odd_off = sample_index<Inverse>(halo_z + 2 * j + 1, active.z) * stridez + column;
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
                if (z < active.z) emit(even_z[j], z * stridez + column);
                if (z + 1 < active.z) emit(odd_z[j], (z + 1) * stridez + column);
            } else {
                const unsigned low_z = z / 2;
                const unsigned high_z = low_z + (active.z + 1) / 2;
                if (z < active.z) emit(even_z[j], low_z * stridez + column, x, y, low_z);
                if (z + 1 < active.z) emit(odd_z[j], high_z * stridez + column, x, y, high_z);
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
__global__ void strip(const T* __restrict__ input, dim3 active, Emit emit) {
    constexpr int wave_width = 64;
    constexpr int pairs_per_lane = 1;
    constexpr int tilex = 2 * pairs_per_lane * wave_width - 8;
    const unsigned lane = threadIdx.x % wave_width;
    const int x = int(blockIdx.x) * tilex + int(lane) * 2 * pairs_per_lane - 4;
    const int halo_y = int(blockIdx.y) * 8 - 4;
    const unsigned z = blockIdx.z * (blockDim.x / wave_width) + threadIdx.x / wave_width;
    if (z >= active.z) return;

    const unsigned z_offset = z * active.x * active.y;
    T even_y[2 * pairs_per_lane][8], odd_y[2 * pairs_per_lane][8];
    unsigned x_indices[2 * pairs_per_lane];
#pragma unroll
    for (int k = 0; k < 2 * pairs_per_lane; ++k)
        x_indices[k] = sample_index<Inverse>(x + k, active.x);

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const T* even_row = input + z_offset + sample_index<Inverse>(halo_y + 2 * j, active.y) * active.x;
        const T* odd_row = input + z_offset + sample_index<Inverse>(halo_y + 2 * j + 1, active.y) * active.x;
#pragma unroll
        for (int k = 0; k < 2 * pairs_per_lane; ++k) {
            even_y[k][j] = (j == 0 && Inverse) ? T(0) : even_row[x_indices[k]];
            odd_y[k][j] = odd_row[x_indices[k]];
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
            T even_x[2 * pairs_per_lane], odd_x[2 * pairs_per_lane];
#pragma unroll
            for (int k = 0; k < 2 * pairs_per_lane; ++k) {
                even_x[k] = even_y[k][j];
                odd_x[k] = odd_y[k][j];
            }
            horizontal<wave_width, true, pairs_per_lane>(even_x);
            horizontal<wave_width, true, pairs_per_lane>(odd_x);
            if (lane >= 2 / pairs_per_lane && lane < wave_width - 2 / pairs_per_lane && y < active.y) {
#pragma unroll
                for (int k = 0; k < 2 * pairs_per_lane; ++k) {
                    if (unsigned(x + k) < active.x) {
                        const unsigned output_offset = z_offset + y * active.x + x + k;
                        emit(even_x[k], output_offset);
                        if (y + 1 < active.y) emit(odd_x[k], output_offset + active.x);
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
            if (lane >= 2 / pairs_per_lane && lane < wave_width - 2 / pairs_per_lane && y < active.y) {
                const unsigned low_y_offset = z_offset + (y / 2) * active.x;
                const unsigned high_y_offset = low_y_offset + ((active.y + 1) / 2) * active.x;
#pragma unroll
                for (int k = 0; k < 2 * pairs_per_lane; ++k) {
                    if (unsigned(x + k) < active.x) {
                        const unsigned band_x = (x + k) / 2 + ((k & 1) ? (active.x + 1) / 2 : 0);
                        emit(ev[k], low_y_offset + band_x);
                        if (y + 1 < active.y) emit(od[k], high_y_offset + band_x);
                    }
                }
            }
        }
    }
}

// The Z pass has already separated its bands. Each wave advances one slice in Y.
template <int steps, class T, class Emit>
__global__ void forward_strip(const T* __restrict__ input, dim3 active, Emit emit) {
    constexpr int wave_width = 64;
    const int lane = threadIdx.x % wave_width;
    const int x = int(blockIdx.x) * 120 + 2 * lane - 4;
    const int start_y = int(blockIdx.y) * steps * 8;
    const unsigned z = blockIdx.z * (blockDim.x / wave_width) + threadIdx.x / wave_width;
    if (z >= active.z) return;

    const unsigned z_offset = z * active.x * active.y;
    const int even_x = sample_index<false>(x, active.x);
    const int odd_x = sample_index<false>(x + 1, active.x);
    T even_state[4]{}, odd_state[4]{};
#pragma unroll 1
    for (int step = 0; step <= steps; ++step) {
        const int output_y = start_y + (step - 1) * 8;
        if (output_y >= int(active.y)) break;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int y = output_y + 2 * pair;
            const T* odd_line = input + z_offset + sample_index<false>(y + 3, active.y) * active.x;
            const T* even_line = input + z_offset + sample_index<false>(y + 4, active.y) * active.x;
            T low[2], high[2];
            halo3d::advance_forward_y(even_state, odd_line[even_x], even_line[even_x], low[0], high[0]);
            halo3d::advance_forward_y(odd_state, odd_line[odd_x], even_line[odd_x], low[1], high[1]);
            if (step > 0 && y < int(active.y)) {
                horizontal<wave_width, false, 1>(low);
                horizontal<wave_width, false, 1>(high);
                if (lane >= 2 && lane < wave_width - 2) {
                    const unsigned low_y = y / 2;
                    const unsigned high_y = low_y + (active.y + 1) / 2;
#pragma unroll
                    for (int side = 0; side < 2; ++side) {
                        if (unsigned(x + side) < active.x) {
                            const unsigned band_x = x / 2 + (side ? (active.x + 1) / 2 : 0);
                            emit(low[side], z_offset + low_y * active.x + band_x, band_x, low_y, z);
                            if (unsigned(y + 1) < active.y)
                                emit(high[side], z_offset + high_y * active.x + band_x, band_x, high_y, z);
                        }
                    }
                }
            }
        }
    }
}

template <class T>
inline bool valid(const dim3& active, const T* input, T* scratch) {
    return active.x >= 128 && active.y >= 16 && active.z >= 64 &&
           active.y <= 8 * 65535 && active.z <= 4 * 65535 && input != scratch && scratch;
}

template <class T, bool Inverse, class Emit>
inline void split(const T* input, T* scratch, const dim3& active, const Emit& emit, int steps, hipStream_t stream) {
    constexpr int tilez = (std::is_same_v<T, float> ? 8 : 4) * (Inverse ? 2 : 1);
    constexpr int threads = 128;
    const dim3 z_grid((active.x * active.y + threads - 1) / threads, (active.z + steps * tilez - 1) / (steps * tilez));
    const dim3 xy_grid((active.x + 119) / 120, (active.y + 7) / 8, (active.z + 3) / 4);
    if constexpr (Inverse) {
        depth<T, true><<<z_grid, threads, 0, stream>>>(input, active, Store<T>{scratch}, steps);
        strip<T, true><<<xy_grid, 256, 0, stream>>>(scratch, active, emit);
    } else {
        constexpr int y_steps = 4;
        const dim3 strip_grid(xy_grid.x, (xy_grid.y + y_steps - 1) / y_steps, xy_grid.z);
        depth<T, false><<<z_grid, threads, 0, stream>>>(input, active, Store<T>{scratch}, steps);
        forward_strip<y_steps><<<strip_grid, 256, 0, stream>>>(scratch, active, emit);
    }
}

} // namespace split_wave

template <class T, class Emit>
inline void idwt_halo(const T* src, const dim3& active, const Emit& emit, hipStream_t stream) {
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    constexpr unsigned shared_bytes = Z * 16 * 64 * sizeof(T);
    const dim3 grid((active.x + 55) / 56, (active.y + 7) / 8, (active.z + Z - 1) / Z);
    if (active.x >= 64 && active.y >= 64 && active.z >= 64) {
        halo3d::inverse<Z, T, Emit, true>
            <<<grid, WALTZ_DCU_TUNED ? 512 : 256, shared_bytes, stream>>>(src, active.x, active.y, active.z, emit);
        return;
    }
    halo3d::inverse<Z, T, Emit>
        <<<grid, WALTZ_DCU_TUNED ? 512 : 256, shared_bytes, stream>>>(src, active.x, active.y, active.z, emit);
}

template <class T, class Emit>
inline void idwt_xyz(const Read<T>& src, const dim3& active, const Emit& emit, hipStream_t stream) {
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    constexpr unsigned shared_bytes = Z * 16 * 64 * sizeof(T);
    const dim3 grid((active.x + 55) / 56, (active.y + 7) / 8, (active.z + Z - 1) / Z);
    if (active.x >= 64 && active.y >= 64 && active.z >= 64) {
        inverse_xyz<Z, T, Emit, true><<<grid, WALTZ_DCU_TUNED ? 512 : 256, shared_bytes, stream>>>(src, active, emit);
        return;
    }
    inverse_xyz<Z, T, Emit><<<grid, WALTZ_DCU_TUNED ? 512 : 256, shared_bytes, stream>>>(src, active, emit);
}

template <class T>
static void dwt_z(const T* input, T* data, T* scratch, T* coefficients, const dim3& dims, int lz, gpu::Stream stream) {
    if (plane_z::use_pipeline(dims, lz)) {
        constexpr int block = plane_z::threads;
        plane_z::forward<<<(dims.x * dims.y + block - 1) / block, block, 0, stream>>>(input, dims, lz, data);
        return;
    }

    dim3 active = dims;
    for (int level = 0; level < lz; ++level) {
        T* next_low = (level & 1) ? coefficients : scratch;
        constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
        constexpr int step = 32;
        constexpr int threads = std::is_same_v<T, float> ? 128 : 256;
        zline<Z, T, false, ZSplit<T>, step>
            <<<dim3((active.x * active.y + threads - 1) / threads, (active.z + step - 1) / step),
               threads, 0, stream>>>(Read<T>{input, nullptr, dims, dim3(0, 0, 0)}, active,
                                     ZSplit<T>{data, next_low, int((active.z + 1) / 2), level + 1 == lz});
        input = next_low;
        active = shrink(active, 1);
    }
}

template <class T, class Final>
static void idwt_z(T* z_bands, T* z_scratch, T* scratch, const dim3& dims, int lz,
                   const Final& final, gpu::Stream stream) {
    dim3 sizes[CDF97_MAX_LEVELS];
    dim3 level_dims = dims;
    for (int level = 0; level < lz; ++level) {
        sizes[level] = level_dims;
        level_dims = shrink(level_dims, 1);
    }
    const T* previous_low = nullptr;
    const bool pipeline = plane_z::use_pipeline(dims, lz);
    for (int level = lz - 1; level >= 0; --level) {
        if (pipeline && level >= 1) {
            constexpr int block = plane_z::threads;
            const dim3 grid((dims.x * dims.y + block - 1) / block);
            const T* low = previous_low ? previous_low : z_bands;
            if (level == 1) {
                plane_z::inverse_pair<<<grid, block, 0, stream>>>(z_bands, low, sizes[level - 1], final);
            } else {
                T* dst = ((level / 2) & 1) ? z_scratch : scratch;
                plane_z::inverse_pair<<<grid, block, 0, stream>>>(z_bands, low, sizes[level - 1], Store<T>{dst});
                previous_low = dst;
            }
            --level;
        } else {
            const Read<T> src{z_bands, previous_low, dims, level + 1 < lz ? sizes[level + 1] : dim3(0, 0, 0)};
            T* dst = (level & 1) ? z_scratch : scratch;
            const dim3 active = sizes[level];
            constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
            constexpr int step = 32;
            constexpr int threads = std::is_same_v<T, float> ? 128 : 256;
            const dim3 grid((active.x * active.y + threads - 1) / threads, (active.z + step - 1) / step);
            if (level == 0)
                zline<Z, T, true, Final, step><<<grid, threads, 0, stream>>>(src, active, final);
            else
                zline<Z, T, true, Store<T>, step><<<grid, threads, 0, stream>>>(src, active, Store<T>{dst});
            previous_low = dst;
        }
    }
}

template <CoefficientLayout Layout, class T, class Final>
static void idwt_finest(T* fine, T* stage, const dim3& dims, const Final& final, gpu::Stream stream) {
    const bool native = std::is_same_v<T, float> && dims.y >= 128 && !(dims.x % 4);
    if (!native && split_wave::valid(dims, fine, stage)) {
        if constexpr (Layout == CoefficientLayout::Compression) {
            constexpr int steps = std::is_same_v<T, float> ? 2 : 4;
            split_wave::split<T, true>(fine, stage, dims, final, steps, stream);
            return;
        } else if constexpr (std::is_same_v<T, float>) {
            if (dims.y >= 64 && dims.z <= 65535 * 8) {
                halo3d::slide_i<16><<<dim3((dims.x + 55) / 56, (dims.y + 23) / 24, (dims.z + 15) / 16),
                                      512, 65536, stream>>>(fine, dims.x, dims.y, dims.z, final, 3);
                return;
            }
        }
    }
    if constexpr (WALTZ_DCU_TUNED && std::is_same_v<T, float>) {
        if (dims.x >= 128 && dims.y >= 128 && dims.y <= 65535 && dims.z >= 64 && (dims.x & 3u) == 0 &&
            (dims.z + 3u) / 4u <= 65535 &&
            ((reinterpret_cast<uintptr_t>(stage) | reinterpret_cast<uintptr_t>(fine)) & 7u) == 0) {
            wave64::inverse_zpairs<<<dim3((dims.x + 255u) / 256u, dims.y, (dims.z + 15u) / 16u), 128, 0, stream>>>(
                fine, dims, stage);
            wave64::inverse_xy_pairs<<<dim3((dims.x + 119u) / 120u, (dims.y + 7u) / 8u, (dims.z + 3u) / 4u),
                                       256, 0, stream>>>(stage, dims, final);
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
            const Final& final, const uint32_t* active_blocks, uint32_t block_depth, gpu::Stream stream) {
    (void)active_blocks;
    (void)block_depth;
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
                const int steps = (std::is_same_v<T, float> && !(active.x % 4)) ? 4 : 3;
                if (split_wave::valid(active, input, scratch))
                    split_wave::split<T, false>(input, scratch, active, fine, steps, stream);
                else
                    halo3d::forward<Z><<<grid, 256, 64 * 15 * Z * sizeof(T), stream>>>(
                        input, active.x, active.y, active.z, fine);
            } else if (level == 0) {
                halo3d::forward<Z><<<grid, 256, 64 * 15 * Z * sizeof(T), stream>>>(
                    input, active.x, active.y, active.z, emit);
            } else {
                forward_xyz<Z><<<grid, 256, 64 * 15 * Z * sizeof(T), stream>>>(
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
            const Final& final, const uint32_t* active_blocks, uint32_t block_depth, gpu::Stream stream) {
    (void)active_blocks;
    (void)block_depth;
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
        for (int level = lxy - 1; level >= 1; --level) {
            const Read<T> src{coarse, previous_low, dims, level + 1 < lxy ? sizes[level + 1] : dim3(0, 0, 0)};
            T* dst = (level & 1) ? fine : scratch;
            idwt_xyz(src, sizes[level], Store<T>{dst}, stream);
            previous_low = dst;
        }
        idwt_finest<Layout>(fine, fine == data ? coefficients : data, dims, final, stream);
        return;
    }

    for (int level = lxy - 1; level >= 0; --level) {
        const Read<T> src{coefficients, previous_low, dims, level + 1 < lxy ? sizes[level + 1] : dim3(0, 0, 0)};
        T* dst = lz ? ((level & 1) ? scratch : data) : ((level & 1) ? data : scratch);
        const dim3 active = sizes[level];
        if (level == 0 && !lz)
            idwt_xy(src, active, final, stream);
        else
            idwt_xy(src, active, Store<T>{dst}, stream);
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
    float*, float*, float*, const dim3&, int, const native_repairs::Emit<float>&,
    const uint32_t*, uint32_t, gpu::Stream);
template void idwt3d<CoefficientLayout::Compression>(
    float*, float*, float*, const dim3&, int, int, bool, const native_repairs::Emit<float>&,
    const uint32_t*, uint32_t, gpu::Stream);
template void idwt2d<CoefficientLayout::Decode>(
    float*, float*, float*, const dim3&, int, const Store<float>&,
    const uint32_t*, uint32_t, gpu::Stream);
template void idwt3d<CoefficientLayout::Decode>(
    float*, float*, float*, const dim3&, int, int, bool, const Store<float>&,
    const uint32_t*, uint32_t, gpu::Stream);

template void dwt2d<double, true>(const double*, double*, double*, const dim3&, int, gpu::Stream);
template void dwt3d<double, true>(const double*, double*, double*, double*, const dim3&, int, int, bool, gpu::Stream);
template void dwt2d<double, false>(const double*, double*, double*, const dim3&, int, gpu::Stream);
template void dwt3d<double, false>(const double*, double*, double*, double*, const dim3&, int, int, bool, gpu::Stream);
template void idwt2d<CoefficientLayout::Compression>(
    double*, double*, double*, const dim3&, int, const native_repairs::Emit<double>&,
    const uint32_t*, uint32_t, gpu::Stream);
template void idwt3d<CoefficientLayout::Compression>(
    double*, double*, double*, const dim3&, int, int, bool, const native_repairs::Emit<double>&,
    const uint32_t*, uint32_t, gpu::Stream);
template void idwt2d<CoefficientLayout::Decode>(
    double*, double*, double*, const dim3&, int, const Store<double>&,
    const uint32_t*, uint32_t, gpu::Stream);
template void idwt3d<CoefficientLayout::Decode>(
    double*, double*, double*, const dim3&, int, int, bool, const Store<double>&,
    const uint32_t*, uint32_t, gpu::Stream);

} // namespace WALTZ::allhalo

#ifdef WALTZ_BUILD_TESTS
namespace waltz_test {

void check_halo_addresses() {
    // Single reflection is valid only for axes of at least 64 samples.
    for (int n = 64; n <= 4096; ++n)
        for (int p = -4; p < n + 59; ++p)
            if (halo3d::coeff(p, n) != halo3d::inverse_coeff<true>(p, n))
                throw std::runtime_error("address mismatch");
}

template <class T, bool SingleFold>
void launch_halo(dim3 dims, const T* input, T* output) {
    using WALTZ::allhalo::Store;
    constexpr int tilez = std::is_same_v<T, float> ? 16 : 8;
    constexpr unsigned shared = tilez * 16 * 64 * sizeof(T);
    constexpr int threads = WALTZ_DCU_TUNED ? 512 : 256;
    const dim3 grid((dims.x + 55) / 56, (dims.y + 7) / 8, (dims.z + tilez - 1) / tilez);
    halo3d::inverse<tilez, T, Store<T>, SingleFold><<<grid, threads, shared>>>(
        input, dims.x, dims.y, dims.z, Store<T>{output});
    WALTZ::gpu::check(WALTZ_GPU(GetLastError)());
}

template void launch_halo<float, false>(dim3, const float*, float*);
template void launch_halo<float, true>(dim3, const float*, float*);
template void launch_halo<double, false>(dim3, const double*, double*);
template void launch_halo<double, true>(dim3, const double*, double*);

} // namespace waltz_test
#endif
