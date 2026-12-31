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
        return cudaMemcpyToSymbolAsync(
            double_quant_params, &params, sizeof(params), 0, cudaMemcpyHostToDevice, stream);
    else
        return cudaMemcpyToSymbolAsync(
            float_quant_params, &params, sizeof(params), 0, cudaMemcpyHostToDevice, stream);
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
__device__ inline double sub(double a, double b) { return __dsub_rn(a, b); }
__device__ inline double add(double a, double b) { return __dadd_rn(a, b); }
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
        return (size_t(z) * dims.y + y) * dims.x + x;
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

__device__ __forceinline__ float madd(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ double madd(double a, double b, double c) { return __fma_rn(a, b, c); }

template <bool Up, class T>
__device__ __forceinline__ T neighbor(T value) {
    if constexpr (Up)
        return __shfl_up_sync(0xffffffff, value, 1);
    else
        return __shfl_down_sync(0xffffffff, value, 1);
}

template <class T>
__device__ __forceinline__ void analysis_x(T& even, T& odd) {
    odd = madd(CDF97::alpha<T>, even + neighbor<false>(even), odd);
    even = madd(CDF97::beta<T>, odd + neighbor<true>(odd), even);
    odd = madd(CDF97::gamma<T>, even + neighbor<false>(even), odd);
    even = madd(CDF97::delta<T>, odd + neighbor<true>(odd), even);
    even *= CDF97::scale<T>;
    odd *= -CDF97::inv_scale<T>;
}

template <class T>
__device__ __forceinline__ void synthesis_x(T& even, T& odd) {
    even *= CDF97::inv_scale<T>;
    odd *= -CDF97::scale<T>;
    even = madd(-CDF97::delta<T>, odd + neighbor<true>(odd), even);
    odd = madd(-CDF97::gamma<T>, even + neighbor<false>(even), odd);
    even = madd(-CDF97::beta<T>, odd + neighbor<true>(odd), even);
    odd = madd(-CDF97::alpha<T>, even + neighbor<false>(even), odd);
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
__device__ __forceinline__ size_t& shared_z_offset(T* shared_mem, unsigned index) {
    return reinterpret_cast<size_t*>(shared_mem + (1 + index / 16) * SliceStride)[index % 16];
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
    analysis_x(low_even, low_odd);
    analysis_x(high_even, high_odd);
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
    constexpr int window_y = 16;
    __shared__ unsigned z_offsets[tilez + 8];
    __shared__ unsigned y_offsets[16];
    if (threadIdx.x < tilez + 8)
        z_offsets[threadIdx.x] = mirror(start_z + int(threadIdx.x) - 4, nz) * stridez;
    if (threadIdx.x < 16)
        y_offsets[threadIdx.x] = mirror(start_y + int(threadIdx.x) - 4, ny) * stridey;
    __syncthreads();
#pragma unroll 1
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
            odd_y0[pair] = input_y[pair * 128 + 64];
            odd_y1[pair] = input_y[pair * 128 + 96];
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
__launch_bounds__(256, std::is_same_v<T, float> ? 4 : 3)
void forward(const T* __restrict__ src, int nx, int ny, int nz, Emit emit) {
    extern __shared__ __align__(16) unsigned char halo_storage[];
    forward_tile<tilez>(src, reinterpret_cast<T*>(halo_storage), nx, ny, nz, nx, size_t(nx) * ny, emit);
}

// Dyadic synthesis uses Z, then Y, then X on both the repair and decode paths.
// Only the four interior Y pairs need X shuffles. All lanes participate before stores.
template <int Z, class T, class Emit, bool SingleFold = false>
__global__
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

    auto* y_offsets = reinterpret_cast<size_t*>(shared_mem);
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
            synthesis_x(even_y0[j], even_y1[j]);
            synthesis_x(odd_y0[j], odd_y1[j]);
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
__launch_bounds__(512, 2)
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
                synthesis_x(even_y0[j], even_y1[j]);
                synthesis_x(odd_y0[j], odd_y1[j]);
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
__launch_bounds__(256, std::is_same_v<T, float> ? 4 : 3)
void forward_xyz(Read<T> src, dim3 active, Emit emit) {
    extern __shared__ __align__(16) unsigned char memory[];
    halo3d::forward_tile<tilez>(src.base, reinterpret_cast<T*>(memory), active.x, active.y, active.z,
                               src.dims.x, size_t(src.dims.x) * src.dims.y, emit);
}

template <int Z, class T, class Emit, bool SingleFold = false>
__global__
void inverse_xyz(Read<T> src, dim3 active, Emit emit) {
    extern __shared__ __align__(16) unsigned char memory[];
    T* shared_mem = reinterpret_cast<T*>(memory);
    constexpr int z_pairs = Z / 2 + 4;
    constexpr int slice_stride = 64 * 16;

    const int halo_x = int(blockIdx.x) * 56 - 4;
    const int halo_y = int(blockIdx.y) * 8 - 4;
    const int halo_z = int(blockIdx.z) * Z - 4;
    const size_t stridez = size_t(src.dims.x) * src.dims.y;

    auto* y_offsets = reinterpret_cast<size_t*>(shared_mem);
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
            synthesis_x(even_y0[j], even_y1[j]);
            synthesis_x(odd_y0[j], odd_y1[j]);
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

template <class T, class Emit, bool FlatGrid = false>
__global__ void transform_xy(Read<T> src, dim3 active, Emit emit) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int warps_per_block = blockDim.x / 32;
    int tile_x = blockIdx.x;
    int tile_y = blockIdx.y;
    int z = int(blockIdx.z) * warps_per_block + warp;

    if constexpr (FlatGrid) {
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

    if (z >= int(active.z)) return;

    const int halo_x = tile_x * 56 - 4;
    const int halo_y = tile_y * 8 - 4;
    const int x = halo_x + 2 * lane;
    const int x0 = plane_sample<64, false>(x, active.x);
    const int x1 = plane_sample<64, false>(x + 1, active.x);
    const size_t z_offset = size_t(z) * src.dims.x * src.dims.y;
    const T* base_slice = src.base + z_offset;

    T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const size_t even_offset = size_t(plane_sample<16, false>(halo_y + 2 * j, active.y)) * src.dims.x;
        const size_t odd_offset = size_t(plane_sample<16, false>(halo_y + 2 * j + 1, active.y)) * src.dims.x;
        even_y0[j] = base_slice[even_offset + x0];
        even_y1[j] = base_slice[even_offset + x1];
        odd_y0[j] = base_slice[odd_offset + x0];
        odd_y1[j] = base_slice[odd_offset + x1];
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
// Four warps per Plane block. Preserve the original FP32 and FP64 residency.
__launch_bounds__(128, std::is_same_v<T, float> ? 10 : 8)
itransform_xy(Read<T> src, dim3 active, Emit emit) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int warps_per_block = blockDim.x / 32;
    int tile_x = blockIdx.x;
    int tile_y = blockIdx.y;
    int z = int(blockIdx.z) * warps_per_block + warp;

    if constexpr (FlatGrid) {
        const unsigned tiles_x = (active.x + 55) / 56;
        tile_x = blockIdx.x % tiles_x;
        tile_y = blockIdx.x / tiles_x;
    }

    __shared__ size_t y_offsets[16];
    if (threadIdx.x < 16) {
        const int y = tile_y * 8 - 4 + int(threadIdx.x);
        y_offsets[threadIdx.x] = size_t(plane_sample<16, true>(y, active.y)) * src.dims.x;
    }
    __syncthreads();
    if (z >= int(active.z)) return;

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
        const size_t even_offset = y_offsets[2 * j];
        const size_t odd_offset = y_offsets[2 * j + 1];
        even_y0[j] = j ? low_slice[even_offset + x0] : T(0);
        even_y1[j] = j ? base_slice[even_offset + x1] : T(0);
        odd_y0[j] = base_slice[odd_offset + x0];
        odd_y1[j] = base_slice[odd_offset + x1];
    }
    // Synthesize Y first. Only four interior pairs need X shuffles.
    warp97::lift_inverse(even_y0, odd_y0);
    warp97::lift_inverse(even_y1, odd_y1);
#pragma unroll
    for (int j = 2; j < 6; ++j) {
        const int y = halo_y + 2 * j;
        synthesis_x(even_y0[j], even_y1[j]);
        synthesis_x(odd_y0[j], odd_y1[j]);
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
    __shared__ size_t even_z_offsets[Step / 2 + 4];
    __shared__ size_t odd_z_offsets[Step / 2 + 4];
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

} // namespace WALTZ::allhalo

// Forward and inverse have independent register lifetimes.
namespace halo3d {

template <int tilez, int steps, class T, class Emit>
__global__ void __launch_bounds__(32 * tilez, 3) bridge_f(const T* __restrict__ input, int nx, int ny, int nz, Emit emit) {
    constexpr int pairs = tilez / 2 + 4;
    __shared__ T z_buffer[64 * 8 * tilez];
    __shared__ unsigned y_offsets[8 * (steps + 1)];
    __shared__ unsigned z_offsets[tilez + 8];

    const int lane = threadIdx.x % 32;
    const int local_z = threadIdx.x / 32;
    const int start_x = int(blockIdx.x) * 56 - 4;
    const int start_y = int(blockIdx.y) * 8 * steps;
    const int start_z = int(blockIdx.z) * tilez;
    const int global_z = start_z + local_z;
    const int band_z = global_z / 2 + (local_z & 1 ? (nz + 1) / 2 : 0);
    const unsigned stridez = unsigned(nx) * ny;
    if (threadIdx.x < 8 * (steps + 1))
        y_offsets[threadIdx.x] = mirror(start_y + int(threadIdx.x) - 5, ny) * nx;
    if (threadIdx.x < tilez + 8)
        z_offsets[threadIdx.x] = mirror(start_z + int(threadIdx.x) - 4, nz) * stridez;

    T even_state[4]{}, odd_state[4]{};
#pragma unroll 1
    for (int step = 0; step <= steps; ++step) {
        const int output_y = start_y + (step - 1) * 8;
        if (output_y >= ny) break;
        __syncthreads();
#pragma unroll
        for (int column = threadIdx.x; column < 512; column += 32 * tilez) {
            const int x = mirror(start_x + column % 64, nx);
            const T* input_z = input + y_offsets[step * 8 + column / 64] + x;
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
                z_buffer[(2 * pair - 4) * 512 + offset] = even_z[pair];
                z_buffer[(2 * pair - 3) * 512 + offset] = odd_z[pair];
            }
        }
        __syncthreads();
        if (global_z < nz) {
            const T* input_y = z_buffer + local_z * 512 + lane;
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                T low_even, low_odd, high_even, high_odd;
                advance_forward_y(even_state, input_y[pair * 128], input_y[pair * 128 + 64], low_even, high_even);
                advance_forward_y(odd_state, input_y[pair * 128 + 32], input_y[pair * 128 + 96], low_odd, high_odd);
                if (step > 0) {
                    write_forward_xy(low_even, low_odd, high_even, high_odd, start_x + 2 * lane,
                                     output_y + 2 * pair, band_z, nx, ny, nx, stridez, emit);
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

// Each warp advances two Y streams after Z synthesis. The first eight rows
// only initialize Y state. Subsequent steps synthesize X for the output rows.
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

                T even_y0, odd_y0, even_y1, odd_y1;
                advance_y(state_x0, low_y0, high_y0, even_y0, odd_y0);
                advance_y(state_x1, low_y1, high_y1, even_y1, odd_y1);
                if (step) {
                    synthesis_x(even_y0, even_y1);
                    synthesis_x(odd_y0, odd_y1);
                }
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
            if (xy_mask) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int even_at = k * ring_stride + ((8 * step + 2 * j + 14) % 15) * 64 + lane;
                    const int odd_at = k * ring_stride + ((8 * step + 2 * j) % 15) * 64 + lane;
                    even_y0[j] = (xy_mask & 1u) && j ? shared_mem[even_at] : T(0);
                    even_y1[j] = (xy_mask & 2u) && j ? shared_mem[even_at + 32] : T(0);
                    odd_y0[j] = (xy_mask & 4u) ? shared_mem[odd_at] : T(0);
                    odd_y1[j] = (xy_mask & 8u) ? shared_mem[odd_at + 32] : T(0);
                }
                warp97::lift_inverse(even_y0, odd_y0);
                if (xy_mask & 10u) {
                    warp97::lift_inverse(even_y1, odd_y1);
                }
#pragma unroll
                for (int j = 2; j < 6; ++j) {
                    if (xy_mask & 10u) {
                        synthesis_x(even_y0[j], even_y1[j]);
                        synthesis_x(odd_y0[j], odd_y1[j]);
                    } else {
                        WALTZ::sparse::synth_low(even_y0[j], even_y1[j]);
                        WALTZ::sparse::synth_low(odd_y0[j], odd_y1[j]);
                    }
                }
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
template <bool Fast, class Emit>
__device__ __forceinline__ void transform_tile(Read<float> src, dim3 active, Emit emit, unsigned tile_x, unsigned tile_y) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned stridey = src.dims.x;
    const int x = tile_x * 56 + 2 * lane - 4;
    const unsigned x0 = Fast ? x : plane_sample<64, false>(x, active.x);
    const unsigned x1 = Fast ? x + 1 : plane_sample<64, false>(x + 1, active.x);
    const float* base = src.base;
    const int halo_y = tile_y * 8 - 4;
    float even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned even_offset =
            Fast ? (halo_y + 2 * j) * stridey
                 : plane_sample<16, false>(halo_y + j * 2, active.y) * stridey;
        const unsigned odd_offset =
            Fast ? (halo_y + 2 * j + 1) * stridey
                 : plane_sample<16, false>(halo_y + j * 2 + 1, active.y) * stridey;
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
    lift_forward(even_y0, odd_y0);
    lift_forward(even_y1, odd_y1);

#pragma unroll
    for (int j = 2; j < 6; ++j) {
        const unsigned y = halo_y + 2 * j;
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

template <class Emit>
__global__ void transform_xy(Read<float> src, dim3 active, Emit emit) {
    const unsigned tile_x = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned tile_y = blockIdx.y;
    if (tile_x * 56 >= active.x) return;
    if (tile_x && tile_y && tile_x * 56 + 60 <= active.x && tile_y * 8 + 12 <= active.y && !(src.dims.x & 1)) {
        transform_tile<true>(src, active, emit, tile_x, tile_y);
        return;
    }
    transform_tile<false>(src, active, emit, tile_x, tile_y);
}

template <class Emit>
__global__ void itransform_xy(Read<float> src, dim3 active, Emit emit) {
    const unsigned tile_x = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned tile_y = blockIdx.y;
    if (tile_x * 56 >= active.x) return;

    const unsigned lane = threadIdx.x % 32;
    const unsigned stridey = src.dims.x;
    const int x = tile_x * 56 + 2 * lane - 4;
    const unsigned x0 = plane_sample<64, true>(x, active.x);
    const unsigned x1 = plane_sample<64, true>(x + 1, active.x);
    const float* base = src.base;
    const float* low = src.low ? src.low : base;
    const int halo_y = tile_y * 8 - 4;
    float even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned even_offset =
            plane_sample<16, true>(halo_y + j * 2, active.y) * stridey;
        const unsigned odd_offset =
            plane_sample<16, true>(halo_y + j * 2 + 1, active.y) * stridey;
        even_y0[j] = j ? low[even_offset + x0] : 0.0f;
        even_y1[j] = j ? base[even_offset + x1] : 0.0f;
        odd_y0[j] = base[odd_offset + x0];
        odd_y1[j] = base[odd_offset + x1];
    }
    warp97::lift_inverse(even_y0, odd_y0);
    warp97::lift_inverse(even_y1, odd_y1);

#pragma unroll
    for (int j = 2; j < 6; ++j) {
        const unsigned y = halo_y + 2 * j;
        synthesis_x(even_y0[j], even_y1[j]);
        synthesis_x(odd_y0[j], odd_y1[j]);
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
    }
}

} // namespace xy2d

template <class T, class Emit>
inline void dwt_xy(const Read<T>& src, const dim3& active, const Emit& emit, cudaStream_t stream) {
    const unsigned tiles_x = (active.x + 55) / 56;
    const unsigned tiles_y = (active.y + 7) / 8;
    if constexpr (std::is_same_v<T, float>) {
        if (active.z == 1 && src.dims.z == 1 && tiles_y <= 65535 &&
            size_t(src.dims.x) * src.dims.y <= 0xffffffffu &&
            src.dims.x < 0x40000000u && !(size_t(src.base) & 7u)) {
            const dim3 grid((tiles_x + 3) / 4, tiles_y);
            xy2d::transform_xy<<<grid, 128, 0, stream>>>(src, active, emit);
            return;
        }
    }
    if (active.z == 1 && tiles_y > 65535) {
        transform_xy<T, Emit, true><<<tiles_x * tiles_y, 32, 0, stream>>>(src, active, emit);
        return;
    }
    const unsigned warps_per_block = active.z == 1 ? 1 : 4;
    const dim3 grid(tiles_x, tiles_y, (active.z + warps_per_block - 1) / warps_per_block);
    transform_xy<T><<<grid, 32 * warps_per_block, 0, stream>>>(src, active, emit);
}

template <class T, class Emit>
inline void idwt_xy(const Read<T>& src, const dim3& active, const Emit& emit, cudaStream_t stream) {
    const unsigned tiles_x = (active.x + 55) / 56;
    const unsigned tiles_y = (active.y + 7) / 8;
    if constexpr (std::is_same_v<T, float>) {
        if (active.z == 1 && src.dims.z == 1 && tiles_y <= 65535 &&
            size_t(src.dims.x) * src.dims.y <= 0xffffffffu &&
            src.dims.x < 0x40000000u && !(size_t(src.base) & 7u)) {
            const dim3 grid((tiles_x + 3) / 4, tiles_y);
            xy2d::itransform_xy<<<grid, 128, 0, stream>>>(src, active, emit);
            return;
        }
    }
    if (active.z == 1 && tiles_y > 65535) {
        itransform_xy<T, Emit, true><<<tiles_x * tiles_y, 32, 0, stream>>>(src, active, emit);
        return;
    }
    const unsigned warps_per_block = active.z == 1 ? 1 : 4;
    const dim3 grid(tiles_x, tiles_y, (active.z + warps_per_block - 1) / warps_per_block);
    itransform_xy<T><<<grid, 32 * warps_per_block, 0, stream>>>(src, active, emit);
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
template <class T, class Emit>
__global__ void __launch_bounds__(896, 1) itransform_cascade(Read<T> src, dim3 dims, int lz, Emit emit) {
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
    const int x0 = plane_sample<64, true>(x, dims.x);
    const int x1 = plane_sample<64, true>(x + 1, dims.x);
    const unsigned stridez = dims.x * dims.y;

    __shared__ unsigned y_offsets[16];
    if (tid < 16) y_offsets[tid] = plane_sample<16, true>(start_y + tid - 4, dims.y) * dims.x;
    __syncthreads();

#pragma unroll 1
    for (int z = tid / 32; z < int(dims.z); z += blockDim.x / 32) {
        const T* base_slice = src.base + stridez * z;
        const T* low_slice = src.low ? src.low + stridez * z : base_slice;
        T even_y0[8], odd_y0[8], even_y1[8], odd_y1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned even_offset = y_offsets[2 * i];
            const unsigned odd_offset = y_offsets[2 * i + 1];
            even_y0[i] = !i ? T(0) : low_slice[even_offset + x0];
            even_y1[i] = !i ? T(0) : base_slice[even_offset + x1];
            odd_y0[i] = base_slice[odd_offset + x0];
            odd_y1[i] = base_slice[odd_offset + x1];
        }
        int slot = z << lz;
        for (int j = 0; j < lz; ++j) {
            const int low_len = (dims.z + (1u << (j + 1)) - 1) >> (j + 1);
            if (z >= low_len) {
                slot = (2 * (z - low_len) + 1) << j;
                break;
            }
        }
        warp97::lift_inverse(even_y0, odd_y0);
        warp97::lift_inverse(even_y1, odd_y1);
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            synthesis_x(even_y0[j], even_y1[j]);
            synthesis_x(odd_y0[j], odd_y1[j]);
            if (lane >= 2 && lane < 30) {
                const int idx = slot * tile_area + (2 * j - 4) * 56 + 2 * (lane - 2);
                tile[idx] = even_y0[j];
                tile[idx + 1] = even_y1[j];
                tile[idx + 56] = odd_y0[j];
                tile[idx + 57] = odd_y1[j];
            }
        }
    }
    __syncthreads();

    const int col = tid % tile_area;
    const int team = tid / tile_area;
    const int local_x = col % 56;
    const int local_y = col / 56;
    const int global_x = start_x + local_x;
    const int global_y = start_y + local_y;
    const unsigned column = global_y * dims.x + global_x;
    const bool in_bounds = global_x < dims.x && global_y < dims.y;

    if (in_bounds && !team) {
        for (int step = 0; step < lz - 1; ++step) {
            const int level = lz - step - 1;
            const int length = (dims.z + (1u << level) - 1) >> level;
            const int z_stride = tile_area << level;
            T pending[4] = {};
#pragma unroll 1
            for (int start = 0; start < length; start += tilez) {
                T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
                for (int j = 0; j < z_pairs; ++j) {
                    const int z = start + 2 * j - 4;
                    int r0 = pyramid_mirror(z, length);
                    int r1 = pyramid_mirror(z + 1, length);
                    even_z[j] = tile[col + r0 * z_stride];
                    odd_z[j] = tile[col + r1 * z_stride];
                }
                if (start) {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        tile[col + (start - 4 + j) * z_stride] = pending[j];
                }
                warp97::lift_inverse(even_z, odd_z);
#pragma unroll
                for (int j = 2; j < z_pairs - 2; ++j) {
                    const int z = start + 2 * j - 4;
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
                }
            }
        }
    }
    __syncthreads();

    if (!in_bounds) return;
    const int length = dims.z;
#pragma unroll 1
    for (int start = team * tilez; start < length; start += 2 * tilez) {
        T even_z[z_pairs], odd_z[z_pairs];
#pragma unroll
        for (int j = 0; j < z_pairs; ++j) {
            const int z = start + 2 * j - 4;
            even_z[j] = tile[col + pyramid_mirror(z, length) * tile_area];
            odd_z[j] = tile[col + pyramid_mirror(z + 1, length) * tile_area];
        }
        warp97::lift_inverse(even_z, odd_z);
#pragma unroll
        for (int j = 2; j < z_pairs - 2; ++j) {
            const int z = start + 2 * j - 4;
            if (z < length) emit(even_z[j], z * stridez + column);
            if (z + 1 < length) emit(odd_z[j], (z + 1) * stridez + column);
        }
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
        cudaFuncGetAttributes(&attrs, itransform_cascade<T, Emit>);
        cap = shared - int(attrs.sharedSizeBytes);
        if (attrs.maxThreadsPerBlock < 2 * 56 * 8) cap = 0;
        if (cap > 0) {
            const cudaError_t status = cudaFuncSetAttribute(
                itransform_cascade<T, Emit>, cudaFuncAttributeMaxDynamicSharedMemorySize, cap);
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
        const bool high_x_active = bits & 10u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned even_offset = plane_sample<16, true>(start_y + 2 * j - 4, active.y) * active.x;
            const unsigned odd_offset = plane_sample<16, true>(start_y + 2 * j - 3, active.y) * active.x;
            even_y0[j] = (bits & 1u) && j ? low_slice[even_offset + x0] : T(0);
            even_y1[j] = (bits & 2u) && j ? base_slice[even_offset + x1] : T(0);
            odd_y0[j] = (bits & 4u) ? base_slice[odd_offset + x0] : T(0);
            odd_y1[j] = (bits & 8u) ? base_slice[odd_offset + x1] : T(0);
        }
        warp97::lift_inverse(even_y0, odd_y0);
        if (high_x_active) warp97::lift_inverse(even_y1, odd_y1);
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            if (high_x_active) {
                synthesis_x(even_y0[j], even_y1[j]);
                synthesis_x(odd_y0[j], odd_y1[j]);
            } else {
                WALTZ::sparse::synth_low(even_y0[j], even_y1[j]);
                WALTZ::sparse::synth_low(odd_y0[j], odd_y1[j]);
            }
        }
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

template <class T, class Emit>
inline void idwt_sparse_xy(const Read<T>& src, const dim3& active, const Emit& emit,
                           const uint32_t* active_blocks, uint32_t block_depth, gpu::Stream stream) {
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
static void idwt_finest(T* fine, int lxy, const dim3& dims, const Final& final,
                        const uint32_t* active_blocks, uint32_t block_depth, gpu::Stream stream) {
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
    // Keep the streaming Y state in registers for FP32. FP64 uses the shared-memory halo kernel.
    if constexpr (Layout == CoefficientLayout::Compression && std::is_same_v<T, float>) {
        if (dims.x >= 64 && dims.y >= 64 && dims.z >= 64 && dims.y <= 65535 * 8 && dims.z <= 65535 * 8) {
            constexpr int Z = 16;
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
            const Final& final, const uint32_t* active_blocks, uint32_t block_depth, gpu::Stream stream) {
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
        idwt_sparse_xy(src, dims, final, active_blocks, block_depth, stream);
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
                constexpr int block_depth = 8;
                constexpr int steps = 8;
                if (active.x >= 64 && active.y >= 16 && active.z >= block_depth) {
                    const dim3 bridge_grid(grid.x, (grid.y + steps - 1) / steps,
                                           (active.z + block_depth - 1) / block_depth);
                    halo3d::bridge_f<block_depth, steps><<<bridge_grid, 32 * block_depth, 0, stream>>>(
                        input, active.x, active.y, active.z, fine);
                } else {
                    halo3d::forward<Z><<<grid, 256, 64 * 16 * Z * sizeof(T), stream>>>(
                        input, active.x, active.y, active.z, fine);
                }
            } else if (level == 0) {
                halo3d::forward<Z><<<grid, 256, 64 * 16 * Z * sizeof(T), stream>>>(
                    input, active.x, active.y, active.z, emit);
            } else {
                forward_xyz<Z><<<grid, 256, 64 * 16 * Z * sizeof(T), stream>>>(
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
        idwt_finest<Layout>(fine, lxy, dims, final, active_blocks, block_depth, stream);
        return;
    }

    const bool fuse_z = lxy && can_fuse_z<T, Final>(dims, lz);
    for (int level = lxy - 1; level >= 0; --level) {
        const Read<T> src{coefficients, previous_low, dims, level + 1 < lxy ? sizes[level + 1] : dim3(0, 0, 0)};
        T* dst = (lz && !fuse_z) ? ((level & 1) ? scratch : data) : ((level & 1) ? data : scratch);
        const dim3 active = sizes[level];
        if (level == 0 && fuse_z) {
            const dim3 grid((active.x + 55) / 56, (active.y + 7) / 8);
            itransform_cascade<<<grid, 2 * 56 * 8, 56 * 8 * active.z * sizeof(T), stream>>>(src, active, lz, final);
            return;
        }
        if (Layout == CoefficientLayout::Decode && level == 0 && active_blocks) {
            if (!lz)
                idwt_sparse_xy(src, active, final, active_blocks, block_depth, stream);
            else
                idwt_sparse_xy(src, active, Store<T>{dst}, active_blocks, block_depth, stream);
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
    constexpr int threads = 256;
    WALTZ::gpu::check(cudaFuncSetAttribute(halo3d::inverse<tilez, T, Store<T>, SingleFold>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    const dim3 grid((dims.x + 55) / 56, (dims.y + 7) / 8, (dims.z + tilez - 1) / tilez);
    halo3d::inverse<tilez, T, Store<T>, SingleFold><<<grid, threads, shared>>>(
        input, dims.x, dims.y, dims.z, Store<T>{output});
    WALTZ::gpu::check(WALTZ_GPU(GetLastError)());
}

template void launch_halo<float, false>(dim3, const float*, float*);
template void launch_halo<float, true>(dim3, const float*, float*);
template void launch_halo<double, false>(dim3, const double*, double*);
template void launch_halo<double, true>(dim3, const double*, double*);

template <class T>
void forward_level(const T* input, T* output, dim3 dims, dim3 active, int axes) {
    using namespace WALTZ::allhalo;
    const Read<T> read{input, nullptr, dims, dim3(0, 0, 0)};
    const Store<T> store{output};
    if (axes == 3) {
        constexpr int tilez = std::is_same_v<T, float> ? 8 : 4;
        const dim3 grid((active.x + 55) / 56, (active.y + 7) / 8, (active.z + tilez - 1) / tilez);
        forward_xyz<tilez><<<grid, 256, 64 * 16 * tilez * sizeof(T)>>>(read, active, store);
    } else if (axes == 2) {
        const dim3 grid((active.x + 55) / 56, (active.y + 7) / 8, (active.z + 3) / 4);
        transform_xy<T><<<grid, 128>>>(read, active, store);
    } else {
        constexpr int tilez = std::is_same_v<T, float> ? 16 : 8;
        const dim3 grid((active.x * active.y + 255) / 256, (active.z + tilez - 1) / tilez);
        zline<tilez, T, false><<<grid, 256>>>(read, active, store);
    }
}

template void forward_level(const float*, float*, dim3, dim3, int);
template void forward_level(const double*, double*, dim3, dim3, int);

} // namespace waltz_test
#endif
