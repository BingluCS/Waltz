#pragma once

#include "transform.cuh"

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
        return WALTZ_GPU(MemcpyToSymbolAsync)(
            double_quant_params, &params, sizeof(params), 0, WALTZ_GPU(MemcpyHostToDevice), stream);
    else
        return WALTZ_GPU(MemcpyToSymbolAsync)(
            float_quant_params, &params, sizeof(params), 0, WALTZ_GPU(MemcpyHostToDevice), stream);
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
