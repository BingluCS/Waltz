#pragma once

#include "transform.cuh"

namespace CDF97 {

template <typename T>
struct DwtQuantParams {
    uint16_t* qint_z;
    uint32_t* sign_bm;
    T* iquant;
    const uint16_t* rank_table;
    uint32_t q_bz;
    uint32_t block_nx;
    uint32_t block_ny;
    uint32_t bz_shift;
    uint32_t block_elems;
    T inv_q;
    T q;
    uint32_t* qout_idx;
    int32_t* qout_val;
    unsigned int* qout_cnt;
    uint32_t qout_cap;
};

static __constant__ DwtQuantParams<double> double_quant_params;
static __constant__ DwtQuantParams<float> float_quant_params;

template <typename T>
WALTZ::gpu::Error set_quant_params(uint16_t* qint_z, uint32_t* sign_bm, T* iquant,
                                   const uint16_t* rank_table, const dim3& dims, uint32_t q_bz,
                                   double q, uint32_t* qout_idx, int32_t* qout_val,
                                   unsigned int* qout_cnt, uint32_t qout_cap,
                                   WALTZ::gpu::Stream stream) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "fused quantization supports float and double");
    const uint32_t bz_shift = static_cast<uint32_t>(__builtin_ctz(q_bz));
    const DwtQuantParams<T> params{
        qint_z, sign_bm, iquant, rank_table, q_bz,
        (dims.x + 15U) >> 4U, (dims.y + 15U) >> 4U,
        bz_shift, 16U * 16U * q_bz,
        static_cast<T>(1.0 / q), static_cast<T>(q),
        qout_idx, qout_val, qout_cnt, qout_cap};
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
    const dim3& data_dims, T* destination = nullptr) {
    const DwtQuantParams<T>* params;
    if constexpr (std::is_same_v<T, float>)
        params = &float_quant_params;
    else
        params = &double_quant_params;

    T* const reconstructed = ExplicitTarget ? destination : params->iquant;
    const T scaled = value * params->inv_q;
    long long rounded;
    if constexpr (std::is_same_v<T, float>)
        rounded = llrintf(scaled);
    else
        rounded = llrint(scaled);
    if (rounded == 0) {
        reconstructed[offset] = T(0);
        return false;
    }

    const bool negative = rounded < 0;
    const int32_t mag = (rounded > INT32_MAX || rounded < -INT32_MAX)
                            ? INT32_MAX
                            : int32_t(negative ? -rounded : rounded);

    constexpr uint32_t Bx = 16U;
    constexpr uint32_t By = 16U;
    const uint32_t Bz = params->q_bz;
    size_t morton_pos;
    if constexpr (RegularBlocks) {
        const uint32_t block = (x >> 4U) + params->block_nx * (y >> 4U) +
                               params->block_nx * params->block_ny * (z >> params->bz_shift);
        const uint32_t local = (x & (Bx - 1U)) + (y & (By - 1U)) * Bx + (z & (Bz - 1U)) * Bx * By;
        morton_pos = static_cast<size_t>(block) * params->block_elems + params->rank_table[local];
    } else {
        const uint32_t start_x = x & ~(Bx - 1U);
        const uint32_t start_y = y & ~(By - 1U);
        uint32_t start_z, local_z;
        if ((Bz & (Bz - 1U)) == 0U) {
            start_z = z & ~(Bz - 1U);
            local_z = z & (Bz - 1U);
        } else {
            start_z = (z / Bz) * Bz;
            local_z = z - start_z;
        }
        const bool full = start_x + Bx <= data_dims.x &&
                          start_y + By <= data_dims.y &&
                          start_z + Bz <= data_dims.z;
        size_t block_base;
        size_t rank;
        if (full) {
            const uint32_t local = (x & (Bx - 1U)) + ((y & (By - 1U)) << 4U) + (local_z << 8U);
            block_base = static_cast<size_t>(data_dims.x) * data_dims.y * start_z +
                         static_cast<size_t>(data_dims.x) * Bz * start_y +
                         static_cast<size_t>(Bx) * Bz * start_x;
            rank = params->rank_table[local];
        } else {
            const uint32_t dx = min(Bx, data_dims.x - start_x);
            const uint32_t dy = min(By, data_dims.y - start_y);
            const uint32_t dz = min(Bz, data_dims.z - start_z);
            block_base = static_cast<size_t>(data_dims.x) * data_dims.y * start_z +
                         static_cast<size_t>(data_dims.x) * dz * start_y +
                         static_cast<size_t>(dy) * dz * start_x;
            const size_t local = (x & (Bx - 1U)) + static_cast<size_t>(y & (By - 1U)) * dx +
                                 static_cast<size_t>(local_z) * dx * dy;
            const uint32_t shape_id = static_cast<uint32_t>(dx != Bx) |
                                      (static_cast<uint32_t>(dy != By) << 1U) |
                                      (static_cast<uint32_t>(dz != Bz) << 2U);
            rank = params->rank_table[shape_id * params->block_elems + local];
        }
        morton_pos = block_base + rank;
    }

    params->qint_z[morton_pos] = static_cast<uint16_t>(mag > 65535 ? 65535 : mag);
    if (negative && mag != 0)
        atomicOr(params->sign_bm + (morton_pos >> 5U), 1U << (morton_pos & 31U));
    reconstructed[offset] = static_cast<T>(negative ? -mag : mag) * params->q;
    if (mag > 65535) {
        const unsigned int slot = atomicAdd(params->qout_cnt, 1U);
        if (slot < params->qout_cap) {
            params->qout_idx[slot] = static_cast<uint32_t>(offset);
            params->qout_val[slot] = mag;
        }
    }
    return true;
}

} // namespace CDF97

namespace WALTZ::allhalo {

template <class T, bool Regular, bool FineTarget = false>
struct Quant {
    T* low;
    dim3 full;
    dim3 active;
    bool include_z;
    bool last;

    __device__ __forceinline__ void operator()(T value, size_t at, int x, int y, int z) const {
        if (last || x >= int((active.x + 1) / 2) || y >= int((active.y + 1) / 2) ||
            (include_z && z >= int((active.z + 1) / 2))) {
            CDF97::quantization<Regular, T, FineTarget>(value, at, x, y, z, full, low);
        } else {
            low[at] = value;
        }
    }
};

} // namespace WALTZ::allhalo
