#pragma once

#include "gpu_compat.cuh"
#include "format/Layout.hpp"
#include <cstdint>
#include <type_traits>

namespace WALTZ::lossless {

// Slot 0 is regular. Bits 0, 1 and 2 select clipped X, Y and Z extents.
// The table stride is always the size of a complete brick.
struct BrickEntry {
    uint32_t index, x, y, z;
    uint16_t rank;
};

__device__ inline bool brick_entry(BrickEntry& e, uint32_t bx, uint32_t by, uint32_t bz, dim3 dims) {
    const uint32_t shape = blockIdx.y;
    if (shape & 1U) bx = dims.x % bx;
    if (shape & 2U) by = dims.y % by;
    if (shape & 4U) bz = dims.z % bz;
    e.index = blockIdx.x * blockDim.x + threadIdx.x;
    if (e.index >= bx * by * bz) return false;
    e.x = e.index % bx;
    e.y = (e.index / bx) % by;
    e.z = e.index / (bx * by);
    e.rank = morton_rank(e.x, e.y, e.z, bx, by, bz);
    return true;
}

// Row-major coefficient -> brick-local Morton rank.
static __global__ void d_build_block_rank(uint16_t* table, uint32_t bx, uint32_t by, uint32_t bz,
                                          dim3 dims = dim3(0, 0, 0)) {
    BrickEntry e;
    if (brick_entry(e, bx, by, bz, dims))
        table[blockIdx.y * bx * by * bz + e.index] = e.rank;
}

// Brick-local Morton rank -> row-major offset in the output field.
static __global__ void d_build_block_ioffset(uint32_t* table, uint32_t bx, uint32_t by, uint32_t bz,
                                             uint32_t nx, size_t nxy, dim3 dims = dim3(0, 0, 0)) {
    BrickEntry e;
    if (brick_entry(e, bx, by, bz, dims))
        table[blockIdx.y * bx * by * bz + e.rank] = uint32_t(e.x + size_t(e.y) * nx + size_t(e.z) * nxy);
}

} // namespace WALTZ::lossless

#define CDF97_MAX_LEVELS 5
namespace CDF97 {
template <typename T>
struct DwtQuantParams {
    uint16_t* qint_z;
    uint32_t* sign_bm;
    T* iquant;
    const uint16_t* rank_table; // Regular slot, then edge slots selected by short XYZ bits.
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
inline WALTZ::gpu::Error set_quant_params(uint16_t* qint_z, uint32_t* sign_bm, T* iquant,
                                    const uint16_t* rank_table, dim3 dims, uint32_t q_bz,
                                    double q, uint32_t* qout_idx, int32_t* qout_val,
                                    unsigned int* qout_cnt, uint32_t qout_cap,
                                    WALTZ::gpu::Stream stream = 0) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "fused quantization supports float and double");
    const uint32_t bz_shift = static_cast<uint32_t>(__builtin_ctz(q_bz));
    const DwtQuantParams<T> p{qint_z, sign_bm, iquant, rank_table, q_bz,
                   (dims.x + 15U) >> 4U, (dims.y + 15U) >> 4U,
                   bz_shift, 16U * 16U * q_bz,
                   static_cast<T>(1.0 / q), static_cast<T>(q),
                   qout_idx, qout_val, qout_cnt, qout_cap};
    if constexpr (std::is_same_v<T, double>)
        return WALTZ_GPU(MemcpyToSymbolAsync)(
            double_quant_params, &p, sizeof(p), 0, WALTZ_GPU(MemcpyHostToDevice), stream);
    else
        return WALTZ_GPU(MemcpyToSymbolAsync)(
            float_quant_params, &p, sizeof(p), 0, WALTZ_GPU(MemcpyHostToDevice), stream);
}

template <bool RegularBlocks, typename T, bool ExplicitTarget = false>
__device__ __forceinline__ bool quantization(
    T value, size_t s, uint32_t x, uint32_t y, uint32_t z, dim3 data_dims, T* destination = nullptr) {
    const DwtQuantParams<T>* p;
    if constexpr (std::is_same_v<T, float>)
        p = &float_quant_params;
    else
        p = &double_quant_params;

    T* const reconstructed = ExplicitTarget ? destination : p->iquant;
    const T scaled = value * p->inv_q;
    long long rll;
    if constexpr (std::is_same_v<T, float>)
        rll = llrintf(scaled);
    else
        rll = llrint(scaled);
    if (rll == 0) {
        reconstructed[s] = T(0);
        return false;
    }
    const bool neg = rll < 0;
    const int32_t mag = (rll > INT32_MAX || rll < -INT32_MAX) ? INT32_MAX : int32_t(neg ? -rll : rll);

    // Regular and clipped bricks differ only in how they address the Morton table.
    constexpr uint32_t Bx = 16U, By = 16U;
    const uint32_t Bz = p->q_bz;
    size_t outpos;
    if constexpr (RegularBlocks) {
        const uint32_t block = (x >> 4U) + p->block_nx * (y >> 4U) +
                               p->block_nx * p->block_ny * (z >> p->bz_shift);
        const uint32_t local = (x & (Bx - 1U)) + (y & (By - 1U)) * Bx + (z & (Bz - 1U)) * Bx * By;
        outpos = static_cast<size_t>(block) * p->block_elems + p->rank_table[local];
    } else {
        const uint32_t x0 = x & ~(Bx - 1U), y0 = y & ~(By - 1U);
        uint32_t z0, lz;
        if ((Bz & (Bz - 1U)) == 0U) {
            z0 = z & ~(Bz - 1U);
            lz = z & (Bz - 1U);
        } else {
            z0 = (z / Bz) * Bz;
            lz = z - z0;
        }
        size_t b0, rank;
        const bool full =
            x0 + Bx <= data_dims.x && y0 + By <= data_dims.y && z0 + Bz <= data_dims.z;
        if (full) {
            const uint32_t local = (x & (Bx - 1U)) + ((y & (By - 1U)) << 4U) + (lz << 8U);
            b0 = static_cast<size_t>(data_dims.x) * data_dims.y * z0 +
                 static_cast<size_t>(data_dims.x) * Bz * y0 + static_cast<size_t>(Bx) * Bz * x0;
            rank = p->rank_table[local];
        } else {
            const uint32_t bdx = min(Bx, data_dims.x - x0);
            const uint32_t bdy = min(By, data_dims.y - y0);
            const uint32_t bdz = min(Bz, data_dims.z - z0);
            b0 = static_cast<size_t>(data_dims.x) * data_dims.y * z0 +
                 static_cast<size_t>(data_dims.x) * bdz * y0 + static_cast<size_t>(bdy) * bdz * x0;
            const size_t local = (x & (Bx - 1U)) + static_cast<size_t>(y & (By - 1U)) * bdx +
                                 static_cast<size_t>(lz) * bdx * bdy;
            const uint32_t shape = static_cast<uint32_t>(bdx != Bx) |
                (static_cast<uint32_t>(bdy != By) << 1U) |
                (static_cast<uint32_t>(bdz != Bz) << 2U);
            rank = p->rank_table[shape * p->block_elems + local];
        }
        outpos = b0 + rank;
    }
    p->qint_z[outpos] = static_cast<uint16_t>(mag > 65535 ? 65535 : mag);
    if (neg && mag != 0)
        atomicOr(p->sign_bm + (outpos >> 5U), 1U << (outpos & 31U));
    reconstructed[s] = static_cast<T>(neg ? -mag : mag) * p->q;
    if (mag > 65535) {
        const unsigned int slot = atomicAdd(p->qout_cnt, 1U);
        if (slot < p->qout_cap) {
            p->qout_idx[slot] = static_cast<uint32_t>(s);
            p->qout_val[slot] = mag;
        }
    }
    return true;
}
} // namespace CDF97
