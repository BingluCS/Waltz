#pragma once
#include "quantizer/quantize.hpp"
#include <type_traits>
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
    uint32_t regular_blocks;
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
inline hipError_t set_quant_params(uint16_t* qint_z, uint32_t* sign_bm, T* iquant,
                                    const uint16_t* rank_table, dim3 dims, uint32_t q_bz,
                                    double q, uint32_t* qout_idx, int32_t* qout_val,
                                    unsigned int* qout_cnt, uint32_t qout_cap,
                                    hipStream_t stream = 0) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "fused quantization supports float and double");
    const bool regular_blocks =
        q_bz != 0U && (q_bz & (q_bz - 1U)) == 0U && (dims.x & 15U) == 0U &&
        (dims.y & 15U) == 0U && dims.z % q_bz == 0U;
    const uint32_t bz_shift = q_bz != 0U
        ? static_cast<uint32_t>(__builtin_ctz(static_cast<unsigned int>(q_bz))) : 0U;
    const DwtQuantParams<T> p{qint_z, sign_bm, iquant, rank_table, q_bz,
                   (dims.x + 15U) >> 4U, (dims.y + 15U) >> 4U,
                   bz_shift, 16U * 16U * q_bz, regular_blocks,
                   static_cast<T>(q != 0.0 ? 1.0 / q : 0.0), static_cast<T>(q),
                   qout_idx, qout_val, qout_cnt, qout_cap};
    if constexpr (std::is_same_v<T, double>)
        return hipMemcpyToSymbolAsync(
            double_quant_params, &p, sizeof(p), 0, hipMemcpyHostToDevice, stream);
    else
        return hipMemcpyToSymbolAsync(
            float_quant_params, &p, sizeof(p), 0, hipMemcpyHostToDevice, stream);
}


template <typename T, bool ExplicitTarget = false>
__device__ __forceinline__ bool dwt_quant_emit(
    T value, size_t s, uint32_t x, uint32_t y, uint32_t z, dim3 data_dims,
    const DwtQuantParams<T>* __restrict__ p, T* destination = nullptr) {
    T* const reconstructed = ExplicitTarget ? destination : p->iquant;
    const long long rll = WALTZ::quantizer::llrint_real(value * p->inv_q);
    if (rll == 0) {
        reconstructed[s] = T(0);
        return false;
    }
    const bool neg = rll < 0;
    const int32_t mag = WALTZ::quantizer::saturate_q<int32_t>(neg ? -rll : rll);
    constexpr uint32_t Bx = 16U, By = 16U;
    const uint32_t x0 = x & ~(Bx - 1U), y0 = y & ~(By - 1U);
    const uint32_t Bz = p->q_bz;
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
        x0 + Bx <= data_dims.x && y0 + By <= data_dims.y && z0 + Bz <= data_dims.z &&
        p->rank_table != nullptr;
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
    const size_t outpos = b0 + rank;
    p->qint_z[outpos] = static_cast<uint16_t>(mag > 65535 ? 65535 : mag);
    if (neg && mag != 0)
        atomicOr(p->sign_bm + (outpos >> 5U), 1U << (outpos & 31U));
    reconstructed[s] = static_cast<T>(neg ? -mag : mag) * p->q;
    if (mag > 65535 && p->qout_cnt != nullptr) {
        const unsigned int slot = atomicAdd(p->qout_cnt, 1U);
        if (slot < p->qout_cap) {
            p->qout_idx[slot] = static_cast<uint32_t>(s);
            p->qout_val[slot] = mag;
        }
    }
    return true;
}

// Fast emitter for dynamic volumes made entirely of full 16x16xBZ blocks.
// The dimensions remain runtime values; only the absence of edge blocks is a
// compile-time property of this kernel variant.  Irregular volumes continue to
// use the generic emitter above.
template <typename T, bool ExplicitTarget = false>
__device__ __forceinline__ bool dwt_quant_emit_regular(T value, size_t s,
    uint32_t x, uint32_t y, uint32_t z, const DwtQuantParams<T>* __restrict__ p, T* destination = nullptr) {
    T* const reconstructed = ExplicitTarget ? destination : p->iquant;
    const long long rll=WALTZ::quantizer::llrint_real(value*p->inv_q);
    if(rll==0){reconstructed[s]=T(0);return false;}
    const bool neg=rll<0;
    const int32_t mag=WALTZ::quantizer::saturate_q<int32_t>(neg?-rll:rll);
    constexpr uint32_t BX = 16U, BY = 16U;
    const uint32_t bz = p->q_bz;
    const uint32_t block = (x >> 4U) + p->block_nx * (y >> 4U) + p->block_nx * p->block_ny * (z >> p->bz_shift);
    const uint32_t local = (x & (BX - 1U)) + (y & (BY - 1U)) * BX + (z & (bz - 1U)) * BX * BY;
    const size_t outpos = static_cast<size_t>(block) * p->block_elems + p->rank_table[local];
    p->qint_z[outpos] = static_cast<uint16_t>(mag > 65535 ? 65535 : mag);

    if (neg && mag != 0)
        atomicOr(p->sign_bm + (outpos >> 5U), 1U << (outpos & 31U));
    
    reconstructed[s] = static_cast<T>(neg ? -mag : mag) * p->q;
    if (mag > 65535 && p->qout_cnt != nullptr) {
        const unsigned int slot = atomicAdd(p->qout_cnt, 1U);
        if (slot < p->qout_cap) {
            p->qout_idx[slot] = static_cast<uint32_t>(s);
            p->qout_val[slot] = mag;
        }
    }
    return true;
}

template <typename T>
__device__ __forceinline__ bool quantization(
    T value, size_t s, uint32_t x, uint32_t y, uint32_t z, dim3 data_dims) {
    const DwtQuantParams<T>* params;
    if constexpr (std::is_same_v<T, float>)
        params = &float_quant_params;
    else
        params = &double_quant_params;

    if (params->regular_blocks != 0U)
        return dwt_quant_emit_regular(value, s, x, y, z, params);
    else
        return dwt_quant_emit(value, s, x, y, z, data_dims, params);
}

template <bool RegularBlocks, typename T, bool ExplicitTarget = false>
__device__ __forceinline__ bool quantization(
    T value, size_t s, uint32_t x, uint32_t y, uint32_t z, dim3 data_dims,T* destination = nullptr) {
    const DwtQuantParams<T>* params;
    if constexpr (std::is_same_v<T, float>)
        params = &float_quant_params;
    else
        params = &double_quant_params;

    if constexpr (RegularBlocks)
        return dwt_quant_emit_regular<T, ExplicitTarget>(value, s, x, y, z, params, destination);
    else
        return dwt_quant_emit<T, ExplicitTarget>(value, s, x, y, z, data_dims, params, destination);
}


}
