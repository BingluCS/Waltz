#pragma once

#include "transform.cuh"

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

// Keep the upload and the fused DWT kernels in one translation unit.
// Both must refer to the same device constants.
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

template WALTZ::gpu::Error set_quant_params<float>(
    uint16_t*, uint32_t*, float*, const uint16_t*, const dim3&, uint32_t, double,
    uint32_t*, int32_t*, unsigned*, uint32_t, WALTZ::gpu::Stream);
template WALTZ::gpu::Error set_quant_params<double>(
    uint16_t*, uint32_t*, double*, const uint16_t*, const dim3&, uint32_t, double,
    uint32_t*, int32_t*, unsigned*, uint32_t, WALTZ::gpu::Stream);

template <bool RegularBlocks, typename T, bool ExplicitTarget = false>
__device__ __forceinline__ bool quantization(
    T value, size_t s, uint32_t x, uint32_t y, uint32_t z, const dim3& data_dims, T* destination = nullptr) {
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

    // Regular and clipped blocks differ only in how they address the Morton table.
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

namespace WALTZ::allhalo {

// Quantize each finished subband as the lifting kernel emits it.
// The next level still needs the unquantized low band.
template<class T,bool Regular,bool FineTarget=false> struct Quant {
    T* low;
    dim3 full, active;
    bool include_z;
    bool last;
    __device__ __forceinline__ void operator()(T v,size_t at,int x,int y,int z) const {
        if(last || x>=int((active.x+1)/2) || y>=int((active.y+1)/2) ||
           (include_z && z>=int((active.z+1)/2)))
            CDF97::quantization<Regular,T,FineTarget>(v,at,x,y,z,full,low);
        else low[at]=v;
    }
};
} // namespace WALTZ::allhalo
