#pragma once

#include "runtime.cuh"
#include <cstdint>
#include <type_traits>

#define CDF97_MAX_LEVELS 5

namespace CDF97 {
template <typename T>
WALTZ::gpu::Error set_quant_params(uint16_t* qint_z, uint32_t* sign_bm, T* iquant,
                                 const uint16_t* rank_table, dim3 dims, uint32_t q_bz,
                                 double q, uint32_t* qout_idx, int32_t* qout_val,
                                 unsigned int* qout_cnt, uint32_t qout_cap,
                                 WALTZ::gpu::Stream stream);
} // namespace CDF97

namespace WALTZ::allhalo {

enum class CoefficientLayout { Contiguous, Compression, Decode };

template<class T, bool Regular>
void dwt(const T* input, T* a, T* b, T* coefficients, dim3 full,
         int lxy, int lz, bool dyadic, gpu::Stream stream);

template<CoefficientLayout Layout, class T, class Final>
void idwt(T* coefficients, T* a, T* b, dim3 full, int lxy, int lz,
          bool dyadic, Final final, gpu::Stream stream);

template<class T> struct Read {
    const T* base;
    const T* low;
    dim3 full, low_dims;
    __device__ __forceinline__ size_t index(int x,int y,int z) const {
        // The archive stores indices in 32 bits and validates the element count.
#if WALTZ_HIP && WALTZ_DCU_TUNED
        return (unsigned(z)*full.y+unsigned(y))*full.x+unsigned(x);
#else
        return (size_t(z)*full.y+y)*full.x+x;
#endif
    }
    __device__ __forceinline__ T get(int x,int y,int z) const {
        const size_t at=index(x,y,z);
        // The previous inverse level owns only this low-frequency rectangle.
        // Untouched high bands remain in the immutable coefficient array.
        if(low && x<int(low_dims.x) && y<int(low_dims.y) && z<int(low_dims.z)) return low[at];
        return base[at];
    }
};
template<class T> struct Store {
    T* output;
#if WALTZ_HIP
    __device__ __forceinline__ void pair(T left,T right,size_t at) const {
        if constexpr (std::is_same_v<T,float>) {
            if ((reinterpret_cast<uintptr_t>(output+at)&7u)==0) {
                *reinterpret_cast<float2*>(output+at)=make_float2(left,right);
                return;
            }
        }
        output[at]=left;
        output[at+1]=right;
    }
#endif
    __device__ __forceinline__ void operator()(T v,size_t i) const {output[i]=v;}
    __device__ __forceinline__ void operator()(T v,size_t i,int,int,int) const {output[i]=v;}
};

template<class T> struct ZSplit {
    T* bands;
    T* low;
    int low_z;
    bool last;
    __device__ __forceinline__ void operator()(T v,size_t at,int,int,int z) const {
        if(last || z>=low_z) bands[at]=v; else low[at]=v;
    }
};

} // namespace WALTZ::allhalo
