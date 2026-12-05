#pragma once
#include <hip/hip_runtime.h>
#ifndef WALTZ_DCU_TUNED
#define WALTZ_DCU_TUNED 1
#endif
#ifdef __HIPCC__
// Archive sign words and XY lifting lanes are always 32 wide. Each physical
// wave contains two independent logical groups with the same lane numbering.
template<class T> __device__ __forceinline__ T dcu_shfl(T x,int i){return __shfl(x,i,32);}
template<class T> __device__ __forceinline__ T dcu_shfl_up(T x,unsigned d){return __shfl_up(x,d,32);}
template<class T> __device__ __forceinline__ T dcu_shfl_down(T x,unsigned d){return __shfl_down(x,d,32);}
template<class T> __device__ __forceinline__ T dcu_shfl_xor(T x,int d){return __shfl_xor(x,d,32);}
__device__ __forceinline__ unsigned dcu_ballot32(bool x){return unsigned(__ballot(x) >> (threadIdx.x & 32));}
__device__ __forceinline__ bool dcu_any32(bool x){return dcu_ballot32(x)!=0;}
__device__ __forceinline__ double dcu_sub(double a,double b){return a-b;}
__device__ __forceinline__ double dcu_add(double a,double b){return a+b;}

#endif
