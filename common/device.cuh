#pragma once
#include "utils/gpu_compat.cuh"
#if WALTZ_HIP
#include "utils/wave.hpp"
#endif

namespace WALTZ::gpu {
#if WALTZ_HIP
constexpr unsigned lanes = WALTZ_DCU_TUNED ? 64 : 32;
using Mask = unsigned long long;
__device__ inline Mask ballot(bool p) { return WALTZ_DCU_TUNED ? __ballot(p) : dcu_ballot32(p); }
__device__ inline unsigned count(Mask mask) { return __popcll(mask); }
template<class T> __device__ inline T down(T x, unsigned d) { return __shfl_down(x,d,lanes); }
__device__ inline unsigned up(unsigned x, unsigned d) { return __shfl_up(x,d,lanes); }
__device__ inline unsigned shuffle(unsigned x, unsigned i) { return __shfl(x,i,lanes); }
__device__ inline double sub(double a, double b) { return dcu_sub(a,b); }
__device__ inline double add(double a, double b) { return dcu_add(a,b); }
#else
constexpr unsigned lanes = 32;
using Mask = unsigned;
__device__ inline Mask ballot(bool p) { return __ballot_sync(~0u,p); }
__device__ inline unsigned count(Mask mask) { return __popc(mask); }
template<class T> __device__ inline T down(T x, unsigned d) { return __shfl_down_sync(~0u,x,d); }
__device__ inline unsigned up(unsigned x, unsigned d) { return __shfl_up_sync(~0u,x,d); }
__device__ inline unsigned shuffle(unsigned x, unsigned i) { return __shfl_sync(~0u,x,i); }
__device__ inline double sub(double a, double b) { return __dsub_rn(a,b); }
__device__ inline double add(double a, double b) { return __dadd_rn(a,b); }
#endif
} // namespace WALTZ::gpu
