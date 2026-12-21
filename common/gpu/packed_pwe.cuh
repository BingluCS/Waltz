#pragma once
#include "gpu_compat.cuh"
#if WALTZ_HIP
#include "utils/wave.hpp"
#endif
#include "format/PackedPwe.hpp"
#include <type_traits>
#if WALTZ_HIP
#include <hipcub/hipcub.hpp>
#else
#include <cub/device/device_radix_sort.cuh>
#include <cub/block/block_radix_sort.cuh>
#endif
#include <cmath>
#include <cstdint>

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

namespace WALTZ::native_repairs {
#if WALTZ_HIP
namespace radix = hipcub;
#else
namespace radix = cub;
#endif

// Slow only for errors on the rounding boundary. Compare the exact difference
// of the represented values, including the low part of a rounded tie.
__device__ inline bool within(double a, double b, double bound) {
    const double hi = gpu::sub(a, b);
    if (!isfinite(hi) || fabs(hi) > bound) return false;
    if (fabs(hi) < bound) return true;
    const double bv = gpu::sub(a, hi);
    const double lo = gpu::add(gpu::sub(a, gpu::add(hi, bv)), gpu::sub(bv, b));
    return !((hi > 0 && lo > 0) || (hi < 0 && lo < 0));
}

// Final lifting output: record exactly the CPU's native residual. Check the
// value the decoder will return here, while the sample is still in registers.
template<class T> struct Emit {
    const T* original;
    double bound;
    T native_bound;
    unsigned* count;
    uint32_t* indices;
    T* errors;
    unsigned capacity;
    unsigned* invalid;
    __device__ void operator()(T value, size_t i) const {
        check(value, original[i], i);
    }
    __device__ void pair(T left, T right, size_t i) const {
        if constexpr (std::is_same_v<T,float>) {
            if ((reinterpret_cast<uintptr_t>(original+i)&7u)==0) {
                const float2 refs=*reinterpret_cast<const float2*>(original+i);
                check(left,refs.x,i);
                check(right,refs.y,i+1);
                return;
            }
        }
        check(left,original[i],i);
        check(right,original[i+1],i+1);
    }
    __device__ void check(T value, T ref, size_t i) const {
        const T err = value - ref;
        const T mag = fabs(err);
        if (mag < native_bound) return;
        // A native-width tie can still exceed the caller's double bound.
        // Store the usual signed residual in that case, after checking the
        // exact sample the decoder obtains by subtracting it.
        if (mag == native_bound && within(double(value), double(ref), bound)) return;
        if (!isfinite(err) || !within(double(value - err), double(ref), bound)) {
            atomicOr(invalid, 1U);
            return;
        }
        const unsigned slot = atomicAdd(count, 1U);
        if (slot < capacity) { indices[slot] = uint32_t(i); errors[slot] = err; }
    }
};

// Sort slot indices so the same CTA kernel serves all repair value types.
static __global__ void sort_tile(const uint32_t* keys, const void* values, uint32_t count,
                                 uint32_t* out_keys, void* out_values, unsigned value_bytes,
                                 int end_bit) {
    constexpr int threads = 128, per_thread = 8;
    using Sort = radix::BlockRadixSort<uint32_t, threads, per_thread, uint32_t>;
    __shared__ typename Sort::TempStorage storage;
    uint32_t local[per_thread], slots[per_thread];
    #pragma unroll
    for (int j = 0; j < per_thread; ++j) {
        const unsigned i = threadIdx.x * per_thread + j;
        slots[j] = i;
        local[j] = i < count ? keys[i] : UINT32_MAX;
    }
    // Padding follows all real slots, including ties in the active key bits.
    Sort(storage).SortBlockedToStriped(local, slots, 0, end_bit);
    #pragma unroll
    for (int j = 0; j < per_thread; ++j) {
        const unsigned out = j * threads + threadIdx.x;
        if (out < count) {
            out_keys[out] = local[j];
            const auto* from = static_cast<const unsigned char*>(values) + size_t(slots[j]) * value_bytes;
            auto* to = static_cast<unsigned char*>(out_values) + size_t(out) * value_bytes;
            if (value_bytes == 8) memcpy(to, from, 8); else memcpy(to, from, 4);
        }
    }
}

// For a single warp every unique point index can rank itself directly.
template<class T> __global__ void sort_warp(const uint32_t* keys, const T* values,
    uint32_t count, uint32_t* out_keys, T* out_values) {
    const unsigned lane = threadIdx.x;
    const uint32_t key = lane < count ? keys[lane] : UINT32_MAX;
    unsigned rank = 0;
    for (unsigned i = 0; i < count; ++i) {
        const uint32_t other = gpu::shuffle(key, i);
        rank += other < key || (other == key && i < lane);
    }
    if (lane < count) {
        out_keys[rank] = key;
        out_values[rank] = values[lane];
    }
}

// Sort only the atomic side records, directly into their final archive spans.
// WZP already writes in logical order by group lookback.
template<class T, class Workspace> WALTZ::gpu::Error write_pairs(
    const uint32_t* keys, const T* vals, uint32_t count, uint32_t element_count, unsigned char* key_dst,
    unsigned char* val_dst, Workspace& workspace, WALTZ::gpu::Stream stream) {
    auto* out_keys = reinterpret_cast<uint32_t*>(key_dst);
    auto* out_vals = reinterpret_cast<T*>(val_dst);
    // Indices lie in [0, element_count). The caller only sorts two or more records.
    const int end_bit = element_count > 1 ? 32 - __builtin_clz(element_count - 1U) : 1;
    using gpu::lanes;
    if (count <= lanes) {
        sort_warp<<<1, lanes, 0, stream>>>(keys, vals, count, out_keys, out_vals);
        return WALTZ_GPU(GetLastError)();
    }
    if (count <= 1024) {
        sort_tile<<<1, 128, 0, stream>>>(keys, vals, count, out_keys, out_vals, sizeof(T), end_bit);
        return WALTZ_GPU(GetLastError)();
    }
    size_t bytes = 0;
    auto run = [&](void* scratch) {
        return radix::DeviceRadixSort::SortPairs(scratch, bytes, keys, out_keys,
                                               vals, out_vals, count, 0, end_bit, stream);
    };
    auto e = run(nullptr);
    return e == WALTZ_GPU(Success) ? run(workspace.reserve(bytes)) : e;
}
} // namespace WALTZ::native_repairs

namespace WALTZ::packed_pwe {
// Fixed scratch slots let every group finish its bit packing independently.
// Only the compact, logical-order prefix and its exact byte count leave scratch.
template<class T> constexpr unsigned slot_bytes = 32+128*(5+sizeof(T));
using gpu::lanes;
struct Stats { unsigned long long common, any; unsigned gaps,good; };
__device__ inline Stats merge(Stats a,Stats b) {
    return {a.common&b.common,a.any|b.any,a.gaps|b.gaps,a.good+b.good};
}
template<class T> __global__ void encode_groups(const unsigned* keys,const T* values,
        unsigned total,double step,uint8_t* slots,unsigned* sizes) {
    const unsigned g=blockIdx.x,t=threadIdx.x,first=g*128,n=min(128u,total-first);
    const unsigned lane=t%lanes,warp=t/lanes;
    __shared__ uint32_t gaps[128];
    __shared__ uint64_t exceptions[128];
    __shared__ Stats warps[128/lanes];
    __shared__ unsigned starts[128/lanes], ex_count;
    __shared__ Desc spec;
    const T v=t<n?values[first+t]:T(0);
    const unsigned gap=t && t<n?keys[first+t]-keys[first+t-1]-1:0;
    if(t) gaps[t-1]=gap;
    const uint64_t mag=raw(v)&~signbit_v<T>;
    const int k=t<n?code(v,step):0;
    Stats s{t<n?mag:UINT64_MAX,mag,gap,unsigned(k!=0)};
    for(unsigned d=lanes/2;d;d/=2) {
        Stats other{gpu::down(s.common,d),gpu::down(s.any,d),
                    gpu::down(s.gaps,d),gpu::down(s.good,d)};
        s=merge(s,other);
    }
    if(!lane) warps[warp]=s;
    __syncthreads();
    if(!t) {
        Stats all=warps[0];
        for(unsigned w=1;w<128/lanes;++w) all=merge(all,warps[w]);
        spec=describe(all.common,all.any,all.gaps,all.good,n);
        unsigned pos=0;
        for(unsigned w=0;w<128/lanes;++w) {
            starts[w]=pos;
            const unsigned count=min(lanes,n>lanes*w?n-lanes*w:0u);
            pos+=count-(spec.mixed?warps[w].good:0);
        }
        ex_count=pos;
        sizes[g]=record_size<T>(spec,n,pos);
    }
    __syncthreads();
    const Desc d=spec;
    const bool escape=t<n && (!d.mixed || !k);
    const gpu::Mask mask = gpu::ballot(escape);
    if(escape) exceptions[starts[warp]+gpu::count(mask&((gpu::Mask{1}<<lane)-1))]=exception(v,d);
    __syncthreads();
    auto* rec=slots+size_t(g)*slot_bytes<T>;
    if(!t) header<T>(rec,d,keys[first]);
    auto* p=rec+8+sizeof(T); const unsigned ib=bitbytes(n-1,d.gap_width);
    for(unsigned j=t;j<ib;j+=128) p[j]=packed_byte(gaps,n-1,d.gap_width,j);
    p+=ib;
    if(d.mixed && t<n) p[t]=uint8_t(k);
    p+=n*d.mixed;
    const unsigned vb=bitbytes(ex_count,d.value_width);
    for(unsigned j=t;j<vb;j+=128) p[j]=packed_byte(exceptions,ex_count,d.value_width,j);
    const unsigned used=8+sizeof(T)+ib+n*d.mixed+vb;
    if(t<align4(used)-used) rec[used+t]=0;
}

// One CTA scans group lengths in tiles. The directory is deterministic across
// devices even when groups finish in a different order.
static __global__ void directory(const unsigned* sizes,unsigned* offsets,unsigned ng) {
    __shared__ unsigned warp_base[256/lanes], carry;
    unsigned t=threadIdx.x,lane=t%lanes,warp=t/lanes;
    if(!t)carry=8+4*ng;
    __syncthreads();
    for(unsigned base=0;base<ng;base+=256) {
        const unsigned g=base+t,len=g<ng?sizes[g]:0;
        unsigned inclusive=len;
        for(unsigned d=1;d<lanes;d*=2) {
            unsigned a=gpu::up(inclusive,d);
            if(lane>=d) inclusive+=a;
        }
        if(lane==lanes-1) warp_base[warp]=inclusive;
        __syncthreads();
        if(!t) {
            unsigned pos=carry;
            for(unsigned w=0;w<256/lanes;++w) {unsigned v=warp_base[w];warp_base[w]=pos;pos+=v;}
            carry=pos;
        }
        __syncthreads();
        if(g<ng)offsets[g]=warp_base[warp]+inclusive-len;
        __syncthreads();
    }
    if(!t)offsets[ng]=carry;
}
template<class T> __global__ void assemble(const uint8_t* slots,const unsigned* offsets,
                                           double step,uint8_t* output) {
    unsigned g=blockIdx.x,t=threadIdx.x,begin=offsets[g],bytes=offsets[g+1]-begin;
    if(!t) { reinterpret_cast<uint32_t*>(output+8)[g]=begin;
             if(!g) memcpy(output,&step,8); }
    const auto* src=reinterpret_cast<const uint32_t*>(slots+size_t(g)*slot_bytes<T>);
    auto* dst=reinterpret_cast<uint32_t*>(output+begin);
    for(unsigned j=t;j<bytes/4;j+=blockDim.x)dst[j]=src[j];
}
template<class T> __global__ void apply(T* output,const uint8_t* section,unsigned total,
                                       unsigned bytes,unsigned volume) {
    const unsigned g=blockIdx.x,t=threadIdx.x,lane=t%lanes,warp=t/lanes;
    const unsigned n=min(128u,total-g*128), ng=groups(total);
    const unsigned offset=unsigned(get(section+8+4*g,4));
    const unsigned end=g+1<ng?unsigned(get(section+12+4*g,4)):bytes;
    if(offset<8+4*ng || end>bytes || offset>end || end-offset<8+sizeof(T))return;
    const uint8_t* p=section+offset;
    const Desc d=descriptor<T>(p);
    if(d.gap_width>32 || d.mixed>1 || !d.value_width || d.value_width+d.shift>8*sizeof(T))return;
    const unsigned ib=bitbytes(n-1,d.gap_width);
    if(8+sizeof(T)+ib+n*d.mixed>end-offset)return;
    const uint8_t* gaps=p+8+sizeof(T); const uint8_t* codes=gaps+ib;
    const int k=t<n && d.mixed?int(int8_t(codes[t])):0;
    unsigned add=t && t<n?unsigned(unpack(gaps,t-1,d.gap_width))+1:0;
    for(unsigned delta=1;delta<lanes;delta*=2) {
        const unsigned v=gpu::up(add,delta);
        if(lane>=delta)add+=v;
    }
    const gpu::Mask mask = gpu::ballot(t<n && !k);
    __shared__ unsigned sum[128/lanes],exceptions[128/lanes];
    if(lane==lanes-1){sum[warp]=add;exceptions[warp]=gpu::count(mask);}
    __syncthreads();
    unsigned idx=unsigned(get(p,4))+add,rank=gpu::count(mask&((gpu::Mask{1}<<lane)-1));
    for(unsigned w=0;w<warp;++w){idx+=sum[w];rank+=exceptions[w];}
    if(t>=n || idx>=volume)return;
    const uint8_t* ex=codes+d.mixed*n;
    if(!k && bitbytes(rank+1,d.value_width)>size_t(section+end-ex))return;
    const double step=real<double>(get(section,8));
    const T e=k?T(double(k)*step):restore<T>(unpack(ex,rank,d.value_width),d);
    output[idx]-=e;
}
} // namespace WALTZ::packed_pwe
