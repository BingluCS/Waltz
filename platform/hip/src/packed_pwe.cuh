#pragma once
#include "utils/wave.hpp"
#include "utils/PackedPwe.hpp"
#include <hip/hip_runtime.h>

namespace WALTZ::packed_pwe {
// Fixed scratch slots let every group finish its bit packing independently.
// Only the compact, logical-order prefix and its exact byte count leave scratch.
template<class T> constexpr unsigned slot_bytes = 32+128*(5+sizeof(T));
constexpr unsigned lanes = WALTZ_DCU_TUNED ? 64 : 32;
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
        Stats other{__shfl_down(s.common,d,lanes),__shfl_down(s.any,d,lanes),
                    __shfl_down(s.gaps,d,lanes),__shfl_down(s.good,d,lanes)};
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
    const uint64_t mask = WALTZ_DCU_TUNED ? __ballot(escape) : dcu_ballot32(escape);
    if(escape) exceptions[starts[warp]+__popcll(mask&((1ULL<<lane)-1))]=exception(v,d);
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
            unsigned a=__shfl_up(inclusive,d,lanes);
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
        const unsigned v=__shfl_up(add,delta,lanes);
        if(lane>=delta)add+=v;
    }
    const uint64_t mask=WALTZ_DCU_TUNED ? __ballot(t<n && !k) : dcu_ballot32(t<n && !k);
    __shared__ unsigned sum[128/lanes],exceptions[128/lanes];
    if(lane==lanes-1){sum[warp]=add;exceptions[warp]=__popcll(mask);}
    __syncthreads();
    unsigned idx=unsigned(get(p,4))+add,rank=__popcll(mask&((1ULL<<lane)-1));
    for(unsigned w=0;w<warp;++w){idx+=sum[w];rank+=exceptions[w];}
    if(t>=n || idx>=volume)return;
    const uint8_t* ex=codes+d.mixed*n;
    if(!k && bitbytes(rank+1,d.value_width)>size_t(section+end-ex))return;
    const double step=real<double>(get(section,8));
    const T e=k?T(double(k)*step):restore<T>(unpack(ex,rank,d.value_width),d);
    output[idx]-=e;
}
} // namespace WALTZ::packed_pwe
