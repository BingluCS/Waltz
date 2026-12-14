#pragma once
#if defined(__HIPCC__)
// HIP interop tests include both encoders in one translation unit.
#include "utils/PackedPwe.hpp"
#else
#include "../../include/utils/PackedPwe.hpp"
#endif
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace waltz_cpu_detail {
namespace pw = WALTZ::packed_pwe;
// The caller first sizes the records, then writes directly to the archive.
template<class T> size_t pack_repairs(const uint32_t* idx,const T* val,unsigned total,
                                     double step,uint8_t* dst) {
    const unsigned ng=pw::groups(total);
    size_t offset=8+size_t(ng)*4;
    if (dst) pw::put(dst,pw::raw(step),8);
    for (unsigned g=0;g<ng;++g) {
        unsigned n=std::min(128u,total-g*128), gaps[128]{}, maxgap=0, good=0;
        const auto* i=idx+g*128; const auto* v=val+g*128;
        uint64_t common=UINT64_MAX, any=0, tokens[128];
        int8_t codes[128];
        for(unsigned j=0;j<n;++j) {
            const uint64_t mag=pw::raw(v[j]) & ~pw::signbit_v<T>;
            common&=mag; any|=mag;
            codes[j]=int8_t(pw::code(v[j],step)); good+=codes[j]!=0;
            if(j) { gaps[j-1]=i[j]-i[j-1]-1; maxgap|=gaps[j-1]; }
        }
        const auto d=pw::describe(common,any,maxgap,good,n);
        const unsigned ex=n-(d.mixed?good:0), bytes=pw::record_size<T>(d,n,ex);
        if(dst) {
            pw::put(dst+8+4*g,offset,4);
            uint8_t* p=dst+offset; std::memset(p,0,bytes);
            pw::header<T>(p,d,i[0]); p+=8+sizeof(T);
            const unsigned ib=pw::bitbytes(n-1,d.gap_width);
            for(unsigned k=0;k<ib;++k) p[k]=pw::packed_byte(gaps,n-1,d.gap_width,k);
            p+=ib;
            if(d.mixed) { std::memcpy(p,codes,n); p+=n; }
            unsigned k=0;
            for(unsigned j=0;j<n;++j)
                if(!d.mixed || !codes[j]) tokens[k++]=pw::exception(v[j],d);
            for(unsigned j=0;j<pw::bitbytes(ex,d.value_width);++j)
                p[j]=pw::packed_byte(tokens,ex,d.value_width,j);
        }
        offset+=bytes;
    }
    return offset;
}
template<class T> void unpack_repairs(const uint8_t* src,size_t bytes,unsigned np,
                                     unsigned volume,uint32_t* idx,T* val) {
    const unsigned ng=pw::groups(np);
    size_t offset=8+size_t(ng)*4;
    auto require=[](bool condition){if(!condition)throw std::runtime_error("invalid packed PWE record");};
    require(ng && offset<=bytes);
    const double step=pw::real<double>(pw::get(src,8));
    require(step>0 && std::isfinite(step)); uint64_t previous=0;
    for(unsigned g=0;g<ng;++g) {
        const unsigned n=std::min(128u,np-128*g);
        require(pw::get(src+8+4*g,4)==offset && bytes-offset>=8+sizeof(T));
        const uint8_t* p=src+offset;
        auto d=pw::descriptor<T>(p);
        require(d.gap_width<=32 && d.mixed<=1 && d.value_width>=1 &&
                d.value_width<=8*sizeof(T) && d.shift<8*sizeof(T) &&
                d.value_width+d.shift<=8*sizeof(T) && d.base<pw::signbit_v<T>);
        uint64_t anchor=pw::get(p,4);
        const unsigned ib=pw::bitbytes(n-1,d.gap_width), head=8+sizeof(T);
        require(head+ib+n*d.mixed<=bytes-offset);
        const uint8_t* gaps=p+head; const uint8_t* codes=gaps+ib;
        const uint8_t* exceptions=codes+n*d.mixed;
        unsigned ex=0;
        for(unsigned j=0;j<n;++j) ex+=!d.mixed || !codes[j];
        const unsigned len=pw::record_size<T>(d,n,ex);
        require(len<=bytes-offset); ex=0;
        for(unsigned j=0;j<n;++j) {
            if(j) anchor+=1+pw::unpack(gaps,j-1,d.gap_width);
            require(anchor<volume && ((!g&&!j)||anchor>previous)); previous=anchor;
            int k=d.mixed?int(int8_t(codes[j])):0;
            const T e=k?T(double(k)*step):pw::restore<T>(pw::unpack(exceptions,ex++,d.value_width),d);
            require(std::isfinite(e)); idx[g*128+j]=uint32_t(anchor);val[g*128+j]=e;
        }
        offset+=len;
    }
    require(offset==bytes);
}
} // namespace waltz_cpu_detail
