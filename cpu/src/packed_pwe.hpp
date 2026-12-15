#pragma once
#include "../../include/utils/Archive.hpp"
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
using WALTZ::unpack_repairs;
} // namespace waltz_cpu_detail
