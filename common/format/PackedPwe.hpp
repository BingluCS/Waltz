#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

// Little-endian PWE section: binary64 step, one LE32 absolute record offset per
// 128 repairs, then 4-byte-aligned records. A record holds its LE32 anchor,
// gap width, code mode, exception width, trailing-bit count and magnitude base.
// Gap bits, optional signed byte codes (zero = exception), and exact exception
// bits follow. Bits are least-significant first. All padding is zero.
namespace WALTZ::packed_pwe {
#if defined(__CUDACC__) || defined(__HIPCC__)
#define PW_HD __host__ __device__
#else
#define PW_HD
#endif
constexpr unsigned block = 128;
PW_HD inline unsigned groups(unsigned n) { return n / block + (n % block != 0); }
PW_HD inline unsigned bitbytes(unsigned n, unsigned w) { return (n * w + 7) / 8; }
PW_HD inline unsigned align4(unsigned n) { return (n + 3) & ~3u; }
PW_HD inline unsigned width(uint64_t x) {
    // HIP Clang exposes the same bit count without a runtime header.
#if defined(__CUDA_ARCH__)
    return x ? 64 - __clzll(x) : 0;
#else
    return x ? 64 - __builtin_clzll(x) : 0;
#endif
}
PW_HD inline unsigned trailing(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return x ? __ffsll(x) - 1 : 0;
#else
    return x ? __builtin_ctzll(x) : 0;
#endif
}
PW_HD inline uint64_t get(const uint8_t* p, unsigned n) {
    uint64_t v = 0;
    for (unsigned b=0; b<n; ++b) v |= uint64_t(p[b]) << (8*b);
    return v;
}
PW_HD inline void put(uint8_t* p, uint64_t v, unsigned n) {
    for (unsigned b=0; b<n; ++b) p[b] = uint8_t(v >> (8*b));
}
template<class T> PW_HD inline uint64_t raw(T x) {
    if constexpr (sizeof(T)==4) { uint32_t v; memcpy(&v,&x,4); return v; }
    else { uint64_t v; memcpy(&v,&x,8); return v; }
}
template<class T> PW_HD inline T real(uint64_t x) {
    T v;
    if constexpr (sizeof(T)==4) { uint32_t u=uint32_t(x); memcpy(&v,&u,4); }
    else memcpy(&v,&x,8);
    return v;
}
template<class T> constexpr uint64_t signbit_v = uint64_t(1) << (8*sizeof(T)-1);

// Native synthesis already verifies the pointwise bound. Only substitute a
// quantized repair when its T value is identical, preserving the checked PSNR.
template<class T> PW_HD inline int code(T value, double step) {
    const double ratio = double(value) / step;
    if (!(ratio > -127.5 && ratio < 127.5)) return 0;
    const int k = int(ratio + (ratio < 0 ? -.5 : .5));
    return k && T(double(k)*step)==value ? k : 0;
}
struct Desc {
    uint64_t base;
    unsigned gap_width, mixed, value_width, shift;
};
PW_HD inline Desc describe(uint64_t common, uint64_t any, unsigned gaps,
                           unsigned codes, unsigned n) {
    const uint64_t varying = common ^ any;
    const unsigned shift = trailing(varying);
    const unsigned vw = 1 + width(varying >> shift);
    const bool mixed = n + bitbytes(n-codes,vw) < bitbytes(n,vw);
    return {common,width(gaps),unsigned(mixed),vw,shift};
}
template<class T> PW_HD inline uint64_t exception(T x, Desc d) {
    const uint64_t u = raw(x), mag = u & ~signbit_v<T>;
    return (((mag ^ d.base) >> d.shift) << 1) | unsigned(bool(u & signbit_v<T>));
}
template<class T> PW_HD inline T restore(uint64_t token, Desc d) {
    return real<T>(d.base ^ ((token >> 1) << d.shift) ^ ((token & 1) * signbit_v<T>));
}
template<class T> PW_HD inline unsigned record_size(Desc d,unsigned n,unsigned exceptions) {
    return align4(8+sizeof(T)+bitbytes(n-1,d.gap_width)+n*d.mixed+bitbytes(exceptions,d.value_width));
}
template<class T> PW_HD inline void header(uint8_t* p,Desc d,uint32_t anchor) {
    put(p,anchor,4); p[4]=uint8_t(d.gap_width); p[5]=uint8_t(d.mixed);
    p[6]=uint8_t(d.value_width); p[7]=uint8_t(d.shift); put(p+8,d.base,sizeof(T));
}
template<class T> PW_HD inline Desc descriptor(const uint8_t* p) {
    return {get(p+8,sizeof(T)),p[4],p[5],p[6],p[7]};
}
template<class U> PW_HD inline uint8_t packed_byte(const U* tokens,unsigned n,unsigned w,unsigned byte) {
    unsigned bit = byte*8, pos=bit/w, skip=bit%w, filled=0, result=0;
    while (filled<8 && pos<n) {
        result |= unsigned(uint64_t(tokens[pos++])>>skip)<<filled;
        filled += w-skip; skip=0;
    }
    return uint8_t(result);
}
PW_HD inline uint64_t unpack(const uint8_t* p,unsigned i,unsigned w) {
    if (!w) return 0;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    // Record ends are 4-byte aligned. Read only words intersecting this token.
    const unsigned bit=i*w;
    const uintptr_t addr=reinterpret_cast<uintptr_t>(p+bit/8);
    const unsigned skip=unsigned(addr&3u)*8+bit%8;
    const auto* words=reinterpret_cast<const uint32_t*>(addr&~uintptr_t(3));
    uint64_t v=words[0];
    if(skip+w>32)v|=uint64_t(words[1])<<32;
    v>>=skip;
    if(skip+w>64)v|=uint64_t(words[2])<<(64-skip);
#else
    unsigned bit=i*w, skip=bit%8, bytes=(skip+w+7)/8; p+=bit/8;
    uint64_t v=get(p,bytes<8?bytes:8)>>skip;
    if (bytes==9) v|=uint64_t(p[8])<<(64-skip);
#endif
    return w==64?v:(v&((uint64_t(1)<<w)-1));
}
#undef PW_HD
} // namespace WALTZ::packed_pwe
