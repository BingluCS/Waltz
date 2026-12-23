#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace WALTZ::constant {

// A complete constant archive fits the existing 32-byte header read. The
// synthesis bits are zero, so decoders predating this format reject it.
// Byte 0: compact tag plus FP64 bit. Bytes 1..3: CST. Little-endian words:
// nx, eight reserved zero bytes, the native sample (zero extended), ny, nz.
// Keeping the old quantum slot zero also avoids interpreting arbitrary bits
// as a floating-point quantum when the device header is copied to the host.
inline constexpr unsigned size = 32;
inline constexpr bool tagged(unsigned char flags) {
    return flags == 0xc0 || flags == 0xc4;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#define WALTZ_CONSTANT_HD __host__ __device__
#else
#define WALTZ_CONSTANT_HD
#endif

WALTZ_CONSTANT_HD inline void put32(unsigned char* p, uint32_t v) {
    for (unsigned i = 0; i < 4; ++i) p[i] = static_cast<unsigned char>(v >> (8*i));
}

template<class T>
WALTZ_CONSTANT_HD inline void pack(unsigned char* dst, T value, uint32_t nx, uint32_t ny, uint32_t nz) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    dst[0] = std::is_same_v<T, float> ? 0xc0 : 0xc4;
    dst[1] = 'C'; dst[2] = 'S'; dst[3] = 'T';
    put32(dst+4, nx);
    for (unsigned i = 8; i < 24; ++i) dst[i] = 0;
    if constexpr (std::is_same_v<T, float>) {
        uint32_t bits;
        memcpy(&bits, &value, sizeof(T));
        put32(dst+16, bits);
    } else {
        uint64_t bits;
        memcpy(&bits, &value, sizeof(T));
        put32(dst+16, uint32_t(bits));
        put32(dst+20, uint32_t(bits >> 32));
    }
    put32(dst+24, ny);
    put32(dst+28, nz);
}
#undef WALTZ_CONSTANT_HD

template<class T>
inline T unpack(const unsigned char* src, uint32_t nx, uint32_t ny, uint32_t nz) {
    using Word = std::conditional_t<std::is_same_v<T, float>, uint32_t, uint64_t>;
    Word bits = 0;
    for (unsigned i = 0; i < sizeof(T); ++i) bits |= Word(src[16+i]) << (8*i);
    T value;
    std::memcpy(&value, &bits, sizeof(T));
    unsigned char expected[size];
    pack(expected, value, nx, ny, nz);
    if (!std::isfinite(value) || std::memcmp(src, expected, size) != 0)
        throw std::runtime_error("Waltz: invalid constant archive, type or dimensions");
    return value;
}

} // namespace WALTZ::constant
