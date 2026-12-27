#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace WALTZ::constant {

// Constant-field 32-byte archive:
// Byte 0: tag (0xc0 for FP32, 0xc4 for FP64). Bytes 1..3: "CST".
// Bytes 4..7: nx. Bytes 8..15: zero. Bytes 16..23: value bits. Bytes 24..31: ny, nz.
inline constexpr unsigned size = 32;

inline constexpr bool tagged(unsigned char flags) {
    return flags == 0xc0 || flags == 0xc4;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#define WALTZ_CONSTANT_HD __host__ __device__
#else
#define WALTZ_CONSTANT_HD
#endif

WALTZ_CONSTANT_HD inline void put32(unsigned char* dst, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i)
        dst[i] = static_cast<unsigned char>(value >> (8 * i));
}

template <class T>
WALTZ_CONSTANT_HD inline void pack(unsigned char* archive, T value, uint32_t nx, uint32_t ny, uint32_t nz) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    archive[0] = std::is_same_v<T, float> ? 0xc0 : 0xc4;
    archive[1] = 'C';
    archive[2] = 'S';
    archive[3] = 'T';
    put32(archive + 4, nx);
    for (unsigned i = 8; i < 24; ++i) archive[i] = 0;
    if constexpr (std::is_same_v<T, float>) {
        uint32_t bits;
        memcpy(&bits, &value, sizeof(T));
        put32(archive + 16, bits);
    } else {
        uint64_t bits;
        memcpy(&bits, &value, sizeof(T));
        put32(archive + 16, uint32_t(bits));
        put32(archive + 20, uint32_t(bits >> 32));
    }
    put32(archive + 24, ny);
    put32(archive + 28, nz);
}

#undef WALTZ_CONSTANT_HD

template <class T>
inline T unpack(const unsigned char* archive, uint32_t nx, uint32_t ny, uint32_t nz) {
    using Word = std::conditional_t<std::is_same_v<T, float>, uint32_t, uint64_t>;
    Word bits = 0;
    for (unsigned i = 0; i < sizeof(T); ++i)
        bits |= Word(archive[16 + i]) << (8 * i);
    T value;
    std::memcpy(&value, &bits, sizeof(T));
    unsigned char expected[size];
    pack(expected, value, nx, ny, nz);
    if (!std::isfinite(value) || std::memcmp(archive, expected, size) != 0)
        throw std::runtime_error("Waltz: invalid constant archive, type or dimensions");
    return value;
}

} // namespace WALTZ::constant
