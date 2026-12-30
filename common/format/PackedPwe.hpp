#pragma once

#include "Blob.hpp"
#include <cstdint>
#include <cstring>
#include <type_traits>

// Each LE32 directory entry points to a 4-byte-aligned group of up to 128 repairs.
// A record stores its anchor, gap width, value width, shift, a reserved zero byte
// and the common magnitude bits. Index gaps and exact residuals follow, LSB first.
namespace WALTZ::packed_pwe {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define WALTZ_PWE_HD __host__ __device__
#else
#define WALTZ_PWE_HD
#endif

constexpr unsigned block = 128;

WALTZ_PWE_HD inline unsigned groups(unsigned n) {
    return n / block + (n % block != 0);
}

WALTZ_PWE_HD inline unsigned bitbytes(unsigned n, unsigned bit_width) {
    return (n * bit_width + 7) / 8;
}

WALTZ_PWE_HD inline unsigned align4(unsigned n) {
    return (n + 3) & ~3u;
}

WALTZ_PWE_HD inline unsigned width(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return x ? 64 - __clzll(x) : 0;
#else
    return x ? 64 - __builtin_clzll(x) : 0;
#endif
}

WALTZ_PWE_HD inline unsigned trailing(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return x ? __ffsll(x) - 1 : 0;
#else
    return x ? __builtin_ctzll(x) : 0;
#endif
}

WALTZ_PWE_HD inline uint64_t get(const uint8_t* src, unsigned n) {
    uint64_t value = 0;
    for (unsigned b = 0; b < n; ++b)
        value |= uint64_t(src[b]) << (8 * b);
    return value;
}

WALTZ_PWE_HD inline void put(uint8_t* dst, uint64_t value, unsigned n) {
    for (unsigned b = 0; b < n; ++b)
        dst[b] = uint8_t(value >> (8 * b));
}

template <class T>
using Word = std::conditional_t<std::is_same_v<T, float>, uint32_t, uint64_t>;

template <class T>
WALTZ_PWE_HD inline Word<T> raw(T x) {
    Word<T> bits;
    memcpy(&bits, &x, sizeof(T));
    return bits;
}

template <class T>
WALTZ_PWE_HD inline T real(uint64_t x) {
    const Word<T> bits = static_cast<Word<T>>(x);
    T value;
    memcpy(&value, &bits, sizeof(T));
    return value;
}

template <class T>
constexpr uint64_t signbit_v = uint64_t(1) << (8 * sizeof(T) - 1);

struct Desc {
    uint64_t base;
    unsigned gap_width;
    unsigned value_width;
    unsigned shift;
};

WALTZ_PWE_HD inline Desc describe(uint64_t common, uint64_t any, unsigned gaps) {
    const uint64_t varying = common ^ any;
    const unsigned shift = trailing(varying);
    return {common, width(gaps), 1 + width(varying >> shift), shift};
}

template <class U>
WALTZ_PWE_HD inline U token(U bits, Desc d) {
    const U varying = (bits & ~U(signbit_v<U>)) - U(d.base);
    return ((varying >> d.shift) << 1) | (bits >> (8 * sizeof(U) - 1));
}

template <class T>
WALTZ_PWE_HD inline T restore(uint64_t encoded_token, Desc d) {
    return real<T>((d.base + ((encoded_token >> 1) << d.shift)) ^ ((encoded_token & 1) * signbit_v<T>));
}

template <class T>
WALTZ_PWE_HD inline unsigned record_size(Desc d, unsigned n) {
    return align4(8 + sizeof(T) + bitbytes(n - 1, d.gap_width) + bitbytes(n, d.value_width));
}

template <class T>
WALTZ_PWE_HD inline void header(uint8_t* dst, Desc d, uint32_t anchor) {
    put(dst, anchor, 4);
    dst[4] = uint8_t(d.gap_width);
    dst[5] = uint8_t(d.value_width);
    dst[6] = uint8_t(d.shift);
    dst[7] = 0;
    put(dst + 8, d.base, sizeof(T));
}

template <class T>
WALTZ_PWE_HD inline Desc descriptor(const uint8_t* src) {
    return {get(src + 8, sizeof(T)), src[4], src[5], src[6]};
}

WALTZ_PWE_HD inline uint64_t unpack(const uint8_t* src, unsigned index, unsigned bit_width) {
    if (!bit_width) return 0;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const unsigned bit = index * bit_width;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src + bit / 8);
    const unsigned skip = unsigned(addr & 3u) * 8 + bit % 8;
    const auto* words = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
    uint64_t value = words[0];
    if (skip + bit_width > 32) value |= uint64_t(words[1]) << 32;
    value >>= skip;
    if (skip + bit_width > 64) value |= uint64_t(words[2]) << (64 - skip);
#else
    const unsigned bit = index * bit_width;
    const unsigned skip = bit % 8;
    const unsigned num_bytes = (skip + bit_width + 7) / 8;
    src += bit / 8;
    uint64_t value = get(src, num_bytes < 8 ? num_bytes : 8) >> skip;
    if (num_bytes == 9) value |= uint64_t(src[8]) << (64 - skip);
#endif
    return bit_width == 64 ? value : (value & ((uint64_t(1) << bit_width) - 1));
}

#undef WALTZ_PWE_HD

} // namespace WALTZ::packed_pwe
