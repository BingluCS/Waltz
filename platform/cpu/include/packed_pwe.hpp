#pragma once
#include "format/Archive.hpp"
#include <algorithm>

namespace waltz_cpu_detail {
namespace pw = WALTZ::packed_pwe;
using WALTZ::unpack_repairs;

// Both streams start on byte boundaries, least significant bits first.
template<class U>
uint8_t* pack_bits(uint8_t* dst, const U* values, unsigned count, unsigned width) {
    if (!width) return dst;
    uint64_t word = 0;
    unsigned used = 0;
    for (unsigned i = 0; i < count; ++i) {
        const uint64_t value = values[i];
        word |= value << used;
        used += width;
        if (used >= 64) {
            pw::put(dst, word, 8);
            dst += 8;
            used -= 64;
            word = used ? value >> (width - used) : 0;
        }
    }
    const unsigned tail = (used + 7) / 8;
    pw::put(dst, word, tail);
    return dst + tail;
}

// Write once. If a group would exceed the budget, the caller replaces the
// partial section with native indices and residuals.
template<class T>
size_t pack_repairs(const uint32_t* indices, const T* errors, unsigned total,
                    uint8_t* dst, size_t budget) {
    const unsigned groups = pw::groups(total);
    size_t offset = size_t(groups) * 4;
    if (offset > budget) return 0;
    for (unsigned g = 0; g < groups; ++g) {
        const unsigned first = g * pw::block;
        const unsigned n = std::min(pw::block, total - first);
        unsigned gaps[pw::block], gap_bits = 0;
        pw::Word<T> common = ~pw::Word<T>(0), any = 0, tokens[pw::block];
        std::memcpy(tokens, errors + first, n * sizeof(T));
        for (unsigned j = 0; j < n; ++j) {
            common &= tokens[j];
            any |= tokens[j];
        }
        for (unsigned j = 1; j < n; ++j) {
            gaps[j - 1] = indices[first + j] - indices[first + j - 1] - 1;
            gap_bits |= gaps[j - 1];
        }
        const pw::Desc d = pw::describe(common & ~pw::signbit_v<T>, any & ~pw::signbit_v<T>, gap_bits);
        const unsigned bytes = pw::record_size<T>(d, n);
        if (bytes > budget - offset) return 0;
        pw::put(dst + 4 * g, offset, 4);
        uint8_t* record = dst + offset;
        pw::header<T>(record, d, indices[first]);
        uint8_t* data = record + 8 + sizeof(T);
        data = pack_bits(data, gaps, n - 1, d.gap_width);
        for (unsigned j = 0; j < n; ++j) tokens[j] = pw::token(tokens[j], d);
        data = pack_bits(data, tokens, n, d.value_width);
        std::fill(data, record + bytes, uint8_t(0));
        offset += bytes;
    }
    return offset;
}
} // namespace waltz_cpu_detail
