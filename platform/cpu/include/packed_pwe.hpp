#pragma once
#include "format/Archive.hpp"
#include <algorithm>

namespace waltz_cpu_detail {
namespace pw = WALTZ::packed_pwe;
using WALTZ::unpack_repairs;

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
        uint64_t common = UINT64_MAX, any = 0, tokens[pw::block];
        for (unsigned j = 0; j < n; ++j) {
            const uint64_t mag = pw::raw(errors[first + j]) & ~pw::signbit_v<T>;
            common &= mag;
            any |= mag;
            if (j) {
                gaps[j - 1] = indices[first + j] - indices[first + j - 1] - 1;
                gap_bits |= gaps[j - 1];
            }
        }
        const pw::Desc d = pw::describe(common, any, gap_bits);
        const unsigned bytes = pw::record_size<T>(d, n);
        if (bytes > budget - offset) return 0;
        pw::put(dst + 4 * g, offset, 4);
        uint8_t* record = dst + offset;
        pw::header<T>(record, d, indices[first]);
        uint8_t* data = record + 8 + sizeof(T);
        const unsigned gap_bytes = pw::bitbytes(n - 1, d.gap_width);
        for (unsigned j = 0; j < gap_bytes; ++j)
            data[j] = pw::packed_byte(gaps, n - 1, d.gap_width, j);
        data += gap_bytes;
        for (unsigned j = 0; j < n; ++j) tokens[j] = pw::token(errors[first + j], d);
        const unsigned value_bytes = pw::bitbytes(n, d.value_width);
        for (unsigned j = 0; j < value_bytes; ++j)
            data[j] = pw::packed_byte(tokens, n, d.value_width, j);
        std::fill(data + value_bytes, record + bytes, uint8_t(0));
        offset += bytes;
    }
    return offset;
}
} // namespace waltz_cpu_detail
