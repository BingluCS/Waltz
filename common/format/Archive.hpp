#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include "Bitplanes.hpp"
#include "Blob.hpp"
#include "Constant.hpp"
#include "PackedPwe.hpp"
#include <type_traits>

namespace WALTZ {
namespace packed_pwe {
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
            put(dst, word, 8);
            dst += 8;
            used -= 64;
            word = used ? value >> (width - used) : 0;
        }
    }
    const unsigned tail = (used + 7) / 8;
    put(dst, word, tail);
    return dst + tail;
}
} // namespace packed_pwe

// Write once. If a group would exceed the budget, the caller replaces the
// partial section with native indices and residuals.
template<class T>
size_t pack_pwe(const uint32_t* indices, const T* errors, unsigned total,
                uint8_t* dst, size_t budget) {
    const unsigned groups = packed_pwe::groups(total);
    size_t offset = size_t(groups) * 4;
    if (offset > budget) return 0;
    for (unsigned g = 0; g < groups; ++g) {
        const unsigned first = g * packed_pwe::block;
        const unsigned n = std::min(packed_pwe::block, total - first);
        unsigned gaps[packed_pwe::block], gap_bits = 0;
        packed_pwe::Word<T> common = ~packed_pwe::Word<T>(0), any = 0, tokens[packed_pwe::block];
        std::memcpy(tokens, errors + first, n * sizeof(T));
        for (unsigned j = 0; j < n; ++j) {
            common &= tokens[j];
            any |= tokens[j];
        }
        for (unsigned j = 1; j < n; ++j) {
            gaps[j - 1] = indices[first + j] - indices[first + j - 1] - 1;
            gap_bits |= gaps[j - 1];
        }
        const packed_pwe::Desc d = packed_pwe::describe(
            common & ~packed_pwe::signbit_v<T>, any & ~packed_pwe::signbit_v<T>, gap_bits);
        const unsigned bytes = packed_pwe::record_size<T>(d, n);
        if (bytes > budget - offset) return 0;
        packed_pwe::put(dst + 4 * g, offset, 4);
        uint8_t* record = dst + offset;
        packed_pwe::header<T>(record, d, indices[first]);
        uint8_t* data = record + 8 + sizeof(T);
        data = packed_pwe::pack_bits(data, gaps, n - 1, d.gap_width);
        for (unsigned j = 0; j < n; ++j) tokens[j] = packed_pwe::token(tokens[j], d);
        data = packed_pwe::pack_bits(data, tokens, n, d.value_width);
        std::fill(data, record + bytes, uint8_t(0));
        offset += bytes;
    }
    return offset;
}

// A validation-only pass supplies null destinations. No array is allocated
// based on counts from the file.
template <class T>
void unpack_pwe(const uint8_t *src, size_t bytes, unsigned num_pwe, unsigned volume,
                uint32_t *idx, T *val) {
    const unsigned ng = packed_pwe::groups(num_pwe);
    size_t offset = size_t(ng) * 4;
    auto require = [](bool condition) {
        if (!condition) throw std::runtime_error("invalid packed PWE record");
    };
    require(ng && offset <= bytes);
    uint64_t previous = 0;
    for (unsigned g = 0; g < ng; ++g) {
        const unsigned n = std::min(128u, num_pwe - 128 * g);
        require(packed_pwe::get(src + 4 * g, 4) == offset && bytes - offset >= 8 + sizeof(T));
        const uint8_t *p = src + offset;
        const packed_pwe::Desc d = packed_pwe::descriptor<T>(p);
        require(p[7] == 0 && d.gap_width <= 32 && d.value_width >= 1 &&
                d.value_width + d.shift <= 8 * sizeof(T) && d.base < packed_pwe::signbit_v<T>);
        const unsigned len = packed_pwe::record_size<T>(d, n);
        require(len <= bytes - offset);
        uint64_t anchor = packed_pwe::get(p, 4);
        const uint8_t *gaps = p + 8 + sizeof(T);
        const uint8_t *values = gaps + packed_pwe::bitbytes(n - 1, d.gap_width);
        for (unsigned j = 0; j < n; ++j) {
            if (j) anchor += 1 + packed_pwe::unpack(gaps, j - 1, d.gap_width);
            require(anchor < volume && ((!g && !j) || anchor > previous));
            previous = anchor;
            const T e = packed_pwe::restore<T>(packed_pwe::unpack(values, j, d.value_width), d);
            require(std::isfinite(e));
            if (idx) idx[g * 128 + j] = uint32_t(anchor);
            if (val) val[g * 128 + j] = e;
        }
        offset += len;
    }
    require(offset == bytes);
}

// Validate a complete host archive before passing untrusted bytes to a GPU.
// The device entry point also checks the transform schedule for this shape.
template <class T>
void validate_archive(const void *data, size_t bytes, uint32_t nx, uint32_t ny, uint32_t nz) {
    auto check = [](bool good) {
        if (!good) throw std::runtime_error("Invalid or truncated Waltz archive");
    };
    check(data && bytes >= BlobSize && nx && ny && nz && nx <= UINT32_MAX / 2 / ny / nz);
    const auto *in = static_cast<const uint8_t *>(data);
    const auto n = nx * ny * nz;
    if (constant::tagged(*in)) {
        check(bytes == BlobSize);
        constant::unpack<T>(in, nx, ny, nz);
        return;
    }
    WaltzHeader h;
    std::memcpy(&h, in, sizeof(h));
    check(h.valid() && h.fp64() == std::is_same_v<T, double> && h.q > 0 && T(h.q) > 0 &&
          std::isfinite(T(h.q)) && h.num_pwe <= n && h.num_quant_outliers <= n);
    const uint8_t *wzp_data, *pwe_index, *pwe_error, *quant_index, *quant_value;
    decompress_scatter(in, bytes, h, wzp_data, pwe_index, pwe_error, quant_index, quant_value);
    check(planes::valid(wzp_data, h.wzp_bytes, n));
    auto indices = [&](const uint8_t *p, uint32_t count) {
        for (uint32_t i = 0; i < count; i++, p += 4) check(planes::read<uint32_t>(p) < n);
    };
    if (h.packed())
        unpack_pwe<T>(pwe_error, h.pwe_bytes, h.num_pwe, n, nullptr, nullptr);
    else
        indices(pwe_index, h.num_pwe);
    indices(quant_index, h.num_quant_outliers);
    for (uint32_t i = 0; i < h.num_quant_outliers; i++) {
        const uint32_t v = planes::read<uint32_t>(quant_value + size_t(i) * 4);
        check(v > 65535 && v <= INT32_MAX);
    }
}
}
