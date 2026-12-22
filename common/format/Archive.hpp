#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "Bitplanes.hpp"
#include "Blob.hpp"
#include "Constant.hpp"
#include "PackedPwe.hpp"

namespace WALTZ {
// A validation-only pass supplies null destinations. No array is allocated
// based on counts from the file.
template <class T>
void unpack_repairs(const uint8_t *src, size_t bytes, unsigned num_pwe, unsigned volume,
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
    WaltzBlobHeader h;
    std::memcpy(&h, in, sizeof(h));
    check(h.valid_flags(h.flags) && h.element_bytes() == sizeof(T) && h.q > 0 && T(h.q) > 0 &&
          std::isfinite(T(h.q)) && h.n_pwe <= n && h.n_qo <= n && h.mag_comp_bytes <= UINT32_MAX);
    size_t pos = BlobSize;
    auto take = [&](uint64_t length) {
        const uint64_t aligned = align_bytes(length);
        check(aligned >= length && aligned <= bytes - pos);
        const auto *start = in + pos;
        pos += aligned;
        return start;
    };
    const auto *magnitudes = take(h.mag_comp_bytes);
    check(planes::valid(magnitudes, h.mag_comp_bytes, n));
    auto indices = [&](const uint8_t *p, uint32_t count) {
        for (uint32_t i = 0; i < count; i++, p += 4) check(planes::read<uint32_t>(p) < n);
    };
    const uint64_t native_bytes = uint64_t(h.n_pwe) * (sizeof(uint32_t) + sizeof(T));
    if (h.pwe_encoding() == PweEncoding::Packed) {
        check(align_bytes(h.pwe_bytes) < align_bytes(native_bytes));
        unpack_repairs<T>(take(h.pwe_bytes), h.pwe_bytes, h.n_pwe, n, nullptr, nullptr);
    } else {
        check(h.pwe_bytes == uint64_t(h.n_pwe) * sizeof(T));
        indices(take(native_bytes), h.n_pwe);
    }
    const uint64_t quant_bytes = uint64_t(h.n_qo) * sizeof(uint32_t);
    const auto *quant = take(2 * quant_bytes);
    indices(quant, h.n_qo);
    const auto *values = quant + quant_bytes;
    for (uint32_t i = 0; i < h.n_qo; i++) {
        auto v = planes::read<uint32_t>(values + size_t(i) * 4);
        check(v > 65535 && v <= INT32_MAX);
    }
    check(pos == bytes);
}
}
