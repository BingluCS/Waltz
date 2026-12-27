#pragma once

#include "Bitplanes.hpp"
#include "Blob.hpp"
#include "Constant.hpp"
#include "PackedPwe.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace WALTZ {

namespace packed_pwe {

template <class U>
uint8_t* pack_bits(uint8_t* dst, const U* values, unsigned count, unsigned bit_width) {
    if (!bit_width) return dst;
    uint64_t word = 0;
    unsigned used = 0;
    for (unsigned i = 0; i < count; ++i) {
        const uint64_t value = values[i];
        word |= value << used;
        used += bit_width;
        if (used >= 64) {
            put(dst, word, 8);
            dst += 8;
            used -= 64;
            word = used ? value >> (bit_width - used) : 0;
        }
    }
    const unsigned tail = (used + 7) / 8;
    put(dst, word, tail);
    return dst + tail;
}

} // namespace packed_pwe

// Pack sorted PWE repairs into 128-point groups. Return 0 if native representation is smaller.
template <class T>
size_t pack_pwe(const uint32_t* pwe_index, const T* pwe_error, unsigned num_pwe, uint8_t* pwe_section, size_t budget) {
    const unsigned num_groups = packed_pwe::groups(num_pwe);
    size_t offset = size_t(num_groups) * 4;
    if (offset > budget) return 0;

    for (unsigned g = 0; g < num_groups; ++g) {
        const unsigned first = g * packed_pwe::block;
        const unsigned count = std::min(packed_pwe::block, num_pwe - first);
        unsigned gaps[packed_pwe::block];
        unsigned gap_bits = 0;
        packed_pwe::Word<T> common = ~packed_pwe::Word<T>(0);
        packed_pwe::Word<T> any = 0;
        packed_pwe::Word<T> tokens[packed_pwe::block];

        std::memcpy(tokens, pwe_error + first, count * sizeof(T));
        for (unsigned j = 0; j < count; ++j) {
            common &= tokens[j];
            any |= tokens[j];
        }
        for (unsigned j = 1; j < count; ++j) {
            gaps[j - 1] = pwe_index[first + j] - pwe_index[first + j - 1] - 1;
            gap_bits |= gaps[j - 1];
        }
        const packed_pwe::Desc desc = packed_pwe::describe(
            common & ~packed_pwe::signbit_v<T>, any & ~packed_pwe::signbit_v<T>, gap_bits);
        const unsigned record_bytes = packed_pwe::record_size<T>(desc, count);
        if (record_bytes > budget - offset) return 0;

        packed_pwe::put(pwe_section + 4 * g, offset, 4);
        uint8_t* record = pwe_section + offset;
        packed_pwe::header<T>(record, desc, pwe_index[first]);
        uint8_t* payload = record + 8 + sizeof(T);
        payload = packed_pwe::pack_bits(payload, gaps, count - 1, desc.gap_width);
        for (unsigned j = 0; j < count; ++j)
            tokens[j] = packed_pwe::token(tokens[j], desc);
        payload = packed_pwe::pack_bits(payload, tokens, count, desc.value_width);
        std::fill(payload, record + record_bytes, uint8_t(0));
        offset += record_bytes;
    }
    return offset;
}

template <class T>
void unpack_pwe(const uint8_t* pwe_section, size_t pwe_bytes, unsigned num_pwe, unsigned n,
                uint32_t* pwe_index, T* pwe_error) {
    const unsigned num_groups = packed_pwe::groups(num_pwe);
    size_t offset = size_t(num_groups) * 4;
    if (!num_groups || offset > pwe_bytes)
        throw std::runtime_error("invalid packed PWE record");

    uint64_t previous = 0;
    for (unsigned g = 0; g < num_groups; ++g) {
        const unsigned count = std::min(packed_pwe::block, num_pwe - packed_pwe::block * g);
        if (packed_pwe::get(pwe_section + 4 * g, 4) != offset || pwe_bytes - offset < 8 + sizeof(T))
            throw std::runtime_error("invalid packed PWE record");

        const uint8_t* record = pwe_section + offset;
        const packed_pwe::Desc desc = packed_pwe::descriptor<T>(record);
        if (record[7] != 0 || desc.gap_width > 32 || desc.value_width < 1 ||
            desc.value_width + desc.shift > 8 * sizeof(T) || desc.base >= packed_pwe::signbit_v<T>)
            throw std::runtime_error("invalid packed PWE record");

        const unsigned record_bytes = packed_pwe::record_size<T>(desc, count);
        if (record_bytes > pwe_bytes - offset)
            throw std::runtime_error("invalid packed PWE record");

        uint64_t anchor = packed_pwe::get(record, 4);
        const uint8_t* gaps = record + 8 + sizeof(T);
        const uint8_t* values = gaps + packed_pwe::bitbytes(count - 1, desc.gap_width);
        for (unsigned j = 0; j < count; ++j) {
            if (j) anchor += 1 + packed_pwe::unpack(gaps, j - 1, desc.gap_width);
            if (anchor >= n || ((g || j) && anchor <= previous))
                throw std::runtime_error("invalid packed PWE record");
            previous = anchor;
            const T error = packed_pwe::restore<T>(packed_pwe::unpack(values, j, desc.value_width), desc);
            if (!std::isfinite(error))
                throw std::runtime_error("invalid packed PWE record");
            if (pwe_index) pwe_index[g * packed_pwe::block + j] = uint32_t(anchor);
            if (pwe_error) pwe_error[g * packed_pwe::block + j] = error;
        }
        offset += record_bytes;
    }
    if (offset != pwe_bytes)
        throw std::runtime_error("invalid packed PWE record");
}

template <class T>
void validate_archive(const void* archive, size_t bytes, uint32_t nx, uint32_t ny, uint32_t nz) {
    if (!archive || bytes < BlobSize || !nx || !ny || !nz || nx > UINT32_MAX / 2 / ny / nz)
        throw std::runtime_error("Invalid or truncated Waltz archive");

    const auto* archive_data = static_cast<const uint8_t*>(archive);
    const uint32_t n = nx * ny * nz;
    if (constant::tagged(*archive_data)) {
        if (bytes != BlobSize) throw std::runtime_error("Invalid or truncated Waltz archive");
        constant::unpack<T>(archive_data, nx, ny, nz);
        return;
    }

    WaltzHeader hdr;
    std::memcpy(&hdr, archive_data, sizeof(hdr));
    if (!hdr.valid() || hdr.fp64() != std::is_same_v<T, double> || !(hdr.q > 0) ||
        !(T(hdr.q) > 0) || !std::isfinite(T(hdr.q)) || hdr.num_pwe > n || hdr.num_quant_outliers > n)
        throw std::runtime_error("Invalid or truncated Waltz archive");

    const uint8_t *wzp_data, *pwe_index_data, *pwe_error_data, *quant_index_data, *quant_value_data;
    decompress_scatter(archive_data, bytes, hdr, wzp_data, pwe_index_data, pwe_error_data,
                       quant_index_data, quant_value_data);
    if (!planes::valid(wzp_data, hdr.wzp_bytes, n))
        throw std::runtime_error("Invalid or truncated Waltz archive");

    if (hdr.packed()) {
        unpack_pwe<T>(pwe_error_data, hdr.pwe_bytes, hdr.num_pwe, n, nullptr, nullptr);
    } else {
        for (uint32_t i = 0; i < hdr.num_pwe; ++i)
            if (planes::read<uint32_t>(pwe_index_data + size_t(i) * 4) >= n)
                throw std::runtime_error("Invalid or truncated Waltz archive");
    }
    for (uint32_t i = 0; i < hdr.num_quant_outliers; ++i) {
        if (planes::read<uint32_t>(quant_index_data + size_t(i) * 4) >= n)
            throw std::runtime_error("Invalid or truncated Waltz archive");
        const uint32_t mag = planes::read<uint32_t>(quant_value_data + size_t(i) * 4);
        if (mag <= 65535 || mag > INT32_MAX)
            throw std::runtime_error("Invalid or truncated Waltz archive");
    }
}

} // namespace WALTZ
