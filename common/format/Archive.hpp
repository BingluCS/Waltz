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
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace WALTZ {

namespace packed_pwe {

template <class U>
uint8_t* pack_bits(uint8_t* dst, const U* values, unsigned count, unsigned bit_width) {
    if (!bit_width) return dst;
#ifdef __AVX2__
    // Eight narrow fields form an integral number of bytes. Keep the short tail scalar.
    if constexpr (std::is_same_v<U, uint32_t>) {
        if (bit_width <= 8) {
            const __m256i shifts = _mm256_mullo_epi32(_mm256_set1_epi32(bit_width),
                _mm256_setr_epi32(0,1,2,3,0,1,2,3));
            while (count * bit_width >= 64) {
                const __m256i fields = _mm256_loadu_si256((const __m256i*)values);
                const __m256i shifted = _mm256_sllv_epi32(fields, shifts);
                const __m256i pairs = _mm256_or_si256(shifted, _mm256_srli_epi64(shifted, 32));
                const __m256i words = _mm256_or_si256(pairs, _mm256_srli_si256(pairs, 8));
                const uint64_t low = uint32_t(_mm256_extract_epi32(words, 0));
                const uint64_t high = uint32_t(_mm256_extract_epi32(words, 4));
                put(dst, low | (high << (4 * bit_width)), 8);
                dst += bit_width;
                count -= 8;
                values += 8;
            }
        }
    }
#endif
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

// A refill reads at most the remaining bytes of this stream, including at the record boundary.
template <class U>
inline void unpack_bits(const uint8_t* src, U* values, unsigned count, unsigned bit_width) {
    if (!bit_width) {
        std::fill_n(values, count, U{});
        return;
    }
    const uint64_t mask = UINT64_MAX >> (64 - bit_width);
    unsigned bytes = bitbytes(count, bit_width);
#ifdef __AVX2__
    if constexpr (std::is_same_v<U, uint32_t>) {
        if (bit_width <= 8) {
            const __m256i shifts = _mm256_mullo_epi32(_mm256_set1_epi32(bit_width),
                _mm256_setr_epi32(0,1,2,3,0,1,2,3));
            while (count >= 8 && bytes >= 8) {
                const uint64_t word = get(src, 8);
                const __m256i fields = _mm256_set_m128i(_mm_set1_epi32(word >> (4 * bit_width)), _mm_set1_epi32(word));
                const __m256i decoded = _mm256_and_si256(_mm256_srlv_epi32(fields, shifts), _mm256_set1_epi32(mask));
                _mm256_storeu_si256((__m256i*)values, decoded);
                values += 8;
                count -= 8;
                src += bit_width;
                bytes -= bit_width;
            }
        }
    }
#endif
    uint64_t word = 0;
    unsigned available = 0;
    for (unsigned i = 0; i < count; ++i) {
        uint64_t value = word;
        if (available < bit_width) {
            const unsigned take = std::min(8u, bytes);
            word = take == 8 ? get(src, 8) : get(src, take);
            src += take;
            bytes -= take;
            value |= word << available;
            const unsigned consumed = bit_width - available;
            word = consumed == 64 ? 0 : word >> consumed;
            available += 64;
        } else {
            word >>= bit_width;
        }
        values[i] = U(value & mask);
        available -= bit_width;
    }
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
        using namespace packed_pwe;
        unsigned gaps[block], gap_bits = 0;
        Word<T> tokens[block];
        std::memcpy(tokens, pwe_error + first, count * sizeof(T));
        const Word<T> magnitude_mask = ~Word<T>(signbit_v<T>);
        Word<T> lowest = tokens[0] & magnitude_mask, highest = lowest, varying = 0;
#ifdef _OPENMP
#pragma omp simd reduction(min:lowest) reduction(max:highest) reduction(|:varying,gap_bits)
#endif
        for (unsigned j = 1; j < count; ++j) {
            const Word<T> magnitude = tokens[j] & magnitude_mask;
            lowest = std::min(lowest, magnitude);
            highest = std::max(highest, magnitude);
            varying |= tokens[j] ^ tokens[0];
            gaps[j - 1] = pwe_index[first + j] - pwe_index[first + j - 1] - 1;
            gap_bits |= gaps[j - 1];
        }
        const unsigned shift = trailing(varying & magnitude_mask);
        const Desc desc{lowest, width(gap_bits), 1 + width((highest - lowest) >> shift), shift};
        const unsigned record_bytes = record_size<T>(desc, count);
        if (record_bytes > budget - offset) return 0;

        put(pwe_section + 4 * g, offset, 4);
        uint8_t* record = pwe_section + offset;
        header<T>(record, desc, pwe_index[first]);
        uint8_t* payload = pack_bits(record + 8 + sizeof(T), gaps, count - 1, desc.gap_width);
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

        using namespace packed_pwe;
        const unsigned record_bytes = record_size<T>(desc, count);
        if (record_bytes > pwe_bytes - offset)
            throw std::runtime_error("truncated repair");

        uint64_t anchor = get(record, 4);
        const uint8_t* gaps = record + 8 + sizeof(T);
        const uint8_t* values = gaps + bitbytes(count - 1, desc.gap_width);
        unsigned delta[block];
        unpack_bits(gaps, delta, count - 1, desc.gap_width);

        const unsigned first = g * block;
        if (anchor >= n || (g && anchor <= previous))
            throw std::runtime_error("invalid packed PWE record");
        if (pwe_index) pwe_index[first] = uint32_t(anchor);
        unsigned j = 0;
#ifdef __AVX2__
        // Validate strict monotonicity across every four-point prefix sum, including wraparound.
        __m128i indices = _mm_set1_epi32(int(anchor));
        __m128i invalid = _mm_setzero_si128();
        for (; j + 4 < count; j += 4) {
            __m128i sums = _mm_add_epi32(_mm_loadu_si128((const __m128i*)(delta + j)), _mm_set1_epi32(1));
            sums = _mm_add_epi32(sums, _mm_slli_si128(sums, 4));
            sums = _mm_add_epi32(sums, _mm_slli_si128(sums, 8));
            sums = _mm_add_epi32(sums, _mm_shuffle_epi32(indices, 0xff));
            const __m128i prior = _mm_alignr_epi8(sums, indices, 12);
            invalid = _mm_or_si128(invalid, _mm_cmpeq_epi32(prior, _mm_max_epu32(sums, prior)));
            if (pwe_index) _mm_storeu_si128((__m128i*)(pwe_index + first + j + 1), sums);
            indices = sums;
        }
        anchor = uint32_t(_mm_extract_epi32(indices, 3));
        if (!_mm_testz_si128(invalid, invalid) || anchor >= n)
            throw std::runtime_error("invalid packed PWE record");
#endif
        for (; j + 1 < count; ++j) {
            anchor += 1ull + delta[j];
            if (anchor >= n) throw std::runtime_error("invalid packed PWE record");
            if (pwe_index) pwe_index[first + j + 1] = uint32_t(anchor);
        }
        previous = anchor;

        Word<T> tokens[block];
        unpack_bits(values, tokens, count, desc.value_width);
        unsigned nonfinite = 0;
#ifdef _OPENMP
#pragma omp simd reduction(|:nonfinite)
#endif
        for (unsigned k = 0; k < count; ++k) {
            const T error = restore<T>(tokens[k], desc);
            nonfinite |= !std::isfinite(error);
            if (pwe_error) pwe_error[first + k] = error;
        }
        if (nonfinite) throw std::runtime_error("invalid packed PWE record");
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
