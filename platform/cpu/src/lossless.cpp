#include "codec.hpp"
#include "format/Bitplanes.hpp"
#include "format/Layout.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>

// Little-endian sparse bitplane codec (8192 magnitudes/chunk, 16 chunks/group).
// Signs are natural-index bitmaps with ceil(n / 32) uint32_t words.
namespace waltz_cpu_detail {
namespace {

template <class T>
inline T load_unaligned(const void* src) {
    T value;
    std::memcpy(&value, src, sizeof(value));
    return value;
}

template <class T>
inline void store_unaligned(void* dst, T value) {
    std::memcpy(dst, &value, sizeof(value));
}

inline uint32_t popcount32(uint32_t x) {
    return __builtin_popcount(x);
}

inline uint32_t ctz32(uint32_t x) {
    return __builtin_ctz(x);
}

inline uint32_t bit_width32(uint32_t x) {
    return x ? 32 - __builtin_clz(x) : 0;
}

#ifdef __AVX2__
inline uint32_t nonzero_mask16(__m256i vec) {
    return _pext_u32(~_mm256_movemask_epi8(_mm256_cmpeq_epi16(vec, _mm256_setzero_si256())), 0xaaaaaaaa);
}

inline uint32_t nonzero_mask32(const uint16_t* src) {
    return nonzero_mask16(load_unaligned<__m256i>(src)) |
           (nonzero_mask16(load_unaligned<__m256i>(src + 16)) << 16);
}
#else
inline uint32_t extract_bits(uint32_t value, uint32_t mask) {
    uint32_t packed = 0;
    uint32_t out_bit = 1;
    while (mask) {
        if (value & (mask & -mask)) packed |= out_bit;
        out_bit <<= 1;
        mask &= mask - 1;
    }
    return packed;
}

inline uint32_t deposit_bits(uint32_t packed, uint32_t mask) {
    uint32_t expanded = 0;
    while (mask) {
        if (packed & 1) expanded |= mask & -mask;
        packed >>= 1;
        mask &= mask - 1;
    }
    return expanded;
}
#endif

inline uint32_t scan_active_tiles(const uint16_t* chunk_mag, uint32_t* nonzero_masks) {
#ifdef __AVX2__
    uint32_t active_mask = 0;
    for (int tile = 0; tile < 32; ++tile) {
        __m256i acc = _mm256_setzero_si256();
        for (int j = 0; j < 16; ++j)
            acc = _mm256_or_si256(acc, load_unaligned<__m256i>(chunk_mag + tile * 256 + 16 * j));
        if (!_mm256_testz_si256(acc, acc)) {
            active_mask |= 1u << tile;
            for (int word = tile * 8; word < tile * 8 + 8; ++word)
                nonzero_masks[word] = nonzero_mask32(chunk_mag + word * 32);
        }
    }
    return active_mask;
#else
    uint32_t active_mask = 0;
    for (int word = 0; word < 256; ++word) {
        uint32_t mask = 0;
        for (int bit = 0; bit < 32; ++bit)
            mask |= uint32_t(chunk_mag[32 * word + bit] != 0) << bit;
        nonzero_masks[word] = mask;
        active_mask |= uint32_t(mask != 0) << (word / 8);
    }
    return active_mask;
#endif
}

inline uint32_t encode_bitplanes(const uint16_t* chunk_mag, uint32_t active_mask, uint8_t* dst) {
    uint8_t widths[16] = {};
    uint8_t tags[256] = {};
    uint8_t sides[512];
    uint8_t descriptors[2048];
    uint8_t literals[16384];
    uint32_t num_short = 0;
    uint32_t num_planes = 0;
    uint32_t desc_bytes = 0;
    uint32_t tile_rank = 0;
    uint32_t literal_bytes = 0;

    for (uint32_t remaining = active_mask; remaining; remaining &= remaining - 1) {
        const uint16_t* tile_mag = chunk_mag + ctz32(remaining) * 256;
#ifdef __AVX2__
        __m256i acc = _mm256_setzero_si256();
        for (int j = 0; j < 16; ++j)
            acc = _mm256_or_si256(acc, load_unaligned<__m256i>(tile_mag + j * 16));
        auto merged = _mm_or_si128(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        merged = _mm_or_si128(merged, _mm_srli_si128(merged, 8));
        merged = _mm_or_si128(merged, _mm_srli_si128(merged, 4));
        merged = _mm_or_si128(merged, _mm_srli_si128(merged, 2));
        const uint32_t bit_width = bit_width32(_mm_extract_epi16(merged, 0));
#else
        uint32_t or_all = 0;
        for (int j = 0; j < 256; ++j) or_all |= tile_mag[j];
        const uint32_t bit_width = bit_width32(or_all);
#endif
        widths[tile_rank / 2] |= uint8_t((bit_width - 1) << (4 * (tile_rank % 2)));
        ++tile_rank;

        for (uint32_t bit = 0; bit < bit_width; ++bit, ++num_planes) {
            alignas(32) uint16_t plane[16];
#ifdef __AVX2__
            const auto shift = _mm_cvtsi32_si128(15 - bit);
            for (int j = 0; j < 16; ++j) {
                const auto shifted = _mm256_sll_epi16(load_unaligned<__m256i>(tile_mag + j * 16), shift);
                plane[j] = uint16_t(_pext_u32(_mm256_movemask_epi8(shifted), 0xaaaaaaaa));
            }
            const auto plane_vec = load_unaligned<__m256i>(plane);
            uint32_t byte_mask = ~_mm256_movemask_epi8(_mm256_cmpeq_epi8(plane_vec, _mm256_setzero_si256()));
#else
            uint32_t byte_mask = 0;
            uint32_t full_mask = 0;
            for (int j = 0; j < 32; ++j) {
                uint32_t val = 0;
                for (int k = 0; k < 8; ++k)
                    val |= uint32_t((tile_mag[8 * j + k] >> bit) & 1) << k;
                reinterpret_cast<uint8_t*>(plane)[j] = uint8_t(val);
                byte_mask |= uint32_t(val != 0) << j;
                full_mask |= uint32_t(val == 255) << j;
            }
#endif
            if (byte_mask) {
                const uint32_t nz_bytes = popcount32(byte_mask);
                const uint32_t low16 = byte_mask & 65535u;
                const uint32_t high16 = byte_mask >> 16;
#ifdef __AVX2__
                const bool mask_only = nz_bytes >= 5 && nz_bytes < 28 &&
                    uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(plane_vec, _mm256_set1_epi8(-1)))) == byte_mask;
#else
                const bool mask_only = nz_bytes >= 5 && nz_bytes < 28 && full_mask == byte_mask;
#endif
                const uint32_t tag = nz_bytes >= 28 ? 1u
                    : (mask_only || !low16 || !high16 || low16 == high16 || nz_bytes <= 2) ? 2u : 3u;
                tags[num_planes / 4] |= uint8_t(tag << (2 * (num_planes % 4)));

                if (tag == 1) {
                    std::memcpy(literals + literal_bytes, plane, 32);
                    literal_bytes += 32;
                } else if (mask_only) {
                    sides[num_short++] = 2;
                    store_unaligned<uint16_t>(descriptors + desc_bytes, uint16_t(1u << 15));
                    desc_bytes += 2;
                    store_unaligned<uint32_t>(literals + literal_bytes, byte_mask);
                    literal_bytes += 4;
                } else {
                    if (tag == 2) {
                        const uint32_t side = !high16 ? 0u : !low16 ? 1u : low16 == high16 ? 3u : 2u;
                        sides[num_short++] = uint8_t(side);
                        const uint32_t desc = side == 2 ? (ctz32(byte_mask) | ((bit_width32(byte_mask) - 1) << 8))
                                                        : (low16 | high16);
                        store_unaligned<uint16_t>(descriptors + desc_bytes, uint16_t(desc));
                        desc_bytes += 2;
                    } else {
                        store_unaligned<uint32_t>(descriptors + desc_bytes, byte_mask);
                        desc_bytes += 4;
                    }
                    while (byte_mask) {
                        literals[literal_bytes++] = reinterpret_cast<const uint8_t*>(plane)[ctz32(byte_mask)];
                        byte_mask &= byte_mask - 1;
                    }
                }
            }
        }
    }

    for (uint32_t i = 0; i < num_short; ++i, ++num_planes)
        tags[num_planes / 4] |= uint8_t(sides[i] << (2 * (num_planes % 4)));

    const uint32_t width_bytes = (tile_rank + 1) / 2;
    const uint32_t tag_bytes = (num_planes + 3) / 4;
    const uint32_t total_bytes = 4 + width_bytes + tag_bytes + desc_bytes + literal_bytes;
    if (total_bytes >= 16383) return total_bytes;

    store_unaligned<uint32_t>(dst, active_mask);
    std::memcpy(dst + 4, widths, width_bytes);
    std::memcpy(dst + 4 + width_bytes, tags, tag_bytes);
    std::memcpy(dst + 4 + width_bytes + tag_bytes, descriptors, desc_bytes);
    std::memcpy(dst + 4 + width_bytes + tag_bytes + desc_bytes, literals, literal_bytes);
    return total_bytes;
}

inline bool decode_bitplanes(const uint8_t* src, uint32_t bytes, uint32_t count,
                             uint16_t* chunk_mag, uint32_t* nonzero_masks) {
    if (bytes < 4) return false;
    const uint8_t* end = src + bytes;
    const uint32_t active_mask = load_unaligned<uint32_t>(src);
    const uint32_t num_active = popcount32(active_mask);
    if (!active_mask || (active_mask >> ((count - 1) / 256)) > 1 || bytes < 4 + (num_active + 1) / 2)
        return false;

    const uint8_t* widths = src + 4;
    uint32_t num_planes = 0;
    for (uint32_t i = 0; i < num_active; ++i)
        num_planes += 1 + ((widths[i / 2] >> (4 * (i % 2))) & 15);

    const uint8_t* tags = widths + (num_active + 1) / 2;
    if (uint32_t(end - tags) < (num_planes + 3) / 4) return false;

    uint32_t desc_bytes = 0;
    uint32_t num_short = 0;
    for (uint32_t i = 0; i < num_planes; ++i) {
        const uint32_t tag = (tags[i / 4] >> (2 * (i % 4))) & 3;
        if (tag >= 2) desc_bytes += 2 * (tag - 1);
        if (tag == 2) ++num_short;
    }
    if (uint32_t(end - tags) < (num_planes + num_short + 3) / 4 + desc_bytes) return false;

    const uint8_t* descriptors = tags + (num_planes + num_short + 3) / 4;
    const uint8_t* literals = descriptors + desc_bytes;
    uint32_t tile_rank = 0;
    uint32_t plane_idx = 0;
    uint32_t short_idx = num_planes;

#ifdef __AVX2__
    const __m256i bit_weights = _mm256_setr_epi16(
        1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, -32768);
#endif
    for (uint32_t remaining = active_mask; remaining; remaining &= remaining - 1, ++tile_rank) {
        const uint32_t tile = ctz32(remaining);
        const uint32_t bit_width = 1 + ((widths[tile_rank / 2] >> (4 * (tile_rank % 2))) & 15);
        alignas(32) uint16_t planes[16][16];
#ifdef __AVX2__
        __m256i nz_vec = _mm256_setzero_si256();
#else
        uint32_t nz_words[8] = {};
#endif
        for (uint32_t bit = 0; bit < bit_width; ++bit, ++plane_idx) {
            const uint32_t tag = (tags[plane_idx / 4] >> (2 * (plane_idx % 4))) & 3;
            if ((!tag && bit + 1 == bit_width) || (tag == 1 && end - literals < 32))
                return false;

            if (tag == 1) {
                std::memcpy(planes[bit], literals, 32);
                literals += 32;
            } else {
                std::memset(planes[bit], 0, 32);
                uint32_t byte_mask = 0;
                bool implicit_ones = false;
                if (tag == 2) {
                    const uint32_t side = (tags[short_idx / 4] >> (2 * (short_idx % 4))) & 3;
                    ++short_idx;
                    const uint32_t desc = load_unaligned<uint16_t>(descriptors);
                    if (side == 2 && desc == 0x8000u) {
                        if (end - literals < 4) return false;
                        const uint32_t mask_bits = load_unaligned<uint32_t>(literals);
                        if (!mask_bits) return false;
                        implicit_ones = true;
                        literals += 4;
#ifdef __AVX2__
                        for (int k = 0; k < 4; ++k) {
                            const uint64_t expanded = _pdep_u64(mask_bits >> (8 * k), 0x0101010101010101ULL);
                            store_unaligned(reinterpret_cast<uint8_t*>(planes[bit]) + k * 8, expanded * 255);
                        }
#else
                        for (int k = 0; k < 32; ++k)
                            reinterpret_cast<uint8_t*>(planes[bit])[k] = uint8_t(((mask_bits >> k) & 1) * 255);
#endif
                    } else {
                        if (side == 2 && (descriptors[0] >= 32 || descriptors[1] >= 32)) return false;
                        byte_mask = side == 0   ? desc
                                    : side == 1 ? (desc << 16)
                                    : side == 2 ? ((1u << descriptors[0]) | (1u << descriptors[1]))
                                                : (desc * 65537u);
                    }
                    descriptors += 2;
                } else if (tag == 3) {
                    byte_mask = load_unaligned<uint32_t>(descriptors);
                    descriptors += 4;
                }
                if (tag && !implicit_ones && (!byte_mask || uint32_t(end - literals) < popcount32(byte_mask)))
                    return false;
                while (byte_mask) {
                    reinterpret_cast<uint8_t*>(planes[bit])[ctz32(byte_mask)] = *literals++;
                    byte_mask &= byte_mask - 1;
                }
            }
#ifdef __AVX2__
            nz_vec = _mm256_or_si256(nz_vec, load_unaligned<__m256i>(planes[bit]));
#else
            for (int k = 0; k < 8; ++k)
                nz_words[k] |= load_unaligned<uint32_t>(reinterpret_cast<const uint8_t*>(planes[bit]) + k * 4);
#endif
        }
#ifdef __AVX2__
        store_unaligned(nonzero_masks + 8 * tile, nz_vec);
        for (int h = 0; h < 16; ++h) {
            __m256i acc = _mm256_setzero_si256();
            for (uint32_t bit = 0; bit < bit_width; ++bit) {
                const __m256i word_vec = _mm256_set1_epi16(planes[bit][h]);
                const __m256i ones = _mm256_cmpeq_epi16(_mm256_and_si256(word_vec, bit_weights), bit_weights);
                acc = _mm256_or_si256(acc, _mm256_and_si256(ones, _mm256_set1_epi16(short(1u << bit))));
            }
            store_unaligned(chunk_mag + tile * 256 + 16 * h, acc);
        }
#else
        std::memcpy(nonzero_masks + 8 * tile, nz_words, 32);
        for (int i = 0; i < 256; ++i) {
            uint16_t val = 0;
            for (unsigned bit = 0; bit < bit_width; ++bit)
                val |= uint16_t((planes[bit][i / 16] >> (i % 16)) & 1) << bit;
            chunk_mag[tile * 256 + i] = val;
        }
#endif
    }
    return literals == end;
}

static size_t encode_groups(const uint16_t* mag, const uint32_t* signs, uint32_t n, uint8_t* wzp_data) {
    const uint32_t num_groups = (n + 131071u) / 131072u;
    uint8_t* body = wzp_data + 4 * size_t(num_groups);
    uint8_t* cursor = body;
    alignas(32) uint8_t encoded_planes[16384];
    alignas(32) uint16_t padded_tail[8192];

    for (uint32_t g = 0; g < num_groups; ++g) {
        uint8_t* group_start = cursor;
        uint16_t chunk_mask = 0;
        uint8_t records[48];
        uint32_t num_active_chunks = 0;

        for (uint32_t c = 0; c < 16; ++c) {
            const uint32_t offset = (g * 16 + c) * 8192;
            if (offset >= n) break;
            const uint32_t chunk_count = std::min(8192u, n - offset);
            const uint16_t* chunk_mag = mag + offset;
            if (chunk_count < 8192) {
                std::memcpy(padded_tail, chunk_mag, 2 * chunk_count);
                std::memset(padded_tail + chunk_count, 0, 2 * (8192 - chunk_count));
                chunk_mag = padded_tail;
            }

            uint32_t nonzero_masks[256];
            const uint32_t active_mask = scan_active_tiles(chunk_mag, nonzero_masks);
            if (active_mask) {
                chunk_mask |= uint16_t(1u << c);
                uint32_t mag_bytes = encode_bitplanes(chunk_mag, active_mask, encoded_planes);
                const bool store_raw = mag_bytes >= 16383u || mag_bytes >= chunk_count * 2;
                if (store_raw) mag_bytes = chunk_count * 2;
                std::memcpy(cursor, store_raw ? static_cast<const void*>(chunk_mag)
                                              : static_cast<const void*>(encoded_planes), mag_bytes);
                cursor += mag_bytes;

                uint32_t pending_bits = 0;
                uint64_t sign_buffer = 0;
                uint8_t* sign_start = cursor;
                for (uint32_t tiles = active_mask; tiles; tiles &= tiles - 1) {
                    const uint32_t first_word = 8 * ctz32(tiles);
                    for (uint32_t w = first_word; w < first_word + 8; ++w) {
                        if (nonzero_masks[w]) {
#ifdef __AVX2__
                            sign_buffer |= uint64_t(_pext_u32(signs[offset / 32 + w], nonzero_masks[w])) << pending_bits;
#else
                            sign_buffer |= uint64_t(extract_bits(signs[offset / 32 + w], nonzero_masks[w])) << pending_bits;
#endif
                            pending_bits += popcount32(nonzero_masks[w]);
                            if (pending_bits >= 32) {
                                store_unaligned<uint32_t>(cursor, uint32_t(sign_buffer));
                                cursor += 4;
                                pending_bits -= 32;
                                sign_buffer >>= 32;
                            }
                        }
                    }
                }
                for (uint32_t bit = 0; bit < pending_bits; bit += 8)
                    *cursor++ = uint8_t(sign_buffer >> bit);

                const uint32_t code = (store_raw ? 16383u : mag_bytes) |
                                      (uint32_t((cursor - sign_start) & 1023) << 14);
                std::memcpy(records + 3 * num_active_chunks++, &code, 3);
            }
        }

        if (chunk_mask && size_t(group_start - body) >= UINT32_MAX)
            throw std::runtime_error("WZP offset overflow");
        store_unaligned<uint32_t>(wzp_data + 4 * g, chunk_mask ? uint32_t(group_start - body) : ~0u);
        if (chunk_mask) {
            const uint32_t header_bytes = 2 + num_active_chunks * 3;
            std::memmove(group_start + header_bytes, group_start, size_t(cursor - group_start));
            store_unaligned(group_start, chunk_mask);
            std::memcpy(group_start + 2, records, 3 * num_active_chunks);
            cursor += header_bytes;
        }
    }
    return size_t(cursor - wzp_data);
}

bool decode_groups(const uint8_t* wzp_data, uint32_t n, uint16_t* mag, uint32_t* signs) {
    int invalid = 0;
    const uint32_t num_groups = (n + 131071u) / 131072u;
    alignas(32) uint16_t padded_tail[8192];

#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(padded_tail) reduction(| : invalid)
#endif
    for (uint32_t g = 0; g < num_groups; ++g) {
        const uint32_t group_offset = load_unaligned<uint32_t>(wzp_data + 4 * g);
        const uint32_t group_base = g * 131072u;
        const uint32_t group_count = std::min(n - group_base, 131072u);
        std::memset(mag + group_base, 0, group_count * sizeof(uint16_t));
        std::memset(signs + group_base / 32, 0, sizeof(uint32_t) * ((group_count + 31) / 32));

        if (group_offset != ~0u) {
            const uint8_t* records = wzp_data + 4 * size_t(num_groups) + group_offset + 2;
            uint32_t chunk_mask = load_unaligned<uint16_t>(records - 2);
            const uint8_t* cursor = records + 3 * popcount32(chunk_mask);

            for (; chunk_mask; chunk_mask &= chunk_mask - 1, records += 3) {
                const uint32_t code = load_unaligned<uint32_t>(records) & 0xffffffu;
                const uint32_t chunk_base = group_base + 8192u * ctz32(chunk_mask);
                const uint32_t chunk_count = std::min(n - chunk_base, 8192u);
                uint32_t mag_bytes = code & 16383u;
                uint32_t sign_bytes = code >> 14;
                if (!sign_bytes) sign_bytes = 1024u;

                uint32_t nonzero_masks[256] = {};
                uint16_t* dst_mag = mag + chunk_base;
                if (chunk_count < 8192) {
                    dst_mag = padded_tail;
                    std::memset(dst_mag, 0, sizeof(padded_tail));
                }

                if (mag_bytes == 16383u) {
                    mag_bytes = chunk_count * 2;
                    std::memcpy(dst_mag, cursor, mag_bytes);
                    scan_active_tiles(dst_mag, nonzero_masks);
                } else if (!decode_bitplanes(cursor, mag_bytes, chunk_count, dst_mag, nonzero_masks)) {
                    invalid = 1;
                    break;
                }

                if (chunk_count < 8192) {
                    const uint32_t rem = chunk_count % 32;
                    if (rem && (nonzero_masks[chunk_count / 32] >> rem)) invalid = 1;
                    for (uint32_t i = (chunk_count + 31) / 32; i < 256; ++i)
                        if (nonzero_masks[i]) invalid = 1;
                    std::memcpy(mag + chunk_base, dst_mag, chunk_count * sizeof(uint16_t));
                }

                cursor += mag_bytes;
                const uint8_t* sign_cursor = cursor;
                cursor += sign_bytes;
                uint32_t avail_bits = 0;
                uint64_t sign_buffer = 0;

                for (uint32_t w = 0; w < (chunk_count + 31) / 32; ++w) {
                    if (nonzero_masks[w]) {
                        const uint32_t needed = popcount32(nonzero_masks[w]);
                        if (needed > avail_bits) {
                            const uint32_t read_bytes = std::min(4u, uint32_t(cursor - sign_cursor));
                            uint32_t next_word = 0;
                            if (read_bytes == 4)
                                next_word = load_unaligned<uint32_t>(sign_cursor);
                            else
                                std::memcpy(&next_word, sign_cursor, read_bytes);
                            sign_buffer |= uint64_t(next_word) << avail_bits;
                            avail_bits += 8 * read_bytes;
                            sign_cursor += read_bytes;
                            if (avail_bits < needed) {
                                invalid = 1;
                                break;
                            }
                        }
#ifdef __AVX2__
                        signs[chunk_base / 32 + w] = _pdep_u32(uint32_t(sign_buffer), nonzero_masks[w]);
#else
                        signs[chunk_base / 32 + w] = deposit_bits(uint32_t(sign_buffer), nonzero_masks[w]);
#endif
                        sign_buffer >>= needed;
                        avail_bits -= needed;
                    }
                }
                if (sign_cursor != cursor || avail_bits >= 8 || sign_buffer != 0) invalid = 1;
            }
        }
    }
    return !invalid;
}

constexpr size_t group_stride = 131072 * 2 + 16384 + 64;

} // namespace

size_t wzp_max_bytes(uint32_t n) {
    if (n > UINT32_MAX / 2) throw std::runtime_error("WZP element count overflow");
    return WALTZ::lossless::wzp_maxsize(n);
}

uint64_t wzp_work_bytes(uint32_t n) {
    const uint64_t num_groups = (uint64_t(n) + 131071) / 131072;
    if (omp_get_max_threads() == 1 || num_groups < 2) return wzp_max_bytes(n);
    return num_groups * (group_stride + sizeof(uint32_t));
}

size_t wzp_encode(const uint16_t* mag, const uint32_t* signs, uint32_t n,
                  uint8_t* wzp_data, size_t capacity, uint8_t* wzp_work) {
    if (!n) return 0;
    if (!mag || !signs || !wzp_data || !capacity) throw std::runtime_error("invalid WZP buffers");
    const size_t limit = wzp_max_bytes(n);
    const uint32_t num_groups = uint32_t((size_t(n) + 131071) / 131072);
    if (omp_get_max_threads() == 1 || num_groups < 2) {
        uint8_t* dst = capacity < limit ? wzp_work : wzp_data;
        const size_t wzp_bytes = encode_groups(mag, signs, n, dst);
        if (wzp_bytes > capacity || wzp_bytes > UINT32_MAX) throw std::runtime_error("insufficient WZP capacity");
        if (dst != wzp_data) std::memcpy(wzp_data, dst, wzp_bytes);
        return wzp_bytes;
    }

    if (capacity < 4 * size_t(num_groups)) throw std::runtime_error("insufficient WZP capacity");
    auto* sizes = reinterpret_cast<uint32_t*>(wzp_work + size_t(num_groups) * group_stride);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t g = 0; g < num_groups; ++g) {
        const uint32_t group_base = g * 131072u;
        sizes[g] = uint32_t(encode_groups(
            mag + group_base, signs + group_base / 32,
            std::min(n - group_base, 131072u), wzp_work + group_stride * g) - 4);
    }

    uint64_t payload_bytes = 0;
    for (uint32_t g = 0; g < num_groups; ++g) {
        store_unaligned<uint32_t>(wzp_data + 4 * g, sizes[g] ? uint32_t(payload_bytes) : ~0u);
        payload_bytes += sizes[g];
        if (payload_bytes > std::min<size_t>(capacity, UINT32_MAX) - 4 * size_t(num_groups))
            throw std::runtime_error("insufficient WZP capacity");
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t g = 0; g < num_groups; ++g) {
        if (sizes[g]) {
            const uint32_t offset = load_unaligned<uint32_t>(wzp_data + 4 * g);
            std::memcpy(wzp_data + 4 * size_t(num_groups) + offset, wzp_work + group_stride * g + 4, sizes[g]);
        }
    }
    return 4 * size_t(num_groups) + payload_bytes;
}

void wzp_decode(const uint8_t* wzp_data, size_t wzp_bytes, uint32_t n, uint16_t* mag, uint32_t* signs) {
    if (!n && !wzp_bytes) return;
    if (!n || !wzp_data || !mag || !signs || wzp_bytes > wzp_max_bytes(n) ||
        !WALTZ::planes::valid_directory(wzp_data, wzp_bytes, n))
        throw std::runtime_error("invalid sparse bitplane stream");
    if (!decode_groups(wzp_data, n, mag, signs))
        throw std::runtime_error("invalid sparse bitplane payload");
}

} // namespace waltz_cpu_detail
