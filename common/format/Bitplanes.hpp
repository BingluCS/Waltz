#pragma once

#include "api.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

// Host-side parser for CPU decoding and archive validation.
namespace WALTZ::planes {

template <typename T>
inline T read(const uint8_t* src) {
    T value;
    std::memcpy(&value, src, sizeof(value));
    return value;
}

inline bool count_signs(const uint8_t* src, size_t bytes, uint32_t count, unsigned& signs) {
    if (bytes < 4) return false;
    uint32_t active_mask = read<uint32_t>(src);
    const unsigned num_active = __builtin_popcount(active_mask);
    if (!num_active || (active_mask >> ((count - 1) / 256)) > 1 || bytes < 4 + (num_active + 1) / 2)
        return false;

    const uint8_t* widths = src + 4;
    const uint8_t* tags = widths + (num_active + 1) / 2;
    const uint8_t* end = src + bytes;

    unsigned num_planes = 0;
    for (unsigned i = 0; i < num_active; ++i)
        num_planes += 1u + ((widths[i / 2] >> (4 * (i % 2))) & 15u);
    if (size_t(end - tags) < (num_planes + 3) / 4) return false;

    unsigned desc_bytes = 0;
    unsigned num_short = 0;
    for (unsigned i = 0; i < num_planes; ++i) {
        const unsigned tag = (tags[i / 4] >> (2 * (i % 4))) & 3u;
        if (tag >= 2) desc_bytes += 2 * (tag - 1);
        if (tag == 2) ++num_short;
    }
    if (size_t(end - tags) < (num_planes + num_short + 3) / 4 + desc_bytes) return false;

    const uint8_t* descriptors = tags + (num_planes + num_short + 3) / 4;
    const uint8_t* literals = descriptors + desc_bytes;
    unsigned tile_rank = 0;
    unsigned plane_index = 0;
    unsigned short_index = num_planes;

    while (active_mask) {
        const unsigned tile = __builtin_ctz(active_mask);
        active_mask &= active_mask - 1;
        const unsigned bit_width = 1u + ((widths[tile_rank / 2] >> (4 * (tile_rank % 2))) & 15u);
        ++tile_rank;

        uint8_t nonzero[32] = {};
        for (unsigned bit = 0; bit < bit_width; ++bit) {
            const unsigned tag = (tags[plane_index / 4] >> (2 * (plane_index % 4))) & 3u;
            ++plane_index;
            if (tag == 0) {
                if (bit + 1 == bit_width) return false;
            } else if (tag == 1) {
                if (end - literals < 32) return false;
                for (int i = 0; i < 32; ++i) nonzero[i] |= literals[i];
                literals += 32;
            } else {
                uint32_t byte_mask = 0;
                bool fill_ones = false;
                if (tag == 3) {
                    byte_mask = read<uint32_t>(descriptors);
                    descriptors += 4;
                } else {
                    const uint32_t desc = read<uint16_t>(descriptors);
                    const unsigned side = (tags[short_index / 4] >> (2 * (short_index % 4))) & 3u;
                    ++short_index;
                    if (side == 0) {
                        byte_mask = desc;
                    } else if (side == 1) {
                        byte_mask = desc << 16;
                    } else if (side == 3) {
                        byte_mask = desc * 65537u;
                    } else if (desc == 0x8000u) {
                        if (end - literals < 4) return false;
                        byte_mask = read<uint32_t>(literals);
                        literals += 4;
                        fill_ones = true;
                    } else {
                        if (descriptors[0] >= 32 || descriptors[1] >= 32) return false;
                        byte_mask = (1u << descriptors[0]) | (1u << descriptors[1]);
                    }
                    descriptors += 2;
                }
                if (!byte_mask || (!fill_ones && end - literals < __builtin_popcount(byte_mask)))
                    return false;
                while (byte_mask) {
                    nonzero[__builtin_ctz(byte_mask)] |= fill_ones ? 255u : *literals++;
                    byte_mask &= byte_mask - 1;
                }
            }
        }

        const unsigned remaining = count - tile * 256;
        if (remaining < 256) {
            const unsigned tail = remaining / 8;
            if (nonzero[tail] >> (remaining % 8)) return false;
            for (unsigned i = tail + 1; i < sizeof(nonzero); ++i)
                if (nonzero[i]) return false;
        }
        for (unsigned i = 0; i < sizeof(nonzero); i += sizeof(uint64_t))
            signs += __builtin_popcountll(read<uint64_t>(nonzero + i));
    }
    return literals == end;
}

template <bool CheckPayload>
inline bool check(const uint8_t* wzp_data, size_t wzp_bytes, uint32_t n) {
    if (!n) return wzp_bytes == 0;
    if (!wzp_data || n > UINT32_MAX / 2 || wzp_bytes > UINT32_MAX) return false;
    const uint32_t num_groups = (n + 131071u) / 131072u;
    if (wzp_bytes < size_t(num_groups) * 4) return false;

    const uint8_t* body = wzp_data + size_t(num_groups) * 4;
    const uint8_t* cursor = body;
    const uint8_t* end = wzp_data + wzp_bytes;

    AlignedBuffer sorted;
    uint32_t* order = nullptr;
    uint32_t last_offset = 0;
    for (uint32_t g = 0; g < num_groups; ++g) {
        const uint32_t offset = read<uint32_t>(wzp_data + 4 * g);
        if (offset != UINT32_MAX) {
            if (offset < last_offset) {
                order = sorted.get<uint32_t>(num_groups);
                for (uint32_t i = 0; i < num_groups; ++i) order[i] = i;
                std::sort(order, order + num_groups, [&](uint32_t a, uint32_t b) {
                    return read<uint32_t>(wzp_data + 4 * a) < read<uint32_t>(wzp_data + 4 * b);
                });
                break;
            }
            last_offset = offset;
        }
    }

    for (uint32_t i = 0; i < num_groups; ++i) {
        const uint32_t g = order ? order[i] : i;
        const uint32_t offset = read<uint32_t>(wzp_data + g * 4);
        if (offset != UINT32_MAX) {
            if (offset != size_t(cursor - body) || end - cursor < 2) return false;
            uint32_t chunk_mask = read<uint16_t>(cursor);
            cursor += 2;
            const int record_bytes = 3 * __builtin_popcount(chunk_mask);
            if (!chunk_mask || end - cursor < record_bytes) return false;
            const uint8_t* records = cursor;
            cursor += record_bytes;

            while (chunk_mask) {
                const uint32_t chunk_base = (16 * g + __builtin_ctz(chunk_mask)) * 8192;
                chunk_mask &= chunk_mask - 1;
                if (chunk_base >= n) return false;
                const uint32_t chunk_count = std::min(8192u, n - chunk_base);
                const uint32_t code = read<uint16_t>(records) | (uint32_t(records[2]) << 16);
                records += 3;

                uint32_t mag_bytes = code & 16383u;
                uint32_t sign_bytes = code >> 14;
                if (!sign_bytes) sign_bytes = 1024;
                const bool is_raw = mag_bytes == 16383u;
                if (is_raw)
                    mag_bytes = chunk_count * 2;
                else if (!mag_bytes || mag_bytes >= chunk_count * 2)
                    return false;
                if (size_t(end - cursor) < mag_bytes + sign_bytes) return false;

                if constexpr (CheckPayload) {
                    unsigned nnz = 0;
                    if (is_raw) {
                        for (uint32_t k = 0; k < chunk_count; ++k)
                            nnz += read<uint16_t>(cursor + 2 * k) != 0;
                    } else if (!count_signs(cursor, mag_bytes, chunk_count, nnz)) {
                        return false;
                    }
                    cursor += mag_bytes + sign_bytes;
                    if (!nnz || (nnz + 7) / 8 != sign_bytes || ((nnz % 8) && cursor[-1] >> (nnz % 8)))
                        return false;
                } else {
                    cursor += mag_bytes + sign_bytes;
                }
            }
        }
    }
    return cursor == end;
}

inline bool valid(const uint8_t* wzp_data, size_t wzp_bytes, uint32_t n) {
    return check<true>(wzp_data, wzp_bytes, n);
}

inline bool valid_directory(const uint8_t* wzp_data, size_t wzp_bytes, uint32_t n) {
    return check<false>(wzp_data, wzp_bytes, n);
}

} // namespace WALTZ::planes
