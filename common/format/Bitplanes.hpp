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

inline bool clip_tile(const uint8_t* data, size_t available, unsigned count, uint32_t record, size_t& bytes) {
    if (record & 0x800000u) {
        bytes = (17u * count + 7) / 8;
        return bytes <= available && (!(count & 7) || !(data[bytes - 1] >> (count & 7)));
    }
    const unsigned limit = static_cast<unsigned>(std::min<size_t>(available, 8704)) * 8;
    unsigned cursor = 0;
    auto take = [&](unsigned& position, unsigned length) {
        if (position + length > limit) {
            position = limit + 1;
            return 0u;
        }
        unsigned value = 0;
        for (unsigned bit = 0; bit < length; ++bit, ++position) {
            value |= unsigned((data[position / 8] >> (position % 8)) & 1) << bit;
        }
        return value;
    };
    uint8_t levels[2][512]{};
    unsigned level = 0;
    levels[0][0] = take(cursor, 5);
    if (!levels[0][0] || levels[0][0] > 16) return false;
    for (unsigned parents = 1; parents < 512; parents *= 8, level ^= 1) {
        unsigned side = cursor;
        for (unsigned index = 0; index < parents; ++index) {
            const unsigned top = levels[level][index];
            side += !top ? 0 : top == 1 ? 8 : top == 2 ? 13 : 16;
        }
        const unsigned end_labels = side;
        if (side > limit) return false;
        for (unsigned index = 0; index < parents; ++index) {
            const unsigned top = levels[level][index];
            unsigned tag = 0;
            if (top == 1) {
                tag = take(cursor, 8);
            } else if (top == 2) {
                tag = take(cursor, 13);
                if (tag >= 6561) return false;
            } else if (top) {
                tag = take(cursor, 16);
            }
            unsigned largest = 0;
            for (unsigned child = 0; child < 8; ++child) {
                const unsigned pos = index * 8 + child;
                unsigned width = 0;
                if (top == 1) width = (tag >> child) & 1;
                else if (top == 2) {
                    width = tag % 3;
                    tag /= 3;
                } else if (top >= 3) {
                    const unsigned delta = (tag >> (2 * child)) & 3;
                    width = top - delta;
                    if (delta == 3 && top > 3) {
                        width = take(side, 32 - __builtin_clz(top - 3));
                        if (width > top - 3) return false;
                    }
                }
                largest = std::max(largest, width);
                levels[level ^ 1][pos] = width;
            }
            if (largest != top) return false;
        }
        if (cursor != end_labels || side > limit) return false;
        cursor = side;
    }

    // One flag per active leaf, then three bits per singleton, then whole plane bytes.
    const auto* widths = levels[level];
    unsigned flags = cursor;
    unsigned singles = 0;
    for (unsigned leaf = 0; leaf < 512; ++leaf) {
        if (!widths[leaf]) continue;
        if (leaf * 8 >= count) return false;
        singles += take(cursor, 1);
    }
    unsigned coordinates = cursor;
    cursor += 3 * singles;
    if (cursor > limit || ((cursor & 7) && (data[cursor / 8] >> (cursor & 7)))) return false;
    cursor = (cursor + 7) & ~7u;

    unsigned signs = 0;
    for (unsigned leaf = 0; leaf < (count + 7) / 8; ++leaf) {
        if (!widths[leaf]) continue;
        const bool single = take(flags, 1);
        const unsigned planes = widths[leaf] - single;
        if (cursor + planes * 8 > limit) return false;
        const auto* payload = data + cursor / 8;
        if (!single && __builtin_popcount(payload[planes - 1]) < 2) return false;
        unsigned active = single ? 1u << take(coordinates, 3) : 0;
        for (unsigned plane = 0; plane < planes; ++plane) active |= payload[plane];
        const unsigned remaining = count - 8 * leaf;
        if (remaining < 8 && (active >> remaining)) return false;
        signs += __builtin_popcount(active);
        cursor += planes * 8;
    }
    cursor += signs;
    if (cursor > limit) return false;
    bytes = (cursor + 7) / 8;
    if (bytes > available || ((cursor & 7) && (data[cursor / 8] >> (cursor & 7)))) return false;
    return bytes < (17u * count + 7) / 8;
}
inline bool valid(const uint8_t* data, size_t length, uint32_t count) {
    constexpr unsigned group_size = 32 * 4096;
    const unsigned groups = count / group_size + (count % group_size != 0);
    size_t cursor = 4ull * groups;
    if (length < cursor) return false;
    for (unsigned group = 0; group < groups; ++group) {
        const unsigned entry = read<uint32_t>(data + 4 * group);
        if (entry == UINT32_MAX) continue;
        if (entry != cursor || length - cursor < 4) return false;
        const uint32_t mask = read<uint32_t>(data + cursor);
        if (!mask) return false;
        const uint8_t* directory = data + cursor + 4;
        cursor += 4 + 3 * __builtin_popcount(mask);
        if (cursor > length) return false;
        const size_t start = cursor;
        for (unsigned tile = 0; tile < 32; ++tile) {
            if (!((mask >> tile) & 1)) continue;
            const unsigned position = group * group_size + tile * 4096;
            const uint32_t record = directory[0] | (directory[1] << 8) | (directory[2] << 16);
            if (position >= count || (record & 0x7fffffu) != cursor - start) return false;
            size_t bytes = 0;
            if (!clip_tile(data + cursor, length - cursor, std::min(4096u, count - position), record, bytes))
                return false;
            cursor += bytes;
            directory += 3;
        }
    }
    return cursor == length;
}

inline bool valid_directory(const uint8_t* wzp_data, size_t wzp_bytes, uint32_t n) {
    return valid(wzp_data, wzp_bytes, n);
}

} // namespace WALTZ::planes
