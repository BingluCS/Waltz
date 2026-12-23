#pragma once
#include "api.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

// Host-side parser for CPU decoding and explicit archive validation.
namespace WALTZ::planes {
template <typename T> inline T read(const uint8_t *p) {
    T v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
inline bool count_signs(const uint8_t *p, size_t bytes, uint32_t count, unsigned &signs) {
    if (bytes < 4) return false;
    auto active = read<uint32_t>(p);
    unsigned na = __builtin_popcount(active);
    if (!na || (active >> ((count - 1) / 256)) > 1 || bytes < 4 + (na + 1) / 2) return false;
    auto widths = p + 4, tags = widths + (na + 1) / 2, end = p + bytes;
    auto width = [&](unsigned i) { return 1u + ((widths[i / 2] >> (4 * (i % 2))) & 15); };
    unsigned np = 0, nd = 0, ns = 0;
    for (unsigned i = 0; i < na; ++i) np += width(i);
    if (size_t(end - tags) < (np + 3) / 4) return false;
    auto tag = [&](unsigned i) { return (tags[i / 4] >> (2 * (i % 4))) & 3; };
    for (unsigned i = 0; i < np; i++) {
        auto t = tag(i);
        if (t >= 2) nd += 2 * (t - 1);
        ns += t == 2;
    }
    if (size_t(end - tags) < (np + ns + 3) / 4 + nd) return false;
    auto desc = tags + (np + ns + 3) / 4, lit = desc + nd;
    unsigned r = 0, j = 0, si = np;
    for (; active; active &= active - 1, ++r) {
        unsigned tile = __builtin_ctz(active);
        uint8_t nz[32] = {};
        for (unsigned b = 0; b < width(r); ++b) {
            auto t = tag(j++);
            if (!t) {
                if (b + 1 == width(r)) return false;
                continue;
            }
            if (t == 1) {
                if (end - lit < 32) return false;
                for (int i = 0; i < 32; i++) nz[i] |= lit[i];
                lit += 32;
                continue;
            }
            uint32_t mask;
            bool ones = false;
            if (t == 3) {
                mask = read<uint32_t>(desc);
                desc += 4;
            } else {
                uint32_t d = read<uint16_t>(desc);
                switch (tag(si++)) {
                case 0:
                    mask = d;
                    break;
                case 1:
                    mask = d << 16;
                    break;
                case 3:
                    mask = d * 65537u;
                    break;
                default:
                    if (d == 0x8000) {
                        if (end - lit < 4) return false;
                        mask = read<uint32_t>(lit);
                        lit += 4;
                        ones = true;
                    } else {
                        if (desc[0] >= 32 || desc[1] >= 32) return false;
                        mask = (1u << desc[0]) | (1u << desc[1]);
                    }
                }
                desc += 2;
            }
            if (!mask || (!ones && end - lit < __builtin_popcount(mask))) return false;
            for (; mask; mask &= mask - 1) nz[__builtin_ctz(mask)] |= ones ? 255 : *lit++;
        }
        // Only the last, partial tile can have bits outside the field.
        const unsigned remaining = count - tile * 256;
        if (remaining < 256) {
            const unsigned tail = remaining / 8;
            if (nz[tail] >> (remaining % 8)) return false;
            for (unsigned i = tail + 1; i < sizeof(nz); ++i)
                if (nz[i]) return false;
        }
        for (unsigned i = 0; i < sizeof(nz); i += sizeof(uint64_t))
            signs += __builtin_popcountll(read<uint64_t>(nz + i));
    }
    return lit == end;
}

// CPU decode checks literals and signs during expansion. The standalone
// host validator checks them here.
template <bool CheckPayload>
inline bool check(const uint8_t *in, size_t bytes, uint32_t n) {
    if (!n) return bytes == 0;
    if (!in || n > UINT32_MAX / 2 || bytes > UINT32_MAX) return false;
    const auto groups = (n + 131071u) / 131072u;
    if (bytes < groups * 4) return false;
    auto body = in + groups * 4, p = body, end = in + bytes;
    // Offsets may appear in arbitrary order. Check disjoint, gap-free
    // ownership in physical order without allocating for ordered archives.
    AlignedBuffer sorted;
    unsigned* order = nullptr;
    unsigned last = 0;
    for (unsigned g = 0; g < groups; g++) {
        auto off = read<uint32_t>(in + 4 * g);
        if (off == UINT32_MAX) continue;
        if (off < last) {
            order = sorted.get<unsigned>(groups);
            for (unsigned i = 0; i < groups; ++i) order[i] = i;
            std::sort(order, order + groups, [&](unsigned a, unsigned b) {
                return read<uint32_t>(in + 4 * a) < read<uint32_t>(in + 4 * b);
            });
            break;
        }
        last = off;
    }
    for (unsigned i = 0; i < groups; i++) {
        unsigned g = order ? order[i] : i;
        auto off = read<uint32_t>(in + g * 4);
        if (off == UINT32_MAX) continue;
        if (off != size_t(p - body) || end - p < 2) return false;
        unsigned occ = read<uint16_t>(p);
        p += 2;
        int dir = 3 * __builtin_popcount(occ);
        if (!occ || end - p < dir) return false;
        auto rec = p;
        p += dir;
        for (; occ; occ &= occ - 1, rec += 3) {
            const unsigned base = (16 * g + __builtin_ctz(occ)) * 8192;
            if (base >= n) return false;
            unsigned count = std::min(8192u, n - base);
            unsigned code = read<uint16_t>(rec) | (unsigned(rec[2]) << 16);
            unsigned length = code & 16383, sign = code >> 14;
            if (!sign) sign = 1024;
            bool raw = length == 16383;
            if (raw)
                length = count * 2;
            else if (!length || length >= count * 2)
                return false;
            if (size_t(end - p) < length + sign) return false;
            if constexpr (!CheckPayload) {
                p += length + sign;
                continue;
            }
            unsigned nnz = 0;
            if (raw) {
                for (unsigned i = 0; i < count; i++) nnz += read<uint16_t>(p + 2 * i) != 0;
            } else if (!count_signs(p, length, count, nnz))
                return false;
            p += length + sign;
            if (!nnz || (nnz + 7) / 8 != sign || ((nnz % 8) && p[-1] >> (nnz % 8))) return false;
        }
    }
    return p == end;
}

inline bool valid(const uint8_t *in, size_t bytes, uint32_t n) { return check<true>(in, bytes, n); }
inline bool valid_directory(const uint8_t *in, size_t bytes, uint32_t n) { return check<false>(in, bytes, n); }
}
