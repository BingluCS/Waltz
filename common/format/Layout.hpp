#pragma once

#include "Config.h"
#include "Blob.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>

// All three transforms use the same rounded constants, including the reciprocal.
namespace CDF97 {
template<class T> inline constexpr T alpha = T(-1.586134342059924);
template<class T> inline constexpr T beta = T(-0.052980118572961);
template<class T> inline constexpr T gamma = T(0.882911075530934);
template<class T> inline constexpr T delta = T(0.443506852043971);
template<class T> inline constexpr T scale = T(1.1496043988602418);
template<class T> inline constexpr T inv_scale = T(1) / scale<T>;
} // namespace CDF97

namespace WALTZ {

// Each level keeps the low-pass half, rounded up for an odd axis.
inline uint8_t wavelet_levels(uint32_t length) {
    uint8_t levels = 0;
    while (length > 8 && levels < 5) {
        length = length / 2 + length % 2;
        ++levels;
    }
    return levels;
}

// Depth of a 16 x 16 Morton block in the coefficient array.
inline uint32_t morton_depth(const WaltzConfig& c, bool dyadic, uint8_t levels_z) {
    if (dyadic) {
        const uint32_t depth = ((c.dimz - 1) >> levels_z) + 1;
        return std::min(depth, 16u);
    }
    if (c.dimz < 4) return c.dimz;

    // Plane uses four slices when at least 1/32 of XY blocks are clipped.
    const uint64_t blocks = ((uint64_t(c.dimx) + 15) / 16) * ((uint64_t(c.dimy) + 15) / 16);
    const uint64_t full = uint64_t(c.dimx / 16) * (c.dimy / 16);
    return (blocks - full) * 32 >= blocks ? 4u : 2u;
}

// A clipped block has at most 16 x 16 x 16 entries. Low halves round up.
// Count the octants preceding each child in X-fastest order.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline uint16_t morton_rank(uint32_t x, uint32_t y, uint32_t z, uint32_t nx, uint32_t ny, uint32_t nz) {
    uint32_t rank = 0;
    while (nx > 1 || ny > 1 || nz > 1) {
        uint32_t sx[2] = {nx - nx / 2, nx / 2}, sy[2] = {ny - ny / 2, ny / 2}, sz[2] = {nz - nz / 2, nz / 2};
        unsigned cx = x >= sx[0], cy = y >= sy[0], cz = z >= sz[0];
        if (cz) rank += sz[0] * nx * ny;
        if (cy) rank += sz[cz] * sy[0] * nx;
        if (cx) rank += sz[cz] * sy[cy] * sx[0];
        if (cx) x -= sx[0];
        if (cy) y -= sy[0];
        if (cz) z -= sz[0];
        nx = sx[cx];
        ny = sy[cy];
        nz = sz[cz];
    }
    return uint16_t(rank);
}

namespace lossless {
// LE32 group offset, LE16 mask, LE24 chunk records, raw magnitudes and signs.
inline size_t wzp_maxsize(uint32_t n) {
    const size_t chunks = (size_t(n) + 8191) / 8192;
    const size_t groups = (chunks + 15) / 16;
    return groups * 6 + chunks * 3 + size_t(n) * sizeof(uint16_t) + (size_t(n) + 7) / 8;
}
} // namespace lossless

// One native repair and one quantization outlier per sample at most.
inline size_t archive_size_limit(uint32_t n, waltz_type type) {
    const uint64_t indices = uint64_t(n) * sizeof(uint32_t);
    const uint64_t repairs = align_bytes(indices + uint64_t(n) * unsigned(type));
    const uint64_t bytes = BlobSize + align_bytes(lossless::wzp_maxsize(n)) + repairs + 2 * indices;
    if (bytes > SIZE_MAX) throw std::overflow_error("Waltz archive exceeds address space");
    return size_t(bytes);
}

} // namespace WALTZ
