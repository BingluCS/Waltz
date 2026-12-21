#pragma once

#include <cstddef>
#include <cstdint>

namespace WALTZ {

// The archive stores the transform schedule and Morton brick depth. Both
// encoders and readers derive the expected values from the same shape.
struct TransformLayout {
    uint8_t levels_xy, levels_z;
    bool dyadic;
    uint32_t block_z;
};

inline TransformLayout transform_layout(uint32_t nx, uint32_t ny, uint32_t nz) {
    const auto levels = [](uint32_t n) {
        uint8_t count = 0;
        while (n > 8 && count < 5) {
            n = n / 2 + n % 2;
            ++count;
        }
        return count;
    };
    const auto xy = levels(nx < ny ? nx : ny);
    const auto z = levels(nz);
    if (xy == z) {
        const uint32_t depth = ((nz - 1) >> z) + 1;
        return {xy, z, true, depth > 16 ? 16u : depth};
    }
    if (nz < 4) return {xy, z, false, nz};
    const uint64_t blocks = ((uint64_t(nx) + 15) / 16) * ((uint64_t(ny) + 15) / 16);
    const uint64_t full = uint64_t(nx / 16) * (ny / 16);
    return {xy, z, false, (blocks - full) * 32 >= blocks ? 4u : 2u};
}

// A clipped brick has at most 16 x 16 x 16 entries. Low halves round up.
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

} // namespace WALTZ
