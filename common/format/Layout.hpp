#pragma once

#include "Config.h"
#include "Blob.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace CDF97 {
template <class T> inline constexpr T alpha = T(-1.586134342059924);
template <class T> inline constexpr T beta = T(-0.052980118572961);
template <class T> inline constexpr T gamma = T(0.882911075530934);
template <class T> inline constexpr T delta = T(0.443506852043971);
template <class T> inline constexpr T scale = T(1.1496043988602418);
template <class T> inline constexpr T inv_scale = T(1) / scale<T>;
} // namespace CDF97

namespace WALTZ {

inline uint8_t wavelet_levels(uint32_t length) {
    uint8_t levels = 0;
    while (length > 8 && levels < 5) {
        length = (length + 1) / 2;
        ++levels;
    }
    return levels;
}

// Z depth of a 16 x 16 Morton block in the quantized coefficient array.
inline uint32_t morton_depth(const WaltzConfig& config, bool dyadic, uint8_t lz) {
    if (dyadic) {
        const uint32_t depth = ((config.dimz - 1) >> lz) + 1;
        return std::min(depth, 16u);
    }
    if (config.dimz < 4) return config.dimz;

    const uint64_t total_blocks = ((uint64_t(config.dimx) + 15) / 16) * ((uint64_t(config.dimy) + 15) / 16);
    const uint64_t full_blocks = uint64_t(config.dimx / 16) * (config.dimy / 16);
    return (total_blocks - full_blocks) * 32 >= total_blocks ? 4u : 2u;
}

// Recursive Z-order rank inside a (possibly clipped) Morton block of size nx x ny x nz.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline uint16_t morton_rank(uint32_t x, uint32_t y, uint32_t z, uint32_t nx, uint32_t ny, uint32_t nz) {
    uint32_t rank = 0;
    while (nx > 1 || ny > 1 || nz > 1) {
        const uint32_t split_x[2] = {nx - nx / 2, nx / 2};
        const uint32_t split_y[2] = {ny - ny / 2, ny / 2};
        const uint32_t split_z[2] = {nz - nz / 2, nz / 2};
        const unsigned high_x = x >= split_x[0];
        const unsigned high_y = y >= split_y[0];
        const unsigned high_z = z >= split_z[0];

        if (high_z) rank += split_z[0] * nx * ny;
        if (high_y) rank += split_z[high_z] * split_y[0] * nx;
        if (high_x) rank += split_z[high_z] * split_y[high_y] * split_x[0];

        if (high_x) x -= split_x[0];
        if (high_y) y -= split_y[0];
        if (high_z) z -= split_z[0];
        nx = split_x[high_x];
        ny = split_y[high_y];
        nz = split_z[high_z];
    }
    return uint16_t(rank);
}

namespace lossless {
inline size_t wzp_maxsize(uint32_t n) {
    const size_t chunks = (size_t(n) + 8191) / 8192;
    const size_t groups = (chunks + 15) / 16;
    return groups * 6 + chunks * 3 + size_t(n) * sizeof(uint16_t) + (size_t(n) + 7) / 8;
}
} // namespace lossless

inline size_t archive_size_limit(uint32_t n, waltz_type type) {
    const uint64_t indices = uint64_t(n) * sizeof(uint32_t);
    const uint64_t repairs = align_bytes(indices + uint64_t(n) * unsigned(type));
    const uint64_t bytes = BlobSize + align_bytes(lossless::wzp_maxsize(n)) + repairs + 2 * indices;
    if (bytes > SIZE_MAX) throw std::overflow_error("Waltz archive exceeds address space");
    return size_t(bytes);
}

} // namespace WALTZ
