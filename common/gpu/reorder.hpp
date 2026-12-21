#pragma once

#include "gpu_compat.cuh"
#include "format/Layout.hpp"

namespace WALTZ::lossless {

// Slot 0 is regular. Bits 0, 1 and 2 select clipped X, Y and Z extents.
// The table stride is always the size of a complete brick.
struct BrickEntry {
    uint32_t index, x, y, z;
    uint16_t rank;
};

__device__ inline bool brick_entry(BrickEntry& e, uint32_t bx, uint32_t by, uint32_t bz, dim3 dims) {
    const uint32_t shape = blockIdx.y;
    if (shape & 1U) bx = dims.x % bx;
    if (shape & 2U) by = dims.y % by;
    if (shape & 4U) bz = dims.z % bz;
    e.index = blockIdx.x * blockDim.x + threadIdx.x;
    if (e.index >= bx * by * bz) return false;
    e.x = e.index % bx;
    e.y = (e.index / bx) % by;
    e.z = e.index / (bx * by);
    e.rank = morton_rank(e.x, e.y, e.z, bx, by, bz);
    return true;
}

// Row-major coefficient -> brick-local Morton rank.
static __global__ void d_build_block_rank(uint16_t* table, uint32_t bx, uint32_t by, uint32_t bz,
                                          dim3 dims = dim3(0, 0, 0)) {
    BrickEntry e;
    if (brick_entry(e, bx, by, bz, dims))
        table[blockIdx.y * bx * by * bz + e.index] = e.rank;
}

// Brick-local Morton rank -> row-major offset in the output field.
static __global__ void d_build_block_ioffset(uint32_t* table, uint32_t bx, uint32_t by, uint32_t bz,
                                             uint32_t nx, size_t nxy, dim3 dims = dim3(0, 0, 0)) {
    BrickEntry e;
    if (brick_entry(e, bx, by, bz, dims))
        table[blockIdx.y * bx * by * bz + e.rank] = uint32_t(e.x + size_t(e.y) * nx + size_t(e.z) * nxy);
}

} // namespace WALTZ::lossless
