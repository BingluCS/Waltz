#pragma once

#include "wzp.hpp"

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

namespace {
using byte = unsigned char;
constexpr int CS = 16 * 1024;
constexpr int TPB = 512;
constexpr uint32_t ELEMS_PER_CHUNK = CS / sizeof(uint16_t);
constexpr uint32_t GROUP_CHUNKS = 16;
constexpr uint32_t SIGN_SLOT_BYTES = ELEMS_PER_CHUNK / 8;
constexpr uint32_t TEMP_BYTES = 3u * 1024u;
constexpr uint32_t STORAGE_BYTES = 2u * CS + TEMP_BYTES;

__device__ __forceinline__ uint32_t load_meta24(const byte* meta, uint32_t chunk) {
    meta += static_cast<size_t>(chunk) * 3u;
    return static_cast<uint32_t>(meta[0]) | (static_cast<uint32_t>(meta[1]) << 8u) |
           (static_cast<uint32_t>(meta[2]) << 16u);
}

__device__ __forceinline__ uint32_t decode_mag_bytes(uint32_t meta, uint32_t raw_bytes) {
    const uint32_t code = meta & 0x3fffu;
    return code == 0x3fffu ? raw_bytes : code;
}

__device__ __forceinline__ uint32_t decode_sign_bytes(uint32_t meta) {
    const uint32_t mag_code = meta & 0x3fffu;
    const uint32_t sign_code = meta >> 14u;
    return mag_code == 0 ? 0u : (sign_code == 0 ? SIGN_SLOT_BYTES : sign_code);
}

// In a 16x16x2 brick the recursive octants put the four interleaved XY bits in
// rank bits [0,7] and the single Z bit in bit 8.
__device__ __forceinline__ uint32_t rank_16x16x2(uint32_t natural) {
    // Interleave packed X/Y nibbles by swapping two-bit groups, then
    // individual bits. The existing Z rank bit stays in position 8.
    uint32_t v = natural;
    const uint32_t pairs = (v ^ (v >> 2U)) & 0x0cU;
    v ^= pairs | (pairs << 2U);
    const uint32_t singles = (v ^ (v >> 1U)) & 0x22U;
    return v ^ singles ^ (singles << 1U);
}

// Row-major local index -> recursive Morton rank for a complete 16x16xBz
// brick, where Bz is a power of two no greater than 16.  Z participates only
// in the coarsest log2(Bz) octree levels, matching the recursive ceil-half Z-order exactly.
__device__ __forceinline__ uint32_t
rank_16x16_power2_z(uint32_t natural, uint32_t block_z) {
    const uint32_t x = natural & 15U;
    const uint32_t y = (natural >> 4U) & 15U;
    const uint32_t z = natural >> 8U;
    const uint32_t z_bits = 31U - __clz(block_z);
    const uint32_t z_begin = 4U - z_bits;
    uint32_t rank = 0, position = 0;
#pragma unroll
    for (uint32_t bit = 0; bit < 4U; ++bit) {
        rank |= ((x >> bit) & 1U) << position++;
        rank |= ((y >> bit) & 1U) << position++;
        if (bit >= z_begin)
            rank |= ((z >> (bit - z_begin)) & 1U) << position++;
    }
    return rank;
}

struct ReorderRun {
    size_t origin;
    uint32_t rank;
    uint32_t bdx, bdy, bdz;
    bool full;
};

__device__ __forceinline__ ReorderRun
reorder_run(uint32_t zpos, uint32_t nx, uint32_t ny, uint32_t nz, uint32_t block_z) {
    constexpr uint32_t BX = 16U, BY = 16U;
    const size_t nxy = static_cast<size_t>(nx) * ny;
    const size_t band = nxy * block_z;
    // zpos is 32-bit: a band larger than UINT32_MAX can only have quotient 0.
    // Otherwise use a 32-bit division without narrowing the global offsets.
    const uint32_t z0 =
        (band > 0xffffffffULL ? 0U : zpos / static_cast<uint32_t>(band)) * block_z;
    const uint32_t bdz = min(block_z, nz - z0);
    uint32_t rem = static_cast<uint32_t>(zpos - static_cast<size_t>(z0) * nxy);
    const uint32_t max_by = (ny - 1U) / BY;
    const uint32_t y0 = min(rem / (nx * bdz * BY), max_by) * BY;
    const uint32_t bdy = min(BY, ny - y0);
    rem -= nx * bdz * y0;
    const uint32_t max_bx = (nx - 1U) / BX;
    const uint32_t x0 = min(rem / (bdy * bdz * BX), max_bx) * BX;
    const uint32_t bdx = min(BX, nx - x0);
    const uint32_t rank = rem - bdy * bdz * x0;
    const size_t origin = static_cast<size_t>(x0) + static_cast<size_t>(y0) * nx +
                          static_cast<size_t>(z0) * nxy;
    return {origin, rank, bdx, bdy, bdz, bdx == BX && bdy == BY && bdz == block_z};
}

__device__ __forceinline__ size_t reordered_natural_index(
    uint32_t zpos,
    uint32_t nx,
    uint32_t ny,
    uint32_t nz,
    uint32_t block_z,
    const uint32_t* __restrict__ offset_table) {
    const ReorderRun run = reorder_run(zpos, nx, ny, nz, block_z);
    const uint32_t shape = static_cast<uint32_t>(run.bdx != 16U) |
        (static_cast<uint32_t>(run.bdy != 16U) << 1U) |
        (static_cast<uint32_t>(run.bdz != block_z) << 2U);
    return run.origin + offset_table[shape * 256U * block_z + run.rank];
}

__device__ __forceinline__ size_t
full_brick_origin(uint32_t bi, uint32_t nx, uint32_t ny, uint32_t block_z) {
    const uint32_t nbx = nx / 16U;
    const uint32_t nby = ny / 16U;
    const uint32_t bx = bi % nbx;
    const uint32_t byz = bi / nbx;
    const uint32_t by = byz % nby;
    const uint32_t bz = byz / nby;
    return static_cast<size_t>(bx * 16U) + static_cast<size_t>(by * 16U) * nx +
           static_cast<size_t>(bz * block_z) * nx * ny;
}

struct ReorderWarp {
    size_t origin;
    uint32_t table_rank;
    uint32_t span;
};
static_assert(((ELEMS_PER_CHUNK + 31U) / 32U) * sizeof(ReorderWarp) <= CS);
static_assert((ELEMS_PER_CHUNK + 31U) / 32U <= TPB);

// Decode has finished with expanded, so reuse that shared buffer for mapping
// descriptors. One thread resolves each 32-rank run once, in parallel, instead
// of repeatedly evaluating divisions inside each warp's store loop.
template <bool Zero = false>
__device__ __forceinline__ void build_reorder_warps(
    ReorderWarp* runs, uint32_t elem_base, uint32_t elements,
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t block_z) {
    const uint32_t i = threadIdx.x * 32U;
    if (i < elements) {
        const ReorderRun run = reorder_run(elem_base + i, nx, ny, nz, block_z);
        const uint32_t shape = static_cast<uint32_t>(run.bdx != 16U) |
            (static_cast<uint32_t>(run.bdy != 16U) << 1U) |
            (static_cast<uint32_t>(run.bdz != block_z) << 2U);
        uint32_t span = run.bdx * run.bdy * run.bdz - run.rank;
        // A whole regular brick contained in a zero chunk can be cleared in
        // row-major order. Partial bricks at either chunk end retain Morton order.
        if constexpr (Zero) {
            if (shape == 0U && run.rank <= i && span <= elements - i)
                span |= 0x80000000U;
        }
        runs[threadIdx.x] = {run.origin, shape * 256U * block_z + run.rank, span};
    }
    __syncthreads();
}

template <bool Zero = false>
__device__ __forceinline__ size_t reordered_warp_index(
    const ReorderWarp& run, uint32_t warp_pos, uint32_t valid,
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t block_z,
    const uint32_t* __restrict__ table, uint32_t chunk_base = 0U, uint32_t elements = 0U) {
    const uint32_t lane = threadIdx.x & 31U;
    if (lane >= valid) return 0;
    const uint32_t span = Zero ? run.span & 0x7fffffffU : run.span;
    if (valid <= span) {
        if constexpr (Zero) {
            if (run.span & 0x80000000U) {
                const uint32_t natural = run.table_rank + lane;
                return run.origin + (natural & 15U) +
                    static_cast<size_t>((natural >> 4U) & 15U) * nx +
                    static_cast<size_t>(natural >> 8U) * nx * ny;
            }
        }
        return run.origin + table[run.table_rank + lane];
    }
    if constexpr (Zero) {
        const uint32_t pos = warp_pos + lane;
        const ReorderRun r = reorder_run(pos, nx, ny, nz, block_z);
        const uint32_t i = pos - chunk_base;
        const uint32_t shape = static_cast<uint32_t>(r.bdx != 16U) |
            (static_cast<uint32_t>(r.bdy != 16U) << 1U) |
            (static_cast<uint32_t>(r.bdz != block_z) << 2U);
        if (shape == 0U && r.rank <= i && 256U * block_z - r.rank <= elements - i)
            return r.origin + (r.rank & 15U) +
                static_cast<size_t>((r.rank >> 4U) & 15U) * nx +
                static_cast<size_t>(r.rank >> 8U) * nx * ny;
        return r.origin + table[shape * 256U * block_z + r.rank];
    }
    return reordered_natural_index(warp_pos + lane, nx, ny, nz, block_z, table);
}

enum class LowRouting { Linear, PerElement, PerBrick };

template<class T> struct CoefficientTarget {
    T* fine;
    T* coarse;
    dim3 n;
    LowRouting route;
    __device__ __forceinline__ size_t origin(uint32_t bi,uint32_t nx,uint32_t ny,uint32_t bz) const {
        if (route != LowRouting::PerBrick) return full_brick_origin(bi,nx,ny,bz);
        const uint32_t nbx=nx/16U,nby=ny/16U;
        const uint32_t yz=bi/nbx,bx=bi-yz*nbx,iz=yz/nby,by=yz-iz*nby;
        const size_t logical=bx*16U+size_t(by*16U)*nx+size_t(iz*bz)*nx*ny;
        const bool low=bx<nbx/2U && by<nby/2U && iz<(n.z/bz)/2U;
        return logical+(low?size_t(coarse-fine):0U);
    }
    __device__ __forceinline__ T& operator[](size_t pos) const {
        if (route == LowRouting::PerElement) return *dyadic_coefficient(fine,coarse,n,static_cast<uint32_t>(pos));
        return fine[pos];
    }
    __device__ __forceinline__ void clear_vector(size_t pos) const {
        constexpr unsigned width=16/sizeof(T);
        bool scalar = (reinterpret_cast<uintptr_t>(fine) & 15U) != 0;
        if (route == LowRouting::PerElement) {
            scalar |= (reinterpret_cast<uintptr_t>(coarse) & 15U) != 0 ||
                      ((n.x | (n.x - n.x / 2U)) & (width - 1U)) != 0;
        }
        if (scalar) {
            #pragma unroll
            for (unsigned i = 0; i < width; ++i) (*this)[pos + i] = T(0);
            return;
        }
        *reinterpret_cast<uint4*>(&(*this)[pos])=make_uint4(0,0,0,0);
    }
};

} // namespace
} // namespace WALTZ::lossless
