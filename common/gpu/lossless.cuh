#pragma once

#include <cstddef>
#include <cstdint>
#include "runtime.cuh"
#include "format/Layout.hpp"

namespace WALTZ {

struct WZPConfig {
#if WALTZ_HIP
    static inline uint32_t workers = 0;
#else
    static inline uint32_t* host_payload = nullptr;
#endif
    static inline int device = -1;
    static inline uint32_t capacity_n = 0;
    static inline unsigned char* slots = nullptr;
    static inline unsigned char* sign_slots = nullptr;
    static inline unsigned char* cmpdata = nullptr;
    static inline uint32_t* group_done = nullptr;
    static inline unsigned long long* group_carry = nullptr;
    static inline size_t blob_capacity = 0;
    // Shared by serialized WZP operations; finish signed encode before reuse.
    static inline WALTZ::gpu::Event timing_begin = nullptr;
    static inline WALTZ::gpu::Event timing_end = nullptr;
    static inline size_t signed_payload_offset = 0;

    static double elapsed() {
        float ms;
        gpu::check(WALTZ_GPU(EventElapsedTime)(&ms, timing_begin, timing_end));
        return ms;
    }
};

} // namespace WALTZ

namespace WALTZ::lossless {

// Waltz Zero-aware Parallel magnitude codec.  The archive is chunk independent:
// groups of 16 have a LE32 offset or UINT32_MAX for an empty group. Each active
// group starts with a LE16 mask and one LE24 record per set bit.
// Nonzero chunks use the fast bit-plane sparse
// hierarchy.  All metadata and payload remain device resident.
// Encode into a caller-owned, 8-byte aligned archive payload or use
// the internal slab when archive is null.
#if WALTZ_HIP
// HIP joins the payload length with the caller's other device counters.
// When ready is provided, the producer signals after preparing the input.
void encode_into(const uint16_t* input, const uint32_t* signs, uint32_t n, gpu::Stream stream, uint32_t* payload_bytes,
                 unsigned char* archive, size_t capacity, gpu::Stream producer = nullptr, gpu::Event ready = nullptr);
size_t wzp_encoded_size(uint32_t payload_bytes);
#else
void encode_into(const uint16_t* input, const uint32_t* signs, uint32_t n, gpu::Stream stream, unsigned char* archive,
                 size_t capacity);
// Finish host readback before another operation reuses the events.
size_t finish_encode(double* ms = nullptr);
#endif

// Decode magnitudes and signs directly into dequantized coefficients.
// A non-null ms waits for completion. Otherwise the caller orders consumers.
// offset_table is rank -> row-major offset: slot 0 for regular bricks, slots
// 1..7 for short X/Y/Z combinations, each with stride 256*block_z entries.
// Edge-capable calls require the matching edge slots to have been built.
template <class T>
void wzp_decode_reordered(const void* archive, uint32_t n, T* output, const uint32_t* offsets, T q, dim3 dims,
                          uint32_t bz, double* ms, gpu::Stream stream = 0);

// Select the original coefficient workspace for the low octant. Keeping the
// remaining details in the fine buffer permits out-of-place coarse synthesis.
template <class T> __device__ __forceinline__ T* dyadic_coefficient(T* fine, T* coarse, dim3 n, uint32_t pos) {
    const uint32_t row = pos / n.x, z = row / n.y;
    const bool low = pos - row * n.x < n.x - n.x / 2 && row - z * n.y < n.y - n.y / 2 && z < n.z - n.z / 2;
    return (low ? coarse : fine) + pos;
}
// workspace contains two adjacent n-element arrays, for fine and coarse bands.
template <class T>
void wzp_decode_dyadic(const void* archive, uint32_t n, T* workspace, const uint32_t* offsets, T q, dim3 dims,
                       uint32_t bz, gpu::Stream stream);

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
    if (brick_entry(e, bx, by, bz, dims)) table[blockIdx.y * bx * by * bz + e.index] = e.rank;
}

// Brick-local Morton rank -> row-major offset in the output field.
static __global__ void d_build_block_ioffset(uint32_t* table, uint32_t bx, uint32_t by, uint32_t bz, uint32_t nx,
                                             size_t nxy, dim3 dims = dim3(0, 0, 0)) {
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
__device__ __forceinline__ uint32_t rank_16x16_power2_z(uint32_t natural, uint32_t block_z) {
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
        if (bit >= z_begin) rank |= ((z >> (bit - z_begin)) & 1U) << position++;
    }
    return rank;
}

struct ReorderRun {
    size_t origin;
    uint32_t rank;
    uint32_t bdx, bdy, bdz;
    bool full;
};

__device__ __forceinline__ ReorderRun reorder_run(uint32_t zpos, uint32_t nx, uint32_t ny, uint32_t nz,
                                                  uint32_t block_z) {
    constexpr uint32_t BX = 16U, BY = 16U;
    const size_t nxy = static_cast<size_t>(nx) * ny;
    const size_t band = nxy * block_z;
    // zpos is 32-bit: a band larger than UINT32_MAX can only have quotient 0.
    // Otherwise use a 32-bit division without narrowing the global offsets.
    const uint32_t z0 = (band > 0xffffffffULL ? 0U : zpos / static_cast<uint32_t>(band)) * block_z;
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
    const size_t origin = static_cast<size_t>(x0) + static_cast<size_t>(y0) * nx + static_cast<size_t>(z0) * nxy;
    return {origin, rank, bdx, bdy, bdz, bdx == BX && bdy == BY && bdz == block_z};
}

__device__ __forceinline__ size_t reordered_natural_index(uint32_t zpos, uint32_t nx, uint32_t ny, uint32_t nz,
                                                          uint32_t block_z, const uint32_t* __restrict__ offset_table) {
    const ReorderRun run = reorder_run(zpos, nx, ny, nz, block_z);
    const uint32_t shape = static_cast<uint32_t>(run.bdx != 16U) | (static_cast<uint32_t>(run.bdy != 16U) << 1U) |
                           (static_cast<uint32_t>(run.bdz != block_z) << 2U);
    return run.origin + offset_table[shape * 256U * block_z + run.rank];
}

__device__ __forceinline__ size_t full_brick_origin(uint32_t bi, uint32_t nx, uint32_t ny, uint32_t block_z) {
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
__device__ __forceinline__ void build_reorder_warps(ReorderWarp* runs, uint32_t elem_base, uint32_t elements,
                                                    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t block_z) {
    const uint32_t i = threadIdx.x * 32U;
    if (i < elements) {
        const ReorderRun run = reorder_run(elem_base + i, nx, ny, nz, block_z);
        const uint32_t shape = static_cast<uint32_t>(run.bdx != 16U) | (static_cast<uint32_t>(run.bdy != 16U) << 1U) |
                               (static_cast<uint32_t>(run.bdz != block_z) << 2U);
        uint32_t span = run.bdx * run.bdy * run.bdz - run.rank;
        // A whole regular brick contained in a zero chunk can be cleared in
        // row-major order. Partial bricks at either chunk end retain Morton order.
        if constexpr (Zero) {
            if (shape == 0U && run.rank <= i && span <= elements - i) span |= 0x80000000U;
        }
        runs[threadIdx.x] = {run.origin, shape * 256U * block_z + run.rank, span};
    }
    __syncthreads();
}

template <bool Zero = false>
__device__ __forceinline__ size_t reordered_warp_index(const ReorderWarp& run, uint32_t warp_pos, uint32_t valid,
                                                       uint32_t nx, uint32_t ny, uint32_t nz, uint32_t block_z,
                                                       const uint32_t* __restrict__ table, uint32_t chunk_base = 0U,
                                                       uint32_t elements = 0U) {
    const uint32_t lane = threadIdx.x & 31U;
    if (lane >= valid) return 0;
    const uint32_t span = Zero ? run.span & 0x7fffffffU : run.span;
    if (valid <= span) {
        if constexpr (Zero) {
            if (run.span & 0x80000000U) {
                const uint32_t natural = run.table_rank + lane;
                return run.origin + (natural & 15U) + static_cast<size_t>((natural >> 4U) & 15U) * nx +
                       static_cast<size_t>(natural >> 8U) * nx * ny;
            }
        }
        return run.origin + table[run.table_rank + lane];
    }
    if constexpr (Zero) {
        const uint32_t pos = warp_pos + lane;
        const ReorderRun r = reorder_run(pos, nx, ny, nz, block_z);
        const uint32_t i = pos - chunk_base;
        const uint32_t shape = static_cast<uint32_t>(r.bdx != 16U) | (static_cast<uint32_t>(r.bdy != 16U) << 1U) |
                               (static_cast<uint32_t>(r.bdz != block_z) << 2U);
        if (shape == 0U && r.rank <= i && 256U * block_z - r.rank <= elements - i)
            return r.origin + (r.rank & 15U) + static_cast<size_t>((r.rank >> 4U) & 15U) * nx +
                   static_cast<size_t>(r.rank >> 8U) * nx * ny;
        return r.origin + table[shape * 256U * block_z + r.rank];
    }
    return reordered_natural_index(warp_pos + lane, nx, ny, nz, block_z, table);
}

enum class LowRouting { Linear, PerElement, PerBrick };

template <class T> struct CoefficientTarget {
    T* fine;
    T* coarse;
    dim3 n;
    LowRouting route;

    __device__ __forceinline__ size_t origin(uint32_t bi, uint32_t nx, uint32_t ny, uint32_t bz) const {
        if (route != LowRouting::PerBrick) return full_brick_origin(bi, nx, ny, bz);
        const uint32_t nbx = nx / 16U, nby = ny / 16U;
        const uint32_t yz = bi / nbx, bx = bi - yz * nbx, iz = yz / nby, by = yz - iz * nby;
        const size_t logical = bx * 16U + size_t(by * 16U) * nx + size_t(iz * bz) * nx * ny;
        const bool low = bx < nbx / 2U && by < nby / 2U && iz < (n.z / bz) / 2U;
        return logical + (low ? size_t(coarse - fine) : 0U);
    }

    __device__ __forceinline__ T& operator[](size_t pos) const {
        if (route == LowRouting::PerElement) return *dyadic_coefficient(fine, coarse, n, static_cast<uint32_t>(pos));
        return fine[pos];
    }

    __device__ __forceinline__ void clear_vector(size_t pos) const {
        constexpr unsigned width = 16 / sizeof(T);
        bool scalar = (reinterpret_cast<uintptr_t>(fine) & 15U) != 0;
        if (route == LowRouting::PerElement) {
            scalar |=
                (reinterpret_cast<uintptr_t>(coarse) & 15U) != 0 || ((n.x | (n.x - n.x / 2U)) & (width - 1U)) != 0;
        }
        if (scalar) {
#pragma unroll
            for (unsigned i = 0; i < width; ++i) (*this)[pos + i] = T(0);
            return;
        }
        *reinterpret_cast<uint4*>(&(*this)[pos]) = make_uint4(0, 0, 0, 0);
    }
};

// One 512-thread block processes 32 tiles of 256 magnitudes.
// Plane tags and compact descriptors use logical 16-lane teams.
using U = unsigned;
using H = unsigned short;
using L = unsigned long long;
#if WALTZ_HIP
__device__ __forceinline__ U prefix(U v, byte* tmp, U& total) {
    U l = threadIdx.x & 63, w = threadIdx.x / 64, x = v;
    U* s = (U*)tmp;
#pragma unroll
    for (int j = 1; j < 64; j *= 2) {
        U a = __shfl_up(x, j, 64);
        if (l >= j) x += a;
    }
    if (l == 63) s[w] = x;
    __syncthreads();
    U base = 0;
    total = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        U a = s[j];
        if (j < w) base += a;
        total += a;
    }
    __syncthreads();
    return x - v + base;
}

__device__ __forceinline__ U interleave(U x, U y, U selector) {
    U shift = selector == 0x7531 ? 8 : 0;
    x >>= shift;
    y >>= shift;
    return (x & 255) | ((x >> 8) & 0xff00) | ((y & 255) << 16) | ((y & 0xff0000) << 8);
}
#else
__device__ __forceinline__ U prefix(U v, byte* tmp, U& total) {
    U l = threadIdx.x % 32, w = threadIdx.x / 32, x = v;
    U* s = (U*)tmp;
#pragma unroll
    for (int j = 1; j < 32; j *= 2) {
        U y = __shfl_up_sync(~0u, x, j);
        if (l >= j) x += y;
    }
    if (l == 31) s[w] = x;
    __syncthreads();
    U part = l < 16 ? s[l] : 0;
#if __CUDA_ARCH__ >= 800
    total = __reduce_add_sync(~0u, part);
    U base = __reduce_add_sync(~0u, l < w ? part : 0);
#else
    total = part;
    U base = l < w ? part : 0;
    for (int j = 16; j; j >>= 1) {
        total += __shfl_xor_sync(~0u, total, j);
        base += __shfl_xor_sync(~0u, base, j);
    }
#endif
    __syncthreads();
    return x - v + base;
}

__device__ __forceinline__ U interleave(U x, U y, U selector) {
    return __byte_perm(x, y, selector);
}
#endif
__device__ __forceinline__ U get4(const byte* p) {
    return p[0] | (p[1] << 8) | (p[2] << 16) | (U(p[3]) << 24);
}

__device__ __forceinline__ void put4(byte* p, U x) {
    p[0] = x;
    p[1] = x >> 8;
    p[2] = x >> 16;
    p[3] = x >> 24;
}

__device__ __forceinline__ void nibble(byte* p, U i, U x) {
    atomicOr((U*)p + i / 8, x << (4 * (i % 8)));
}

__device__ __forceinline__ U below(U n) {
    return (1u << n) - 1;
}

// Involutory 8x8 transpose. Two halves of 16-bit data, no tables.
__device__ __forceinline__ L tr(L x) {
    L v = (x ^ (x >> 7)) & 0x00aa00aa00aa00aaull;
    x ^= v ^ (v << 7);
    v = (x ^ (x >> 14)) & 0x0000cccc0000ccccull;
    x ^= v ^ (v << 14);
    v = (x ^ (x >> 28)) & 0x00000000f0f0f0f0ull;
    return x ^ v ^ (v << 28);
}

__device__ __forceinline__ U pack_planes(byte* raw, byte* scratch, byte* tmp) {
    U i = threadIdx.x, s = i / 16, b = i % 16;
    auto plane = (H*)scratch;
    // Each thread transposes two short rows into a pair of plane bytes.
    // Each 16-lane team produces one 256-element tile.
    U local = 0;
    L lo[2], hi[2];
#pragma unroll
    for (int a = 0; a < 2; a++) {
        auto v = ((uint4*)raw)[i * 2 + a];
        local |= v.x | v.y | v.z | v.w;
        lo[a] = interleave(v.x, v.y, 0x6420) | (L(interleave(v.z, v.w, 0x6420)) << 32);
        hi[a] = interleave(v.x, v.y, 0x7531) | (L(interleave(v.z, v.w, 0x7531)) << 32);
    }
    local = (local | (local >> 16)) & 65535;
    if (!i) *(U*)(tmp + 256) = 0;
#if WALTZ_HIP
#pragma unroll
    for (int t = 8; t; t >>= 1) local |= __shfl_xor(local, t, 16);
    U width = local ? 32 - __clz(local) : 0;
#else
#if __CUDA_ARCH__ >= 800
    U pair = __reduce_or_sync(~0u, local << ((s & 1) * 16));
#else
    U pair = local << ((s & 1) * 16);
    for (int j = 16; j; j >>= 1) pair |= __shfl_xor_sync(~0u, pair, j);
#endif
    U width = 32 - __clz((pair >> ((s & 1) * 16)) & 65535);
#endif
    __syncthreads();
    if (!b && width) atomicOr((U*)(tmp + 256), 1u << s);
    if (width) {
        lo[0] = tr(lo[0]);
        lo[1] = tr(lo[1]);
        if (width > 8) {
            hi[0] = tr(hi[0]);
            hi[1] = tr(hi[1]);
        }
#pragma unroll
        for (int j = 0; j < 16; j++)
            if (j < width) {
                U x = ((j < 8 ? lo[0] : hi[0]) >> ((j % 8) * 8)) & 255;
                U y = ((j < 8 ? lo[1] : hi[1]) >> ((j % 8) * 8)) & 255;
                plane[s * 256 + j * 16 + ((b + j) & 15)] = x | (y << 8);
            }
    }
    __syncthreads();
    U m = 0, mixed = 0;
    if (b < width) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            U x = plane[i * 16 + ((j + b) & 15)];
            mixed |= x ^ (x >> 1);
            m |= (U((x & 255) != 0) + 2 * U(x >> 8 != 0)) << (j * 2);
        }
    }
    __syncthreads();
    U active = *(U*)(tmp + 256);
    if (i < 70) ((U*)raw)[i] = i ? 0 : active;
    U rank = __popc(active & below(s));
    // Pack widths and types in scratch until every offset is known.
    U n = __popc(m), lo16 = m & 65535, hi16 = m >> 16;
    // A plane made only of zero and all-one bytes is itself a repeated-bit mask.
    bool maskonly = !(mixed & 0x7f7f) && n >= 5 && n < 28;
    bool shortmask = maskonly || !lo16 || !hi16 || n <= 2 || lo16 == hi16;
    U kind = !n ? 0 : (n >= 28 ? 1 : (shortmask ? 2 : 3));
    U desc = kind == 3 ? 4 : kind == 2 ? 2 : 0, bytes = maskonly ? 4 : kind == 1 ? 32 : n;
    U all, part = prefix((b < width) + ((kind == 2) << 10) + (desc << 20), tmp, all);
    U cnt = all & 1023, nh = all >> 20, po = part & 1023, dh = part >> 20;
    U ns = (all >> 10) & 1023, si = (part >> 10) & 1023;
    U base = 4 + (__popc(active) + 1) / 2, tags = (cnt + ns + 3) / 4;
    U sum, pos = prefix(bytes, tmp, sum);
    U size = base + tags + nh + sum;
    if (size >= 16383) return size;
    if (b == 0 && width) nibble(raw + 4, rank, width - 1);
    if (b < width && kind) {
        U off = 8 * base + 2 * po;
        atomicOr((U*)raw + off / 32, kind << (off % 32));
    }
    if (kind == 2) {
        U off = 8 * base + 2 * (cnt + si);
        U side = maskonly ? 2 : !hi16 ? 0 : !lo16 ? 1 : lo16 == hi16 ? 3 : 2;
        if (side) atomicOr((U*)raw + off / 32, side << (off % 32));
    }
    __syncthreads();
    byte* p = raw + base + tags + dh;
    if (kind == 3) put4(p, m);
    if (kind == 2) {
        U d = maskonly                           ? (1u << 15)
              : (!lo16 || !hi16 || lo16 == hi16) ? lo16 | hi16
                                                 : U(__ffs(m) - 1) | ((31 - __clz(m)) << 8);
        p[0] = d;
        p[1] = d >> 8;
    }
    U* masks = (U*)tmp;
    H* starts = (H*)(masks + 512);
    masks[i] = maskonly ? 0 : kind == 1 ? ~0u : m;
    starts[i] = pos;
    if (maskonly) put4(raw + base + tags + nh + pos, m);
    __syncthreads();
    for (U j = 0; j < width; j++) {
        U k = s * 16 + j, v = masks[k], live = (v >> (b * 2)) & 3;
        if (live) {
            U offset = starts[k] + __popc(v & below(b * 2));
            U ax = U((j < 8 ? lo[0] : hi[0]) >> ((j % 8) * 8)) & 255;
            U ay = U((j < 8 ? lo[1] : hi[1]) >> ((j % 8) * 8)) & 255;
            U pair = ax | (ay << 8);
            byte* q = raw + base + tags + nh + offset;
            if (live & 1) *q++ = pair;
            if (live & 2) *q = pair >> 8;
        }
    }
    __syncthreads();
    return size;
}

__device__ __forceinline__ U unpack_planes(byte* enc, byte* scratch, byte* tmp) {
    U i = threadIdx.x, s = i / 16, b = i % 16, active = *(U*)enc;
    U rank = __popc(active & below(s));
    U width = (active >> s & 1) ? 1 + ((enc[4 + rank / 2] >> (4 * (rank % 2))) & 15) : 0;
    U cnt, pi = prefix(b < width, tmp, cnt);
    U base = 4 + (__popc(active) + 1) / 2, tags = (cnt + 3) / 4;
    U kind = b < width ? (enc[base + pi / 4] >> (2 * (pi % 4))) & 3 : 0;
    U both, ds = prefix(((kind == 3 ? 4 : kind == 2 ? 2 : 0) << 10) + (kind == 2), tmp, both);
    U nh = both >> 10, dh = ds >> 10, si = cnt + (ds & 1023);
    tags = (cnt + (both & 1023) + 3) / 4;
    byte* p = enc + base + tags + dh;
    U m = kind == 1 ? ~0u : kind == 3 ? get4(p) : 0;
    bool maskonly = false;
    if (kind == 2) {
        U side = (enc[base + si / 4] >> (2 * (si % 4))) & 3, d = U(p[0]) + 256 * p[1];
        maskonly = side == 2 && (d >> 15);
        m = side == 0 ? d : side == 1 ? d << 16 : side == 2 ? ((1u << (p[0] & 31)) | (1u << (p[1] & 31))) : d * 65537u;
    }
    U sz, pos = prefix(maskonly ? 4 : __popc(m), tmp, sz);
    p = enc + base + tags + nh + pos;
    auto plane = (H*)scratch;
    if (maskonly) {
        m = get4(p);
#pragma unroll
        for (int j = 0; j < 16; j++) {
            U h = m >> (j * 2);
            plane[i * 16 + ((j + b) & 15)] = 255 * ((h & 1) + ((h & 2) << 7));
        }
    } else
#pragma unroll 4
        for (int j = 0; j < 16; j++) {
            U h = m >> (j * 2), x = (h & 1) ? *p++ : 0;
            if (h & 2) x |= U(*p++) << 8;
            plane[i * 16 + ((j + b) & 15)] = x;
        }
    __syncthreads();
    U nz = 0;
    L lo[2] = {}, hi[2] = {};
#pragma unroll
    for (int j = 0; j < 16; j++) {
        U x = plane[s * 256 + j * 16 + ((b + j) & 15)];
        nz |= x;
        if (j < 8) {
            lo[0] |= L(x & 255) << (j * 8);
            lo[1] |= L(x >> 8) << (j * 8);
        } else {
            hi[0] |= L(x & 255) << ((j - 8) * 8);
            hi[1] |= L(x >> 8) << ((j - 8) * 8);
        }
    }
#pragma unroll
    for (int a = 0; a < 2; a++) {
        L x = tr(lo[a]), y = tr(hi[a]);
#pragma unroll
        for (int j = 0; j < 8; j++)
            ((H*)enc)[i * 16 + a * 8 + j] = ((x >> (8 * j)) & 255) | (((y >> (8 * j)) & 255) << 8);
    }
    __syncthreads();
    return nz;
}

} // namespace
} // namespace WALTZ::lossless
