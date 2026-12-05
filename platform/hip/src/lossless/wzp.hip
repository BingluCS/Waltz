#include "utils/wave.hpp"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <hip/hip_runtime.h>

#include <type_traits>

using byte = unsigned char;
static const int CS = 1024 * 16;
static const int TPB = 512;
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
#define WS 64
#else
#define WS 32
#endif

#include "include/macros.h"
#include "include/max_scan.h"
#include "include/prefix_sum.h"
#include "include/sum_reduction.h"
#include "components/d_BIT_2.h"
#include "components/d_RZE_1.h"
#include "lossless/wzp.hpp"
#include "utils/Config.hpp"

namespace WALTZ::lossless {
namespace {

constexpr uint32_t ELEMS_PER_CHUNK = CS / sizeof(uint16_t);
constexpr uint32_t GROUP_CHUNKS = 16;
constexpr uint32_t SIGN_SLOT_BYTES = ELEMS_PER_CHUNK / 8;
constexpr uint32_t ITEMS_PER_THREAD = (ELEMS_PER_CHUNK + TPB - 1u) / TPB;
// BIT_2 never touches its temp argument.  Byte-RZE needs 2340 bitmap bytes
// after a 132-byte scan prefix, while the signed path needs only 1536 bytes.
// The old kernels nevertheless reserved a third full 16-KiB chunk.  Keeping a
// compact 3-KiB scratch leaves the byte stream unchanged and permits four
// resident CTAs per SM once register pressure is capped below.
constexpr uint32_t TEMP_BYTES = 3u * 1024u;
constexpr uint32_t STORAGE_BYTES = 2u * CS + TEMP_BYTES;

__device__ unsigned int payload_size;  // Set by the final group, not an allocator.
__device__ unsigned int nnz_counter;
__device__ unsigned long long chunk_counter;

__global__ void reset_counter_kernel() {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        payload_size = 0;
        nnz_counter = 0;
        chunk_counter = 0;
    }
}

// LC-style decoupled lookback, at WZP group granularity. A single atomic
// descriptor publishes both tag and value (including zero-length groups).
// Dynamic chunk tickets are issued by running CTAs in increasing order:
// before group g can finish, every predecessor chunk has a running producer
// or has already published. Never wait for a higher numbered group.
__device__ __forceinline__ uint32_t group_lookback(unsigned long long* desc,
        uint32_t g, uint32_t length) {

    constexpr unsigned long long partial = 1ull << 32, complete = 2ull << 32;
    uint32_t base = 0;
    if (g) {
        __atomic_store_n(desc+g,partial | length,__ATOMIC_RELEASE);
        for (uint32_t i = g; i != 0;) {
            --i;
            unsigned long long word;
            do { word = __atomic_load_n(desc+i,__ATOMIC_ACQUIRE); } while (!word);
            base += static_cast<uint32_t>(word);
            if (word & complete) break;
        }
    }
    __atomic_store_n(desc+g,complete | (base+length),__ATOMIC_RELEASE);
    return base;
}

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

// Dynamic scheduling is essential because RZE work varies substantially across
// a field. Compact the negative bits while raw magnitudes are already
// in shared memory, so there is no second magnitude read or global sign scan.
__global__
__launch_bounds__(TPB)
void encode_kernel(const byte* __restrict__ input,
    uint32_t input_bytes, const uint32_t* __restrict__ sign_bitmap, byte* __restrict__ slots,
    byte* __restrict__ sign_slots, byte* __restrict__ meta,
    byte* __restrict__ cmpdata, unsigned int* __restrict__ group_done,
    unsigned long long* __restrict__ group_carry, uint32_t* payload_bytes) {
    const uint32_t chunks = input_bytes / CS + (input_bytes % CS != 0U);
    __shared__ __align__(16) long long storage[STORAGE_BYTES / sizeof(long long)];
    constexpr int counter_slot = STORAGE_BYTES / sizeof(long long) - 2 - WS;
    byte* const raw = reinterpret_cast<byte*>(storage);
    byte* const transformed = raw + CS;
    byte* const temp = transformed + CS;

    __shared__ uint32_t block_nnz;
    __shared__ bool pack_ready;
    if (threadIdx.x == 0) block_nnz = 0U;
    while (true) {
        if (threadIdx.x == 0)
            storage[counter_slot] = static_cast<long long>(atomicAdd(&chunk_counter, 1ull));
        __syncthreads();
        const uint32_t chunk = static_cast<uint32_t>(storage[counter_slot]);
        if (chunk >= chunks) {
            if (!payload_bytes && threadIdx.x == 0 && block_nnz != 0U)
                atomicAdd(&nnz_counter, block_nnz);
            return;
        }

        const uint32_t base = chunk * CS;
        const uint32_t raw_bytes = min(static_cast<uint32_t>(CS), input_bytes - base);
        uint32_t any = 0;
        if ((reinterpret_cast<uintptr_t>(input) & 15U) == 0U) {
            const auto* source128 = reinterpret_cast<const uint4*>(input + base);
            auto* shared128 = reinterpret_cast<uint4*>(raw);
            for (uint32_t i = threadIdx.x; i < raw_bytes / 16u; i += blockDim.x) {
                const uint4 value = source128[i];
                shared128[i] = value;
                any |= value.x | value.y | value.z | value.w;
            }
            const uint32_t extra = raw_bytes & 15u;
            if (threadIdx.x < extra) {
                const byte value = input[base + raw_bytes - extra + threadIdx.x];
                raw[raw_bytes - extra + threadIdx.x] = value;
                any |= value;
            }
        } else {
            for (uint32_t i = threadIdx.x; i < raw_bytes; i += blockDim.x) {
                const byte value = input[base + i];
                raw[i] = value;
                any |= value;
            }
        }
        const bool zero = __syncthreads_or(any != 0) == 0;

        uint32_t chunk_nnz = 0;
        uint32_t local_nnz = 0;
        uint32_t local_negative = 0;
        long long sign_exclusive = 0;
        byte* const chunk_sign_slot = sign_slots + static_cast<size_t>(chunk) * SIGN_SLOT_BYTES;

        if (!zero) {
            auto* sign_stage = reinterpret_cast<uint32_t*>(temp + 512);
            for (uint32_t i = threadIdx.x; i < SIGN_SLOT_BYTES / sizeof(uint32_t);
                 i += blockDim.x)
                sign_stage[i] = 0;
            __syncthreads();

            const auto* mag = reinterpret_cast<const uint16_t*>(raw);
            const uint32_t elements = raw_bytes / sizeof(uint16_t);
            const uint32_t start = threadIdx.x * ITEMS_PER_THREAD;
#if WALTZ_DCU_TUNED
            static_assert(32 % ITEMS_PER_THREAD == 0);
            const unsigned first = base / 2u + start;
            const unsigned sign_bits = start < elements ? sign_bitmap[first >> 5] >> (first & 31u) : 0;
#endif
            #pragma unroll
            for (uint32_t j = 0; j < ITEMS_PER_THREAD; ++j) {
                const uint32_t i = start + j;
                if (i < elements && mag[i] != 0) {
#if WALTZ_DCU_TUNED
                    if ((sign_bits >> j) & 1u)
#else
                    const uint32_t global = base / 2u + i;
                    if ((sign_bitmap[global >> 5u] >> (global & 31u)) & 1u)
#endif
                        local_negative |= 1u << local_nnz;
                    ++local_nnz;
                }
            }
            const uint32_t inclusive = block_prefix_sum<uint32_t>(local_nnz, temp);
            sign_exclusive = inclusive - local_nnz;
            // The scan's final barrier publishes the last warp's prefix.
            chunk_nnz = reinterpret_cast<const uint32_t*>(temp)[TPB / WS - 1];

            if (local_negative != 0) {
                const uint32_t word = static_cast<uint32_t>(sign_exclusive) >> 5u;
                const uint32_t shift = static_cast<uint32_t>(sign_exclusive) & 31u;
                atomicOr(sign_stage + word, local_negative << shift);
                if (shift + local_nnz > 32u)
                    atomicOr(sign_stage + word + 1u, local_negative >> (32u - shift));
            }
            __syncthreads();
            const uint32_t sign_bytes = (chunk_nnz + 7u) / 8u;
            const byte* sign_stage_bytes = reinterpret_cast<const byte*>(sign_stage);
            for (uint32_t i = threadIdx.x; i < sign_bytes; i += blockDim.x)
                chunk_sign_slot[i] = sign_stage_bytes[i];
            if (threadIdx.x == 0)
                block_nnz += chunk_nnz;
            __syncthreads();
        }

        uint32_t stored_bytes = 0;
        const byte* encoded = raw;
        bool stored_raw = false;
        if (!zero) {
            int compressed_bytes = static_cast<int>(raw_bytes);
            d_BIT_2(compressed_bytes, raw, transformed, temp);
            __syncthreads();
            const bool good = d_RZE_1(compressed_bytes, transformed, raw, temp);
            __syncthreads();
            if (!good || compressed_bytes >= static_cast<int>(raw_bytes)) {
                stored_bytes = raw_bytes;
                encoded = input + base;
                stored_raw = true;
            } else {
                stored_bytes = static_cast<uint32_t>(compressed_bytes - 2);
            }
        }


        byte* const destination = slots + static_cast<size_t>(chunk) * CS;
        for (uint32_t i = threadIdx.x; i < stored_bytes; i += blockDim.x)
            destination[i] = encoded[i];
        if (threadIdx.x == 0) {
            const uint32_t sign_bytes = (chunk_nnz + 7u) / 8u;
            const uint32_t mag_code = stored_raw ? 0x3fffu : stored_bytes;
            const uint32_t sign_code = sign_bytes == SIGN_SLOT_BYTES ? 0u : sign_bytes;
            const uint32_t value = mag_code | (sign_code << 14u);
            byte* m = meta + static_cast<size_t>(chunk) * 3u;
            m[0] = static_cast<byte>(value);
            m[1] = static_cast<byte>(value >> 8u);
            m[2] = static_cast<byte>(value >> 16u);
        }
        if (!zero)
            __syncthreads();
        // Publish the slot/metadata writes. Only the last block in a group
        // acquires the other chunks and packs that group.
        if (threadIdx.x == 0) {
            const uint32_t group = chunk / GROUP_CHUNKS;
            const uint32_t count = min(GROUP_CHUNKS, chunks - group * GROUP_CHUNKS);
            
            pack_ready = __atomic_fetch_add(group_done+group,1U,__ATOMIC_ACQ_REL) + 1U == count;

        }
        __syncthreads();
        if (pack_ready) {
            __shared__ uint32_t group_prefix[GROUP_CHUNKS + 1];
            __shared__ uint32_t group_offset;
            auto* const group_offsets = reinterpret_cast<uint32_t*>(cmpdata);
            byte* const metadata = meta;
            __shared__ unsigned group_mask;
            byte* const payload = cmpdata + sizeof(uint32_t) * ((chunks + GROUP_CHUNKS - 1) / GROUP_CHUNKS);
            const uint32_t group = chunk / GROUP_CHUNKS;
            const uint32_t first = group * GROUP_CHUNKS;
            const uint32_t group_count = min(GROUP_CHUNKS, chunks - first);

            // One warp scans the group's lengths to obtain chunk offsets.
            if (threadIdx.x < 32) {
                const uint32_t lane = threadIdx.x;
                uint32_t bytes = 0;
                if (lane < group_count) {
                    const uint32_t m = load_meta24(metadata, first + lane);
                    bytes = decode_mag_bytes(m, min(static_cast<uint32_t>(CS),
                        input_bytes - (first + lane) * CS)) + decode_sign_bytes(m);
                }
                const uint32_t mask = dcu_ballot32( bytes != 0);
                uint32_t inclusive = bytes;
#pragma unroll
                for (uint32_t delta = 1; delta < GROUP_CHUNKS; delta <<= 1u) {
                    const uint32_t prior = dcu_shfl_up( inclusive, delta);
                    if (lane >= delta)
                        inclusive += prior;
                }
                if (lane == 0)
                    group_prefix[0] = 0;
                if (lane < group_count)
                    group_prefix[lane + 1u] = inclusive;
                if (lane + 1u == group_count) {
                    group_mask = mask;
                    const unsigned header = mask ? 2 + 3 * __popc(mask) : 0;
                    group_offset = group_lookback(group_carry, group, inclusive + header);
                    group_offsets[group] = mask ? group_offset : UINT32_MAX;
                    if (first + group_count == chunks) {
                        const uint32_t bytes = group_offset + inclusive + header;
                        if (payload_bytes) *payload_bytes = bytes;
                        else payload_size = bytes;
                    }
                }
            }
            __syncthreads();

            // Each warp copies one chunk's magnitudes and signs.
            const uint32_t local = threadIdx.x >> 5u;
            const uint32_t lane = threadIdx.x & 31u;
            if (group_prefix[group_count] != 0U && local < group_count) {
                const uint32_t chunk = first + local;
                const uint32_t m = load_meta24(metadata, chunk);
                const uint32_t mag_bytes = decode_mag_bytes(m, min(static_cast<uint32_t>(CS),
                    input_bytes - chunk * CS));
                const uint32_t sign_bytes = decode_sign_bytes(m);
                byte* rec = payload + group_offset;
                if (local == 0 && lane < 2)
                    rec[lane] = byte(group_mask >> (8 * lane));
                const unsigned rank = __popc(group_mask & ((1u << local) - 1));
                if (mag_bytes && lane < 3)
                    rec[2 + rank * 3 + lane] = byte(m >> (8 * lane));
                byte* destination = rec + 2 + 3 * __popc(group_mask) + group_prefix[local];
                const byte* mag_source = slots + static_cast<size_t>(chunk) * CS;
                for (uint32_t i = lane; i < mag_bytes; i += 32u)
                    destination[i] = mag_source[i];
                const byte* sign_source = sign_slots + static_cast<size_t>(chunk) * SIGN_SLOT_BYTES;
                for (uint32_t i = lane; i < sign_bytes; i += 32u)
                    destination[mag_bytes + i] = sign_source[i];
            }
            __syncthreads();
            // All publishers for this group have finished. Reuse the counter
            // on the next encode without another per-call memset/launch.
            if (threadIdx.x == 0) {
                
                __atomic_store_n(group_done+group,0U,__ATOMIC_RELAXED);
            }
        }
    }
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

// A native XY plane has a single Z sample per brick. Whole 16x16
// bricks can be written in row order. Partial bricks retain their exact rank.
template<bool Zero,class T> __device__ __forceinline__ void store_plane_chunks(
    T* output,const uint32_t* offsets,unsigned nx,unsigned first,unsigned count,
    const uint16_t* mag,const uint16_t* signs,T q) {
    for(unsigned i=threadIdx.x;i<count;i+=blockDim.x) {
        const unsigned p=first+i, strip=p/(16u*nx);
        const unsigned within=p-strip*16u*nx, x0=(within>>8)*16;
        const unsigned rank=within&255u, origin=strip*16u*nx+x0;
        const bool full=x0+16<=nx;
        unsigned src=i, dst;
        if(full && rank<=i && 256-rank<=count-i) {
            dst=origin+(rank&15u)+(rank>>4)*nx;
            if constexpr(!Zero) src=i-rank+rank_16x16x2(rank);
        } else {
            dst=origin+offsets[(full ? 0u : 256u)+rank];
        }
        if constexpr(Zero) output[dst]=T(0);
        else {
            const T value=T(mag[src])*q;
            output[dst]=((signs[src>>4]>>(src&15))&1u) ? -value : value;
        }
    }
}

#include "rze_full.cuh"

#include "sign_groups.cuh"

template <int DirectLayout = 0, typename DirectT = float>
__global__ __launch_bounds__(TPB) void decode_kernel(
    const byte* __restrict__ cmpdata,
    uint32_t chunks,
    uint32_t groups,
    uint32_t output_bytes,
    byte* __restrict__ output,
    uint32_t* __restrict__ sign_bitmap,
    DirectT* __restrict__ direct_coeff = nullptr,
    const uint32_t* __restrict__ direct_offset = nullptr,
    DirectT direct_q = static_cast<DirectT>(0),
    uint32_t direct_nx = 0,
    uint32_t direct_ny = 0,
    uint32_t direct_nz = 0,
    uint32_t direct_block_z = 0, DirectT* coarse=nullptr, LowRouting route=LowRouting::Linear, unsigned store_layout=1) {
    CoefficientTarget<DirectT> target{direct_coeff,coarse,dim3(direct_nx,direct_ny,direct_nz),route};
    __shared__ __align__(16) long long storage[STORAGE_BYTES / sizeof(long long)];
    byte* const encoded = reinterpret_cast<byte*>(storage);
    byte* const expanded = encoded + CS;
    byte* const temp = expanded + CS;
    const uint32_t chunk = blockIdx.x;
    if (chunk >= chunks)
        return;

    const auto* group_offsets = reinterpret_cast<const uint32_t*>(cmpdata);
    const uint32_t group = chunk / GROUP_CHUNKS, local = chunk % GROUP_CHUNKS;
    const uint32_t off = group_offsets[group];
    const byte* body = reinterpret_cast<const byte*>(group_offsets + groups);
    const byte* rec = off == UINT32_MAX ? cmpdata : body + off;
    const unsigned mask = off == UINT32_MAX ? 0 : uint32_t(rec[0]) | (uint32_t(rec[1]) << 8);
    const byte* metadata = rec + 2;
    const byte* payload = metadata + 3 * __popc(mask);
    const uint32_t base = chunk * CS;
    const uint32_t raw_bytes = min(static_cast<uint32_t>(CS), output_bytes - base);

    const unsigned active_before = __popc(mask & ((1u << local) - 1));
    uint32_t stored_bytes = 0, sign_bytes = 0;
    {
        const uint32_t m = (mask & (1u << local)) ? load_meta24(metadata, active_before) : 0;
        stored_bytes = decode_mag_bytes(m, raw_bytes);
        sign_bytes = decode_sign_bytes(m);
    }

    auto* const shared_begin = reinterpret_cast<uint32_t*>(storage);
    // Decode blocks used to make lane 0 serially walk every preceding chunk in
    // the group.  A warp-wide metadata scan computes the same local byte
    // offset in four shuffle steps.
    uint32_t chunk_begin = 0;
    if (stored_bytes != 0U) {
        if (threadIdx.x < 32) {
            const uint32_t lane = threadIdx.x;
            uint32_t bytes = 0;
            if (lane < active_before) {
                const uint32_t m = load_meta24(metadata, lane);
                // All predecessors of this chunk are complete.
                bytes = decode_mag_bytes(m, CS) + decode_sign_bytes(m);
            }
#if __CUDA_ARCH__ >= 800
            bytes = __reduce_add_sync(0xffffffffU, bytes);
#else
            for (int d = 16; d; d >>= 1) bytes += dcu_shfl_xor( bytes, d);
#endif
            if (lane == 0) *shared_begin = bytes;
        }
        __syncthreads();
        chunk_begin = *shared_begin;
        __syncthreads();
    }

    if (stored_bytes == 0) {
        if constexpr (DirectLayout == 2) {
            store_plane_chunks<true>(direct_coeff,direct_offset,direct_nx,base/2,raw_bytes/2,nullptr,nullptr,direct_q);
        } else if constexpr (DirectLayout != 0) {
            const uint32_t elements = raw_bytes / sizeof(uint16_t);
            const uint32_t elem_base = base / sizeof(uint16_t);
            if (store_layout == 2) {
                constexpr uint32_t BN = 16U * 16U * 2U;
                const size_t nxy = static_cast<size_t>(direct_nx) * direct_ny;
                const uint32_t first_bi = elem_base / BN;
                const uint32_t bricks = elements / BN;
                auto* const origins = reinterpret_cast<size_t*>(expanded);
                if (threadIdx.x < bricks)
                    origins[threadIdx.x] = target.origin(
                        first_bi + threadIdx.x, direct_nx, direct_ny, 2U);
                __syncthreads();
                // The layout contract guarantees complete 16x16x2 bricks.
                // A zero chunk needs no Morton permutation; store 16 bytes
                // per lane, with each brick origin evaluated only once.
                constexpr uint32_t width = sizeof(uint4) / sizeof(DirectT);
                if ((reinterpret_cast<uintptr_t>(direct_coeff) & 15U) == 0U) {
                    for (uint32_t i = threadIdx.x * width; i < elements;
                         i += blockDim.x * width) {
                        const uint32_t natural = i & (BN - 1U);
                        const size_t local = (natural & 15U) +
                            static_cast<size_t>((natural >> 4U) & 15U) * direct_nx +
                            static_cast<size_t>(natural >> 8U) * nxy;
                        target.clear_vector(origins[i / BN] + local);
                    }
                } else {
                    // The caller may pass a naturally aligned T subview, not
                    // a 16-byte-aligned allocation base. No permutation is
                    // needed here either, but its stores must remain scalar.
                    for (uint32_t i = threadIdx.x; i < elements; i += blockDim.x) {
                        const uint32_t natural = i & (BN - 1U);
                        const size_t local = (natural & 15U) +
                            static_cast<size_t>((natural >> 4U) & 15U) * direct_nx +
                            static_cast<size_t>(natural >> 8U) * nxy;
                        target[origins[i / BN] + local] = static_cast<DirectT>(0);
                    }
                }
            } else if (store_layout == 3) {
                const size_t nxy = static_cast<size_t>(direct_nx) * direct_ny;
                const uint32_t first_bi = elem_base >> 12U;
                const size_t origin0 = target.origin(first_bi, direct_nx, direct_ny, 16U);
                const size_t origin1 = target.origin(first_bi + 1U, direct_nx, direct_ny, 16U);
                for (uint32_t i = threadIdx.x * 4U; i < elements; i += blockDim.x * 4U) {
                    const uint32_t natural = i & 4095U;
                    const uint32_t x = natural & 15U;
                    const uint32_t y = (natural >> 4U) & 15U;
                    const uint32_t z = natural >> 8U;
                    target.clear_vector((i < 4096U ? origin0 : origin1) +
                                 x + static_cast<size_t>(y) * direct_nx +
                                 static_cast<size_t>(z) * nxy);
                }
            } else {
                const bool full_layout = direct_nx % 16U == 0U && direct_ny % 16U == 0U &&
                                         direct_nz % direct_block_z == 0U;
                if (full_layout) {
                    const uint32_t block_n = 16U * 16U * direct_block_z;
                    if ((ELEMS_PER_CHUNK % block_n) == 0U) {
                        auto* const origins = reinterpret_cast<size_t*>(expanded);
                        const uint32_t first_bi = elem_base / block_n;
                        const uint32_t bricks = (elements + block_n - 1U) / block_n;
                        if (threadIdx.x < bricks)
                            origins[threadIdx.x] = target.origin(first_bi + threadIdx.x,
                                direct_nx, direct_ny, direct_block_z);
                        __syncthreads();
                        constexpr uint32_t width = sizeof(uint4) / sizeof(DirectT);
                        for (uint32_t i = threadIdx.x * width; i < elements; i += blockDim.x * width) {
                            const uint32_t pos = elem_base + i;
                            const uint32_t bi = pos / block_n;
                            const uint32_t natural = pos - bi * block_n;
                            const size_t offset = origins[bi - first_bi] +
                                (natural & 15U) + static_cast<size_t>((natural >> 4U) & 15U) * direct_nx +
                                static_cast<size_t>(natural >> 8U) * direct_nx * direct_ny;
                            target.clear_vector(offset);
                        }
                        return;
                    }
                    for (uint32_t i = threadIdx.x; i < elements; i += blockDim.x) {
                        const uint32_t pos = elem_base + i;
                        const uint32_t bi = pos / block_n;
                        const uint32_t rank = pos - bi * block_n;
                        target[target.origin(
                            bi, direct_nx, direct_ny, direct_block_z) +
                            direct_offset[rank]] = static_cast<DirectT>(0);
                    }
                } else {
                    auto* const runs = reinterpret_cast<ReorderWarp*>(expanded);
                    build_reorder_warps<true>(runs, elem_base, elements,
                        direct_nx, direct_ny, direct_nz, direct_block_z);
                    const uint32_t lane = threadIdx.x & 31U;
                    for (uint32_t warp_i = threadIdx.x & ~31U; warp_i < elements;
                         warp_i += blockDim.x) {
                        const uint32_t valid = min(32U, elements - warp_i);
                        const auto& run=runs[warp_i >> 5U];
                        constexpr unsigned width=16/sizeof(DirectT);
                        if((run.span&0x80000000U) && (run.span&0x7fffffffU)>=32 && valid==32 &&
                           ((direct_nx|run.table_rank)&(width-1U))==0 &&
                           (reinterpret_cast<uintptr_t>(direct_coeff+run.origin)&15U)==0) {
                            if(lane<32U/width) {
                                unsigned local=run.table_rank+lane*width;
                                size_t at=run.origin+(local&15U)+size_t((local>>4U)&15U)*direct_nx+size_t(local>>8U)*direct_nx*direct_ny;
                                target.clear_vector(at);
                            }
                            continue;
                        }
                        const size_t destination = reordered_warp_index<true>(
                            runs[warp_i >> 5U], elem_base + warp_i,
                            valid, direct_nx, direct_ny, direct_nz, direct_block_z, direct_offset,
                            elem_base, elements);
                        if (lane < valid) target[destination] = static_cast<DirectT>(0);
                    }
                }
            }
        } else {
            auto* destination64 = reinterpret_cast<uint64_t*>(output + base);
            for (uint32_t i = threadIdx.x; i < raw_bytes / 8u; i += blockDim.x)
                destination64[i] = 0;
            for (uint32_t i = (raw_bytes & ~7u) + threadIdx.x; i < raw_bytes; i += blockDim.x)
                output[base + i] = 0;
            {
                const uint32_t words = (raw_bytes / 2u + 31u) / 32u;
                const uint32_t word_base = base / 2u / 32u;
                for (uint32_t i = threadIdx.x; i < words; i += blockDim.x)
                    sign_bitmap[word_base + i] = 0;
            }
        }
        return;
    }

    const byte* source = payload + chunk_begin;
    for (uint32_t i = threadIdx.x; i < stored_bytes; i += blockDim.x)
        encoded[i] = source[i];
    const byte* const decoded = encoded;
    if (stored_bytes < raw_bytes && threadIdx.x == 0) {
        encoded[stored_bytes] = static_cast<byte>(raw_bytes);
        encoded[stored_bytes + 1u] = static_cast<byte>(raw_bytes >> 8u);
    }
    __syncthreads();
    if (stored_bytes < raw_bytes) {
        int compressed_bytes = static_cast<int>(stored_bytes + 2u);
        if (WALTZ_DCU_TUNED && raw_bytes == CS && stored_bytes >= 4) {
            rze_full(encoded, stored_bytes, expanded, temp);
            compressed_bytes = CS;
        } else {
            d_iRZE_1(compressed_bytes, encoded, expanded, temp);
        }
        __syncthreads();
        d_iBIT_2(compressed_bytes, expanded, encoded, temp);
        __syncthreads();
    }

    if constexpr (DirectLayout == 0) {
        auto* destination64 = reinterpret_cast<uint64_t*>(output + base);
        const auto* decoded64 = reinterpret_cast<const uint64_t*>(decoded);
        for (uint32_t i = threadIdx.x; i < raw_bytes / 8u; i += blockDim.x)
            destination64[i] = decoded64[i];
        for (uint32_t i = (raw_bytes & ~7u) + threadIdx.x; i < raw_bytes; i += blockDim.x)
            output[base + i] = decoded[i];
    }

    {
        __syncthreads();
        // Each warp owns 512 contiguous magnitudes. A block prefix gives the
        // warp's sign-stream base; ballots then consume 32 adjacent elements
        // at a time and publish the natural 32-bit sign bitmap.
        const auto* mag = reinterpret_cast<const uint16_t*>(decoded);
        const uint32_t elements = raw_bytes / sizeof(uint16_t);
        const byte* packed_sign = source + stored_bytes;
#if WALTZ_DCU_TUNED
        expand_sign_groups(mag, elements, packed_sign, sign_bytes, temp);
        const auto* sign_words = reinterpret_cast<const uint32_t*>(temp);
#else
        const uint32_t lane = threadIdx.x & 31U;
        const uint32_t warp = threadIdx.x >> 5U;
        const uint32_t start = warp * (32U * ITEMS_PER_THREAD) + lane;
        uint32_t nonzero = 0;
#pragma unroll 4
        for (uint32_t j = ITEMS_PER_THREAD; j--;) {
            const unsigned i = start + j * 32u;
            nonzero = (nonzero << 1) | unsigned(i < elements && mag[i] != 0);
        }
        const uint32_t local_nnz = __popc(nonzero);
        // Only the starting sign rank of each warp is needed by the decoder.
        // Reuse expanded after magnitude unpack, separately from the sign bitmap.
        auto* warp_counts = reinterpret_cast<uint32_t*>(expanded);
#if __CUDA_ARCH__ >= 800
        const uint32_t warp_nnz = __reduce_add_sync(0xffffffffU, local_nnz);
#else
        uint32_t warp_nnz = local_nnz;
        for (int d = 16; d; d >>= 1) warp_nnz += dcu_shfl_xor( warp_nnz, d);
#endif
        if (lane == 0) warp_counts[warp] = warp_nnz;
        __syncthreads();
        uint32_t rank = lane < warp ? warp_counts[lane] : 0U;
#if __CUDA_ARCH__ >= 800
        rank = __reduce_add_sync(0xffffffffU, rank);
#else
        for (int d = 16; d; d >>= 1) rank += dcu_shfl_xor( rank, d);
#endif
        auto* const sign_words = reinterpret_cast<uint32_t*>(temp);
        if (!dcu_any32( nonzero)) {
            if (lane < ITEMS_PER_THREAD) sign_words[warp * ITEMS_PER_THREAD + lane] = 0;
        } else {
#pragma unroll
            for (uint32_t j = 0; j < ITEMS_PER_THREAD; ++j) {
                const bool nz = (nonzero >> j) & 1U;
                const uint32_t nz_mask = dcu_ballot32( nz);
                uint32_t neg_mask = 0;
                if (nz_mask) {
                    const uint32_t pos = rank + __popc(nz_mask & ((1U << lane) - 1U));
                    const bool neg = nz && ((packed_sign[pos >> 3U] >> (pos & 7U)) & 1U) != 0;
                    neg_mask = dcu_ballot32( neg);
                    rank += __popc(nz_mask);
                }
                if (lane == 0U) sign_words[warp * ITEMS_PER_THREAD + j] = neg_mask;
            }
        }
#endif
        __syncthreads();
        if constexpr (DirectLayout == 2) {
            store_plane_chunks<false>(direct_coeff,direct_offset,direct_nx,base/2,elements,mag,
                                      reinterpret_cast<const uint16_t*>(temp),direct_q);
        } else if constexpr (DirectLayout != 0) {
            const uint32_t elem_base = base / sizeof(uint16_t);
            if (store_layout == 2) {
                // A 16x16x2 brick has exactly one thread per natural element.
                // Invert the access direction so stores are row-major for every
                // aligned volume, independent of its global dimensions.
                auto* const negative_words = reinterpret_cast<uint16_t*>(temp);
                constexpr uint32_t BN = 16U * 16U * 2U;
                const uint32_t natural = threadIdx.x;
                const uint32_t source_rank = rank_16x16x2(natural);
                const uint32_t x = natural & 15U;
                const uint32_t y = (natural >> 4U) & 15U;
                const uint32_t z = natural >> 8U;
                const size_t natural_offset = x + static_cast<size_t>(y) * direct_nx +
                                              static_cast<size_t>(z) * direct_nx * direct_ny;
                uint32_t source_i = source_rank;
                const uint32_t nbx = direct_nx >> 4U;
                const uint32_t nby = direct_ny >> 4U;
                const size_t nxy = static_cast<size_t>(direct_nx) * direct_ny;
                const uint32_t first_bi = elem_base / BN;
                uint32_t bx = first_bi % nbx;
                const uint32_t byz = first_bi / nbx;
                uint32_t by = byz % nby;
                size_t brick_origin = static_cast<size_t>(bx * 16U) +
                                      static_cast<size_t>(by * 16U) * direct_nx +
                                      static_cast<size_t>(byz / nby * 2U) * nxy;
                for (uint32_t i = threadIdx.x; i < elements;
                     i += blockDim.x, source_i += BN) {
                    const uint32_t source_word = negative_words[source_i >> 4U];
                    const bool negative = ((source_word >> (source_i & 15U)) & 1U) != 0U;
                    const size_t destination = (route == LowRouting::PerBrick ? target.origin((elem_base+i)/BN,direct_nx,direct_ny,2U) : brick_origin) + natural_offset;
                    const DirectT value = static_cast<DirectT>(mag[source_i]) * direct_q;
                    target[destination] = negative ? -value : value;
                    if (++bx < nbx) {
                        brick_origin += 16U;
                    } else {
                        bx = 0U;
                        if (++by < nby) {
                            brick_origin += static_cast<size_t>(16U) * direct_nx -
                                            static_cast<size_t>(nbx - 1U) * 16U;
                        } else {
                            by = 0U;
                            brick_origin += 2U * nxy -
                                            static_cast<size_t>(nby - 1U) * 16U * direct_nx -
                                            static_cast<size_t>(nbx - 1U) * 16U;
                        }
                    }
                }
            } else if (store_layout == 3) {
                // Decode/sign extraction naturally owns Morton-contiguous data.
                // Re-index the shared-memory reads instead so each warp writes
                // row-major XYZ coefficients.  This trades a few integer bit
                // operations for fully coalesced output stores and removes the
                // global rank->offset table read on complete deep bricks.
                auto* const negative_words = reinterpret_cast<uint16_t*>(temp);
                const size_t nxy = static_cast<size_t>(direct_nx) * direct_ny;
                const uint32_t first_bi = elem_base >> 12U;
                const size_t origin0 = target.origin(first_bi, direct_nx, direct_ny, 16U);
                const size_t origin1 = target.origin(first_bi + 1U, direct_nx, direct_ny, 16U);
                for (uint32_t i = threadIdx.x; i < elements; i += blockDim.x) {
                    const uint32_t natural = i & 4095U;
                    const uint32_t source_rank =
                        rank_16x16_power2_z(natural, 16U);
                    const uint32_t source_i = (i & ~4095U) + source_rank;
                    const uint32_t sign_word = negative_words[source_i >> 4U];
                    const bool negative = ((sign_word >> (source_i & 15U)) & 1U) != 0U;
                    const DirectT value = static_cast<DirectT>(mag[source_i]) * direct_q;
                    const uint32_t x = natural & 15U;
                    const uint32_t y = (natural >> 4U) & 15U;
                    const uint32_t z = natural >> 8U;
                    const size_t destination =
                        (i < 4096U ? origin0 : origin1) + x +
                        static_cast<size_t>(y) * direct_nx + static_cast<size_t>(z) * nxy;
                    target[destination] = negative ? -value : value;
                }
            } else {
                const bool full_layout = direct_nx % 16U == 0U && direct_ny % 16U == 0U &&
                                         direct_nz % direct_block_z == 0U;
                if (full_layout) {
                    // Adjacent lanes handle adjacent Morton ranks. Cache each
                    // brick origin once, independently of the rank-offset table.
                    auto* const negative_words = reinterpret_cast<uint16_t*>(temp);
                    const uint32_t block_n = 16U * 16U * direct_block_z;
                    auto* const origins = reinterpret_cast<size_t*>(expanded);
                    const uint32_t first_bi = elem_base / block_n;
                    const uint32_t bricks = (elem_base + elements - 1U) / block_n - first_bi + 1U;
                    if (threadIdx.x < bricks)
                        origins[threadIdx.x] = target.origin(first_bi + threadIdx.x,
                            direct_nx, direct_ny, direct_block_z);
                    __syncthreads();
                    for (uint32_t i = threadIdx.x; i < elements; i += blockDim.x) {
                        const uint32_t pos = elem_base + i;
                        const uint32_t bi = pos / block_n;
                        const uint32_t rank = pos - bi * block_n;
                        const uint32_t sign_word = negative_words[i >> 4U];
                        const bool negative = ((sign_word >> (i & 15U)) & 1U) != 0U;
                        const DirectT value = static_cast<DirectT>(mag[i]) * direct_q;
                        const size_t origin = origins[bi - first_bi];
                        target[origin + direct_offset[rank]] = negative ? -value : value;
                    }
                } else {
                    // Unpack signs locally, then redistribute stores so adjacent
                    // lanes own adjacent ranks, for regular and short edge bricks.
                    auto* const negative_words = reinterpret_cast<uint16_t*>(temp);
                    const uint32_t lane = threadIdx.x & 31U;
                    auto* const runs = reinterpret_cast<ReorderWarp*>(expanded);
                    build_reorder_warps(runs, elem_base, elements,
                        direct_nx, direct_ny, direct_nz, direct_block_z);
                    for (uint32_t warp_i = threadIdx.x & ~31U; warp_i < elements;
                         warp_i += blockDim.x) {
                        const uint32_t valid = min(32U, elements - warp_i);
                        const size_t destination = reordered_warp_index(
                            runs[warp_i >> 5U], elem_base + warp_i,
                            valid, direct_nx, direct_ny, direct_nz, direct_block_z, direct_offset);
                        if (lane < valid) {
                            const uint32_t i = warp_i + lane;
                            const uint32_t sign_word = negative_words[i >> 4U];
                            const DirectT value = static_cast<DirectT>(mag[i]) * direct_q;
                            target[destination] =
                                ((sign_word >> (i & 15U)) & 1U) ? -value : value;
                        }
                    }
                }
            }
        } else {
            const uint32_t words = (elements + 31U) >> 5U;
            for (uint32_t i = threadIdx.x; i < words; i += blockDim.x)
                sign_bitmap[(base / 2U / 32U) + i] = sign_words[i];
        }
        (void)sign_bytes;
    }
}

void release() {
    if (WZPConfig::device >= 0) {
        int previous = 0;
        hipGetDevice(&previous);
        hipSetDevice(WZPConfig::device);
        // slots owns the allocation. The four other device pointers are views.
        hipFree(WZPConfig::slots);
        if (WZPConfig::timing_begin)
            hipEventDestroy(WZPConfig::timing_begin);
        if (WZPConfig::timing_end)
            hipEventDestroy(WZPConfig::timing_end);
        hipSetDevice(previous);
    }
    if (WZPConfig::host_results)
        hipHostFree(WZPConfig::host_results);
    WZPConfig::device = -1;
    WZPConfig::capacity_n = 0;
    WZPConfig::slots = WZPConfig::sign_slots = WZPConfig::cmpdata = nullptr;
    WZPConfig::blob_capacity = 0;
    WZPConfig::group_done = nullptr;
    WZPConfig::group_carry = nullptr;
    WZPConfig::host_results = nullptr;
    WZPConfig::timing_begin = WZPConfig::timing_end = nullptr;
    WZPConfig::signed_payload_offset = 0;
}

void reserve(uint32_t n, hipStream_t stream) {
    int device = -1;
    const auto device_status = hipGetDevice(&device);
    if (device_status != hipSuccess) throw std::runtime_error(hipGetErrorString(device_status));
    if (!n || (WZPConfig::device == device && WZPConfig::capacity_n >= n)) return;
    release();
    WZPConfig::device = device;
    const size_t chunks = 1 + (size_t(n) - 1) / ELEMS_PER_CHUNK;
    const size_t groups = (chunks + GROUP_CHUNKS - 1) / GROUP_CHUNKS;
    const auto aligned = [](size_t bytes) { return (bytes + 255U) & ~size_t(255U); };
    const size_t signs_at = chunks * CS;
    const size_t blob_at = signs_at + chunks * SIGN_SLOT_BYTES;
    const size_t blob_bytes = groups * (sizeof(uint32_t)+2) + chunks * 3 + size_t(n) * 2 + (size_t(n) + 7) / 8;
    const size_t done_at = blob_at + aligned(blob_bytes) + aligned(chunks*3);
    const size_t carry_at = done_at + aligned(groups * sizeof(uint32_t));
    const size_t total = carry_at + groups * sizeof(unsigned long long);
    auto check = [](hipError_t status) {
        if (status != hipSuccess) {
            release();
            throw std::runtime_error(hipGetErrorString(status));
        }
    };
    int compute_units = 0;
    check(hipDeviceGetAttribute(&compute_units, hipDeviceAttributeMultiprocessorCount, device));
    WZPConfig::workers = 2u * static_cast<unsigned>(compute_units);
    check(hipMalloc(&WZPConfig::slots, total));
    WZPConfig::sign_slots = WZPConfig::slots + signs_at;
    WZPConfig::cmpdata = WZPConfig::slots + blob_at;
    WZPConfig::blob_capacity = blob_bytes;
    WZPConfig::group_done = reinterpret_cast<uint32_t*>(WZPConfig::slots + done_at);
    WZPConfig::group_carry = reinterpret_cast<unsigned long long*>(WZPConfig::slots + carry_at);
    check(hipHostMalloc(&WZPConfig::host_results, 2 * sizeof(uint32_t)));
    check(hipEventCreate(&WZPConfig::timing_begin));
    check(hipEventCreate(&WZPConfig::timing_end));
    check(hipMemsetAsync(WZPConfig::group_done, 0, groups * sizeof(uint32_t), stream));
    reset_counter_kernel<<<1, 1, 0, stream>>>();
    check(hipGetLastError());
    check(hipStreamSynchronize(stream));
    WZPConfig::capacity_n = n;
}

void decode_impl(const void* cmpdata,
                 uint32_t n,
                 uint16_t* output,
                 uint32_t* sign_bitmap,
                 double* ms,
                 hipStream_t stream) {
    reserve(n, stream);
    const uint32_t output_bytes = n * sizeof(uint16_t);
    const uint32_t chunks = (output_bytes + CS - 1u) / CS;
    const uint32_t groups = (chunks + GROUP_CHUNKS - 1u) / GROUP_CHUNKS;
    hipEventRecord(WZPConfig::timing_begin, stream);
    decode_kernel<><<<chunks, TPB, 0, stream>>>(static_cast<const byte*>(cmpdata),
                                                        chunks,
                                                        groups,
                                                        output_bytes,
                                                        reinterpret_cast<byte*>(output),
                                                        sign_bitmap);
    hipEventRecord(WZPConfig::timing_end, stream);
    if (ms) {
        hipEventSynchronize(WZPConfig::timing_end);
        float elapsed = 0;
        hipEventElapsedTime(&elapsed, WZPConfig::timing_begin, WZPConfig::timing_end);
        *ms = elapsed;
    }
    hipGetLastError();
}

// One warp proves an inverse-Z tile's columns zero across a 16-row band.
// The flags are expanded to the exact inverse tile order, leaving only one
// flag read and one branch in the synthesis kernel. Nonempty chunk overlap
// conservatively prevents skipping; edge brick sizes remain exact.
__global__ void build_xy_nonzero_kernel(const byte* cmpdata, uint32_t chunks, uint32_t groups,
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t bz, uint32_t* flags, uint32_t columns) {
    const uint32_t nbx = (nx + columns - 1U) / columns;
    const uint32_t nby = (ny + 15U) / 16U;
    const uint32_t b = (blockIdx.x * blockDim.x + threadIdx.x) / 32U;
    const uint32_t lane = threadIdx.x & 31U;
    if (b >= nbx * nby) return;
    const uint32_t tile_x = b % nbx;
    const uint32_t x0 = tile_x * columns;
    const uint32_t y0 = (b / nbx) * 16U;
    const bool coarse_low = x0 < nx - (nx >> 1U) && y0 < ny - (ny >> 1U);
    const uint32_t first_x = (x0 / 16U) * 16U;
    const uint32_t end_x = min(nx, ((x0 + min(columns, nx - x0) + 15U) / 16U) * 16U);
    const uint32_t dx = end_x - first_x, dy = min(16U, ny - y0);
    const size_t nxy = static_cast<size_t>(nx) * ny;
    const byte* metadata = cmpdata + static_cast<size_t>(groups) * sizeof(uint32_t);
    // bit 0: low-Z may be nonzero; bit 1: high-Z may be nonzero.
    // Coarser inverse levels can change only low-Z in the protected XY region.
    uint32_t nonzero = coarse_low ? 1U : 0U;
    const uint32_t low_z = nz - (nz >> 1U);
    for (uint32_t z0 = lane * bz; z0 < nz; z0 += 32U * bz) {
        const uint32_t dz = min(bz, nz - z0);
        const size_t begin = nxy * z0 + static_cast<size_t>(nx) * dz * y0 +
            static_cast<size_t>(dy) * dz * first_x;
        const uint32_t first = static_cast<uint32_t>(begin / ELEMS_PER_CHUNK);
        const uint32_t last = static_cast<uint32_t>(
            (begin + static_cast<size_t>(dx) * dy * dz - 1U) / ELEMS_PER_CHUNK);
        for (uint32_t chunk = first; chunk <= last; ++chunk) {
            uint32_t off=chunk<chunks?reinterpret_cast<const unsigned*>(cmpdata)[chunk/16]:0xffffffffU;
            unsigned mask=off==0xffffffffU?0:metadata[off]+(unsigned(metadata[off+1])<<8);
            if (chunk >= chunks || ((mask>>(chunk%16))&1))
                nonzero |= (z0 < low_z ? 1U : 0U) | (z0 + dz > low_z ? 2U : 0U);
        }
    }
    const uint32_t low_nonzero = dcu_ballot32( (nonzero & 1U) != 0U);
    const uint32_t high_nonzero = dcu_ballot32( (nonzero & 2U) != 0U);
    if (lane < 16U && y0 + lane < ny)
        flags[(y0 + lane) * nbx + tile_x] = (low_nonzero ? 1U : 0U) | (high_nonzero ? 2U : 0U);
}

template <LowRouting Route = LowRouting::Linear, typename DirectT>
void decode_reordered_impl(const void* cmpdata,
                           uint32_t n,
                           DirectT* output,
                           const uint32_t* offset_table,
                           DirectT q,
                           dim3 dims,
                           uint32_t block_z,
                           double* ms,
                           hipStream_t stream,
                           uint32_t* xy_nonzero, uint32_t zero_columns,DirectT* coarse=nullptr) {
    reserve(n, stream);
    const uint32_t output_bytes = n * sizeof(uint16_t);
    const uint32_t chunks = (output_bytes + CS - 1u) / CS;
    const uint32_t groups = (chunks + GROUP_CHUNKS - 1u) / GROUP_CHUNKS;
    hipEventRecord(WZPConfig::timing_begin, stream);
    if (xy_nonzero != nullptr) {
        const uint32_t xy_bricks = ((dims.x + zero_columns - 1U) / zero_columns) * ((dims.y + 15U) / 16U);
        build_xy_nonzero_kernel<<<(xy_bricks + 7U) / 8U, 256, 0, stream>>>(
            static_cast<const byte*>(cmpdata), chunks, groups,
            dims.x, dims.y, dims.z, block_z, xy_nonzero, zero_columns);
    }
    const bool aligned_bz2 = block_z == 2U && dims.x % 16U == 0U && dims.y % 16U == 0U &&
                             dims.z % 2U == 0U;
    const bool full_layout = dims.x % 16U == 0U && dims.y % 16U == 0U &&
                             dims.z % block_z == 0U;
    const bool natural_store = full_layout && block_z == 16U;
    if (Route==LowRouting::Linear && dims.z==1 && block_z==1 && !(dims.y&15u) && dims.x<=UINT32_MAX/16) {
        decode_kernel<2,DirectT><<<chunks,TPB,0,stream>>>(static_cast<const byte*>(cmpdata),
            chunks,groups,output_bytes,nullptr,nullptr,output,offset_table,q,dims.x,dims.y,1,1);
    } else if (aligned_bz2)
        decode_kernel<1,DirectT><<<chunks, TPB, 0, stream>>>(static_cast<const byte*>(cmpdata),
                                                           chunks,
                                                           groups,
                                                           output_bytes,
                                                           nullptr,
                                                           nullptr,
                                                           output,
                                                           offset_table,
                                                           q,
                                                           dims.x,
                                                           dims.y,
                                                           dims.z,
                                                           block_z,coarse,Route,2);
    else {
        bool launched = false;
        if constexpr (std::is_same_v<DirectT, float>) {
            if (natural_store) {
                decode_kernel<1,DirectT><<<chunks, TPB, 0, stream>>>(
                    static_cast<const byte*>(cmpdata), chunks, groups, output_bytes, nullptr, nullptr,
                    output, offset_table, q, dims.x, dims.y, dims.z, block_z,coarse,Route,3);
                launched = true;
            }
        }
        if (!launched)
            decode_kernel<1,DirectT><<<chunks, TPB, 0, stream>>>(
                static_cast<const byte*>(cmpdata), chunks, groups, output_bytes, nullptr, nullptr,
                output, offset_table, q, dims.x, dims.y, dims.z, block_z,coarse,Route,1);
    }
    hipEventRecord(WZPConfig::timing_end, stream);
    if (ms) {
        hipEventSynchronize(WZPConfig::timing_end);
        float elapsed = 0;
        hipEventElapsedTime(&elapsed, WZPConfig::timing_begin, WZPConfig::timing_end);
        *ms = elapsed;
    }
    hipGetLastError();
}

} // namespace

size_t wzp_maxsize(uint32_t n) {
    const uint32_t chunks = (n + ELEMS_PER_CHUNK - 1u) / ELEMS_PER_CHUNK;
    const uint32_t groups = (chunks + GROUP_CHUNKS - 1u) / GROUP_CHUNKS;
    return static_cast<size_t>(groups) * (sizeof(uint32_t) + 2u) + static_cast<size_t>(chunks) * 3u +
           static_cast<size_t>(n) * sizeof(uint16_t) + (static_cast<size_t>(n) + 7u) / 8u;
}

void wzp_prealloc(uint32_t n, hipStream_t stream) {
    reserve(n, stream);
}

size_t wzp_encode_with_sign(const uint16_t* input,
                            const uint32_t* sign_bitmap,
                            uint32_t n,
                            uint32_t* nnz,
                            double* ms,
                            hipStream_t stream) {
    wzp_encode(input, sign_bitmap, n, stream);
    return wzp_encode_with_sign_finish(nnz, ms);
}

void wzp_encode_archive(const uint16_t* input, const uint32_t* sign_bitmap,
                        uint32_t n, hipStream_t stream, uint32_t* payload_bytes) {
    reserve(n, stream);
    const uint32_t input_bytes = n * sizeof(uint16_t);
    const uint32_t chunks = (input_bytes + CS - 1u) / CS;
    const uint32_t groups = (chunks + GROUP_CHUNKS - 1u) / GROUP_CHUNKS;
    const size_t metadata_offset = static_cast<size_t>(groups) * sizeof(uint32_t);
    WZPConfig::signed_payload_offset = metadata_offset;
    const byte* const raw = reinterpret_cast<const byte*>(input);
    byte* const metadata = WZPConfig::cmpdata + ((WZPConfig::blob_capacity+255u)&~size_t(255));
    hipEventRecord(WZPConfig::timing_begin, stream);
    hipMemsetAsync(WZPConfig::group_carry, 0, size_t(groups) * sizeof(unsigned long long), stream);
    const unsigned workers = WALTZ_DCU_TUNED
        ? std::min<unsigned>(chunks, WZPConfig::workers) : 512;
    encode_kernel<<<workers, TPB, 0, stream>>>(raw, input_bytes, sign_bitmap,
        WZPConfig::slots, WZPConfig::sign_slots, metadata, WZPConfig::cmpdata,
        WZPConfig::group_done, WZPConfig::group_carry, payload_bytes);

    if (!payload_bytes) {
        hipMemcpyFromSymbolAsync(WZPConfig::host_results, payload_size, sizeof(uint32_t), 0, hipMemcpyDeviceToHost, stream);
        hipMemcpyFromSymbolAsync(WZPConfig::host_results + 1, nnz_counter, sizeof(uint32_t), 0, hipMemcpyDeviceToHost, stream);
    }
    hipEventRecord(WZPConfig::timing_end, stream);
    reset_counter_kernel<<<1, 1, 0, stream>>>();
    hipGetLastError();
}

void wzp_encode(const uint16_t* input, const uint32_t* signs, uint32_t n, hipStream_t stream) {
    wzp_encode_archive(input, signs, n, stream, nullptr);
}

size_t wzp_encoded_size(uint32_t payload_bytes) {
    return WZPConfig::signed_payload_offset + size_t(payload_bytes);
}

size_t wzp_encode_with_sign_finish(uint32_t* nnz, double* ms) {
    hipEventSynchronize(WZPConfig::timing_end);
    float elapsed = 0;
    hipEventElapsedTime(&elapsed, WZPConfig::timing_begin, WZPConfig::timing_end);
    if (ms)
        *ms = elapsed;
    if (nnz)
        *nnz = WZPConfig::host_results[1];
    return wzp_encoded_size(WZPConfig::host_results[0]);
}

const void* wzp_encoded_buf() {
    return WZPConfig::cmpdata;
}

double wzp_elapsed() {
    float ms = 0;
    hipEventElapsedTime(&ms, WZPConfig::timing_begin, WZPConfig::timing_end);
    return ms;
}

double wzp_decode_elapsed() { return wzp_elapsed(); }

void wzp_decode_with_sign(const void* cmpdata,
                          uint32_t n,
                          uint16_t* output,
                          uint32_t* sign_bitmap,
                          double* ms,
                          hipStream_t stream) {
    decode_impl(cmpdata, n, output, sign_bitmap, ms, stream);
}

void wzp_decode_reordered_float(const void* cmpdata,
                                uint32_t n,
                                float* output,
                                const uint32_t* offset_table,
                                float q,
                                dim3 dims,
                                uint32_t block_z,
                                double* ms,
                                hipStream_t stream,
                                uint32_t* xy_nonzero, uint32_t zero_columns) {
    decode_reordered_impl(cmpdata, n, output, offset_table, q, dims, block_z, ms, stream, xy_nonzero, zero_columns);
}

void wzp_decode_reordered_double(const void* cmpdata,
                                 uint32_t n,
                                 double* output,
                                 const uint32_t* offset_table,
                                 double q,
                                 dim3 dims,
                                 uint32_t block_z,
                                 double* ms,
                                 hipStream_t stream,
                                 uint32_t* xy_nonzero, uint32_t zero_columns) {
    decode_reordered_impl(cmpdata, n, output, offset_table, q, dims, block_z, ms, stream, xy_nonzero, zero_columns);
}

template<class T>
void wzp_decode_dyadic(const void* archive, uint32_t n, T* workspace,
                       const uint32_t* offsets, T q, dim3 dims, uint32_t bz, hipStream_t stream) {
    // Route once per brick when no brick straddles a face of the low octant.
    const bool whole_bricks = dims.x % 32U == 0 && dims.y % 32U == 0 && dims.z % (2U * bz) == 0;
    if (whole_bricks)
        decode_reordered_impl<LowRouting::PerBrick>(archive, n, workspace, offsets, q, dims, bz,
            nullptr, stream, nullptr, 0U, workspace + n);
    else
        decode_reordered_impl<LowRouting::PerElement>(archive, n, workspace, offsets, q, dims, bz,
            nullptr, stream, nullptr, 0U, workspace + n);
}
template void wzp_decode_dyadic<float>(const void*, uint32_t, float*, const uint32_t*, float,
                                      dim3, uint32_t, hipStream_t);
template void wzp_decode_dyadic<double>(const void*, uint32_t, double*, const uint32_t*, double,
                                       dim3, uint32_t, hipStream_t);

} // namespace WALTZ::lossless
