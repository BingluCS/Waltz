#include "codec.cuh"
#include "format/Layout.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace WALTZ::lossless {

// Slot 0 is regular (16 x 16 x depth); bits 0, 1, 2 select clipped X, Y, Z extents.
template <bool Inverse>
static __global__ void morton_table(std::conditional_t<Inverse, uint32_t, uint16_t>* table,
                                    uint32_t block_depth, dim3 dims) {
    const uint32_t shape_id = blockIdx.y;
    const uint32_t nx = (shape_id & 1U) ? dims.x % 16 : 16;
    const uint32_t ny = (shape_id & 2U) ? dims.y % 16 : 16;
    const uint32_t nz = (shape_id & 4U) ? dims.z % block_depth : block_depth;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nx * ny * nz) return;

    const uint32_t x = i % nx;
    const uint32_t y = (i / nx) % ny;
    const uint32_t z = i / (nx * ny);
    const uint16_t rank = morton_rank(x, y, z, nx, ny, nz);
    table += shape_id * 256U * block_depth;
    if constexpr (Inverse)
        table[rank] = x + (y + z * dims.y) * dims.x;
    else
        table[i] = rank;
}

template <bool Inverse>
void build_morton_table(std::conditional_t<Inverse, uint32_t, uint16_t>* table,
                        uint32_t block_depth, unsigned shapes, dim3 dims, gpu::Stream stream) {
    morton_table<Inverse><<<dim3(block_depth, shapes), 256, 0, stream>>>(table, block_depth, dims);
}

template void build_morton_table<false>(uint16_t*, uint32_t, unsigned, dim3, gpu::Stream);
template void build_morton_table<true>(uint32_t*, uint32_t, unsigned, dim3, gpu::Stream);

constexpr int CS = 16 * 1024;
constexpr int TPB = 512;
constexpr uint32_t ELEMS_PER_CHUNK = CS / sizeof(uint16_t);
constexpr uint32_t GROUP_CHUNKS = 16;
constexpr uint32_t SIGN_SLOT_BYTES = ELEMS_PER_CHUNK / 8;

size_t wzp_work_bytes(uint32_t n) {
    const size_t chunks = (size_t(n) + ELEMS_PER_CHUNK - 1) / ELEMS_PER_CHUNK;
    const size_t groups = (chunks + GROUP_CHUNKS - 1) / GROUP_CHUNKS;
    return chunks * (CS + SIGN_SLOT_BYTES + 128) + align_bytes(chunks * 4, 256) +
           align_bytes(groups * sizeof(uint32_t), 256) + (groups + 1) * sizeof(unsigned long long);
}

namespace {

enum class LowRouting : uint8_t { Linear, PerElement, PerMortonBlock };
enum class StoreLayout : uint8_t { General = 1, RegularBz2 = 2, RegularBz16 = 3 };

__device__ __forceinline__ uint32_t rank_16x16x2(uint32_t natural) {
    uint32_t v = natural;
    const uint32_t pairs = (v ^ (v >> 2U)) & 0x0cU;
    v ^= pairs | (pairs << 2U);
    const uint32_t singles = (v ^ (v >> 1U)) & 0x22U;
    return v ^ singles ^ (singles << 1U);
}

__device__ __forceinline__ uint32_t rank_16x16_power2_z(uint32_t natural, uint32_t block_depth) {
    const uint32_t x = natural & 15U;
    const uint32_t y = (natural >> 4U) & 15U;
    const uint32_t z = natural >> 8U;
    const uint32_t z_bits = 31U - __clz(block_depth);
    const uint32_t z_begin = 4U - z_bits;
    uint32_t rank = 0;
    uint32_t position = 0;
#pragma unroll
    for (uint32_t bit = 0; bit < 4U; ++bit) {
        rank |= ((x >> bit) & 1U) << position++;
        rank |= ((y >> bit) & 1U) << position++;
        if (bit >= z_begin) rank |= ((z >> (bit - z_begin)) & 1U) << position++;
    }
    return rank;
}

struct ReorderWarp {
    size_t origin;
    uint32_t table_rank;
    uint32_t span;
};

template <bool Zero>
__device__ __forceinline__ ReorderWarp reorder_run(uint32_t zpos, uint32_t nx, uint32_t ny, uint32_t nz,
                                                   uint32_t block_depth, uint32_t i, uint32_t elements) {
    constexpr uint32_t BX = 16U;
    constexpr uint32_t BY = 16U;
    const size_t stridez = static_cast<size_t>(nx) * ny;
    const size_t slab_elems = stridez * block_depth;
    const uint32_t start_z = (slab_elems > 0xffffffffULL ? 0U : zpos / static_cast<uint32_t>(slab_elems)) * block_depth;
    const uint32_t dz = min(block_depth, nz - start_z);
    uint32_t rem = static_cast<uint32_t>(zpos - static_cast<size_t>(start_z) * stridez);

    const uint32_t max_by = (ny - 1U) / BY;
    const uint32_t start_y = min(rem / (nx * dz * BY), max_by) * BY;
    const uint32_t dy = min(BY, ny - start_y);
    rem -= nx * dz * start_y;

    const uint32_t max_bx = (nx - 1U) / BX;
    const uint32_t start_x = min(rem / (dy * dz * BX), max_bx) * BX;
    const uint32_t dx = min(BX, nx - start_x);
    const uint32_t rank = rem - dy * dz * start_x;

    const size_t origin = static_cast<size_t>(start_x) +
                          static_cast<size_t>(start_y) * nx +
                          static_cast<size_t>(start_z) * stridez;
    const uint32_t shape_id = uint32_t(dx != BX) |
                              (uint32_t(dy != BY) << 1U) |
                              (uint32_t(dz != block_depth) << 2U);
    uint32_t span = dx * dy * dz - rank;
    if constexpr (Zero) {
        if (shape_id == 0U && rank <= i && span <= elements - i)
            span |= 0x80000000U;
    }
    return {origin, shape_id * 256U * block_depth + rank, span};
}

__device__ __forceinline__ size_t full_morton_block_origin(
    uint32_t block_idx, uint32_t nx, uint32_t ny, uint32_t block_depth) {
    const uint32_t blocks_x = nx / 16U;
    const uint32_t blocks_y = ny / 16U;
    const uint32_t bx = block_idx % blocks_x;
    const uint32_t byz = block_idx / blocks_x;
    const uint32_t by = byz % blocks_y;
    const uint32_t bz = byz / blocks_y;
    return static_cast<size_t>(bx * 16U) +
           static_cast<size_t>(by * 16U) * nx +
           static_cast<size_t>(bz * block_depth) * nx * ny;
}

static_assert(((ELEMS_PER_CHUNK + 31U) / 32U) * sizeof(ReorderWarp) <= CS);
static_assert((ELEMS_PER_CHUNK + 31U) / 32U <= TPB);

template <bool Zero = false>
__device__ __forceinline__ void build_reorder_warps(ReorderWarp* runs, uint32_t elem_base, uint32_t elements,
                                                    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t block_depth) {
    const uint32_t i = threadIdx.x * 32U;
    if (i < elements)
        runs[threadIdx.x] = reorder_run<Zero>(elem_base + i, nx, ny, nz, block_depth, i, elements);
    __syncthreads();
}

template <bool Zero = false>
__device__ __forceinline__ size_t reordered_warp_index(ReorderWarp run, uint32_t warp_pos, uint32_t valid,
                                                       uint32_t nx, uint32_t ny, uint32_t nz, uint32_t block_depth,
                                                       const uint32_t* __restrict__ offsets,
                                                       uint32_t chunk_base = 0U, uint32_t elements = 0U) {
    uint32_t lane = threadIdx.x & 31U;
    if (lane >= valid) return 0;
    const uint32_t span = Zero ? (run.span & 0x7fffffffU) : run.span;
    if (valid > span) {
        const uint32_t pos = warp_pos + lane;
        run = reorder_run<Zero>(pos, nx, ny, nz, block_depth, pos - chunk_base, elements);
        lane = 0;
    }
    const uint32_t rank = run.table_rank + lane;
    if constexpr (Zero) {
        if (run.span & 0x80000000U)
            return run.origin + (rank & 15U) +
                   size_t((rank >> 4U) & 15U) * nx +
                   size_t(rank >> 8U) * nx * ny;
    }
    return run.origin + offsets[rank];
}

template <class T>
struct CoefficientTarget {
    T* coefficients;
    T* coarse;
    dim3 dims;
    LowRouting route;

    __device__ __forceinline__ size_t origin(uint32_t block_idx, uint32_t nx, uint32_t ny, uint32_t block_depth) const {
        if (route != LowRouting::PerMortonBlock)
            return full_morton_block_origin(block_idx, nx, ny, block_depth);
        const uint32_t blocks_x = nx / 16U;
        const uint32_t blocks_y = ny / 16U;
        const uint32_t yz = block_idx / blocks_x;
        const uint32_t bx = block_idx - yz * blocks_x;
        const uint32_t iz = yz / blocks_y;
        const uint32_t by = yz - iz * blocks_y;
        const size_t logical = bx * 16U + size_t(by * 16U) * nx + size_t(iz * block_depth) * nx * ny;
        const bool in_low = bx < blocks_x / 2U && by < blocks_y / 2U && iz < (dims.z / block_depth) / 2U;
        return logical + (in_low ? size_t(coarse - coefficients) : 0U);
    }

    __device__ __forceinline__ T& operator[](size_t pos) const {
        if (route == LowRouting::PerElement)
            return *dyadic_coefficient(coefficients, coarse, dims, static_cast<uint32_t>(pos));
        return coefficients[pos];
    }

    __device__ __forceinline__ void clear_vector(size_t pos) const {
        constexpr unsigned vec_width = 16 / sizeof(T);
        bool use_scalar = (reinterpret_cast<uintptr_t>(coefficients) & 15U) != 0;
        if (route == LowRouting::PerElement) {
            use_scalar |= (reinterpret_cast<uintptr_t>(coarse) & 15U) != 0 ||
                          ((dims.x | (dims.x - dims.x / 2U)) & (vec_width - 1U)) != 0;
        }
        if (use_scalar) {
#pragma unroll
            for (unsigned i = 0; i < vec_width; ++i)
                (*this)[pos + i] = T(0);
            return;
        }
        *reinterpret_cast<uint4*>(&(*this)[pos]) = make_uint4(0, 0, 0, 0);
    }
};

// Zero an empty chunk in the fused WZP decoder.
template <class T>
__device__ __forceinline__ void clear_decoded_chunk(
    const CoefficientTarget<T>& target, T* coefficients, const uint32_t* offsets,
    uint8_t* scratch, uint32_t elem_base, uint32_t elements,
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t block_depth, StoreLayout layout) {
    const size_t stridez = static_cast<size_t>(nx) * ny;
    if (layout == StoreLayout::RegularBz2) {
        constexpr uint32_t block_elems = 16U * 16U * 2U;
        const uint32_t first_block = elem_base / block_elems;
        const uint32_t block_count = elements / block_elems;
        auto* const origins = reinterpret_cast<size_t*>(scratch);
        if (threadIdx.x < block_count)
            origins[threadIdx.x] = target.origin(first_block + threadIdx.x, nx, ny, 2U);
        __syncthreads();

        constexpr uint32_t vec_width = sizeof(uint4) / sizeof(T);
        if ((reinterpret_cast<uintptr_t>(coefficients) & 15U) == 0U) {
            for (uint32_t i = threadIdx.x * vec_width; i < elements; i += blockDim.x * vec_width) {
                const uint32_t natural = i & (block_elems - 1U);
                const size_t local = (natural & 15U) +
                                     static_cast<size_t>((natural >> 4U) & 15U) * nx +
                                     static_cast<size_t>(natural >> 8U) * stridez;
                target.clear_vector(origins[i / block_elems] + local);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < elements; i += blockDim.x) {
                const uint32_t natural = i & (block_elems - 1U);
                const size_t local = (natural & 15U) +
                                     static_cast<size_t>((natural >> 4U) & 15U) * nx +
                                     static_cast<size_t>(natural >> 8U) * stridez;
                target[origins[i / block_elems] + local] = T(0);
            }
        }
    } else if (layout == StoreLayout::RegularBz16) {
        // A 4096-coefficient P8 chunk covers one 16 x 16 x 16 Morton block.
        const size_t origin = target.origin(elem_base / 4096U, nx, ny, 16U);
        for (uint32_t natural = threadIdx.x * 4U; natural < 4096U; natural += TPB * 4U) {
            const size_t local = (natural & 15U) +
                                 static_cast<size_t>((natural >> 4U) & 15U) * nx +
                                 static_cast<size_t>(natural >> 8U) * stridez;
            target.clear_vector(origin + local);
        }
    } else {
        const bool full_layout = nx % 16U == 0U && ny % 16U == 0U && nz % block_depth == 0U;
        if (full_layout) {
            const uint32_t block_elems = 16U * 16U * block_depth;
            if ((ELEMS_PER_CHUNK % block_elems) == 0U) {
                auto* const origins = reinterpret_cast<size_t*>(scratch);
                const uint32_t first_block = elem_base / block_elems;
                const uint32_t block_count = (elements + block_elems - 1U) / block_elems;
                if (threadIdx.x < block_count)
                    origins[threadIdx.x] = target.origin(first_block + threadIdx.x, nx, ny, block_depth);
                __syncthreads();

                constexpr uint32_t vec_width = sizeof(uint4) / sizeof(T);
                for (uint32_t i = threadIdx.x * vec_width; i < elements; i += blockDim.x * vec_width) {
                    const uint32_t pos = elem_base + i;
                    const uint32_t block_idx = pos / block_elems;
                    const uint32_t natural = pos - block_idx * block_elems;
                    const size_t offset = origins[block_idx - first_block] + (natural & 15U) +
                                          static_cast<size_t>((natural >> 4U) & 15U) * nx +
                                          static_cast<size_t>(natural >> 8U) * stridez;
                    target.clear_vector(offset);
                }
            } else {
                for (uint32_t i = threadIdx.x; i < elements; i += blockDim.x) {
                    const uint32_t pos = elem_base + i;
                    const uint32_t block_idx = pos / block_elems;
                    const uint32_t rank = pos - block_idx * block_elems;
                    target[target.origin(block_idx, nx, ny, block_depth) + offsets[rank]] = T(0);
                }
            }
        } else {
            auto* const runs = reinterpret_cast<ReorderWarp*>(scratch);
            build_reorder_warps<true>(runs, elem_base, elements, nx, ny, nz, block_depth);
            const uint32_t lane = threadIdx.x & 31U;
            for (uint32_t warp_i = threadIdx.x & ~31U; warp_i < elements; warp_i += blockDim.x) {
                const uint32_t valid = min(32U, elements - warp_i);
                const ReorderWarp& run = runs[warp_i >> 5U];
                constexpr unsigned vec_width = 16 / sizeof(T);
                const bool can_clear_vec = (run.span & 0x80000000U) &&
                                           (run.span & 0x7fffffffU) >= 32 &&
                                           valid == 32 &&
                                           ((nx | run.table_rank) & (vec_width - 1U)) == 0 &&
                                           (reinterpret_cast<uintptr_t>(coefficients + run.origin) & 15U) == 0;
                if (can_clear_vec) {
                    if (lane < 32U / vec_width) {
                        const unsigned local = run.table_rank + lane * vec_width;
                        const size_t at = run.origin + (local & 15U) +
                                          size_t((local >> 4U) & 15U) * nx +
                                          size_t(local >> 8U) * stridez;
                        target.clear_vector(at);
                    }
                } else {
                    const size_t dst = reordered_warp_index<true>(
                        run, elem_base + warp_i, valid, nx, ny, nz, block_depth, offsets, elem_base, elements);
                    if (lane < valid) target[dst] = T(0);
                }
            }
        }
    }
}

// Dequantize and scatter a decoded chunk in inverse Morton order.
template <class T>
__device__ __forceinline__ void store_decoded_chunk(
    const CoefficientTarget<T>& target, const uint16_t* mag, const uint16_t* signs,
    const uint32_t* offsets, uint8_t* scratch, T q,
    uint32_t elem_base, uint32_t elements,
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t block_depth,
    LowRouting route, StoreLayout layout) {
    const size_t stridez = static_cast<size_t>(nx) * ny;
    if (layout == StoreLayout::RegularBz2) {
        constexpr uint32_t block_elems = 16U * 16U * 2U;
        const uint32_t natural = threadIdx.x;
        const uint32_t source_rank = rank_16x16x2(natural);
        const size_t natural_offset = (natural & 15U) +
                                      static_cast<size_t>((natural >> 4U) & 15U) * nx +
                                      static_cast<size_t>(natural >> 8U) * stridez;
        uint32_t source_i = source_rank;
        const uint32_t blocks_x = nx >> 4U;
        const uint32_t blocks_y = ny >> 4U;
        const uint32_t first_block = elem_base / block_elems;
        uint32_t bx = first_block % blocks_x;
        const uint32_t byz = first_block / blocks_x;
        uint32_t by = byz % blocks_y;
        size_t block_origin = static_cast<size_t>(bx * 16U) +
                              static_cast<size_t>(by * 16U) * nx +
                              static_cast<size_t>(byz / blocks_y * 2U) * stridez;

        for (uint32_t i = threadIdx.x; i < elements; i += blockDim.x, source_i += block_elems) {
            const uint32_t sign_word = signs[source_i >> 4U];
            const bool negative = ((sign_word >> (source_i & 15U)) & 1U) != 0U;
            const size_t dst = (route == LowRouting::PerMortonBlock
                                    ? target.origin((elem_base + i) / block_elems, nx, ny, 2U)
                                    : block_origin) + natural_offset;
            const T value = static_cast<T>(mag[source_i]) * q;
            target[dst] = negative ? -value : value;

            if (++bx < blocks_x) {
                block_origin += 16U;
            } else {
                bx = 0U;
                if (++by < blocks_y) {
                    block_origin += static_cast<size_t>(16U) * nx - static_cast<size_t>(blocks_x - 1U) * 16U;
                } else {
                    by = 0U;
                    block_origin += 2U * stridez -
                                    static_cast<size_t>(blocks_y - 1U) * 16U * nx -
                                    static_cast<size_t>(blocks_x - 1U) * 16U;
                }
            }
        }
    } else if (layout == StoreLayout::RegularBz16) {
        // A 4096-coefficient P8 chunk covers one 16 x 16 x 16 Morton block.
        const size_t origin = target.origin(elem_base / 4096U, nx, ny, 16U);
        for (uint32_t natural = threadIdx.x; natural < 4096U; natural += TPB) {
            const uint32_t source_i = rank_16x16_power2_z(natural, 16U);
            const uint32_t sign_word = signs[source_i >> 4U];
            const bool negative = ((sign_word >> (source_i & 15U)) & 1U) != 0U;
            const T value = static_cast<T>(mag[source_i]) * q;
            const size_t dst = origin + (natural & 15U) +
                               static_cast<size_t>((natural >> 4U) & 15U) * nx +
                               static_cast<size_t>(natural >> 8U) * stridez;
            target[dst] = negative ? -value : value;
        }
    } else {
        const bool full_layout = nx % 16U == 0U && ny % 16U == 0U && nz % block_depth == 0U;
        if (full_layout) {
            const uint32_t block_elems = 16U * 16U * block_depth;
            auto* const origins = reinterpret_cast<size_t*>(scratch);
            const uint32_t first_block = elem_base / block_elems;
            const uint32_t block_count = (elem_base + elements - 1U) / block_elems - first_block + 1U;
            if (threadIdx.x < block_count)
                origins[threadIdx.x] = target.origin(first_block + threadIdx.x, nx, ny, block_depth);
            __syncthreads();

            for (uint32_t i = threadIdx.x; i < elements; i += blockDim.x) {
                const uint32_t pos = elem_base + i;
                const uint32_t block_idx = pos / block_elems;
                const uint32_t rank = pos - block_idx * block_elems;
                const uint32_t sign_word = signs[i >> 4U];
                const bool negative = ((sign_word >> (i & 15U)) & 1U) != 0U;
                const T value = static_cast<T>(mag[i]) * q;
                target[origins[block_idx - first_block] + offsets[rank]] = negative ? -value : value;
            }
        } else {
            const uint32_t lane = threadIdx.x & 31U;
            auto* const runs = reinterpret_cast<ReorderWarp*>(scratch);
            build_reorder_warps(runs, elem_base, elements, nx, ny, nz, block_depth);
            for (uint32_t warp_i = threadIdx.x & ~31U; warp_i < elements; warp_i += blockDim.x) {
                const uint32_t valid = min(32U, elements - warp_i);
                const size_t dst = reordered_warp_index(
                    runs[warp_i >> 5U], elem_base + warp_i, valid, nx, ny, nz, block_depth, offsets);
                if (lane < valid) {
                    const uint32_t i = warp_i + lane;
                    const uint32_t sign_word = signs[i >> 4U];
                    const T value = static_cast<T>(mag[i]) * q;
                    target[dst] = ((sign_word >> (i & 15U)) & 1U) ? -value : value;
                }
            }
        }
    }
}

__device__ __forceinline__ uint32_t morton_block_index(uint32_t pos, uint32_t nx, uint32_t ny, uint32_t nz,
                                                       uint32_t block_depth) {
    const uint32_t blocks_x = (nx + 15u) / 16u;
    const uint32_t blocks_y = (ny + 15u) / 16u;
    const uint32_t stridez = nx * ny;
    const uint32_t zb = (pos / stridez) / block_depth;
    const uint32_t dz = min(block_depth, nz - zb * block_depth);
    pos -= zb * block_depth * stridez;

    const uint32_t yb = (pos / (nx * dz)) / 16u;
    const uint32_t dy = min(16u, ny - yb * 16u);
    pos -= yb * 16u * nx * dz;
    return (zb * blocks_y + yb) * blocks_x + pos / (16u * dy * dz);
}

__device__ __forceinline__ void mark_active_blocks(uint32_t *active_blocks, uint32_t begin, uint32_t end,
                                                   uint32_t nx, uint32_t ny, uint32_t nz,
                                                   uint32_t block_depth) {
    if (((nx | ny) & 15u) == 0u && nz % block_depth == 0u) {
        atomicOr(active_blocks + (begin >> 8u) / block_depth, 1u);
        return;
    }
    const uint32_t first = morton_block_index(begin, nx, ny, nz, block_depth);
    const uint32_t last = morton_block_index(end, nx, ny, nz, block_depth);
    for (uint32_t idx = first; idx <= last; ++idx)
        atomicOr(active_blocks + idx, 1u);
}

using U = uint32_t;
using H = uint16_t;
using B = uint8_t;
constexpr U ALL = ~0u;

__device__ __forceinline__ U maskb(U w) { return w >= 32 ? ALL : ((1u << w) - 1); }
__device__ __forceinline__ U readb(const B *p, U at, U w) {
    if (!w) return 0;
    const B *ptr = p + (at >> 3);
    const U *a = (const U *)(uintptr_t(ptr) & ~uintptr_t(3));
    U shift = (uintptr_t(ptr) & 3) * 8 + (at & 7);
    return __funnelshift_r(a[0], shift + w > 32 ? a[1] : 0, shift) & maskb(w);
}
template <int Count = 32>
__device__ __forceinline__ U prefix(U n, U lane) {
    U value = n;
#pragma unroll
    for (int d = 1; d < Count; d *= 2) {
        U x = __shfl_up_sync(ALL, value, d);
        if (lane >= d) value += x;
    }
    return value - n;
}

__device__ __forceinline__ U bits(U v) { return 32 - __clz(v); }
__global__ void directory(U groups, const U *length, U tiles, U *wire, U *size) {
    __shared__ U sums[8], carry;
    U i = threadIdx.x, lane = i % 32, warp = i / 32;
    if (!i) carry = 4 * groups;
    __syncthreads();
    for (U b = 0; b < groups; b += 256) {
        U g = b + i, n = 0;
        if (g * 32 + 32 <= tiles) {
#pragma unroll
            for (U j = 0; j < 32; j += 4) {
                uint4 entry = *reinterpret_cast<const uint4 *>(length + g * 32 + j);
                n += (entry.x & 65535) + (entry.y & 65535) + (entry.z & 65535) + (entry.w & 65535);
                n += 3 * ((entry.x != 0) + (entry.y != 0) + (entry.z != 0) + (entry.w != 0));
            }
        } else if (g < groups)
            for (U j = g * 32; j < tiles; ++j) {
                U a = length[j] & 65535;
                if (a) n += a + 3;
            }
        if (n) n += 4;
        U start = prefix(n, lane);
        if (lane == 31) sums[warp] = start + n;
        __syncthreads();
        if (!warp) {
            U v = lane < 8 ? sums[lane] : 0;
            U a = prefix(v, lane);
            if (lane < 8) sums[lane] = v + a;
        }
        __syncthreads();
        if (g < groups) wire[g] = n ? carry + start + (warp ? sums[warp - 1] : 0) : ALL;
        __syncthreads();
        if (i == 0) carry += sums[7];
        __syncthreads();
    }
    if (!i) *size = carry;
}
__device__ __forceinline__ U packsign(U sg, U lane) {
    sg <<= (lane % 4) * 8;
    sg |= __shfl_xor_sync(ALL, sg, 1);
    sg |= __shfl_xor_sync(ALL, sg, 2);
    return sg;
}

using L = unsigned long long;
__device__ __forceinline__ void patch(U *buf, U at, U len, U value) {
    if (!len || !value) return;
    U shift = at & 31;
    atomicOr(buf + (at >> 5), value << shift);
    if (shift + len > 32) atomicOr(buf + (at >> 5) + 1, value >> (32 - shift));
}
__device__ __forceinline__ U peak8(const U *w) {
    U p = 0;
#pragma unroll
    for (int k = 0; k < 8; k++)
        p = max(w[k], p);
    return p;
}
__device__ __forceinline__ U label_bits(U p, bool cut) {
    return !p ? 0 : p == 1 ? (cut ? 1 : 8) : p == 2 ? 13 : 16;
}
__device__ const U trit4[81] = {
    0,        1,        2,        256,      257,      258,      512,      513,      514,
    65536,    65537,    65538,    65792,    65793,    65794,    66048,    66049,    66050,
    131072,   131073,   131074,   131328,   131329,   131330,   131584,   131585,   131586,
    16777216, 16777217, 16777218, 16777472, 16777473, 16777474, 16777728, 16777729, 16777730,
    16842752, 16842753, 16842754, 16843008, 16843009, 16843010, 16843264, 16843265, 16843266,
    16908288, 16908289, 16908290, 16908544, 16908545, 16908546, 16908800, 16908801, 16908802,
    33554432, 33554433, 33554434, 33554688, 33554689, 33554690, 33554944, 33554945, 33554946,
    33619968, 33619969, 33619970, 33620224, 33620225, 33620226, 33620480, 33620481, 33620482,
    33685504, 33685505, 33685506, 33685760, 33685761, 33685762, 33686016, 33686017, 33686018};
__device__ __forceinline__ U tag8(U p, const U *widths, bool cut, U &auxLen, U &aux, bool leaf) {
    U v = 0;
    if (!p) return 0;
    if (p == 2) {
        return widths[0] + 3 * widths[1] + 9 * widths[2] + 27 * widths[3] + 81 * widths[4] + 243 * widths[5] +
               729 * widths[6] + 2187 * widths[7];
    }
    if (p == 1) {
#pragma unroll
        for (int k = 0; k < 8; ++k)
            v |= widths[k] << k;
        if (cut) {
            bool lone = (v & (v - 1)) == 0;
            aux = lone ? __ffs(v) - 1 : v;
            auxLen = lone ? 3 : 8;
            return lone;
        }
    } else {
        U d = bits(p - 3);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            U sub = p - widths[k];
            v |= min(3u, sub) << (2 * k);
            if (!leaf && sub >= 3) {
                aux |= widths[k] << auxLen;
                auxLen += d;
            }
        }
    }
    return v;
}
__device__ __forceinline__ U scan64(U length, B *workspace, U &total) {
    U lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    U *sums = (U *)workspace;
    U local = prefix(length, lane);
    if (lane == 31) sums[warp] = local + length;
    asm volatile("bar.sync 1, 64;" ::: "memory");
    U left = sums[0], right = sums[1];
    asm volatile("bar.sync 1, 64;" ::: "memory");
    total = left + right;
    return local + (warp ? left : 0);
}

// One byte per plane for eight Morton neighbors. Low and high bytes use the same transpose.
__device__ __forceinline__ L transpose_planes(L values) {
    L swap = (values ^ (values >> 7)) & 0x00aa00aa00aa00aaull;
    values ^= swap ^ (swap << 7);
    swap = (values ^ (values >> 14)) & 0x0000cccc0000ccccull;
    values ^= swap ^ (swap << 14);
    swap = (values ^ (values >> 28)) & 0x00000000f0f0f0f0ull;
    return values ^ swap ^ (swap << 28);
}
__device__ __forceinline__ U scan_leaves(U length, U *scratch, U &total) {
    const U lane = threadIdx.x % 32;
    const U warp = threadIdx.x / 32;
    const U local = prefix(length, lane);
    if (lane == 31) scratch[warp] = local + length;
    __syncthreads();
    const U partial = lane < 16 ? scratch[lane] : 0;
    total = __reduce_add_sync(ALL, partial);
    const U offset = __reduce_add_sync(ALL, lane < warp ? partial : 0u);
    return local + offset;
}

__global__ __launch_bounds__(512, 3) void tree_encode(const H *mag, const U *signs, U n, U *work, U *rec) {
    __shared__ U width[584], tmp[32];
    __shared__ __align__(16) U buf[2176];
    U t = threadIdx.x, b = blockIdx.x * 4096, idx = b + t * 8, valid = min(n - b, 4096u);
    alignas(16) H values[8] = {};
    if (idx + 8 <= n && !(uintptr_t(mag) & 15))
        *reinterpret_cast<uint4 *>(values) = *reinterpret_cast<const uint4 *>(mag + idx);
    else if (idx < n)
        for (int k = 0; k < 8; k++)
            if (idx + k < n) values[k] = mag[idx + k];
    U sg = 0, top = 0, nonzero = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        top |= values[k];
        nonzero |= U(values[k] != 0) << k;
    }
    top = bits(top);
    width[t] = top;
    if (!__syncthreads_or(top != 0)) {
        if (!t) rec[blockIdx.x] = 0;
        return;
    }
    // Retain the eight magnitudes while pricing the upper tree.
    __shared__ uint4 samples[512];
    samples[t] = make_uint4(values[0] | (U(values[1]) << 16), values[2] | (U(values[3]) << 16),
                            values[4] | (U(values[5]) << 16), values[6] | (U(values[7]) << 16));
    // Only a singleton on the highest plane gets a three-bit coordinate.
    U highest = 0;
#pragma unroll
    for (U index = 0; index < 8; ++index)
        highest |= U((2u * values[index]) >> top) << index;
    U maximum = top;
#pragma unroll
    for (int d = 4; d; d >>= 1)
        maximum = max(maximum, __shfl_xor_sync(ALL, maximum, d));
    if (!(t & 7)) width[512 + t / 8] = maximum;
    reinterpret_cast<uint4 *>(buf)[t] = make_uint4(0, 0, 0, 0);
    if (t < 32) reinterpret_cast<uint4 *>(buf)[t + 512] = make_uint4(0, 0, 0, 0);
    __syncthreads();
    if (t < 64) {
        U mid = width[512 + t];
#pragma unroll
        for (int d = 4; d; d >>= 1)
            mid = max(mid, __shfl_xor_sync(ALL, mid, d));
        if (!(t & 7)) width[576 + t / 8] = mid;
    }
    __syncthreads();
    U at = 5;
    // Four 32-lane slices price the three upper levels concurrently.
    __shared__ U upper[4];
    U cap = 0, child = 0, more = 0, desc = 0, head = 0, relative = 0;
    if (t < 128) {
        U slot = t / 32, item = slot < 2 ? t : t % 32;
        const U *children = width + (slot < 2 ? 0u : (slot == 2 ? 512u : 576u));
        U limit = slot < 2 ? 64u : (slot == 2 ? 8u : 1u);
        // The root label writer can reduce its eight children directly.
        if (slot == 3 && item == 0) {
            cap = peak8(children);
            buf[0] = cap;
        } else if (item < limit) {
            cap = children[8 * limit + item];
        }
        desc = cap ? tag8(cap, children + 8 * item, false, more, child, false) : 0;
        head = label_bits(cap, false);
        U sizes = head | (more << 16);
        relative = prefix(sizes, t % 32);
        if (t % 32 == 31) upper[slot] = relative + sizes;
    }
    const U single = __popc(highest) == 1;
    const U length = top - single;
    const U lane = t & 31;
    const U warp = t >> 5;
    const U live_mask = __ballot_sync(ALL, top != 0);
    const U singles = __ballot_sync(ALL, single);
    const U rank_in_warp = __popc(live_mask & maskb(lane)) | (__popc(singles & maskb(lane)) << 16);
    const U sizes = length | (__popc(nonzero) << 16);
    const U local = prefix(sizes, lane);
    if (lane == 31) {
        tmp[warp] = local + sizes;
        tmp[16 + warp] = __popc(live_mask) | (__popc(singles) << 16);
    }
    __syncthreads();
    const U payload = lane < 16 ? tmp[lane] : 0;
    const U labels = lane < 16 ? tmp[16 + lane] : 0;
    const U totals = __reduce_add_sync(ALL, payload);
    const U metadata = __reduce_add_sync(ALL, labels);
    const U offset = local + __reduce_add_sync(ALL, lane < warp ? payload : 0u);
    const U rank = rank_in_warp + __reduce_add_sync(ALL, lane < warp ? labels : 0u);
    U root = upper[3], mid = upper[2], lower = upper[0] + upper[1];
    U mid_start = 5 + (root & 65535) + (root >> 16);
    U low_start = mid_start + (mid & 65535) + (mid >> 16);
    at = low_start + (lower & 65535) + (lower >> 16);
    if (t < 128) {
        U level = t < 64 ? low_start : t < 96 ? mid_start : 5;
        U labels = t < 64 ? lower : t < 96 ? mid : root;
        if (t / 32 == 1) relative += upper[0];
        patch(buf, level + (relative & 65535), head, desc);
        patch(buf, level + (labels & 65535) + (relative >> 16), more, child);
    }
    const U coordinates = at + (metadata & 65535);
    const U planes = (coordinates + 3*(metadata >> 16) + 7) / 8;
    if (single) {
        patch(buf, at + (rank & 65535), 1, 1);
        patch(buf, coordinates + 3*(rank >> 16), 3, __ffs(highest) - 1);
    }
    const U sign_bit = (planes + (totals & 65535)) * 8;
    const U bytes = (sign_bit + (totals >> 16) + 7) / 8;
    const U raw_bytes = (valid * 17 + 7) / 8;
    const bool raw = bytes >= raw_bytes;
    __syncthreads();
    if (idx < n) sg = (signs[idx / 32] >> ((t % 4) * 8)) & nonzero;
    const uint4 words = samples[t];
    if (raw) {
        for (U i = t; i < 2176; i += 512) buf[i] = 0;
        __syncthreads();
        const U pairs[4] = {words.x, words.y, words.z, words.w};
#pragma unroll
        for (U j = 0; j < 8; ++j) {
            const U magnitude = (pairs[j / 2] >> (16 * (j & 1))) & 65535u;
            if (idx + j < n) patch(buf, (8 * t + j) * 17, 17, 2 * magnitude + ((sg >> j) & 1));
        }
    } else {
        if (length) {
            B *dest = reinterpret_cast<B *>(buf) + planes + (offset & 65535);
#pragma unroll
            for (U part = 0; part < 2; ++part) {
                if (part * 8 < length) {
                    const U select = part ? 0x7531u : 0x6420u;
                    const L packed = __byte_perm(words.x, words.y, select)
                                   | (L(__byte_perm(words.z, words.w, select)) << 32);
                    const L transposed = transpose_planes(packed);
#pragma unroll
                    for (U bit = 0; bit < 8; ++bit)
                        if (part * 8 + bit < length) dest[part * 8 + bit] = transposed >> (8 * bit);
                }
            }
        }
        U packed_sign = 0;
#pragma unroll
        for (U j = 0; j < 8; ++j)
            packed_sign |= ((sg >> j) & 1) << __popc(nonzero & maskb(j));
        __syncthreads();
        patch(buf, sign_bit + (offset >> 16), __popc(nonzero), packed_sign);
    }
    __syncthreads();
    const U written = raw ? raw_bytes : bytes;
    if (!t) rec[blockIdx.x] = written | (U(raw) << 23);
    for (U j = t; j < (written + 3) / 4; j += 512)
        work[blockIdx.x * 2176 + j] = buf[j];
}
__global__ void tree_join(U tiles, const U *rec, const U *pool, B *wire) {
    U tile = blockIdx.x, id = tile % 32, group = tile / 32, t = threadIdx.x, lane = t % 32;
    const U record = rec[tile];
    if (id && !record) return;
    U cursor = ((U *)wire)[group];
    if (cursor == ALL) return;
    U entry = group * 32 + lane < tiles ? rec[group * 32 + lane] : 0;
    U live = __ballot_sync(ALL, entry != 0);
    const U offset = __reduce_add_sync(ALL, lane < id ? (entry & 65535u) : 0u);
    if (!id && t < 4) wire[cursor + t] = live >> (8 * t);
    if (!record) return;
    U location = offset | (record & 0xc00000);
    if (t < 3) wire[cursor + 4 + 3 * __popc(live & maskb(id)) + t] = location >> (8 * t);
    B *dst = wire + cursor + 4 + 3 * __popc(live) + offset;
    const B *src = (const B *)(pool + tile * 2176);

    const U bytes = record & 65535;
    const U first = min(bytes, U(-uintptr_t(dst)) & 3u);
    const U last = first + ((bytes - first) & ~3u);
    if (t < first) dst[t] = src[t];
    if (t < bytes - last) dst[last + t] = src[last + t];
    const U *words = reinterpret_cast<const U *>(src);
    for (U j = t; j < (last - first) / 4; j += blockDim.x) {
        U lo = words[j], hi = first ? words[j + 1] : 0u;
        reinterpret_cast<U *>(dst + first)[j] = __funnelshift_r(lo, hi, first * 8);
    }
}
__device__ __forceinline__ const B *tree_ptr(const B *wire, U tile, U &raw, U *extent = nullptr) {
    U off = ((const U *)wire)[tile / 32];
    if (off == ALL) return nullptr;
    U id = tile % 32;
    auto p = wire + off;
    U mask = readb(p, 0, 32);
    if (!(mask >> id & 1)) return nullptr;
    U r = readb(p + 4 + 3 * __popc(mask & maskb(id)), 0, 24);
    if (extent && (mask & ~maskb(id + 1))) {
        U next = readb(p + 7 + 3 * __popc(mask & maskb(id)), 0, 24);
        *extent = (next & 0x3fffff) - (r & 0x3fffff);
    }
    raw = r >> 22;
    return p + 4 + 3 * __popc(mask) + (r & 0x3fffff);
}
template <int Parents>
__device__ __forceinline__ U level_offset(U len, B *tmp, U &total) {
    if constexpr (Parents == 64) {
        return scan64(len, tmp, total);
    } else {
        const U offset = prefix<Parents>(len, threadIdx.x & 31);
        total = __shfl_sync(ALL, offset + len, Parents - 1);
        return offset;
    }
}
__device__ __forceinline__ U bits_at(const B *, U, U);
template <int Parents>
__device__ __forceinline__ void fetch(const B *p, U top, U &at, B *tmp, U *out) {
    U total, len = label_bits(top, false), off = level_offset<Parents>(len, tmp, total);
    U tag = bits_at(p, at + off, len);
    at += total;
    U extra = 0, d = top >= 3 ? bits(top - 3) : 0;
    if (top >= 4)
        extra = d * __popc(tag & (tag >> 1) & 0x5555);
    U e = level_offset<Parents>(extra, tmp, total);
    U aux = bits_at(p, at + e, extra);
    at += total;
    if (top == 2) {
        U upper = tag * 6473u >> 19;
        U lo = trit4[tag - 81 * upper], hi = trit4[upper];
#pragma unroll
        for (int k = 0; k < 8; k++)
            out[k] = ((k < 4 ? lo : hi) >> (8 * (k % 4))) & 255;
        return;
    }
#pragma unroll
    for (int k = 0; k < 8; k++) {
        U v = 0;
        if (top == 1)
            v = tag >> k & 1;

        else if (top >= 3) {
            U delta = tag >> (2 * k) & 3;
            v = top - delta;
            if (delta == 3) {
                v = aux & maskb(d);
                aux >>= d;
            }
        }
        out[k] = v;
    }
}
template <int Parents>
__device__ __forceinline__ void takelevel(const B *p, U *node, U *child, U &at, B *tmp) {
    U t = threadIdx.x, top = t < Parents ? node[t] : 0, values[8];

    fetch<Parents>(p, top, at, tmp, values);
    if (t < Parents) {
#pragma unroll
        for (int k = 0; k < 8; k++)
            child[t * 8 + k] = values[k];
    }
    __syncwarp();
}

constexpr int Threads = 512;

__device__ __forceinline__ U bits_at(const B *encoded, U at, U len) {
    U shift = at + (U(uintptr_t(encoded)) & 3u) * 8;
    const U *a = reinterpret_cast<const U *>(uintptr_t(encoded) & ~uintptr_t(3)) + (shift >> 5);
    return __funnelshift_r(a[0], a[1], shift & 31) & ((1u << len) - 1);
}
__device__ __forceinline__ void expand(const B *p, U raw, U count, U *width, U *scan, H *values, U *sign) {
    U t = threadIdx.x, lane = t & 31;
    if (raw & 2) {
        U tokens[4096 / Threads];
#pragma unroll
        for (U i = 0; i < 4096 / Threads; i++) {
            U j = t + i * Threads;
            tokens[i] = j < count ? readb(p, 17 * j, 17) : 0;
        }
        __syncthreads();
#pragma unroll
        for (U i = 0; i < 4096 / Threads; i++) {
            U j = t + i * Threads, code = tokens[i];
            values[j] = code >> 1;
            U mask = __ballot_sync(ALL, code & 1);
            if (!lane) sign[j / 32] = mask;
        }
        return;
    }
    const B *header = p;
    if (t < 64) {
        if (t < 32) {
            if (!t) width[584] = header[0] & 31;
            __syncwarp();
            U start = 5;
            takelevel<1>(header, width + 584, width + 576, start, (B *)scan);
            takelevel<8>(header, width + 576, width + 512, start, (B *)scan);
            if (!t) width[584] = start;
        }
        asm volatile("bar.sync 1, 64;" ::: "memory");
        U next_bit = width[584];
        takelevel<64>(header, width + 512, width, next_bit, (B *)scan);
        if (!t) width[584] = next_bit;
    }
    __syncthreads();

    const U full = width[t];
    const U flags = width[584];
    U metadata;
    const U rank = scan_leaves(U(full != 0) | (full << 16), scan, metadata);
    const U flag = flags + (rank & 65535);
    const U single = (p[flag >> 3] >> (flag & 7)) & U(full != 0);
    const U selected = __ballot_sync(ALL, single);
    const U warp = t >> 5;
    if (!lane) scan[16 + warp] = __popc(selected);
    __syncthreads();
    const U count_in_warp = lane < 16 ? scan[16 + lane] : 0;
    const U singles = __reduce_add_sync(ALL, count_in_warp);
    const U before = __reduce_add_sync(ALL, lane < warp ? count_in_warp : 0u)
                   + __popc(selected & maskb(lane));
    const U coordinates = flags + (metadata & 65535);
    const U highest = single << bits_at(p, coordinates + 3 * before, 3);
    const U planes = (coordinates + 3*singles + 7) / 8;
    const U length = full - single;
    const U first = planes + (rank >> 16) - before;
    const U plane_bytes = (metadata >> 16) - singles;
    const U sign_bit = (planes + plane_bytes) * 8;
    L parts[2] = {};
#pragma unroll
    for (U part = 0; part < 2; ++part) {
        if (full > 8 * part) {
            // The shared input has a padded tail for the last unaligned eight-byte read.
            const B *src = p + first + 8 * part;
            const U *words = reinterpret_cast<const U *>(uintptr_t(src) & ~uintptr_t(3));
            const U shift = (uintptr_t(src) & 3) * 8;
            const U low = __funnelshift_r(words[0], words[1], shift);
            const U high = __funnelshift_r(words[1], words[2], shift);
            const U bytes = min(length - 8 * part, 8u);
            L packed = L(low) | (L(high) << 32);
            if (bytes < 8) {
                const L mask = (1ull << (8 * bytes)) - 1;
                packed = (packed & mask) | (L(highest) << (8 * bytes));
            }
            parts[part] = transpose_planes(packed);
        }
    }
    alignas(16) H decoded[8];
    U nonzero = 0;
#pragma unroll
    for (U j = 0; j < 8; ++j) {
        decoded[j] = ((parts[0] >> (j * 8)) & 255) | ((parts[1] >> (j * 8)) << 8);
        nonzero |= U(decoded[j] != 0) << j;
    }
    U total_signs;
    const U start_sign = scan_leaves(__popc(nonzero), scan + 32, total_signs);
    const U packed_sign = bits_at(p, sign_bit + start_sign, __popc(nonzero));
    U expanded_sign = 0;
#pragma unroll
    for (U j = 0; j < 8; ++j)
        expanded_sign |= ((packed_sign >> __popc(nonzero & maskb(j))) & 1u) << j;
    expanded_sign &= nonzero;
    const U combined = packsign(expanded_sign, lane);
    if (!(t & 3)) sign[t / 4] = combined;
    __syncthreads();
    reinterpret_cast<uint4 *>(values)[t] = *reinterpret_cast<uint4 *>(decoded);
}

__global__ __launch_bounds__(512, 4) void tree_decode(const B *wire, U n, H *dst, U *sg, U payload_bytes) {
    __shared__ __align__(16) B encoded[8752], expanded[5632], temp[512];
    B *decoded = encoded;
    U elem_base = blockIdx.x * 4096, elements = min(4096u, n - elem_base), t = threadIdx.x;
    U raw = 0;
    U extent = 8704;
    const B *address = tree_ptr(wire, blockIdx.x, raw, &extent);
    if (!address) {
        for (U i = t; i < elements; i += Threads)
            dst[elem_base + i] = 0;
        if (t < (elements + 31) / 32) sg[elem_base / 32 + t] = 0;
        return;
    }

    const U lead = uintptr_t(address) & 15u;
    const U available = payload_bytes - U(address - wire);
    const U bytes = min(available, extent) + lead;
    const uint4 *source = reinterpret_cast<const uint4 *>(address - lead);
    for (U i = t; i < bytes / 16; i += blockDim.x)
        reinterpret_cast<uint4 *>(encoded)[i] = source[i];
    if (t < 16) encoded[(bytes & ~15u) + 16 + t] = 0;
    if (t < 16) encoded[(bytes & ~15u) + t] = t < (bytes & 15) ? (address - lead)[(bytes & ~15u) + t] : 0;
    __syncthreads();
    const B *cached = encoded + lead;

    expand(cached, raw, elements, (U *)expanded, (U *)expanded + 592, (H *)decoded, (U *)temp);
    __syncthreads();
    for (U i = t; i < elements / 8; i += Threads)
        ((uint4 *)(dst + elem_base))[i] = ((uint4 *)decoded)[i];
    if (t < elements % 8) dst[elem_base + (elements & ~7u) + t] = ((H *)decoded)[(elements & ~7u) + t];
    if (t < (elements + 31) / 32) sg[elem_base / 32 + t] = ((U *)temp)[t];
}
} // namespace
void wzp_encode(const H *mag, const U *signs, U n, B *wire, B *work, U *out, gpu::Stream s) {
    U tiles = (n + 4095) / 4096, groups = (tiles + 31) / 32;
    U *tmp = (U *)work, *rec = tmp + tiles * 2176;
    tree_encode<<<tiles, 512, 0, s>>>(mag, signs, n, tmp, rec);
    directory<<<1, 256, 0, s>>>(groups, rec, tiles, (U *)wire, out);
    tree_join<<<tiles, 128, 0, s>>>(tiles, rec, tmp, wire);
    gpu::check(cudaGetLastError());
}
// Independent lossless timing entry, outside the compression pipeline.
extern "C" void independent(const B *wire, U n, H *dst, U *sg, cudaStream_t stream, U length) {
    tree_decode<<<(n + 4095) / 4096, Threads, 0, stream>>>(wire, n, dst, sg, length);
}
namespace {
template <typename T>
__global__ __launch_bounds__(Threads, 4) void decode_kernel(
    const uint8_t *__restrict__ wzp_data, uint32_t payload_bytes, uint32_t mag_bytes_total,
    T *__restrict__ coefficients, const uint32_t *__restrict__ offsets, T q, uint32_t nx, uint32_t ny,
    uint32_t nz, uint32_t block_depth, T *coarse = nullptr, LowRouting route = LowRouting::Linear,
    StoreLayout layout = StoreLayout::General, uint32_t *active_blocks = nullptr) {
    const CoefficientTarget<T> target{coefficients, coarse, dim3(nx, ny, nz), route};
    __shared__ __align__(16) long long storage[14896 / sizeof(long long)];
    auto *const encoded = reinterpret_cast<uint8_t *>(storage);
    uint8_t *const expanded = encoded + 8752;
    uint8_t *const temp = expanded + 5632;
    uint8_t *const decoded = encoded;

    const U elem_base = blockIdx.x * 4096, elements = min(U(4096), mag_bytes_total / 2 - elem_base),
            t = threadIdx.x;
    U raw = 0;
    U extent = 8704;
    const B *address = tree_ptr(wzp_data, blockIdx.x, raw, &extent);
    if (!address) {
        clear_decoded_chunk(target, coefficients, offsets, expanded, elem_base, elements, nx, ny, nz,
                            block_depth, layout);
        return;
    }

    const U lead = uintptr_t(address) & 15u;
    const U available = payload_bytes - U(address - wzp_data);
    const U bytes = min(available, extent) + lead;
    const uint4 *source = reinterpret_cast<const uint4 *>(address - lead);
    for (U i = t; i < bytes / 16; i += blockDim.x)
        reinterpret_cast<uint4 *>(encoded)[i] = source[i];
    if (t < 16) encoded[(bytes & ~15u) + 16 + t] = 0;
    if (t < 16) encoded[(bytes & ~15u) + t] = t < (bytes & 15) ? (address - lead)[(bytes & ~15u) + t] : 0;
    __syncthreads();
    const B *cached = encoded + lead;

    expand(cached, raw, elements, (U *)expanded, (U *)expanded + 592, reinterpret_cast<H *>(decoded),
           (U *)temp);
    if (active_blocks) {
#pragma unroll
        for (U k = t; k < 512; k += Threads) {
            U live = (raw & 2) ? 1 : ((U *)expanded)[k];
            if (__any_sync(ALL, live) && !(t % 32) && k * 8 < elements) {
                U first = elem_base + k * 8;
                mark_active_blocks(active_blocks, first, min(elem_base + elements, first + 256) - 1, nx, ny,
                                   nz, block_depth);
            }
        }
    }
    __syncthreads();
    if (Threads < 512 && layout == StoreLayout::RegularBz2) {

        auto *origins = reinterpret_cast<size_t *>(expanded);
        if (t < elements / 512) origins[t] = target.origin(elem_base / 512 + t, nx, ny, 2);
        __syncthreads();
        const U rank0 = rank_16x16x2(t), rank1 = rank_16x16x2(t + 256);
        const size_t offset0 = (t & 15u) + size_t(t >> 4) * nx, offset1 = offset0 + size_t(nx) * ny;
#pragma unroll
        for (U block = 0; block < 8; block++) {
            if (block * 512 < elements) {
                U i0 = block * 512 + rank0, i1 = block * 512 + rank1;
                T v0 = T(((H *)decoded)[i0]) * q, v1 = T(((H *)decoded)[i1]) * q;
                target[origins[block] + offset0] = (((U *)temp)[i0 >> 5] >> (i0 & 31)) & 1 ? -v0 : v0;
                target[origins[block] + offset1] = (((U *)temp)[i1 >> 5] >> (i1 & 31)) & 1 ? -v1 : v1;
            }
        }
        return;
    }
    store_decoded_chunk(target, reinterpret_cast<const H *>(decoded), reinterpret_cast<const H *>(temp),
                        offsets, expanded, q, elem_base, elements, nx, ny, nz, block_depth, route, layout);
}
} // namespace

template <class T>
void wzp_decode(const void *wzp_data, uint32_t n, uint32_t payload_bytes, T *coefficients,
                const uint32_t *offsets, T q, const dim3 &dims, uint32_t block_depth, T *coarse,
                gpu::Stream stream, uint32_t *active_blocks) {
    const uint32_t mag_bytes_total = n * sizeof(uint16_t);
    const bool aligned_low = dims.x % 32 == 0 && dims.y % 32 == 0 && dims.z % (2 * block_depth) == 0;
    const LowRouting route = !coarse       ? LowRouting::Linear
                             : aligned_low ? LowRouting::PerMortonBlock
                                           : LowRouting::PerElement;
    const bool full = dims.x % 16 == 0 && dims.y % 16 == 0 && dims.z % block_depth == 0;
    const StoreLayout layout = (full && block_depth == 2) ? StoreLayout::RegularBz2
                               : (full && block_depth == 16 && std::is_same_v<T, float>)
                                   ? StoreLayout::RegularBz16
                                   : StoreLayout::General;
    decode_kernel<T><<<(n + 4095) / 4096, Threads, 0, stream>>>(
        static_cast<const uint8_t *>(wzp_data), payload_bytes, mag_bytes_total, coefficients, offsets,
        q, dims.x, dims.y, dims.z, block_depth, coarse, route, layout, active_blocks);
    gpu::check(cudaGetLastError());
}

template void wzp_decode<float>(const void *, uint32_t, uint32_t, float *, const uint32_t *, float,
                                const dim3 &, uint32_t, float *, gpu::Stream, uint32_t *);
template void wzp_decode<double>(const void *, uint32_t, uint32_t, double *, const uint32_t *, double,
                                 const dim3 &, uint32_t, double *, gpu::Stream, uint32_t *);

} // namespace WALTZ::lossless
