#pragma once

#include "runtime.cuh"
#include "format/Layout.hpp"
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace WALTZ::lossless {

void wzp_encode(const uint16_t* mag, const uint32_t* signs, uint32_t n, uint8_t* wzp_data,
                uint8_t* wzp_work, uint32_t* wzp_bytes, gpu::Stream stream);

template <class T>
void wzp_decode(const void* wzp_data, uint32_t n, T* coefficients, const uint32_t* offsets, T q,
                const dim3& dims, uint32_t block_depth, T* coarse, gpu::Stream stream,
                uint32_t* active_blocks = nullptr);

// Route low-octant coefficients to the coarse workspace for out-of-place Dyadic synthesis.
template <class T>
__device__ __forceinline__ T* dyadic_coefficient(T* coefficients, T* coarse, const dim3& dims, uint32_t pos) {
    const uint32_t yz = pos / dims.x;
    const uint32_t z = yz / dims.y;
    const bool in_low = (pos - yz * dims.x) < dims.x - dims.x / 2 &&
                        (yz - z * dims.y) < dims.y - dims.y / 2 &&
                        z < dims.z - dims.z / 2;
    return (in_low ? coarse : coefficients) + pos;
}

// Slot 0 is regular (16 x 16 x depth); bits 0, 1, 2 select clipped X, Y, Z extents.
template <bool Inverse>
static __global__ void build_morton_table(std::conditional_t<Inverse, uint32_t, uint16_t>* table,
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

constexpr int CS = 16 * 1024;
constexpr int TPB = 512;
constexpr uint32_t ELEMS_PER_CHUNK = CS / sizeof(uint16_t);
constexpr uint32_t GROUP_CHUNKS = 16;
constexpr uint32_t SIGN_SLOT_BYTES = ELEMS_PER_CHUNK / 8;
constexpr uint32_t TEMP_BYTES = 3u * 1024u;
constexpr uint32_t STORAGE_BYTES = 2u * CS + TEMP_BYTES;

inline size_t wzp_work_bytes(uint32_t n) {
    const size_t chunks = (size_t(n) + ELEMS_PER_CHUNK - 1) / ELEMS_PER_CHUNK;
    const size_t groups = (chunks + GROUP_CHUNKS - 1) / GROUP_CHUNKS;
    return chunks * (CS + SIGN_SLOT_BYTES) + align_bytes(chunks * 3, 256) +
           align_bytes(groups * sizeof(uint32_t), 256) + (groups + 1) * sizeof(unsigned long long);
}

enum class LowRouting : uint8_t { Linear, PerElement, PerMortonBlock };
enum class StoreLayout : uint8_t { General = 1, RegularBz2 = 2, RegularBz16 = 3 };

namespace {

__device__ __forceinline__ uint32_t load_meta24(const uint8_t* meta, uint32_t chunk) {
    meta += static_cast<size_t>(chunk) * 3u;
    return static_cast<uint32_t>(meta[0]) |
           (static_cast<uint32_t>(meta[1]) << 8u) |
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

// Shared chunk zero-fill across CUDA and HIP fused WZP decoders.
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
        const uint32_t first_block = elem_base >> 12U;
        const size_t origin0 = target.origin(first_block, nx, ny, 16U);
        const size_t origin1 = target.origin(first_block + 1U, nx, ny, 16U);
        for (uint32_t i = threadIdx.x * 4U; i < elements; i += blockDim.x * 4U) {
            const uint32_t natural = i & 4095U;
            const size_t local = (natural & 15U) +
                                 static_cast<size_t>((natural >> 4U) & 15U) * nx +
                                 static_cast<size_t>(natural >> 8U) * stridez;
            target.clear_vector((i < 4096U ? origin0 : origin1) + local);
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

// Shared chunk dequantize + inverse-Morton scatter across CUDA and HIP fused WZP decoders.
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
        const uint32_t first_block = elem_base >> 12U;
        const size_t origin0 = target.origin(first_block, nx, ny, 16U);
        const size_t origin1 = target.origin(first_block + 1U, nx, ny, 16U);
        for (uint32_t i = threadIdx.x; i < elements; i += blockDim.x) {
            const uint32_t natural = i & 4095U;
            const uint32_t source_rank = rank_16x16_power2_z(natural, 16U);
            const uint32_t source_i = (i & ~4095U) + source_rank;
            const uint32_t sign_word = signs[source_i >> 4U];
            const bool negative = ((sign_word >> (source_i & 15U)) & 1U) != 0U;
            const T value = static_cast<T>(mag[source_i]) * q;
            const size_t dst = (i < 4096U ? origin0 : origin1) + (natural & 15U) +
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

#if WALTZ_HIP
__device__ __forceinline__ uint32_t prefix_sum(uint32_t val, uint8_t* tmp, uint32_t& total) {
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t wave = threadIdx.x / 64u;
    uint32_t inclusive = val;
    auto* wave_sums = reinterpret_cast<uint32_t*>(tmp);
#pragma unroll
    for (int delta = 1; delta < 64; delta *= 2) {
        const uint32_t prior = __shfl_up(inclusive, delta, 64);
        if (lane >= uint32_t(delta)) inclusive += prior;
    }
    if (lane == 63) wave_sums[wave] = inclusive;
    __syncthreads();

    uint32_t base = 0;
    total = 0;
#pragma unroll
    for (uint32_t w = 0; w < 8; ++w) {
        const uint32_t sum = wave_sums[w];
        if (w < wave) base += sum;
        total += sum;
    }
    __syncthreads();
    return inclusive - val + base;
}

__device__ __forceinline__ uint32_t interleave_bytes(uint32_t x, uint32_t y, uint32_t selector) {
    const uint32_t shift = selector == 0x7531u ? 8u : 0u;
    x >>= shift;
    y >>= shift;
    return (x & 255u) | ((x >> 8) & 0xff00u) | ((y & 255u) << 16) | ((y & 0xff0000u) << 8);
}
#else
__device__ __forceinline__ uint32_t prefix_sum(uint32_t val, uint8_t* tmp, uint32_t& total) {
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t warp = threadIdx.x / 32u;
    uint32_t inclusive = val;
    auto* warp_sums = reinterpret_cast<uint32_t*>(tmp);
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const uint32_t prior = __shfl_up_sync(~0u, inclusive, delta);
        if (lane >= uint32_t(delta)) inclusive += prior;
    }
    if (lane == 31) warp_sums[warp] = inclusive;
    __syncthreads();

    const uint32_t part = lane < 16 ? warp_sums[lane] : 0;
#if __CUDA_ARCH__ >= 800
    total = __reduce_add_sync(~0u, part);
    const uint32_t base = __reduce_add_sync(~0u, lane < warp ? part : 0);
#else
    total = part;
    uint32_t base = lane < warp ? part : 0;
    for (int delta = 16; delta; delta >>= 1) {
        total += __shfl_xor_sync(~0u, total, delta);
        base += __shfl_xor_sync(~0u, base, delta);
    }
#endif
    __syncthreads();
    return inclusive - val + base;
}

__device__ __forceinline__ uint32_t interleave_bytes(uint32_t x, uint32_t y, uint32_t selector) {
    return __byte_perm(x, y, selector);
}
#endif

__device__ __forceinline__ uint32_t load_le32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

__device__ __forceinline__ void store_le32(uint8_t* p, uint32_t x) {
    p[0] = uint8_t(x);
    p[1] = uint8_t(x >> 8);
    p[2] = uint8_t(x >> 16);
    p[3] = uint8_t(x >> 24);
}

__device__ __forceinline__ void set_nibble(uint8_t* p, uint32_t index, uint32_t nibble_val) {
    atomicOr(reinterpret_cast<uint32_t*>(p) + index / 8, nibble_val << (4 * (index % 8)));
}

__device__ __forceinline__ uint32_t low_mask(uint32_t n) {
    return (1u << n) - 1u;
}

// Involutory 8x8 bit transpose across two 32-bit halves.
__device__ __forceinline__ uint64_t transpose_8x8(uint64_t x) {
    uint64_t v = (x ^ (x >> 7)) & 0x00aa00aa00aa00aaull;
    x ^= v ^ (v << 7);
    v = (x ^ (x >> 14)) & 0x0000cccc0000ccccull;
    x ^= v ^ (v << 14);
    v = (x ^ (x >> 28)) & 0x00000000f0f0f0f0ull;
    return x ^ v ^ (v << 28);
}

__device__ __forceinline__ uint32_t pack_planes(uint8_t* raw, uint8_t* scratch, uint8_t* tmp) {
    const uint32_t tid = threadIdx.x;
    const uint32_t subtile = tid / 16u;
    const uint32_t bit_lane = tid % 16u;
    auto* planes = reinterpret_cast<uint16_t*>(scratch);

    uint32_t local_or = 0;
    uint64_t lo_half[2];
    uint64_t hi_half[2];
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const uint4 vec = reinterpret_cast<const uint4*>(raw)[tid * 2 + part];
        local_or |= vec.x | vec.y | vec.z | vec.w;
        lo_half[part] = interleave_bytes(vec.x, vec.y, 0x6420u) |
                        (uint64_t(interleave_bytes(vec.z, vec.w, 0x6420u)) << 32);
        hi_half[part] = interleave_bytes(vec.x, vec.y, 0x7531u) |
                        (uint64_t(interleave_bytes(vec.z, vec.w, 0x7531u)) << 32);
    }
    local_or = (local_or | (local_or >> 16)) & 65535u;
    if (!tid) *reinterpret_cast<uint32_t*>(tmp + 256) = 0;

#if WALTZ_HIP
#pragma unroll
    for (int delta = 8; delta; delta >>= 1)
        local_or |= __shfl_xor(local_or, delta, 16);
    const uint32_t bit_width = local_or ? 32u - __clz(local_or) : 0u;
#else
#if __CUDA_ARCH__ >= 800
    const uint32_t pair_or = __reduce_or_sync(~0u, local_or << ((subtile & 1u) * 16u));
#else
    uint32_t pair_or = local_or << ((subtile & 1u) * 16u);
    for (int delta = 16; delta; delta >>= 1)
        pair_or |= __shfl_xor_sync(~0u, pair_or, delta);
#endif
    const uint32_t bit_width = 32u - __clz((pair_or >> ((subtile & 1u) * 16u)) & 65535u);
#endif

    __syncthreads();
    if (!bit_lane && bit_width)
        atomicOr(reinterpret_cast<uint32_t*>(tmp + 256), 1u << subtile);
    if (bit_width) {
        lo_half[0] = transpose_8x8(lo_half[0]);
        lo_half[1] = transpose_8x8(lo_half[1]);
        if (bit_width > 8) {
            hi_half[0] = transpose_8x8(hi_half[0]);
            hi_half[1] = transpose_8x8(hi_half[1]);
        }
#pragma unroll
        for (uint32_t j = 0; j < 16; ++j) {
            if (j < bit_width) {
                const uint32_t b0 = uint32_t(((j < 8 ? lo_half[0] : hi_half[0]) >> ((j % 8) * 8)) & 255u);
                const uint32_t b1 = uint32_t(((j < 8 ? lo_half[1] : hi_half[1]) >> ((j % 8) * 8)) & 255u);
                planes[subtile * 256 + j * 16 + ((bit_lane + j) & 15u)] = uint16_t(b0 | (b1 << 8));
            }
        }
    }
    __syncthreads();

    uint32_t byte_mask = 0;
    uint32_t mixed_bits = 0;
    if (bit_lane < bit_width) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t word = planes[tid * 16 + ((j + bit_lane) & 15u)];
            mixed_bits |= word ^ (word >> 1);
            byte_mask |= (uint32_t((word & 255u) != 0) + 2u * uint32_t((word >> 8) != 0)) << (j * 2);
        }
    }
    __syncthreads();

    const uint32_t active_mask = *reinterpret_cast<const uint32_t*>(tmp + 256);
    if (tid < 70) reinterpret_cast<uint32_t*>(raw)[tid] = tid ? 0u : active_mask;
    const uint32_t tile_rank = __popc(active_mask & low_mask(subtile));

    const uint32_t nz_bytes = __popc(byte_mask);
    const uint32_t low16 = byte_mask & 65535u;
    const uint32_t high16 = byte_mask >> 16;
    const bool mask_only = !(mixed_bits & 0x7f7fu) && nz_bytes >= 5 && nz_bytes < 28;
    const bool short_mask = mask_only || !low16 || !high16 || nz_bytes <= 2 || low16 == high16;
    const uint32_t kind = !nz_bytes ? 0u : (nz_bytes >= 28 ? 1u : (short_mask ? 2u : 3u));
    const uint32_t desc_len = kind == 3 ? 4u : (kind == 2 ? 2u : 0u);
    const uint32_t lit_len = mask_only ? 4u : (kind == 1 ? 32u : nz_bytes);

    uint32_t packed_totals = 0;
    const uint32_t packed_prefix = prefix_sum(
        uint32_t(bit_lane < bit_width) + (uint32_t(kind == 2) << 10) + (desc_len << 20), tmp, packed_totals);
    const uint32_t total_planes = packed_totals & 1023u;
    const uint32_t num_short = (packed_totals >> 10) & 1023u;
    const uint32_t total_desc_bytes = packed_totals >> 20;
    const uint32_t plane_idx = packed_prefix & 1023u;
    const uint32_t short_idx = (packed_prefix >> 10) & 1023u;
    const uint32_t desc_offset = packed_prefix >> 20;

    const uint32_t tag_base = 4u + (__popc(active_mask) + 1u) / 2u;
    const uint32_t tag_bytes = (total_planes + num_short + 3u) / 4u;
    uint32_t total_lit_bytes = 0;
    const uint32_t lit_offset = prefix_sum(lit_len, tmp, total_lit_bytes);
    const uint32_t encoded_bytes = tag_base + tag_bytes + total_desc_bytes + total_lit_bytes;
    if (encoded_bytes >= 16383u) return encoded_bytes;

    if (bit_lane == 0 && bit_width)
        set_nibble(raw + 4, tile_rank, bit_width - 1);
    if (bit_lane < bit_width && kind) {
        const uint32_t bit_off = 8 * tag_base + 2 * plane_idx;
        atomicOr(reinterpret_cast<uint32_t*>(raw) + bit_off / 32, kind << (bit_off % 32));
    }
    if (kind == 2) {
        const uint32_t bit_off = 8 * tag_base + 2 * (total_planes + short_idx);
        const uint32_t side = mask_only ? 2u : (!high16 ? 0u : (!low16 ? 1u : (low16 == high16 ? 3u : 2u)));
        if (side) atomicOr(reinterpret_cast<uint32_t*>(raw) + bit_off / 32, side << (bit_off % 32));
    }
    __syncthreads();

    uint8_t* desc_ptr = raw + tag_base + tag_bytes + desc_offset;
    if (kind == 3) {
        store_le32(desc_ptr, byte_mask);
    } else if (kind == 2) {
        const uint32_t desc = mask_only ? (1u << 15)
            : (!low16 || !high16 || low16 == high16) ? (low16 | high16)
            : (uint32_t(__ffs(byte_mask) - 1) | (uint32_t(31 - __clz(byte_mask)) << 8));
        desc_ptr[0] = uint8_t(desc);
        desc_ptr[1] = uint8_t(desc >> 8);
    }

    auto* plane_masks = reinterpret_cast<uint32_t*>(tmp);
    auto* plane_starts = reinterpret_cast<uint16_t*>(plane_masks + 512);
    plane_masks[tid] = mask_only ? 0u : (kind == 1 ? ~0u : byte_mask);
    plane_starts[tid] = uint16_t(lit_offset);
    if (mask_only)
        store_le32(raw + tag_base + tag_bytes + total_desc_bytes + lit_offset, byte_mask);
    __syncthreads();

    for (uint32_t j = 0; j < bit_width; ++j) {
        const uint32_t slot = subtile * 16 + j;
        const uint32_t mask = plane_masks[slot];
        const uint32_t live = (mask >> (bit_lane * 2)) & 3u;
        if (live) {
            const uint32_t out_off = plane_starts[slot] + __popc(mask & low_mask(bit_lane * 2));
            const uint32_t b0 = uint32_t(((j < 8 ? lo_half[0] : hi_half[0]) >> ((j % 8) * 8)) & 255u);
            const uint32_t b1 = uint32_t(((j < 8 ? lo_half[1] : hi_half[1]) >> ((j % 8) * 8)) & 255u);
            uint8_t* dst = raw + tag_base + tag_bytes + total_desc_bytes + out_off;
            if (live & 1u) *dst++ = uint8_t(b0);
            if (live & 2u) *dst = uint8_t(b1);
        }
    }
    __syncthreads();
    return encoded_bytes;
}

__device__ __forceinline__ uint32_t unpack_planes(uint8_t* enc, uint8_t* scratch, uint8_t* tmp) {
    const uint32_t tid = threadIdx.x;
    const uint32_t subtile = tid / 16u;
    const uint32_t bit_lane = tid % 16u;
    const uint32_t active_mask = *reinterpret_cast<const uint32_t*>(enc);
    const uint32_t tile_rank = __popc(active_mask & low_mask(subtile));
    const uint32_t bit_width = ((active_mask >> subtile) & 1u)
        ? 1u + ((enc[4 + tile_rank / 2] >> (4 * (tile_rank % 2))) & 15u) : 0u;

    uint32_t total_planes = 0;
    const uint32_t plane_idx = prefix_sum(uint32_t(bit_lane < bit_width), tmp, total_planes);
    const uint32_t tag_base = 4u + (__popc(active_mask) + 1u) / 2u;
    const uint32_t kind = bit_lane < bit_width ? ((enc[tag_base + plane_idx / 4] >> (2 * (plane_idx % 4))) & 3u) : 0u;

    uint32_t desc_and_short = 0;
    const uint32_t desc_prefix = prefix_sum(
        ((kind == 3 ? 4u : (kind == 2 ? 2u : 0u)) << 10) + uint32_t(kind == 2), tmp, desc_and_short);
    const uint32_t total_desc_bytes = desc_and_short >> 10;
    const uint32_t desc_offset = desc_prefix >> 10;
    const uint32_t short_idx = total_planes + (desc_prefix & 1023u);
    const uint32_t tag_bytes = (total_planes + (desc_and_short & 1023u) + 3u) / 4u;

    const uint8_t* desc_ptr = enc + tag_base + tag_bytes + desc_offset;
    uint32_t byte_mask = kind == 1 ? ~0u : (kind == 3 ? load_le32(desc_ptr) : 0u);
    bool mask_only = false;
    if (kind == 2) {
        const uint32_t side = (enc[tag_base + short_idx / 4] >> (2 * (short_idx % 4))) & 3u;
        const uint32_t desc = uint32_t(desc_ptr[0]) + 256u * desc_ptr[1];
        mask_only = side == 2 && (desc >> 15);
        byte_mask = side == 0   ? desc
                    : side == 1 ? (desc << 16)
                    : side == 2 ? ((1u << (desc_ptr[0] & 31u)) | (1u << (desc_ptr[1] & 31u)))
                                : (desc * 65537u);
    }

    uint32_t total_lit_bytes = 0;
    const uint32_t lit_offset = prefix_sum(mask_only ? 4u : uint32_t(__popc(byte_mask)), tmp, total_lit_bytes);
    const uint8_t* lit_ptr = enc + tag_base + tag_bytes + total_desc_bytes + lit_offset;
    auto* planes = reinterpret_cast<uint16_t*>(scratch);

    if (mask_only) {
        byte_mask = load_le32(lit_ptr);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t pair_bits = byte_mask >> (j * 2);
            planes[tid * 16 + ((j + bit_lane) & 15u)] =
                uint16_t(255u * ((pair_bits & 1u) + ((pair_bits & 2u) << 7)));
        }
    } else {
#pragma unroll 4
        for (int j = 0; j < 16; ++j) {
            const uint32_t pair_bits = byte_mask >> (j * 2);
            uint32_t word = (pair_bits & 1u) ? *lit_ptr++ : 0u;
            if (pair_bits & 2u) word |= uint32_t(*lit_ptr++) << 8;
            planes[tid * 16 + ((j + bit_lane) & 15u)] = uint16_t(word);
        }
    }
    __syncthreads();

    uint32_t nz_mask = 0;
    uint64_t lo_half[2] = {};
    uint64_t hi_half[2] = {};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t word = planes[subtile * 256 + j * 16 + ((bit_lane + j) & 15u)];
        nz_mask |= word;
        if (j < 8) {
            lo_half[0] |= uint64_t(word & 255u) << (j * 8);
            lo_half[1] |= uint64_t(word >> 8) << (j * 8);
        } else {
            hi_half[0] |= uint64_t(word & 255u) << ((j - 8) * 8);
            hi_half[1] |= uint64_t(word >> 8) << ((j - 8) * 8);
        }
    }
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const uint64_t tx_lo = transpose_8x8(lo_half[part]);
        const uint64_t tx_hi = transpose_8x8(hi_half[part]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            reinterpret_cast<uint16_t*>(enc)[tid * 16 + part * 8 + j] =
                uint16_t(((tx_lo >> (8 * j)) & 255u) | (((tx_hi >> (8 * j)) & 255u) << 8));
        }
    }
    __syncthreads();
    return nz_mask;
}

} // namespace
} // namespace WALTZ::lossless
