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
void wzp_decode(const void* wzp_data, uint32_t n, uint32_t payload_bytes, T* coefficients, const uint32_t* offsets, T q,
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

inline size_t wzp_work_bytes(uint32_t n) {
    const size_t chunks = (size_t(n) + ELEMS_PER_CHUNK - 1) / ELEMS_PER_CHUNK;
    const size_t groups = (chunks + GROUP_CHUNKS - 1) / GROUP_CHUNKS;
    return chunks * (CS + SIGN_SLOT_BYTES + 128) + align_bytes(chunks * 4, 256) +
           align_bytes(groups * sizeof(uint32_t), 256) + (groups + 1) * sizeof(unsigned long long);
}

enum class LowRouting : uint8_t { Linear, PerElement, PerMortonBlock };
enum class StoreLayout : uint8_t { General = 1, RegularBz2 = 2, RegularBz16 = 3 };

namespace {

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

#endif

} // namespace
} // namespace WALTZ::lossless
