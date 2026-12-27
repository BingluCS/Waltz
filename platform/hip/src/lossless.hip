#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <type_traits>

#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
#define WS 64
#else
#define WS 32
#endif

#include "lossless.cuh"

namespace WALTZ::lossless {
namespace {

constexpr uint32_t ITEMS_PER_THREAD = (ELEMS_PER_CHUNK + TPB - 1u) / TPB;

// Decoupled lookback at WZP group granularity. Dynamic chunk tickets are issued in
// increasing order, so every predecessor group has an active producer or has published.
__device__ __forceinline__ uint32_t group_lookback(unsigned long long* desc, uint32_t group, uint32_t length) {
    constexpr unsigned long long partial = 1ull << 32;
    constexpr unsigned long long complete = 2ull << 32;
    uint32_t base = 0;
    if (group) {
        __atomic_store_n(desc + group, partial | length, __ATOMIC_RELEASE);
        for (uint32_t prev_group = group; prev_group != 0;) {
            --prev_group;
            unsigned long long word;
            do {
                word = __atomic_load_n(desc + prev_group, __ATOMIC_ACQUIRE);
            } while (!word);
            base += static_cast<uint32_t>(word);
            if (word & complete) break;
        }
    }
    __atomic_store_n(desc + group, complete | (base + length), __ATOMIC_RELEASE);
    return base;
}

__global__ __launch_bounds__(TPB) void encode_kernel(
    const uint8_t* __restrict__ mag_data, uint32_t mag_bytes_total, const uint32_t* __restrict__ signs,
    uint8_t* __restrict__ slots, uint8_t* __restrict__ sign_slots, uint8_t* __restrict__ meta,
    uint8_t* __restrict__ wzp_data, unsigned int* __restrict__ group_done,
    unsigned long long* __restrict__ group_carry, unsigned long long* ticket, uint32_t* wzp_bytes) {
    const uint32_t chunks = mag_bytes_total / CS + (mag_bytes_total % CS != 0U);
    __shared__ __align__(16) long long storage[(CS + TEMP_BYTES) / sizeof(long long)];
    constexpr int counter_slot = (CS + TEMP_BYTES) / sizeof(long long) - 2 - WS;
    auto* const raw = reinterpret_cast<uint8_t*>(storage);
    uint8_t* const transformed = raw;
    uint8_t* const temp = raw + CS;

    __shared__ bool pack_ready;
    while (true) {
        if (threadIdx.x == 0)
            storage[counter_slot] = static_cast<long long>(atomicAdd(ticket, 1ull));
        __syncthreads();
        const uint32_t chunk = static_cast<uint32_t>(storage[counter_slot]);
        if (chunk >= chunks) {
            // Keep wavefronts converged at loop exit to prevent gfx936 hangs on folded back edges.
            __syncthreads();
            return;
        }

        const uint32_t base = chunk * CS;
        const uint32_t raw_bytes = min(static_cast<uint32_t>(CS), mag_bytes_total - base);
        uint32_t any = 0;
        if ((reinterpret_cast<uintptr_t>(mag_data) & 15U) == 0U) {
            const auto* source128 = reinterpret_cast<const uint4*>(mag_data + base);
            auto* shared128 = reinterpret_cast<uint4*>(raw);
            for (uint32_t i = threadIdx.x; i < raw_bytes / 16u; i += blockDim.x) {
                const uint4 value = source128[i];
                shared128[i] = value;
                any |= value.x | value.y | value.z | value.w;
            }
            const uint32_t extra = raw_bytes & 15u;
            if (threadIdx.x < extra) {
                const uint8_t value = mag_data[base + raw_bytes - extra + threadIdx.x];
                raw[raw_bytes - extra + threadIdx.x] = value;
                any |= value;
            }
        } else {
            for (uint32_t i = threadIdx.x; i < raw_bytes; i += blockDim.x) {
                const uint8_t value = mag_data[base + i];
                raw[i] = value;
                any |= value;
            }
        }
        if (raw_bytes < CS) {
            for (uint32_t i = raw_bytes + threadIdx.x; i < CS; i += TPB)
                raw[i] = 0;
        }
        const bool is_zero = __syncthreads_or(any != 0) == 0;

        uint32_t chunk_nnz = 0;
        uint32_t local_nnz = 0;
        uint32_t local_negative = 0;
        uint32_t sign_exclusive = 0;
        uint8_t* const chunk_sign_slot = sign_slots + static_cast<size_t>(chunk) * SIGN_SLOT_BYTES;

        if (!is_zero) {
            auto* sign_stage = reinterpret_cast<uint32_t*>(temp + 512);
            for (uint32_t i = threadIdx.x; i < SIGN_SLOT_BYTES / sizeof(uint32_t); i += blockDim.x)
                sign_stage[i] = 0;
            __syncthreads();

            const auto* mag = reinterpret_cast<const uint16_t*>(raw);
            const uint32_t elements = raw_bytes / sizeof(uint16_t);
            const uint32_t start = threadIdx.x * ITEMS_PER_THREAD;
#if WALTZ_DCU_TUNED
            static_assert(32 % ITEMS_PER_THREAD == 0);
            const unsigned first = base / 2u + start;
            const unsigned sign_bits = start < elements ? (signs[first >> 5] >> (first & 31u)) : 0u;
#endif
#pragma unroll
            for (uint32_t j = 0; j < ITEMS_PER_THREAD; ++j) {
                const uint32_t idx = start + j;
                if (idx < elements && mag[idx] != 0) {
#if WALTZ_DCU_TUNED
                    if ((sign_bits >> j) & 1u)
#else
                    const uint32_t global = base / 2u + idx;
                    if ((signs[global >> 5u] >> (global & 31u)) & 1u)
#endif
                        local_negative |= 1u << local_nnz;
                    ++local_nnz;
                }
            }
            sign_exclusive = prefix_sum(local_nnz, temp, chunk_nnz);
            if (local_negative != 0) {
                const uint32_t word = sign_exclusive >> 5u;
                const uint32_t shift = sign_exclusive & 31u;
                atomicOr(sign_stage + word, local_negative << shift);
                if (shift + local_nnz > 32u)
                    atomicOr(sign_stage + word + 1u, local_negative >> (32u - shift));
            }
            __syncthreads();

            const uint32_t sign_bytes = (chunk_nnz + 7u) / 8u;
            if (threadIdx.x * 4u < sign_bytes)
                reinterpret_cast<uint32_t*>(chunk_sign_slot)[threadIdx.x] = sign_stage[threadIdx.x];
            __syncthreads();
        }

        uint32_t stored_bytes = 0;
        const uint8_t* encoded = raw;
        bool stored_raw = false;
        if (!is_zero) {
            stored_bytes = pack_planes(raw, transformed, temp);
            if (stored_bytes >= raw_bytes || stored_bytes >= 16383u) {
                stored_raw = true;
                stored_bytes = raw_bytes;
                encoded = mag_data + base;
            }
        }

        uint8_t* const destination = slots + static_cast<size_t>(chunk) * CS;
        if (!stored_raw) {
            auto* dst_words = reinterpret_cast<uint32_t*>(destination);
            const auto* src_words = reinterpret_cast<const uint32_t*>(encoded);
            for (uint32_t i = threadIdx.x; i < stored_bytes / 4u; i += TPB)
                dst_words[i] = src_words[i];
            const uint32_t tail = stored_bytes & 3u;
            if (tail && threadIdx.x < 4u) {
                const uint32_t aligned_end = stored_bytes & ~3u;
                destination[aligned_end + threadIdx.x] =
                    threadIdx.x < tail ? encoded[aligned_end + threadIdx.x] : 0;
            }
        } else {
            const uint32_t padded_bytes = (stored_bytes + 3u) & ~3u;
            for (uint32_t i = threadIdx.x; i < padded_bytes; i += TPB)
                destination[i] = i < stored_bytes ? encoded[i] : 0;
        }

        if (threadIdx.x == 0) {
            const uint32_t sign_bytes = (chunk_nnz + 7u) / 8u;
            const uint32_t mag_code = stored_raw ? 0x3fffu : stored_bytes;
            const uint32_t sign_code = sign_bytes == SIGN_SLOT_BYTES ? 0u : sign_bytes;
            const uint32_t meta_word = mag_code | (sign_code << 14u);
            uint8_t* meta_entry = meta + static_cast<size_t>(chunk) * 3u;
            meta_entry[0] = static_cast<uint8_t>(meta_word);
            meta_entry[1] = static_cast<uint8_t>(meta_word >> 8u);
            meta_entry[2] = static_cast<uint8_t>(meta_word >> 16u);
        }
        if (!is_zero) __syncthreads();

        if (threadIdx.x == 0) {
            const uint32_t group = chunk / GROUP_CHUNKS;
            const uint32_t count = min(GROUP_CHUNKS, chunks - group * GROUP_CHUNKS);
            pack_ready = __atomic_fetch_add(group_done + group, 1U, __ATOMIC_ACQ_REL) + 1U == count;
        }
        __syncthreads();

        if (pack_ready) {
            __shared__ uint32_t group_prefix[GROUP_CHUNKS + 1];
            __shared__ uint32_t group_offset;
            __shared__ unsigned group_mask;

            auto* const group_offsets = reinterpret_cast<uint32_t*>(wzp_data);
            uint8_t* const payload = wzp_data + sizeof(uint32_t) * ((chunks + GROUP_CHUNKS - 1) / GROUP_CHUNKS);
            const uint32_t group = chunk / GROUP_CHUNKS;
            const uint32_t first = group * GROUP_CHUNKS;
            const uint32_t group_count = min(GROUP_CHUNKS, chunks - first);

            if (threadIdx.x < 32) {
                const uint32_t lane = threadIdx.x;
                uint32_t bytes = 0;
                if (lane < group_count) {
                    const uint32_t meta_word = load_meta24(meta, first + lane);
                    const uint32_t chunk_raw = min(static_cast<uint32_t>(CS), mag_bytes_total - (first + lane) * CS);
                    bytes = decode_mag_bytes(meta_word, chunk_raw) + decode_sign_bytes(meta_word);
                }
                const uint32_t mask = uint32_t(__ballot(bytes != 0));
                uint32_t inclusive = bytes;
#pragma unroll
                for (uint32_t delta = 1; delta < GROUP_CHUNKS; delta <<= 1u) {
                    const uint32_t prior = __shfl_up(inclusive, delta, 32);
                    if (lane >= delta) inclusive += prior;
                }
                if (lane == 0) group_prefix[0] = 0;
                if (lane < group_count) group_prefix[lane + 1u] = inclusive;
                if (lane + 1u == group_count) {
                    group_mask = mask;
                    const unsigned header = mask ? 2 + 3 * __popc(mask) : 0;
                    group_offset = group_lookback(group_carry, group, inclusive + header);
                    group_offsets[group] = mask ? group_offset : UINT32_MAX;
                    if (first + group_count == chunks)
                        *wzp_bytes = uint32_t(payload - wzp_data) + group_offset + inclusive + header;
                }
            }
            __syncthreads();

            const uint32_t local = threadIdx.x >> 5u;
            const uint32_t lane = threadIdx.x & 31u;
            if (group_prefix[group_count] != 0U && local < group_count) {
                const uint32_t member_chunk = first + local;
                const uint32_t meta_word = load_meta24(meta, member_chunk);
                const uint32_t chunk_raw = min(static_cast<uint32_t>(CS), mag_bytes_total - member_chunk * CS);
                const uint32_t mag_bytes = decode_mag_bytes(meta_word, chunk_raw);
                const uint32_t sign_bytes = decode_sign_bytes(meta_word);
                uint8_t* record = payload + group_offset;
                if (local == 0 && lane < 2)
                    record[lane] = uint8_t(group_mask >> (8 * lane));
                const unsigned rank = __popc(group_mask & ((1u << local) - 1));
                if (mag_bytes && lane < 3)
                    record[2 + rank * 3 + lane] = uint8_t(meta_word >> (8 * lane));

                uint8_t* member_dst = record + 2 + 3 * __popc(group_mask) + group_prefix[local];
                const uint8_t* mag_source = slots + static_cast<size_t>(member_chunk) * CS;
                const uint8_t* sign_source = sign_slots + static_cast<size_t>(member_chunk) * SIGN_SLOT_BYTES;
#pragma unroll
                for (uint32_t part = 0; part < 2u; ++part) {
                    const uint32_t count = part ? sign_bytes : mag_bytes;
                    const uint8_t* src = part ? sign_source : mag_source;
                    uint8_t* dst = member_dst + (part ? mag_bytes : 0u);
                    const uint32_t head = min(count, uint32_t(-uintptr_t(dst)) & 3u);
                    if (lane < head) dst[lane] = src[lane];

                    const uint32_t body = (count - head) & ~3u;
                    const auto* src_words = reinterpret_cast<const uint32_t*>(src);
                    for (uint32_t i = 4u * lane; i < body; i += 128u) {
                        uint32_t word = src_words[i / 4u];
                        if (head) word = (word >> (head * 8u)) | (src_words[i / 4u + 1u] << (32u - head * 8u));
                        *reinterpret_cast<uint32_t*>(dst + head + i) = word;
                    }
                    if (head + body + lane < count)
                        dst[head + body + lane] = src[head + body + lane];
                }
            }
            __syncthreads();
        }
    }
}

// Fast 2D XY plane store when a Morton block has depth 1 (whole 16x16 blocks written row-major).
template <bool Zero, class T>
__device__ __forceinline__ void store_plane_chunks(
    T* coefficients, const uint32_t* offsets, unsigned nx, unsigned first, unsigned count,
    const uint16_t* mag, const uint16_t* signs, T q) {
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
        const unsigned pos = first + i;
        const unsigned strip = pos / (16u * nx);
        const unsigned within = pos - strip * 16u * nx;
        const unsigned start_x = (within >> 8u) * 16u;
        const unsigned rank = within & 255u;
        const unsigned origin = strip * 16u * nx + start_x;
        const bool full_x = start_x + 16u <= nx;

        unsigned src_idx = i;
        unsigned dst_idx;
        if (full_x && rank <= i && 256u - rank <= count - i) {
            dst_idx = origin + (rank & 15u) + (rank >> 4u) * nx;
            if constexpr (!Zero) src_idx = i - rank + rank_16x16x2(rank);
        } else {
            dst_idx = origin + offsets[(full_x ? 0u : 256u) + rank];
        }

        if constexpr (Zero) {
            coefficients[dst_idx] = T(0);
        } else {
            const T value = T(mag[src_idx]) * q;
            coefficients[dst_idx] = ((signs[src_idx >> 4u] >> (src_idx & 15u)) & 1u) ? -value : value;
        }
    }
}

template <bool Plane, typename T>
__global__ __launch_bounds__(TPB) void decode_kernel(
    const uint8_t* __restrict__ wzp_data, uint32_t chunks, uint32_t groups, uint32_t mag_bytes_total,
    T* __restrict__ coefficients, const uint32_t* __restrict__ offsets, T q,
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t block_depth,
    T* coarse = nullptr, LowRouting route = LowRouting::Linear,
    StoreLayout layout = StoreLayout::General) {
    const CoefficientTarget<T> target{coefficients, coarse, dim3(nx, ny, nz), route};
    __shared__ __align__(16) long long storage[STORAGE_BYTES / sizeof(long long)];
    auto* const encoded = reinterpret_cast<uint8_t*>(storage);
    uint8_t* const expanded = encoded + CS;
    uint8_t* const temp = expanded + CS;

    const uint32_t chunk = blockIdx.x;
    if (chunk >= chunks) return;

    const auto* group_offsets = reinterpret_cast<const uint32_t*>(wzp_data);
    const uint32_t group = chunk / GROUP_CHUNKS;
    const uint32_t local = chunk % GROUP_CHUNKS;
    const uint32_t group_off = group_offsets[group];
    const auto* body = reinterpret_cast<const uint8_t*>(group_offsets + groups);
    const uint8_t* record = group_off == UINT32_MAX ? wzp_data : body + group_off;
    const unsigned mask = group_off == UINT32_MAX ? 0u : (uint32_t(record[0]) | (uint32_t(record[1]) << 8));
    const uint8_t* metadata = record + 2;
    const uint8_t* payload = metadata + 3 * __popc(mask);
    const uint32_t base = chunk * CS;
    const uint32_t raw_bytes = min(static_cast<uint32_t>(CS), mag_bytes_total - base);

    const unsigned active_before = __popc(mask & ((1u << local) - 1));
    const uint32_t meta_word = (mask & (1u << local)) ? load_meta24(metadata, active_before) : 0u;
    const uint32_t stored_bytes = decode_mag_bytes(meta_word, raw_bytes);

    auto* const shared_begin = reinterpret_cast<uint32_t*>(storage);
    uint32_t chunk_begin = 0;
    if (stored_bytes != 0U) {
        if (threadIdx.x < 32) {
            const uint32_t lane = threadIdx.x;
            uint32_t bytes = 0;
            if (lane < active_before) {
                const uint32_t prev_meta = load_meta24(metadata, lane);
                bytes = decode_mag_bytes(prev_meta, CS) + decode_sign_bytes(prev_meta);
            }
            for (int delta = 16; delta; delta >>= 1)
                bytes += __shfl_xor(bytes, delta, 32);
            if (lane == 0) *shared_begin = bytes;
        }
        __syncthreads();
        chunk_begin = *shared_begin;
        __syncthreads();
    }

    const uint32_t elements = raw_bytes / sizeof(uint16_t);
    const uint32_t elem_base = base / sizeof(uint16_t);
    if (stored_bytes == 0) {
        if constexpr (Plane)
            store_plane_chunks<true>(coefficients, offsets, nx, elem_base, elements, nullptr, nullptr, q);
        else
            clear_decoded_chunk(target, coefficients, offsets, expanded, elem_base, elements,
                                nx, ny, nz, block_depth, layout);
        return;
    }

    const uint8_t* source = payload + chunk_begin;
    for (uint32_t i = threadIdx.x; i < stored_bytes; i += blockDim.x)
        encoded[i] = source[i];
    __syncthreads();

    uint32_t nz_mask = 0;
    if (stored_bytes < raw_bytes) {
        nz_mask = unpack_planes(encoded, expanded, temp);
    } else {
        const auto* raw_mag = reinterpret_cast<const uint16_t*>(encoded);
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint32_t idx = 16u * threadIdx.x + j;
            nz_mask |= uint32_t(idx < elements && raw_mag[idx] != 0) << j;
        }
    }
    __syncthreads();

    const auto* mag = reinterpret_cast<const uint16_t*>(encoded);
    const uint8_t* packed_sign = source + stored_bytes;
    const uint32_t local_nnz = __popc(nz_mask);
    uint32_t total_nnz = 0;
    const uint32_t sign_bit_off = prefix_sum(local_nnz, expanded, total_nnz);
    uint32_t neg_bits = 0;
    if (local_nnz) {
        const uint32_t byte_idx = sign_bit_off / 8u;
        const uint32_t bit_shift = sign_bit_off % 8u;
        uint32_t packed = packed_sign[byte_idx];
        if (bit_shift + local_nnz > 8u) packed |= uint32_t(packed_sign[byte_idx + 1u]) << 8u;
        if (bit_shift + local_nnz > 16u) packed |= uint32_t(packed_sign[byte_idx + 2u]) << 16u;
        packed >>= bit_shift;
        if (nz_mask == 65535u) {
            neg_bits = packed & 65535u;
        } else {
            for (uint32_t rem = nz_mask; rem; rem &= rem - 1u) {
                if (packed & 1u) neg_bits |= rem & (0u - rem);
                packed >>= 1u;
            }
        }
    }
    reinterpret_cast<uint16_t*>(temp)[threadIdx.x] = static_cast<uint16_t>(neg_bits);
    __syncthreads();

    if constexpr (Plane) {
        store_plane_chunks<false>(coefficients, offsets, nx, elem_base, elements, mag,
                                  reinterpret_cast<const uint16_t*>(temp), q);
    } else {
        store_decoded_chunk(target, mag, reinterpret_cast<const uint16_t*>(temp), offsets, expanded,
                            q, elem_base, elements, nx, ny, nz, block_depth, route, layout);
    }
}

} // namespace

void wzp_encode(const uint16_t* mag, const uint32_t* signs, uint32_t n, uint8_t* wzp_data,
                uint8_t* wzp_work, uint32_t* wzp_bytes, gpu::Stream stream) {
    const uint32_t chunks = (n + ELEMS_PER_CHUNK - 1) / ELEMS_PER_CHUNK;
    const uint32_t groups = (chunks + GROUP_CHUNKS - 1) / GROUP_CHUNKS;
    uint8_t* sign_slots = wzp_work + size_t(chunks) * CS;
    uint8_t* meta = sign_slots + size_t(chunks) * SIGN_SLOT_BYTES;
    uint8_t* counters = meta + align_bytes(chunks * 3, 256);
    auto* group_done = reinterpret_cast<uint32_t*>(counters);
    auto* group_carry = reinterpret_cast<unsigned long long*>(counters + align_bytes(groups * sizeof(uint32_t), 256));
    unsigned long long* ticket = group_carry + groups;

    static thread_local int cached_device = -1;
    static thread_local int compute_units = 0;
    int device;
    gpu::check(hipGetDevice(&device));
    if (cached_device != device) {
        gpu::check(hipDeviceGetAttribute(&compute_units, hipDeviceAttributeMultiprocessorCount, device));
        cached_device = device;
    }
    const unsigned blocks = WALTZ_DCU_TUNED ? std::min(chunks, 2u * unsigned(compute_units)) : 512u;

    gpu::check(hipMemsetAsync(counters, 0, wzp_work_bytes(n) - (counters - wzp_work), stream));
    encode_kernel<<<blocks, TPB, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(mag), n * sizeof(uint16_t),
        signs, wzp_work, sign_slots, meta, wzp_data, group_done, group_carry, ticket, wzp_bytes);
    gpu::check(hipGetLastError());
}

template <class T>
void wzp_decode(const void* wzp_data, uint32_t n, T* coefficients, const uint32_t* offsets, T q,
                const dim3& dims, uint32_t block_depth, T* coarse, gpu::Stream stream,
                uint32_t* active_blocks) {
    (void)active_blocks;
    const uint32_t chunks = (n + ELEMS_PER_CHUNK - 1) / ELEMS_PER_CHUNK;
    const uint32_t groups = (chunks + GROUP_CHUNKS - 1) / GROUP_CHUNKS;
    const uint32_t mag_bytes_total = n * sizeof(uint16_t);
    if (!coarse && dims.z == 1 && block_depth == 1 && !(dims.y & 15u) && dims.x <= UINT32_MAX / 16) {
        decode_kernel<true, T><<<chunks, TPB, 0, stream>>>(
            static_cast<const uint8_t*>(wzp_data), chunks, groups, mag_bytes_total, coefficients, offsets, q,
            dims.x, dims.y, 1, 1);
        gpu::check(hipGetLastError());
        return;
    }
    const bool aligned_low = dims.x % 32 == 0 && dims.y % 32 == 0 && dims.z % (2 * block_depth) == 0;
    const LowRouting route = !coarse ? LowRouting::Linear
                           : aligned_low ? LowRouting::PerMortonBlock
                           : LowRouting::PerElement;
    const bool full = dims.x % 16 == 0 && dims.y % 16 == 0 && dims.z % block_depth == 0;
    const StoreLayout layout = (full && block_depth == 2) ? StoreLayout::RegularBz2
                             : (full && block_depth == 16 && std::is_same_v<T, float>) ? StoreLayout::RegularBz16
                             : StoreLayout::General;
    decode_kernel<false, T><<<chunks, TPB, 0, stream>>>(
        static_cast<const uint8_t*>(wzp_data), chunks, groups, mag_bytes_total, coefficients, offsets, q,
        dims.x, dims.y, dims.z, block_depth, coarse, route, layout);
    gpu::check(hipGetLastError());
}

template void wzp_decode<float>(const void*, uint32_t, float*, const uint32_t*, float,
                                const dim3&, uint32_t, float*, gpu::Stream, uint32_t*);
template void wzp_decode<double>(const void*, uint32_t, double*, const uint32_t*, double,
                                 const dim3&, uint32_t, double*, gpu::Stream, uint32_t*);

} // namespace WALTZ::lossless
