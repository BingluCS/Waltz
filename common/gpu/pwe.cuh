#pragma once

#include "runtime.cuh"
#include "format/PackedPwe.hpp"
#include <cmath>
#include <cstdint>
#include <type_traits>

#if WALTZ_HIP
#include <hipcub/hipcub.hpp>
#else
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#endif

namespace WALTZ::gpu {
#if WALTZ_HIP
constexpr unsigned lanes = WALTZ_DCU_TUNED ? 64 : 32;

template <class T>
__device__ inline T down(T x, unsigned delta) {
    return __shfl_down(x, delta, lanes);
}
__device__ inline unsigned up(unsigned x, unsigned delta) {
    return __shfl_up(x, delta, lanes);
}
__device__ inline unsigned shuffle(unsigned x, unsigned src_lane) {
    return __shfl(x, src_lane, lanes);
}
__device__ inline double sub(double a, double b) { return a - b; }
__device__ inline double add(double a, double b) { return a + b; }
#else
constexpr unsigned lanes = 32;

template <class T>
__device__ inline T down(T x, unsigned delta) {
    return __shfl_down_sync(~0u, x, delta);
}
__device__ inline unsigned up(unsigned x, unsigned delta) {
    return __shfl_up_sync(~0u, x, delta);
}
__device__ inline unsigned shuffle(unsigned x, unsigned src_lane) {
    return __shfl_sync(~0u, x, src_lane);
}
__device__ inline double sub(double a, double b) { return __dsub_rn(a, b); }
__device__ inline double add(double a, double b) { return __dadd_rn(a, b); }
#endif
} // namespace WALTZ::gpu

namespace WALTZ::native_repairs {
#if WALTZ_HIP
namespace radix = hipcub;
#else
namespace radix = cub;
#endif

// Exact TwoDiff error-bound check on rounding-boundary ties.
__device__ inline bool within(double a, double b, double bound) {
    const double hi = gpu::sub(a, b);
    if (!isfinite(hi) || fabs(hi) > bound) return false;
    if (fabs(hi) < bound) return true;
    const double bv = gpu::sub(a, hi);
    const double lo = gpu::add(gpu::sub(a, gpu::add(hi, bv)), gpu::sub(bv, b));
    return !((hi > 0 && lo > 0) || (hi < 0 && lo < 0));
}

template <class T>
struct Emit {
    const T* input;
    double bound;
    T native_bound;
    unsigned* num_pwe;
    uint32_t* pwe_index;
    T* pwe_error;
    unsigned pwe_capacity;
    unsigned* invalid;

    __device__ __forceinline__ void operator()(T value, size_t i) const {
        check(value, input[i], i);
    }

    __device__ __forceinline__ void pair(T left, T right, size_t i) const {
        if constexpr (std::is_same_v<T, float>) {
            if ((reinterpret_cast<uintptr_t>(input + i) & 7u) == 0) {
                const float2 refs = *reinterpret_cast<const float2*>(input + i);
                check(left, refs.x, i);
                check(right, refs.y, i + 1);
                return;
            }
        }
        check(left, input[i], i);
        check(right, input[i + 1], i + 1);
    }

    __device__ __forceinline__ void check(T value, T ref, size_t i) const {
        const T err = value - ref;
        const T mag = fabs(err);
        if (mag < native_bound) return;
        if (mag == native_bound && within(double(value), double(ref), bound)) return;
        if (!isfinite(err) || !within(double(value - err), double(ref), bound)) {
            atomicOr(invalid, 1U);
            return;
        }
        const unsigned slot = atomicAdd(num_pwe, 1U);
        if (slot < pwe_capacity) {
            pwe_index[slot] = uint32_t(i);
            pwe_error[slot] = err;
        }
    }
};

static __global__ void sort_tile(const uint32_t* keys, const void* values, uint32_t count,
                                 uint32_t* out_keys, void* out_values, unsigned value_bytes,
                                 int end_bit) {
    constexpr int threads = 128;
    constexpr int per_thread = 8;
    using Sort = radix::BlockRadixSort<uint32_t, threads, per_thread, uint32_t>;
    __shared__ typename Sort::TempStorage storage;
    uint32_t local[per_thread];
    uint32_t slots[per_thread];
#pragma unroll
    for (int j = 0; j < per_thread; ++j) {
        const unsigned i = threadIdx.x * per_thread + j;
        slots[j] = i;
        local[j] = i < count ? keys[i] : UINT32_MAX;
    }
    Sort(storage).SortBlockedToStriped(local, slots, 0, end_bit);
#pragma unroll
    for (int j = 0; j < per_thread; ++j) {
        const unsigned out = j * threads + threadIdx.x;
        if (out < count) {
            out_keys[out] = local[j];
            const auto* from = static_cast<const unsigned char*>(values) + size_t(slots[j]) * value_bytes;
            auto* to = static_cast<unsigned char*>(out_values) + size_t(out) * value_bytes;
            if (value_bytes == 8)
                memcpy(to, from, 8);
            else
                memcpy(to, from, 4);
        }
    }
}

template <class T>
__global__ void sort_warp(const uint32_t* keys, const T* values,
                          uint32_t count, uint32_t* out_keys, T* out_values) {
    const unsigned lane = threadIdx.x;
    const uint32_t key = lane < count ? keys[lane] : UINT32_MAX;
    unsigned rank = 0;
    for (unsigned i = 0; i < count; ++i) {
        const uint32_t other = gpu::shuffle(key, i);
        rank += other < key || (other == key && i < lane);
    }
    if (lane < count) {
        out_keys[rank] = key;
        out_values[rank] = values[lane];
    }
}

constexpr unsigned tile_capacity = 1024;

template <class T>
WALTZ::gpu::Error write_pairs(const uint32_t* keys, const T* vals, uint32_t count, int end_bit,
                              uint8_t* key_dst, uint8_t* val_dst, void* scratch, size_t bytes,
                              WALTZ::gpu::Stream stream) {
    auto* out_keys = reinterpret_cast<uint32_t*>(key_dst);
    auto* out_vals = reinterpret_cast<T*>(val_dst);
    using gpu::lanes;
    if (count <= lanes) {
        sort_warp<<<1, lanes, 0, stream>>>(keys, vals, count, out_keys, out_vals);
        return WALTZ_GPU(GetLastError)();
    }
    if (count <= tile_capacity) {
        sort_tile<<<1, 128, 0, stream>>>(keys, vals, count, out_keys, out_vals, sizeof(T), end_bit);
        return WALTZ_GPU(GetLastError)();
    }
    return radix::DeviceRadixSort::SortPairs(
        scratch, bytes, keys, out_keys, vals, out_vals, count, 0, end_bit, stream);
}

template <typename T>
__global__ void apply(T* output, const uint32_t* pwe_index, const T* pwe_error, uint32_t num_pwe) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_pwe)
        output[pwe_index[i]] -= pwe_error[i];
}

} // namespace WALTZ::native_repairs

namespace WALTZ::packed_pwe {

template <class T>
constexpr unsigned slot_bytes = 8 + sizeof(T) + (block - 1) * 4 + block * sizeof(T);

using gpu::lanes;

struct Stats {
    unsigned long long common;
    unsigned long long any;
    unsigned gaps;
    unsigned long long lower, upper;
};

__device__ inline Stats merge(Stats a, Stats b) {
    return {a.common & b.common, a.any | b.any, a.gaps | b.gaps, min(a.lower, b.lower), max(a.upper, b.upper)};
}

template <class U>
__device__ inline uint32_t packed_word(const U* values, unsigned count, unsigned bit_width, unsigned start_bit) {
    unsigned i = start_bit / bit_width;
    const unsigned skip = start_bit - i * bit_width;
    uint32_t word = uint32_t(values[i] >> skip);
    for (unsigned shift = bit_width - skip; shift < 32 && ++i < count; shift += bit_width)
        word |= uint32_t(values[i]) << shift;
    return word;
}

template <class T>
__global__ void encode_groups(const unsigned* pwe_index, const T* pwe_error,
                              unsigned num_pwe, uint8_t* slots, unsigned* sizes) {
    const unsigned group = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned first = group * block;
    const unsigned count = min(block, num_pwe - first);
    const unsigned lane = tid % lanes;
    const unsigned warp = tid / lanes;

    __shared__ uint32_t gaps[block];
    __shared__ Word<T> tokens[block];
    __shared__ Stats warps[block / lanes];
    __shared__ Desc spec;

    const T sample = tid < count ? pwe_error[first + tid] : T(0);
    const unsigned gap = (tid && tid < count) ? (pwe_index[first + tid] - pwe_index[first + tid - 1] - 1) : 0;
    if (tid) gaps[tid - 1] = gap;

    const Word<T> bits = raw(sample);
    const uint64_t mag = bits & ~signbit_v<T>;
    Stats stats{tid < count ? mag : UINT64_MAX, mag, gap, tid < count ? mag : UINT64_MAX, mag};
    for (unsigned d = lanes / 2; d; d /= 2)
        stats = merge(stats, {gpu::down(stats.common, d), gpu::down(stats.any, d), gpu::down(stats.gaps, d),
                              gpu::down(stats.lower, d), gpu::down(stats.upper, d)});
    if (!lane) warps[warp] = stats;
    __syncthreads();

    if (!tid) {
        Stats all = warps[0];
        for (unsigned w = 1; w < block / lanes; ++w)
            all = merge(all, warps[w]);
        spec = describe(all.common, all.any, all.gaps);
        spec.base = all.lower;
        spec.value_width = 1 + width((all.upper - all.lower) >> spec.shift);
        sizes[group] = record_size<T>(spec, count);
    }
    __syncthreads();

    const Desc desc = spec;
    uint8_t* record = slots + size_t(group) * slot_bytes<T>;
    if (!tid) header<T>(record, desc, pwe_index[first]);
    if (tid < count) tokens[tid] = token(bits, desc);
    __syncthreads();

    const unsigned gap_bytes = bitbytes(count - 1, desc.gap_width);
    const unsigned payload_bytes = gap_bytes + bitbytes(count, desc.value_width);
    auto* words = reinterpret_cast<uint32_t*>(record + 8 + sizeof(T));
    // Only the word straddling the two streams reads both arrays.
    for (unsigned byte = 4 * tid; byte < payload_bytes; byte += 4 * block) {
        unsigned word = 0;
        if (byte < gap_bytes)
            word = packed_word(gaps, count - 1, desc.gap_width, byte * 8);
        if (byte + 4 > gap_bytes) {
            const unsigned begin = max(byte, gap_bytes);
            word |= packed_word(tokens, count, desc.value_width, (begin - gap_bytes) * 8) << ((begin - byte) * 8);
        }
        words[byte / 4] = word;
    }
}

static __global__ void directory(const unsigned* sizes, unsigned* offsets, unsigned num_groups) {
    __shared__ unsigned warp_base[256 / lanes];
    __shared__ uint64_t carry;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % lanes;
    const unsigned warp = tid / lanes;
    if (!tid) carry = 4 * num_groups;
    __syncthreads();

    for (unsigned base = 0; base < num_groups; base += 256) {
        const unsigned g = base + tid;
        const unsigned len = g < num_groups ? sizes[g] : 0;
        unsigned inclusive = len;
        for (unsigned d = 1; d < lanes; d *= 2) {
            const unsigned prior = gpu::up(inclusive, d);
            if (lane >= d) inclusive += prior;
        }
        if (lane == lanes - 1) warp_base[warp] = inclusive;
        __syncthreads();

        if (!tid) {
            uint64_t pos = carry;
            for (unsigned w = 0; w < 256 / lanes; ++w) {
                const unsigned val = warp_base[w];
                warp_base[w] = unsigned(pos);
                pos += val;
            }
            carry = pos;
        }
        __syncthreads();

        if (g < num_groups)
            offsets[g] = warp_base[warp] + inclusive - len;
        __syncthreads();
    }
    if (!tid) offsets[num_groups] = carry > UINT32_MAX ? 0 : unsigned(carry);
}

template <class T>
__global__ void assemble(const uint8_t* slots, const unsigned* offsets, uint8_t* output) {
    const unsigned group = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned begin = offsets[group];
    const unsigned bytes = offsets[group + 1] - begin;
    if (!tid) reinterpret_cast<uint32_t*>(output)[group] = begin;
    const auto* src = reinterpret_cast<const uint32_t*>(slots + size_t(group) * slot_bytes<T>);
    auto* dst = reinterpret_cast<uint32_t*>(output + begin);
    for (unsigned j = tid; j < bytes / 4; j += blockDim.x)
        dst[j] = src[j];
}

template <class T>
__global__ void apply(T* output, const uint8_t* pwe_section, unsigned num_pwe,
                      unsigned pwe_bytes, unsigned n) {
    const unsigned group = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % lanes;
    const unsigned warp = tid / lanes;
    const unsigned count = min(block, num_pwe - group * block);
    const unsigned num_groups = groups(num_pwe);
    if (pwe_bytes < 4 * num_groups) return;

    const unsigned offset = unsigned(get(pwe_section + 4 * group, 4));
    const unsigned end = group + 1 < num_groups ? unsigned(get(pwe_section + 4 * (group + 1), 4)) : pwe_bytes;
    if (offset < 4 * num_groups || end > pwe_bytes || offset > end || end - offset < 8 + sizeof(T))
        return;

    const uint8_t* record = pwe_section + offset;
    const Desc desc = descriptor<T>(record);
    const uint8_t* gaps = record + 8 + sizeof(T);
    const uint8_t* values = gaps + bitbytes(count - 1, desc.gap_width);
    unsigned step = tid && tid < count ? 1 + unsigned(unpack(gaps, tid - 1, desc.gap_width)) : 0;
    for (unsigned delta = 1; delta < lanes; delta *= 2) {
        const unsigned prior = gpu::up(step, delta);
        if (lane >= delta) step += prior;
    }

    __shared__ unsigned warp_sums[block / lanes];
    if (lane == lanes - 1) warp_sums[warp] = step;
    __syncthreads();

    unsigned idx = unsigned(get(record, 4)) + step;
    for (unsigned w = 0; w < warp; ++w) idx += warp_sums[w];
    if (tid >= count || idx >= n) return;
    output[idx] -= restore<T>(unpack(values, tid, desc.value_width), desc);
}

} // namespace WALTZ::packed_pwe
