#include "codec.cuh"
#include "api.hpp"
#include "format/Constant.hpp"
#include "format/Layout.hpp"
#include "Statistics.hpp"
#include "waltz.h"

#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace WALTZ {

class DeviceBuffer {
    int device = -1;
    char* data = nullptr;
    dim3 cached_dims{0, 0, 0};
    unsigned cached_block_depth = 0;

    void release() {
        int previous;
        if (device < 0 || cudaGetDevice(&previous) != cudaSuccess) return;
        (void)cudaSetDevice(device);
        if (stream) (void)cudaStreamDestroy(stream);
        delete[] timers;
        if (host_counts) (void)cudaFreeHost(host_counts);
        if (data) (void)cudaFree(data);
        if (overflow) (void)cudaFree(overflow);
        (void)cudaSetDevice(previous);
        data = nullptr;
        overflow = nullptr;
        capacity = overflow_bytes = 0;
        timers = nullptr;
        stream = nullptr;
        host_counts = nullptr;
        device = -1;
    }

  public:
    size_t capacity = 0;
    gpu::Timer* timers = nullptr;
    gpu::Stream stream = nullptr;
    unsigned* host_counts = nullptr;
    uint8_t* overflow = nullptr;
    size_t overflow_bytes = 0;
    bool has_rank = false;
    bool has_offsets = false;

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { release(); }

    char* reserve(size_t bytes, dim3 dims = dim3(0, 0, 0), unsigned block_depth = 0) {
        int current;
        gpu::check(cudaGetDevice(&current));
        if (current != device) {
            release();
            device = current;
        }
        if (bytes > capacity) {
            if (data) gpu::check(cudaFree(data));
            data = nullptr;
            capacity = 0;
            cached_block_depth = 0;
            bytes = align_bytes(bytes, 256);
            gpu::check(cudaMalloc(reinterpret_cast<void**>(&data), bytes));
            capacity = bytes;
        }
        if (block_depth && (block_depth != cached_block_depth || dims.x != cached_dims.x ||
                            dims.y != cached_dims.y || dims.z != cached_dims.z)) {
            has_rank = has_offsets = false;
            cached_dims = dims;
            cached_block_depth = block_depth;
        }
        if (block_depth && !timers) timers = new gpu::Timer[5];
        return data;
    }
};

static thread_local DeviceBuffer storage;

} // namespace WALTZ

namespace WALTZ::gpu {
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
} // namespace WALTZ::gpu

namespace WALTZ::native_repairs {

static __global__ void sort_tile(const uint32_t* keys, const void* values, uint32_t count,
                                 uint32_t* out_keys, void* out_values, unsigned value_bytes,
                                 int end_bit) {
    constexpr int threads = 128;
    constexpr int per_thread = 8;
    using Sort = cub::BlockRadixSort<uint32_t, threads, per_thread, uint32_t>;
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
        return cudaGetLastError();
    }
    if (count <= tile_capacity) {
        sort_tile<<<1, 128, 0, stream>>>(keys, vals, count, out_keys, out_vals, sizeof(T), end_bit);
        return cudaGetLastError();
    }
    return cub::DeviceRadixSort::SortPairs(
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

namespace WALTZ::constant {

template <class T>
__global__ void encode(const T* input, unsigned char* archive, unsigned n, dim3 dims, unsigned* invalid) {
    const T first = input[0];
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) pack(archive, first, dims.x, dims.y, dims.z);
    bool bad = !isfinite(first);
    for (unsigned i = tid; i < n; i += blockDim.x * gridDim.x)
        bad |= input[i] != first;
    if (bad) atomicExch(invalid, 1U);
}

template <class T>
__global__ void fill(T* output, unsigned n, T value) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        output[i] = value;
}

inline unsigned blocks(unsigned n) {
    return std::min(4096U, (n - 1) / 256 + 1);
}

} // namespace WALTZ::constant

namespace WALTZ {

__device__ inline void zero_padding(unsigned char* dst, size_t size) {
    if (threadIdx.x < align_bytes(size) - size)
        dst[size + threadIdx.x] = 0;
}

template <class T>
static __global__ void gather_sections(unsigned char* archive, WaltzHeader hdr, unsigned num_groups,
                                       const uint8_t* slots, const unsigned* offsets,
                                       const uint32_t* pwe_index, const T* pwe_error,
                                       const uint32_t* quant_index, const int32_t* quant_value) {
    const unsigned tid = threadIdx.x;
    const unsigned block = blockIdx.x;
    if (block == 0) {
        zero_padding(archive + sizeof(hdr), hdr.wzp_bytes);
        if (tid) return;
    }

    constexpr unsigned width = sizeof(T);
    const size_t index_bytes = size_t(hdr.num_pwe) * sizeof(uint32_t);
    const size_t error_bytes = size_t(hdr.num_pwe) * width;
    const size_t index_span = align_bytes(index_bytes, width);
    const size_t native_bytes = index_span + error_bytes;
    const unsigned packed_bytes = offsets ? offsets[num_groups] : 0;
    const bool packed = packed_bytes && align_bytes(packed_bytes) < native_bytes;
    hdr.pwe_bytes = packed ? packed_bytes : unsigned(error_bytes);
    if (packed) hdr.flags |= 2u;

    if (!block) {
        *reinterpret_cast<WaltzHeader*>(archive) = hdr;
        return;
    }

    auto* pwe_section = archive + sizeof(hdr) + align_bytes(hdr.wzp_bytes);
    const unsigned group = block - 1;
    if (group < num_groups) {
        if (packed) {
            const unsigned off = offsets[group];
            const unsigned len = offsets[group + 1] - off;
            if (!tid) reinterpret_cast<unsigned*>(pwe_section)[group] = off;
            auto* out = reinterpret_cast<uint32_t*>(pwe_section + off);
            const auto* in = reinterpret_cast<const uint32_t*>(slots + size_t(group) * packed_pwe::slot_bytes<T>);
            for (unsigned j = tid; j < len / 4; j += blockDim.x)
                out[j] = in[j];
            if (group + 1 == num_groups) zero_padding(pwe_section, packed_bytes);
        } else {
            const unsigned j = group * 128 + tid;
            auto* values = pwe_section + index_span;
            if (tid < 128 && j < hdr.num_pwe) {
                reinterpret_cast<unsigned*>(pwe_section)[j] = pwe_index[j];
                reinterpret_cast<T*>(values)[j] = pwe_error[j];
            }
            if (group + 1 == num_groups && tid < index_span - index_bytes)
                pwe_section[index_bytes + tid] = 0;
        }
        return;
    }

    const unsigned j = (group - num_groups) * blockDim.x + tid;
    if (j < hdr.num_quant_outliers) {
        auto* quant_index_data = reinterpret_cast<uint32_t*>(
            pwe_section + (packed ? align_bytes(packed_bytes) : native_bytes));
        auto* quant_value_data = reinterpret_cast<int32_t*>(quant_index_data + hdr.num_quant_outliers);
        quant_index_data[j] = quant_index[j];
        quant_value_data[j] = quant_value[j];
    }
}

template <typename T>
static void compress_gather(void* archive, size_t capacity, uint32_t n,
                            const WaltzHeader& hdr, const uint32_t* pwe_index,
                            const T* pwe_error, const uint32_t* quant_index,
                            const int32_t* quant_value, uint8_t* work, size_t work_bytes,
                            gpu::Stream stream, float& pack_ms, size_t& archive_bytes) {
    const uint32_t num_pwe = hdr.num_pwe;
    const uint32_t num_quant_outliers = hdr.num_quant_outliers;
    const size_t error_bytes = size_t(num_pwe) * sizeof(T);
    const size_t index_span = align_bytes(size_t(num_pwe) * sizeof(uint32_t), alignof(T));
    const size_t native_bytes = index_span + error_bytes;
    const size_t quant_bytes = size_t(num_quant_outliers) * sizeof(uint32_t);
    const size_t fixed_bytes = sizeof(hdr) + align_bytes(hdr.wzp_bytes) + 2 * quant_bytes;
    if (fixed_bytes > capacity) throw std::runtime_error("GPU archive capacity too small");

    const bool preflight = native_bytes > capacity - fixed_bytes || error_bytes > UINT32_MAX;
    const bool try_packing = native_bytes > 24;
    if (preflight && !try_packing) throw std::runtime_error("GPU archive capacity too small");

    const unsigned num_groups = packed_pwe::groups(num_pwe);
    const size_t sizes_at = native_bytes + size_t(num_groups) * packed_pwe::slot_bytes<T>;
    const size_t packed_span = try_packing ? sizes_at + (2 * size_t(num_groups) + 1) * sizeof(unsigned) : native_bytes;
    const size_t quant_at = num_pwe > 1 ? align_bytes(packed_span, 256) : 0;
    const size_t required = quant_at + (num_quant_outliers > 1 ? 2 * quant_bytes : 0);

    const int end_bit = n > 1 ? 32 - __builtin_clz(n - 1U) : 1;
    size_t sort_bytes = 0;
    if (num_pwe > native_repairs::tile_capacity) {
        gpu::check(cub::DeviceRadixSort::SortPairs(
            nullptr, sort_bytes, pwe_index, static_cast<uint32_t*>(nullptr),
            pwe_error, static_cast<T*>(nullptr), num_pwe, 0, end_bit, stream));
    }
    if (num_quant_outliers > native_repairs::tile_capacity) {
        size_t bytes = 0;
        gpu::check(cub::DeviceRadixSort::SortPairs(
            nullptr, bytes, quant_index, static_cast<uint32_t*>(nullptr),
            quant_value, static_cast<int32_t*>(nullptr), num_quant_outliers, 0, end_bit, stream));
        sort_bytes = std::max(sort_bytes, bytes);
    }

    const size_t sort_at = align_bytes(required, 256);
    if (sort_at + sort_bytes > work_bytes) {
        if (sort_at + sort_bytes > storage.overflow_bytes) {
            if (storage.overflow) gpu::check(cudaFree(storage.overflow));
            storage.overflow = nullptr;
            storage.overflow_bytes = 0;
            gpu::check(cudaMalloc(&storage.overflow, sort_at + sort_bytes));
            storage.overflow_bytes = sort_at + sort_bytes;
        }
        work = storage.overflow;
    }

    gpu::Timer& pack_timer = storage.timers[4];
    unsigned packed_bytes = 0;
    uint8_t* slots = nullptr;
    unsigned* offsets = nullptr;
    if (num_pwe > 1) {
        gpu::check(native_repairs::write_pairs(
            pwe_index, pwe_error, num_pwe, end_bit,
            work, work + index_span, work + sort_at, sort_bytes, stream));
        pwe_index = reinterpret_cast<unsigned*>(work);
        pwe_error = reinterpret_cast<T*>(work + index_span);
        if (try_packing) {
            slots = work + native_bytes;
            auto* sizes = reinterpret_cast<unsigned*>(work + sizes_at);
            offsets = sizes + num_groups;
            pack_timer.start(stream);
            packed_pwe::encode_groups<T><<<num_groups, 128, 0, stream>>>(
                pwe_index, pwe_error, num_pwe, slots, sizes);
            packed_pwe::directory<<<1, 256, 0, stream>>>(sizes, offsets, num_groups);
            pack_timer.record_stop(stream);
        }
    }

    if (preflight) {
        gpu::check(cudaMemcpyAsync(
            &packed_bytes, offsets + num_groups, sizeof(unsigned), cudaMemcpyDeviceToHost, stream));
        gpu::check(cudaStreamSynchronize(stream));
        if (error_bytes > UINT32_MAX && (!packed_bytes || align_bytes(packed_bytes) >= native_bytes))
            throw std::runtime_error("PWE section exceeds 32-bit archive size");
        if (!packed_bytes || align_bytes(packed_bytes) > capacity - fixed_bytes)
            throw std::runtime_error("GPU archive capacity too small");
    }

    if (num_quant_outliers > 1) {
        uint8_t* q_work = work + quant_at;
        gpu::check(native_repairs::write_pairs(
            quant_index, quant_value, num_quant_outliers, end_bit,
            q_work, q_work + quant_bytes, work + sort_at, sort_bytes, stream));
        quant_index = reinterpret_cast<const unsigned*>(q_work);
        quant_value = reinterpret_cast<const int*>(q_work + quant_bytes);
    }

    gather_sections<<<1 + num_groups + (num_quant_outliers + 255) / 256, 256, 0, stream>>>(
        static_cast<unsigned char*>(archive), hdr, num_groups, slots, offsets,
        pwe_index, pwe_error, quant_index, quant_value);
    gpu::check(cudaGetLastError());

    if (offsets && !preflight) {
        gpu::check(cudaMemcpyAsync(
            &packed_bytes, offsets + num_groups, sizeof(unsigned), cudaMemcpyDeviceToHost, stream));
    }
    gpu::check(cudaStreamSynchronize(stream));
    if (offsets)
        pack_ms = float(pack_timer.elapsed_ready());
    archive_bytes = fixed_bytes + (packed_bytes ? std::min(align_bytes(packed_bytes), native_bytes) : native_bytes);
}

template <typename T, bool Split = false>
__global__ void apply_q_outliers(T* coefficients, const uint32_t* quant_index, const int32_t* quant_value,
                                 uint32_t num_quant_outliers, double q, T* coarse = nullptr, dim3 dims = dim3()) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_quant_outliers) {
        const T mag = static_cast<T>(quant_value[i]) * static_cast<T>(q);
        T* dst = coefficients + quant_index[i];
        if constexpr (Split)
            dst = lossless::dyadic_coefficient(coefficients, coarse, dims, quant_index[i]);
        *dst = (*dst < T(0)) ? -mag : mag;
    }
}

} // namespace WALTZ

namespace WALTZ::gpu {

template <class T>
__device__ inline void atomicMinFp(T* addr, T value) {
    using I = std::conditional_t<std::is_same_v<T, float>, int, long long>;
    using U = std::make_unsigned_t<I>;
    if (signbit(value))
        atomicMax(reinterpret_cast<U*>(addr), *reinterpret_cast<U*>(&value));
    else
        atomicMin(reinterpret_cast<I*>(addr), *reinterpret_cast<I*>(&value));
}

template <class T>
__device__ inline void atomicMaxFp(T* addr, T value) {
    using I = std::conditional_t<std::is_same_v<T, float>, int, long long>;
    using U = std::make_unsigned_t<I>;
    if (signbit(value))
        atomicMin(reinterpret_cast<U*>(addr), *reinterpret_cast<U*>(&value));
    else
        atomicMax(reinterpret_cast<I*>(addr), *reinterpret_cast<I*>(&value));
}

template <typename T>
__global__ void extrema_kernel(const T* input, uint64_t n, T* minimum, T* maximum, int per_thread) {
    __shared__ T shared_min, shared_max;
    const T failsafe = input[0];
    const uint64_t entry =
        static_cast<uint64_t>(blockDim.x) * static_cast<uint64_t>(per_thread) * blockIdx.x + threadIdx.x;
    T local_min = failsafe;
    T local_max = failsafe;
    bool has_nan = false;
    if (threadIdx.x == 0) {
        shared_min = failsafe;
        shared_max = failsafe;
    }
    __syncthreads();

    for (int r = 0; r < per_thread; ++r) {
        const uint64_t idx = entry + static_cast<uint64_t>(r) * blockDim.x;
        if (idx < n) {
            const T sample = input[idx];
            has_nan |= isnan(sample);
            local_min = min(local_min, sample);
            local_max = max(local_max, sample);
        }
    }
    __syncthreads();

    atomicMinFp<T>(&shared_min, has_nan ? -std::numeric_limits<T>::infinity() : local_min);
    atomicMaxFp<T>(&shared_max, local_max);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicMinFp<T>(minimum, shared_min);
        atomicMaxFp<T>(maximum, shared_max);
    }
}

template <typename T>
inline void extrema_scan(const T* input, uint64_t n, T* extrema, Stream stream) {
    constexpr int threads = 512;
    constexpr uint64_t chunk = 32768;
    constexpr int per_thread = static_cast<int>(chunk / threads);
    const uint64_t grid64 = (n - 1) / chunk + 1;
    if (grid64 > std::numeric_limits<uint32_t>::max())
        throw std::length_error("Extrema grid exceeds uint32 capacity");
    const uint32_t grid = static_cast<uint32_t>(grid64);

    T* minimum = reinterpret_cast<T*>(storage.reserve(256));
    T* maximum = minimum + 1;
    check(cudaMemcpyAsync(minimum, input, sizeof(T), cudaMemcpyDeviceToDevice, stream));
    check(cudaMemcpyAsync(maximum, input, sizeof(T), cudaMemcpyDeviceToDevice, stream));
    extrema_kernel<T><<<grid, threads, 0, stream>>>(input, n, minimum, maximum, per_thread);
    check(cudaMemcpyAsync(extrema, minimum, 2U * sizeof(T), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
}

} // namespace WALTZ::gpu

namespace WALTZ {

// CUDA keeps WZP on the caller stream and runs the inverse transform on
// the repair stream as soon as the forward transform has finished.
template <class Verify>
static void encode_and_verify(const uint16_t* mag, const uint32_t* signs, uint32_t n,
                              uint8_t* wzp_data, uint8_t* wzp_work, unsigned* device_counts,
                              Verify verify, gpu::Stream stream, gpu::Timer* timers) {
    const gpu::Stream auxiliary = storage.stream;
    gpu::Timer& wzp = timers[2];
    gpu::Timer& idwt = timers[3];
    wzp.start(stream);
    lossless::wzp_encode(mag, signs, n, wzp_data, wzp_work, device_counts + 3, stream);
    wzp.record_stop(stream);

    gpu::check(cudaStreamWaitEvent(auxiliary, timers[1].end, 0));
    idwt.start(auxiliary);
    verify(auxiliary);
    idwt.record_stop(auxiliary);
    gpu::check(cudaStreamWaitEvent(stream, idwt.end, 0));
}

static size_t archive_capacity(const WaltzConfig& config) {
    const uint64_t num = config.num;
    const uint64_t width = unsigned(config.type);
    const uint64_t stridez = uint64_t(config.dimx) * config.dimy;
    if (!num || num > UINT32_MAX / 2u || stridez > num || stridez * config.dimz != num)
        throw std::invalid_argument("Invalid GPU field size");
    if (config.ndims == 2 && num * width > UINT32_MAX)
        throw std::invalid_argument("Waltz 2D field exceeds section capacity");
    return archive_size_limit(uint32_t(num), config.type);
}

namespace gpu {

template <class T>
static double value_range(const T* input, size_t n, Stream stream) {
    if (!input || uintptr_t(input) % alignof(T) || !n || n > SIZE_MAX / sizeof(T))
        throw std::invalid_argument("Expected a nonempty device array");
    T extrema[2];
    gpu::extrema_scan(input, n, extrema, stream);
    const double lo = extrema[0];
    const double hi = extrema[1];
    if (!std::isfinite(lo) || !std::isfinite(hi) || hi < lo)
        throw std::invalid_argument("Invalid field extrema");
    const double range = hi - lo;
    if (!std::isfinite(range))
        throw std::range_error("Field range exceeds double");
    return range == 0 ? 0.0 : range;
}

template <class T>
size_t decompress(const WaltzConfig& config, const char* archive, size_t bytes,
                  T* output, Stream stream, const void* host_archive) {
    WaltzHeader hdr;
    if (host_archive) {
        std::memcpy(&hdr, host_archive, sizeof(hdr));
    } else {
        if (!archive || !output || bytes < BlobSize || bytes > archive_capacity(config))
            throw std::invalid_argument("Invalid GPU decompression buffer");
        check(cudaMemcpyAsync(&hdr, archive, sizeof(hdr), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
    }

    const uint32_t n = uint32_t(config.num);
    const dim3 dims(config.dimx, config.dimy, config.dimz);
    if (constant::tagged(hdr.flags)) {
        if (bytes != BlobSize)
            throw std::runtime_error("Invalid constant archive size");
        const T value = constant::unpack<T>(
            reinterpret_cast<const unsigned char*>(&hdr), dims.x, dims.y, dims.z);
        constant::fill<<<constant::blocks(n), 256, 0, stream>>>(output, n, value);
        gpu::check(cudaGetLastError());
        gpu::check(cudaStreamSynchronize(stream));
        return size_t(n) * sizeof(T);
    }

    if (!hdr.valid() || hdr.fp64() != std::is_same_v<T, double> || !(T(hdr.q) > 0) ||
        !std::isfinite(T(hdr.q)) || hdr.num_pwe > n || hdr.num_quant_outliers > n)
        throw std::runtime_error("Invalid GPU archive header");

    const size_t num_groups = (n + 131071u) / 131072u;
    if (uintptr_t(archive) % 8 || hdr.wzp_bytes < num_groups * sizeof(uint32_t) ||
        hdr.wzp_bytes > lossless::wzp_maxsize(n))
        throw std::runtime_error("Invalid GPU archive alignment or magnitude size");

    const uint8_t lxy = wavelet_levels(std::min(config.dimx, config.dimy));
    const uint8_t lz = wavelet_levels(config.dimz);
    const bool dyadic = lxy == lz;
    const uint32_t block_depth = morton_depth(config, dyadic, lz);
    if (hdr.levels_xy != lxy || hdr.levels_z != lz || hdr.dyadic() != dyadic || hdr.reorder_bz != block_depth)
        throw std::runtime_error("Waltz: archive metadata does not match the shape");

    const uint8_t *wzp_data, *pwe_index_data, *pwe_error_data, *quant_index_data, *quant_value_data;
    decompress_scatter(archive, bytes, hdr, wzp_data, pwe_index_data, pwe_error_data,
                       quant_index_data, quant_value_data);

    const bool full_blocks = dims.x % 16 == 0 && dims.y % 16 == 0 && dims.z % block_depth == 0;
    const unsigned shapes = full_blocks ? 1 : 8;
    const size_t entries = size_t(shapes) * 16 * 16 * block_depth;
    const bool needs_offsets = !(full_blocks && (block_depth == 2 || (std::is_same_v<T, float> && block_depth == 16)));
    const size_t tables = 256 + entries * (sizeof(uint16_t) + sizeof(uint32_t));
    const size_t field_bytes = size_t(n) * sizeof(T);

    size_t mask_bytes = 0;
    const uint32_t blocks_x = (dims.x + 15) / 16;
    const uint32_t blocks_y = (dims.y + 15) / 16;
    if (!hdr.num_quant_outliers && hdr.wzp_bytes < (size_t(n) + 7) / 8 && lxy >= 2 &&
        dims.x >= 64 && dims.y >= 16 && (!dyadic || dims.z >= 64) && dims.y <= 8 * 65535 &&
        dims.z <= 65535 && dims.x <= 0x3fffffffu) {
        mask_bytes = size_t(blocks_x) * blocks_y * ((dims.z + block_depth - 1) / block_depth) * sizeof(uint32_t);
    }

    char* base = storage.reserve(tables + 2 * field_bytes + mask_bytes, dims, block_depth);
    T* coefficients = reinterpret_cast<T*>(base);
    T* data = coefficients + n;
    uint32_t* offsets = needs_offsets
        ? reinterpret_cast<uint32_t*>(base + storage.capacity - entries * sizeof(uint32_t))
        : nullptr;

    Timer& offset_timer = storage.timers[0];
    Timer& wzp_timer = storage.timers[1];
    Timer& quant_timer = storage.timers[2];
    Timer& idwt_timer = storage.timers[3];
    Timer& pwe_timer = storage.timers[4];

    const bool build_offsets = needs_offsets && !storage.has_offsets;
    if (build_offsets) {
        if (Waltz_report_enabled) offset_timer.start(stream);
        lossless::build_morton_table<true>(offsets, block_depth, shapes, dims, stream);
        check(cudaGetLastError());
        if (Waltz_report_enabled) offset_timer.record_stop(stream);
        storage.has_offsets = true;
    }

    uint32_t* active_blocks = nullptr;
    if (mask_bytes) {
        active_blocks = reinterpret_cast<uint32_t*>(data + n);
        check(cudaMemsetAsync(active_blocks, 0, mask_bytes, stream));
    }

    T* coarse = (dyadic && lxy > 1) ? data : nullptr;
    if (Waltz_report_enabled) wzp_timer.start(stream);
    lossless::wzp_decode(wzp_data, n, hdr.wzp_bytes, coefficients, offsets, T(hdr.q), dims, block_depth, coarse, stream, active_blocks);
    if (Waltz_report_enabled) wzp_timer.record_stop(stream);

    if (hdr.num_quant_outliers) {
        if (Waltz_report_enabled) quant_timer.start(stream);
        const unsigned blocks = (hdr.num_quant_outliers + 255) / 256;
        const auto* quant_index = reinterpret_cast<const uint32_t*>(quant_index_data);
        const auto* quant_value = reinterpret_cast<const int32_t*>(quant_value_data);
        if (coarse)
            apply_q_outliers<T, true><<<blocks, 256, 0, stream>>>(
                coefficients, quant_index, quant_value, hdr.num_quant_outliers, hdr.q, coarse, dims);
        else
            apply_q_outliers<T><<<blocks, 256, 0, stream>>>(
                coefficients, quant_index, quant_value, hdr.num_quant_outliers, hdr.q);
        if (Waltz_report_enabled) quant_timer.record_stop(stream);
    }

    if (Waltz_report_enabled) idwt_timer.start(stream);
    if (config.ndims == 2)
        allhalo::idwt2d<allhalo::CoefficientLayout::Decode>(
            coefficients, data, output, dims, lxy,
            allhalo::Store<T>{output}, active_blocks, block_depth, stream);
    else
        allhalo::idwt3d<allhalo::CoefficientLayout::Decode>(
            coefficients, data, output, dims, lxy, lz, dyadic,
            allhalo::Store<T>{output}, active_blocks, block_depth, stream);
    gpu::check(cudaGetLastError());
    if (Waltz_report_enabled) idwt_timer.record_stop(stream);

    if (Waltz_report_enabled) pwe_timer.start(stream);
    if (hdr.num_pwe) {
        if (hdr.packed()) {
            packed_pwe::apply<T><<<packed_pwe::groups(hdr.num_pwe), 128, 0, stream>>>(
                output, pwe_error_data, hdr.num_pwe, hdr.pwe_bytes, n);
        } else {
            native_repairs::apply<T><<<(hdr.num_pwe + 255) / 256, 256, 0, stream>>>(
                output,
                reinterpret_cast<const uint32_t*>(pwe_index_data),
                reinterpret_cast<const T*>(pwe_error_data), hdr.num_pwe);
        }
    }
    if (Waltz_report_enabled) pwe_timer.record_stop(stream);
    gpu::check(cudaStreamSynchronize(stream));

    if (Waltz_report_enabled) {
        Waltz_print_decompression(
            field_bytes, bytes,
            {build_offsets ? offset_timer.elapsed_ready() : 0.0,
             wzp_timer.elapsed_ready(),
             hdr.num_quant_outliers ? quant_timer.elapsed_ready() : 0.0,
             idwt_timer.elapsed_ready(),
             pwe_timer.elapsed_ready()});
    }
    return field_bytes;
}

template size_t decompress<float>(const WaltzConfig&, const char*, size_t, float*, Stream, const void*);
template size_t decompress<double>(const WaltzConfig&, const char*, size_t, double*, Stream, const void*);

template <class T>
static size_t compress(const WaltzConfig& config, const T* input, char* archive,
                       size_t capacity, Stream stream) {
    if (!input || !archive)
        throw std::invalid_argument("Missing GPU compression buffer");
    const size_t limit = archive_capacity(config);
    if (config.errorBoundMode != WALTZ_ABS && config.errorBoundMode != WALTZ_REL)
        throw std::invalid_argument("Invalid error bound mode");

    double bound = config.absErrorBound;
    if (config.errorBoundMode == WALTZ_REL) {
        if (!(config.relErrorBound > 0))
            throw std::invalid_argument("REL bound must be positive");
        const double range = value_range(input, config.num, stream);
        bound = config.relErrorBound * range;
        if (!std::isfinite(bound) || (range != 0 && bound == 0))
            throw std::range_error("REL bound is outside the absolute error range");
    }

    const dim3 dims(config.dimx, config.dimy, config.dimz);
    const uint32_t n = uint32_t(config.num);
    const double quantum = 1.5 * bound;
    const uintptr_t src_address = reinterpret_cast<uintptr_t>(input);
    const uintptr_t dst_address = reinterpret_cast<uintptr_t>(archive);
    if (bound != 0 && (dst_address & 7U))
        throw std::invalid_argument("Waltz: archive must be 8-byte aligned");

    const size_t archive_limit = bound == 0 ? constant::size : std::min(capacity, limit);
    const size_t required = bound == 0 ? constant::size : BlobSize + lossless::wzp_maxsize(n);
    if (capacity < required)
        throw std::invalid_argument("GPU archive capacity too small");
    if (src_address <= dst_address ? dst_address - src_address < config.num * sizeof(T)
                                   : src_address - dst_address < archive_limit)
        throw std::invalid_argument("Waltz: input and output buffers overlap");

    if (bound == 0) {
        static_assert(BlobSize == constant::size);
        auto* invalid = reinterpret_cast<unsigned*>(storage.reserve(256));
        gpu::check(cudaMemsetAsync(invalid, 0, sizeof(unsigned), stream));
        constant::encode<<<constant::blocks(n), 256, 0, stream>>>(
            input, reinterpret_cast<unsigned char*>(archive), n, dims, invalid);
        gpu::check(cudaGetLastError());
        unsigned bad = 0;
        gpu::check(cudaMemcpyAsync(&bad, invalid, sizeof(bad), cudaMemcpyDeviceToHost, stream));
        gpu::check(cudaStreamSynchronize(stream));
        if (bad)
            throw std::invalid_argument("Waltz: zero bound requires a finite constant field");
        return constant::size;
    }
    if (!(bound > 0) || !std::isfinite(quantum) || !(T(quantum) > 0) ||
        !std::isfinite(T(quantum)) || !std::isfinite(T(1.0 / quantum)))
        throw std::invalid_argument("Waltz: invalid or unrepresentable bound");

    WaltzHeader hdr{};
    hdr.levels_xy = wavelet_levels(std::min(config.dimx, config.dimy));
    hdr.levels_z = wavelet_levels(config.dimz);
    const bool dyadic = hdr.levels_xy == hdr.levels_z;
    hdr.flags = WaltzHeader::Magic | uint8_t(dyadic) | (std::is_same_v<T, double> ? 4u : 0u);
    hdr.q = quantum;
    const uint32_t block_depth = morton_depth(config, dyadic, hdr.levels_z);
    hdr.reorder_bz = uint8_t(block_depth);

    const unsigned shapes = (dims.x % 16 || dims.y % 16 || dims.z % block_depth) ? 8 : 1;
    const bool regular = shapes == 1 && (block_depth & (block_depth - 1)) == 0;
    const size_t entries = size_t(shapes) * 16 * 16 * block_depth;
    const size_t tables = 256 + entries * (sizeof(uint16_t) + sizeof(uint32_t));
    const size_t field_bytes = size_t(n) * sizeof(T);
    const size_t field_span = align_bytes(field_bytes, 256);
    const size_t mag_bytes = size_t(n) * sizeof(uint16_t);
    const size_t sign_bytes = ((size_t(n) + 8191) / 8192) * 1024;
    const size_t wzp_at = 3 * field_span + align_bytes(mag_bytes, 256) + sign_bytes;
    const size_t work_bytes = wzp_at + align_bytes(lossless::wzp_work_bytes(n), 256);
    if (lossless::wzp_maxsize(n) > UINT32_MAX)
        throw std::invalid_argument("WZP section exceeds 32-bit size");

    static thread_local uint32_t quant_reserve = 1u << 20;
    static thread_local uint32_t pwe_reserve = 1u << 22;
    double rank_ms = 0, dwt_ms = 0, wzp_ms = 0, idwt_ms = 0;

    for (unsigned attempt = 0;; ++attempt) {
        const bool retry = attempt != 0;
        const uint32_t quant_capacity = std::min(n, quant_reserve);
        const uint32_t pwe_capacity = std::min(n, pwe_reserve);
        const size_t quant_span = align_bytes(size_t(quant_capacity) * (sizeof(uint32_t) + sizeof(int32_t)), 256);
        const size_t pwe_span = align_bytes(size_t(pwe_capacity) * (sizeof(uint32_t) + sizeof(T)), 256);
        char* base = storage.reserve(tables + work_bytes + quant_span + pwe_span, dims, block_depth);

        if (!storage.stream)
            check(cudaStreamCreateWithFlags(&storage.stream, cudaStreamNonBlocking));
        if (!storage.host_counts) {
            check(cudaMallocHost(&storage.host_counts, 4 * sizeof(unsigned)));
        }

        unsigned* host_counts = storage.host_counts;
        char* metadata = base + storage.capacity - tables;
        auto* device_counts = reinterpret_cast<unsigned*>(metadata);
        auto* rank = reinterpret_cast<uint16_t*>(metadata + 256);
        auto* work = reinterpret_cast<uint8_t*>(base);
        T* data = reinterpret_cast<T*>(work);
        T* scratch = reinterpret_cast<T*>(work + field_span);
        T* coefficients = reinterpret_cast<T*>(work + 2 * field_span);
        auto* mag = reinterpret_cast<uint16_t*>(work + 3 * field_span);
        auto* signs = reinterpret_cast<uint32_t*>(work + wzp_at - sign_bytes);
        auto* quant_index = reinterpret_cast<uint32_t*>(work + work_bytes);
        auto* quant_value = reinterpret_cast<int32_t*>(quant_index + quant_capacity);
        T* pwe_error = reinterpret_cast<T*>(work + work_bytes + quant_span);
        auto* pwe_index = reinterpret_cast<uint32_t*>(pwe_error + pwe_capacity);

        Timer* timers = storage.timers;
        Timer& rank_timer = timers[0];
        Timer& dwt_timer = timers[1];
        Timer& wzp_timer = timers[2];
        Timer& idwt_timer = timers[3];
        const bool build_rank = !storage.has_rank;
        if (build_rank) {
            rank_timer.start(stream);
            lossless::build_morton_table<false>(rank, block_depth, shapes, dims, stream);
            check(cudaGetLastError());
            rank_timer.record_stop(stream);
            storage.has_rank = true;
        }

        check(cudaMemsetAsync(device_counts, 0, 4 * sizeof(unsigned), stream));
        check(cudaMemsetAsync(mag, 0, mag_bytes, stream));
        check(cudaMemsetAsync(signs, 0, sign_bytes, stream));
        check(CDF97::set_quant_params<T>(
            mag, signs, coefficients, rank, dims, block_depth, quantum,
            quant_index, quant_value, device_counts + 1, quant_capacity, stream));

        dwt_timer.start(stream);
        if (config.ndims == 2) {
            const auto dwt = regular ? allhalo::dwt2d<T, true> : allhalo::dwt2d<T, false>;
            dwt(input, data, scratch, dims, hdr.levels_xy, stream);
        } else {
            const auto dwt = regular ? allhalo::dwt3d<T, true> : allhalo::dwt3d<T, false>;
            dwt(input, data, scratch, coefficients, dims, hdr.levels_xy, hdr.levels_z, dyadic, stream);
        }
        check(cudaGetLastError());
        dwt_timer.record_stop(stream);

        const native_repairs::Emit<T> repairs{
            input, bound, T(bound), device_counts, pwe_index, pwe_error, pwe_capacity, device_counts + 2};
        const auto verify = [&](Stream verify_stream) {
            if (config.ndims == 2)
                allhalo::idwt2d<allhalo::CoefficientLayout::Compression>(
                    coefficients, data, scratch, dims, hdr.levels_xy, repairs, nullptr, 1, verify_stream);
            else
                allhalo::idwt3d<allhalo::CoefficientLayout::Compression>(
                    coefficients, data, scratch, dims, hdr.levels_xy, hdr.levels_z, dyadic,
                    repairs, nullptr, 1, verify_stream);
            check(cudaGetLastError());
        };

        if (!retry) {
            auto* wzp_data = reinterpret_cast<uint8_t*>(archive) + BlobSize;
            encode_and_verify(mag, signs, n, wzp_data, work + wzp_at, device_counts, verify, stream, timers);
        } else {
            idwt_timer.start(stream);
            verify(stream);
            idwt_timer.record_stop(stream);
        }

        check(cudaMemcpyAsync(host_counts, device_counts, 4 * sizeof(unsigned),
                                     cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        const uint32_t num_pwe = host_counts[0];
        const uint32_t num_quant_outliers = host_counts[1];
        if (host_counts[2])
            throw std::runtime_error("Waltz: nonfinite coefficient or unrepresentable pointwise repair");
        if (!retry) hdr.wzp_bytes = host_counts[3];
        if (build_rank) rank_ms += rank_timer.elapsed_ready();
        dwt_ms += dwt_timer.elapsed_ready();
        if (!retry) wzp_ms = wzp_timer.elapsed_ready();
        idwt_ms += idwt_timer.elapsed_ready();
        if (num_pwe > pwe_capacity || num_quant_outliers > quant_capacity) {
            if (retry || num_pwe > n || num_quant_outliers > n)
                throw std::runtime_error("Waltz: inconsistent outlier counts");
            pwe_reserve = std::max(pwe_reserve, num_pwe);
            quant_reserve = std::max(quant_reserve, num_quant_outliers);
        } else {
            hdr.num_pwe = num_pwe;
            hdr.num_quant_outliers = num_quant_outliers;
            float pack_ms = 0;
            size_t archive_bytes;
            compress_gather(archive, archive_limit, n, hdr, pwe_index, pwe_error, quant_index, quant_value,
                            work, work_bytes, stream, pack_ms, archive_bytes);
            Waltz_print_compression<T>(
                field_bytes, {rank_ms, dwt_ms, 0.0, wzp_ms, idwt_ms, double(pack_ms)},
                hdr.wzp_bytes, num_pwe, num_quant_outliers, archive_bytes);
            return archive_bytes;
        }
    }
}

} // namespace gpu
} // namespace WALTZ

const char* Waltz_cuda_last_error(void) {
    return last_error;
}

double Waltz_cuda_value_range(const void* input, size_t n, waltz_type type, void* stream) {
    return api_call([&] {
        if (type == FP32)
            return WALTZ::gpu::value_range(static_cast<const float*>(input), n, static_cast<WALTZ::gpu::Stream>(stream));
        if (type == FP64)
            return WALTZ::gpu::value_range(static_cast<const double*>(input), n, static_cast<WALTZ::gpu::Stream>(stream));
        throw std::invalid_argument("Invalid GPU sample type");
    }, -1.0);
}

size_t Waltz_cuda_archive_size_limit(const WaltzConfig* config) {
    return api_call([&] {
        if (!config) throw std::invalid_argument("Missing GPU configuration");
        config->validateShape();
        return WALTZ::archive_capacity(*config);
    });
}

size_t Waltz_cuda_compressed_buffer_capacity(const WaltzConfig* config) {
    return api_call([&] {
        if (!config) throw std::invalid_argument("Missing GPU configuration");
        config->validate();
        const size_t limit = WALTZ::archive_capacity(*config);
        return config->errorBoundMode == WALTZ_ABS && config->absErrorBound == 0 ? WALTZ::BlobSize : limit;
    });
}

size_t Waltz_cuda_compress(const WaltzConfig* config, const void* input, void* archive,
                           size_t capacity, void* stream) {
    return api_call([&] {
        if (!config) throw std::invalid_argument("Missing GPU configuration");
        char* archive_data = static_cast<char*>(archive);
        if (config->type == FP32)
            return WALTZ::gpu::compress(*config, static_cast<const float*>(input), archive_data,
                                        capacity, static_cast<WALTZ::gpu::Stream>(stream));
        if (config->type == FP64)
            return WALTZ::gpu::compress(*config, static_cast<const double*>(input), archive_data,
                                        capacity, static_cast<WALTZ::gpu::Stream>(stream));
        throw std::invalid_argument("Invalid sample type");
    });
}

size_t Waltz_cuda_decompress(const WaltzConfig* config, const void* archive, size_t bytes,
                             void* output, size_t output_bytes, void* stream) {
    return api_call([&] {
        if (!config) throw std::invalid_argument("Missing GPU configuration");
        if (output_bytes < config->bytes()) throw std::invalid_argument("Output capacity too small");
        const char* archive_data = static_cast<const char*>(archive);
        if (config->type == FP32)
            return WALTZ::gpu::decompress(*config, archive_data, bytes, static_cast<float*>(output),
                                          static_cast<WALTZ::gpu::Stream>(stream));
        if (config->type == FP64)
            return WALTZ::gpu::decompress(*config, archive_data, bytes, static_cast<double*>(output),
                                          static_cast<WALTZ::gpu::Stream>(stream));
        throw std::invalid_argument("Invalid sample type");
    });
}

#ifdef WALTZ_BUILD_TESTS
namespace waltz_test {

namespace pw = WALTZ::packed_pwe;

void pwe_directory(const unsigned* sizes, unsigned* offsets, unsigned groups) {
    pw::directory<<<1, 256>>>(sizes, offsets, groups);
}

template <class T>
void pack_pwe(const unsigned* indices, const T* residual, unsigned count, uint8_t* slots,
              unsigned* sizes, unsigned* offsets) {
    const unsigned groups = pw::groups(count);
    pw::encode_groups<T><<<groups, 128>>>(indices, residual, count, slots, sizes);
    pwe_directory(sizes, offsets, groups);
}

template <class T>
void apply_pwe(T* output, const uint8_t* archive, unsigned count, unsigned bytes, unsigned volume) {
    pw::apply<T><<<pw::groups(count), 128>>>(output, archive, count, bytes, volume);
}

template void pack_pwe(const unsigned*, const float*, unsigned, uint8_t*, unsigned*, unsigned*);
template void pack_pwe(const unsigned*, const double*, unsigned, uint8_t*, unsigned*, unsigned*);
template void apply_pwe(float*, const uint8_t*, unsigned, unsigned, unsigned);
template void apply_pwe(double*, const uint8_t*, unsigned, unsigned, unsigned);

} // namespace waltz_test
#endif
