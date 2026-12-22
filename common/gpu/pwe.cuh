#pragma once
#include "runtime.cuh"
#include "format/PackedPwe.hpp"
#include <type_traits>
#if WALTZ_HIP
#include "utils/wave.hpp"
#include <hipcub/hipcub.hpp>
#else
#include <cub/device/device_radix_sort.cuh>
#include <cub/block/block_radix_sort.cuh>
#endif
#include <cmath>
#include <cstdint>

namespace WALTZ::gpu {
#if WALTZ_HIP
constexpr unsigned lanes = WALTZ_DCU_TUNED ? 64 : 32;
template<class T> __device__ inline T down(T x, unsigned d) { return __shfl_down(x,d,lanes); }
__device__ inline unsigned up(unsigned x, unsigned d) { return __shfl_up(x,d,lanes); }
__device__ inline unsigned shuffle(unsigned x, unsigned i) { return __shfl(x,i,lanes); }
__device__ inline double sub(double a, double b) { return dcu_sub(a,b); }
__device__ inline double add(double a, double b) { return dcu_add(a,b); }
#else
constexpr unsigned lanes = 32;
template<class T> __device__ inline T down(T x, unsigned d) { return __shfl_down_sync(~0u,x,d); }
__device__ inline unsigned up(unsigned x, unsigned d) { return __shfl_up_sync(~0u,x,d); }
__device__ inline unsigned shuffle(unsigned x, unsigned i) { return __shfl_sync(~0u,x,i); }
__device__ inline double sub(double a, double b) { return __dsub_rn(a,b); }
__device__ inline double add(double a, double b) { return __dadd_rn(a,b); }
#endif
} // namespace WALTZ::gpu

namespace WALTZ::native_repairs {
#if WALTZ_HIP
namespace radix = hipcub;
#else
namespace radix = cub;
#endif

// Slow only for errors on the rounding boundary. Compare the exact difference
// of the represented values, including the low part of a rounded tie.
__device__ inline bool within(double a, double b, double bound) {
    const double hi = gpu::sub(a, b);
    if (!isfinite(hi) || fabs(hi) > bound) return false;
    if (fabs(hi) < bound) return true;
    const double bv = gpu::sub(a, hi);
    const double lo = gpu::add(gpu::sub(a, gpu::add(hi, bv)), gpu::sub(bv, b));
    return !((hi > 0 && lo > 0) || (hi < 0 && lo < 0));
}

// Final lifting output: record exactly the CPU's native residual. Check the
// value the decoder will return here, while the sample is still in registers.
template<class T> struct Emit {
    const T* original;
    double bound;
    T native_bound;
    unsigned* count;
    uint32_t* indices;
    T* errors;
    unsigned capacity;
    unsigned* invalid;
    __device__ __forceinline__ void operator()(T value, size_t i) const {
        check(value, original[i], i);
    }
    __device__ __forceinline__ void pair(T left, T right, size_t i) const {
        if constexpr (std::is_same_v<T,float>) {
            if ((reinterpret_cast<uintptr_t>(original+i)&7u)==0) {
                const float2 refs=*reinterpret_cast<const float2*>(original+i);
                check(left,refs.x,i);
                check(right,refs.y,i+1);
                return;
            }
        }
        check(left,original[i],i);
        check(right,original[i+1],i+1);
    }
    __device__ __forceinline__ void check(T value, T ref, size_t i) const {
        const T err = value - ref;
        const T mag = fabs(err);
        if (mag < native_bound) return;
        // A native-width tie can still exceed the caller's double bound.
        // Store the usual signed residual in that case, after checking the
        // exact sample the decoder obtains by subtracting it.
        if (mag == native_bound && within(double(value), double(ref), bound)) return;
        if (!isfinite(err) || !within(double(value - err), double(ref), bound)) {
            atomicOr(invalid, 1U);
            return;
        }
        const unsigned slot = atomicAdd(count, 1U);
        if (slot < capacity) { indices[slot] = uint32_t(i); errors[slot] = err; }
    }
};

// Sort slot indices so the same CTA kernel serves all repair value types.
static __global__ void sort_tile(const uint32_t* keys, const void* values, uint32_t count,
                                 uint32_t* out_keys, void* out_values, unsigned value_bytes,
                                 int end_bit) {
    constexpr int threads = 128, per_thread = 8;
    using Sort = radix::BlockRadixSort<uint32_t, threads, per_thread, uint32_t>;
    __shared__ typename Sort::TempStorage storage;
    uint32_t local[per_thread], slots[per_thread];
    #pragma unroll
    for (int j = 0; j < per_thread; ++j) {
        const unsigned i = threadIdx.x * per_thread + j;
        slots[j] = i;
        local[j] = i < count ? keys[i] : UINT32_MAX;
    }
    // Padding follows all real slots, including ties in the active key bits.
    Sort(storage).SortBlockedToStriped(local, slots, 0, end_bit);
    #pragma unroll
    for (int j = 0; j < per_thread; ++j) {
        const unsigned out = j * threads + threadIdx.x;
        if (out < count) {
            out_keys[out] = local[j];
            const auto* from = static_cast<const unsigned char*>(values) + size_t(slots[j]) * value_bytes;
            auto* to = static_cast<unsigned char*>(out_values) + size_t(out) * value_bytes;
            if (value_bytes == 8) memcpy(to, from, 8); else memcpy(to, from, 4);
        }
    }
}

// For a single warp every unique point index can rank itself directly.
template<class T> __global__ void sort_warp(const uint32_t* keys, const T* values,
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

// Sort only the atomic side records, directly into their final archive spans.
// WZP already writes in logical order by group lookback.
template<class T, class Workspace> WALTZ::gpu::Error write_pairs(
    const uint32_t* keys, const T* vals, uint32_t count, uint32_t element_count, unsigned char* key_dst,
    unsigned char* val_dst, Workspace& workspace, WALTZ::gpu::Stream stream) {
    auto* out_keys = reinterpret_cast<uint32_t*>(key_dst);
    auto* out_vals = reinterpret_cast<T*>(val_dst);
    // Indices lie in [0, element_count). The caller only sorts two or more records.
    const int end_bit = element_count > 1 ? 32 - __builtin_clz(element_count - 1U) : 1;
    using gpu::lanes;
    if (count <= lanes) {
        sort_warp<<<1, lanes, 0, stream>>>(keys, vals, count, out_keys, out_vals);
        return WALTZ_GPU(GetLastError)();
    }
    if (count <= 1024) {
        sort_tile<<<1, 128, 0, stream>>>(keys, vals, count, out_keys, out_vals, sizeof(T), end_bit);
        return WALTZ_GPU(GetLastError)();
    }
    size_t bytes = 0;
    auto run = [&](void* scratch) {
        return radix::DeviceRadixSort::SortPairs(scratch, bytes, keys, out_keys,
                                               vals, out_vals, count, 0, end_bit, stream);
    };
    auto e = run(nullptr);
    return e == WALTZ_GPU(Success) ? run(workspace.reserve(bytes)) : e;
}
// Decompression: apply the exact, original-precision PWE error.
template <typename T>
__global__ void apply(T* x, const uint32_t* oidx, const T* oerr, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[oidx[i]] -= oerr[i];
}

} // namespace WALTZ::native_repairs

namespace WALTZ::packed_pwe {
// Fixed scratch slots let every group finish its bit packing independently.
// Only the compact, logical-order prefix and its exact byte count leave scratch.
template<class T> constexpr unsigned slot_bytes = 8 + sizeof(T) + (block - 1) * 4 + block * sizeof(T);
using gpu::lanes;
struct Stats { unsigned long long common, any; unsigned gaps; };
__device__ inline Stats merge(Stats a, Stats b) {
    return {a.common & b.common, a.any | b.any, a.gaps | b.gaps};
}
// The caller supplies a starting bit inside the stream, so width is nonzero.
template<class U>
__device__ inline uint32_t packed_word(const U* values, unsigned count, unsigned width, unsigned bit) {
    unsigned i = bit / width;
    const unsigned skip = bit - i * width;
    uint32_t word = uint32_t(values[i] >> skip);
    for (unsigned shift = width - skip; shift < 32 && ++i < count; shift += width)
        word |= uint32_t(values[i]) << shift;
    return word;
}

template<class T> __global__ void encode_groups(const unsigned* keys, const T* values,
        unsigned total, uint8_t* slots, unsigned* sizes) {
    const unsigned g = blockIdx.x, t = threadIdx.x, first = g * block, n = min(block, total - first);
    const unsigned lane = t % lanes, warp = t / lanes;
    __shared__ uint32_t gaps[block];
    __shared__ Word<T> tokens[block];
    __shared__ Stats warps[block / lanes];
    __shared__ Desc spec;
    const T v = t < n ? values[first + t] : T(0);
    const unsigned gap = t && t < n ? keys[first + t] - keys[first + t - 1] - 1 : 0;
    if (t) gaps[t - 1] = gap;
    const Word<T> bits = raw(v);
    const uint64_t mag = bits & ~signbit_v<T>;
    Stats s{t < n ? mag : UINT64_MAX, mag, gap};
    for (unsigned d = lanes / 2; d; d /= 2)
        s = merge(s, {gpu::down(s.common, d), gpu::down(s.any, d), gpu::down(s.gaps, d)});
    if (!lane) warps[warp] = s;
    __syncthreads();
    if (!t) {
        Stats all = warps[0];
        for (unsigned w = 1; w < block / lanes; ++w) all = merge(all, warps[w]);
        spec = describe(all.common, all.any, all.gaps);
        sizes[g] = record_size<T>(spec, n);
    }
    __syncthreads();
    const Desc d = spec;
    if (t < n) tokens[t] = token(bits, d);
    __syncthreads();
    uint8_t* record = slots + size_t(g) * slot_bytes<T>;
    if (!t) header<T>(record, d, keys[first]);
    uint8_t* data = record + 8 + sizeof(T);
    const unsigned gap_bytes = bitbytes(n - 1, d.gap_width);
    const unsigned value_bytes = bitbytes(n, d.value_width);
    auto* words = reinterpret_cast<uint32_t*>(data);
    for (unsigned j = 4 * t; j < gap_bytes + value_bytes; j += 4 * block) {
        uint32_t word;
        if (j < gap_bytes) {
            word = packed_word(gaps, n - 1, d.gap_width, 8 * j);
            // The two byte streams can share one output word.
            if (j + 4 > gap_bytes)
                word |= packed_word(tokens, n, d.value_width, 0) << (8 * (gap_bytes - j));
        } else {
            word = packed_word(tokens, n, d.value_width, 8 * (j - gap_bytes));
        }
        words[j / 4] = word;
    }
}

// One CTA scans group lengths in tiles. The directory is deterministic across
// devices even when groups finish in a different order.
static __global__ void directory(const unsigned* sizes,unsigned* offsets,unsigned ng) {
    __shared__ unsigned warp_base[256/lanes];
    __shared__ uint64_t carry;
    unsigned t=threadIdx.x,lane=t%lanes,warp=t/lanes;
    if(!t)carry=4*ng;
    __syncthreads();
    for(unsigned base=0;base<ng;base+=256) {
        const unsigned g=base+t,len=g<ng?sizes[g]:0;
        unsigned inclusive=len;
        for(unsigned d=1;d<lanes;d*=2) {
            unsigned a=gpu::up(inclusive,d);
            if(lane>=d) inclusive+=a;
        }
        if(lane==lanes-1) warp_base[warp]=inclusive;
        __syncthreads();
        if(!t) {
            uint64_t pos=carry;
            for(unsigned w=0;w<256/lanes;++w) {unsigned v=warp_base[w];warp_base[w]=unsigned(pos);pos+=v;}
            carry=pos;
        }
        __syncthreads();
        if(g<ng)offsets[g]=warp_base[warp]+inclusive-len;
        __syncthreads();
    }
    // Zero disables the entire directory if its 32-bit offsets overflow.
    if(!t)offsets[ng]=carry>UINT32_MAX?0:unsigned(carry);
}
template<class T> __global__ void assemble(const uint8_t* slots,const unsigned* offsets,
                                           uint8_t* output) {
    unsigned g=blockIdx.x,t=threadIdx.x,begin=offsets[g],bytes=offsets[g+1]-begin;
    if (!t) reinterpret_cast<uint32_t*>(output)[g] = begin;
    const auto* src=reinterpret_cast<const uint32_t*>(slots+size_t(g)*slot_bytes<T>);
    auto* dst=reinterpret_cast<uint32_t*>(output+begin);
    for(unsigned j=t;j<bytes/4;j+=blockDim.x)dst[j]=src[j];
}
template<class T> __global__ void apply(T* output,const uint8_t* section,unsigned total,
                                       unsigned bytes,unsigned volume) {
    const unsigned g=blockIdx.x,t=threadIdx.x,lane=t%lanes,warp=t/lanes;
    const unsigned n = min(block, total - g * block), ng = groups(total);
    if (bytes < 4 * ng) return;
    const unsigned offset = unsigned(get(section + 4 * g, 4));
    const unsigned end = g + 1 < ng ? unsigned(get(section + 4 * (g + 1), 4)) : bytes;
    if (offset < 4 * ng || end > bytes || offset > end || end - offset < 8 + sizeof(T)) return;
    const uint8_t* p = section + offset;
    const Desc d = descriptor<T>(p);
    if (p[7] || d.gap_width > 32 || !d.value_width || d.value_width + d.shift > 8 * sizeof(T) ||
        d.base >= signbit_v<T> || record_size<T>(d, n) != end - offset) return;
    const uint8_t* gaps = p + 8 + sizeof(T);
    const uint8_t* values = gaps + bitbytes(n - 1, d.gap_width);
    unsigned add = t && t < n ? unsigned(unpack(gaps, t - 1, d.gap_width)) + 1 : 0;
    for (unsigned delta = 1; delta < lanes; delta *= 2) {
        const unsigned v = gpu::up(add, delta);
        if (lane >= delta) add += v;
    }
    __shared__ unsigned sum[block / lanes];
    if (lane == lanes - 1) sum[warp] = add;
    __syncthreads();
    unsigned idx = unsigned(get(p, 4)) + add;
    for (unsigned w = 0; w < warp; ++w) idx += sum[w];
    if (t >= n || idx >= volume) return;
    output[idx] -= restore<T>(unpack(values, t, d.value_width), d);
}
} // namespace WALTZ::packed_pwe
