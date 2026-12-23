#pragma once

#include "format/Blob.hpp"
#include "lossless.cuh"
#include "pwe.cuh"
#include "format/Constant.hpp"
#include <algorithm>
#include "Statistics.hpp"
#include <cmath>
#include <cstring>

namespace WALTZ {

// Each calling thread owns one allocation on its current device. The public
// API joins both streams before the next call can reuse any of this space.
class DeviceBuffer {
    int device = -1;
    char* data = nullptr;
    dim3 dims{0, 0, 0};
    unsigned bz = 0;

    void release() {
        int previous;
        if (device < 0 || WALTZ_GPU(GetDevice)(&previous) != WALTZ_GPU(Success)) return;
        (void)WALTZ_GPU(SetDevice)(device);
        if (stream) (void)WALTZ_GPU(StreamDestroy)(stream);
        delete[] timers;
#if WALTZ_HIP
        if (counts) (void)hipHostFree(counts);
#else
        if (counts) (void)cudaFreeHost(counts);
#endif
        if (data) (void)WALTZ_GPU(Free)(data);
        if (overflow) (void)WALTZ_GPU(Free)(overflow);
        (void)WALTZ_GPU(SetDevice)(previous);
        data = nullptr;
        overflow = nullptr;
        capacity = overflow_bytes = 0;
        timers = nullptr;
        stream = nullptr;
        counts = nullptr;
        device = -1;
    }

  public:
    size_t capacity = 0;
    gpu::Timer* timers = nullptr;
    gpu::Stream stream = nullptr;
    unsigned* counts = nullptr;
    uint8_t* overflow = nullptr;
    size_t overflow_bytes = 0;
    bool has_rank = false, has_offsets = false;

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { release(); }

    // Large arrays start at the allocation base. Morton tables occupy the tail,
    // so switching between compression and decompression preserves both tables.
    char* reserve(size_t bytes, dim3 shape = dim3(0, 0, 0), unsigned depth = 0) {
        int current;
        gpu::check(WALTZ_GPU(GetDevice)(&current));
        if (current != device) {
            release();
            device = current;
        }
        if (bytes > capacity) {
            if (data) gpu::check(WALTZ_GPU(Free)(data));
            data = nullptr;
            capacity = 0;
            bz = 0;
            bytes = align_bytes(bytes, 256);
            gpu::check(WALTZ_GPU(Malloc)(reinterpret_cast<void**>(&data), bytes));
            capacity = bytes;
        }
        if (depth && (depth != bz || shape.x != dims.x || shape.y != dims.y || shape.z != dims.z)) {
            has_rank = has_offsets = false;
            dims = shape;
            bz = depth;
        }
        if (depth && !timers) timers = new gpu::Timer[5];
        return data;
    }
};

static thread_local DeviceBuffer storage;

} // namespace WALTZ

namespace WALTZ::constant {

// The public API receives an absolute bound, so zero alone is insufficient
// evidence of a constant. Validate the entire field only on this path.
template<class T>
__global__ void encode(const T* input, unsigned char* dst, unsigned n, dim3 dims, unsigned* invalid) {
    const T first = input[0];
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) pack(dst, first, dims.x, dims.y, dims.z);
    bool bad = !isfinite(first);
    for (unsigned i = tid; i < n; i += blockDim.x * gridDim.x)
        bad |= input[i] != first;
    if (bad) atomicExch(invalid, 1U);
}

template<class T>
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
    if (threadIdx.x < align_bytes(size) - size) dst[size + threadIdx.x] = 0;
}

// Size selection, directory placement and side-stream copies share the archive
// gather. The host reads the scalar result once, after all work is enqueued.
template <class T>
static __global__ void gather_sections(unsigned char* dst, WaltzHeader h, unsigned ng, const uint8_t* slots,
                                       const unsigned* offsets, const uint32_t* pwe_index, const T* pwe_error,
                                       const uint32_t* quant_index, const int32_t* quant_value) {
    const unsigned t = threadIdx.x, block = blockIdx.x;
    if (block == 0) {
        zero_padding(dst + sizeof(h), h.wzp_bytes);
        if (t) return;
    }
    constexpr unsigned width = sizeof(T);
    const size_t index_bytes = size_t(h.num_pwe) * sizeof(uint32_t);
    const size_t error_bytes = size_t(h.num_pwe) * width;
    const size_t index_span = align_bytes(index_bytes, width);
    const size_t native_bytes = index_span + error_bytes;
    const unsigned candidate = offsets ? offsets[ng] : 0;
    const bool packed = candidate && align_bytes(candidate) < native_bytes;
    h.pwe_bytes = packed ? candidate : unsigned(error_bytes);
    if (packed) h.flags |= 2u;
    if (!block) {
        *reinterpret_cast<WaltzHeader*>(dst) = h;
        return;
    }
    auto* repairs = dst + sizeof(h) + align_bytes(h.wzp_bytes);
    const unsigned g = block - 1;
    if (g < ng) {
        if (packed) {
            const unsigned off = offsets[g], len = offsets[g + 1] - off;
            if (!t) reinterpret_cast<unsigned*>(repairs)[g] = off;
            auto* out = reinterpret_cast<uint32_t*>(repairs + off);
            const auto* in = reinterpret_cast<const uint32_t*>(slots + size_t(g) * packed_pwe::slot_bytes<T>);
            for (unsigned j = t; j < len / 4; j += blockDim.x)
                out[j] = in[j];
            if (g + 1 == ng) zero_padding(repairs, candidate);
        } else {
            const unsigned j = g * 128 + t;
            auto* values = repairs + index_span;
            if (t < 128 && j < h.num_pwe) {
                reinterpret_cast<unsigned*>(repairs)[j] = pwe_index[j];
                reinterpret_cast<T*>(values)[j] = pwe_error[j];
            }
            if (g + 1 == ng && t < index_span - index_bytes) repairs[index_bytes + t] = 0;
        }
        return;
    }
    const unsigned j = (g - ng) * blockDim.x + t;
    if (j >= h.num_quant_outliers) return;
    auto* qkeys = reinterpret_cast<uint32_t*>(repairs + (packed ? align_bytes(candidate) : native_bytes));
    auto* qvalues = reinterpret_cast<int32_t*>(qkeys + h.num_quant_outliers);
    qkeys[j] = quant_index[j];
    qvalues[j] = quant_value[j];
}

template <typename T>
static void compress_gather(void* output, size_t capacity, uint32_t element_count,
                            const WaltzHeader& hdr, const uint32_t* pwe_index,
                            const T* pwe_error, const uint32_t* quant_index,
                            const int32_t* quant_value, uint8_t* work, size_t work_bytes,
                            gpu::Stream stream,
                            float& pack_ms, size_t& archive_bytes) {
    const uint32_t pwe_count = hdr.num_pwe;
    const uint32_t qout_count = hdr.num_quant_outliers;
    const size_t value_bytes = size_t(pwe_count) * sizeof(T);
    const size_t index_span = align_bytes(size_t(pwe_count) * sizeof(uint32_t), alignof(T));
    const size_t native_bytes = index_span + value_bytes;
    const size_t quant_bytes = size_t(qout_count) * sizeof(uint32_t);
    const size_t fixed_bytes = sizeof(hdr) + align_bytes(hdr.wzp_bytes) + 2 * quant_bytes;
    if (fixed_bytes > capacity) throw std::runtime_error("GPU archive capacity too small");
    const bool preflight = native_bytes > capacity - fixed_bytes || value_bytes > UINT32_MAX;
    const bool try_packing = native_bytes > 24;
    if (preflight && !try_packing) throw std::runtime_error("GPU archive capacity too small");
    const unsigned ng = packed_pwe::groups(pwe_count);
    const size_t sizes_at = native_bytes + size_t(ng) * packed_pwe::slot_bytes<T>;
    const size_t packed_span = try_packing ? sizes_at + (2 * size_t(ng) + 1) * sizeof(unsigned) : native_bytes;
    const size_t quant_at = pwe_count > 1 ? align_bytes(packed_span, 256) : 0;
    const size_t required = quant_at + (qout_count > 1 ? 2 * quant_bytes : 0);

    // Both queues have finished. Reuse the wavelet and WZP space for sorted records.
    // An exceptionally dense repair list can be larger than the transform itself.
    const int end_bit = element_count > 1 ? 32 - __builtin_clz(element_count - 1U) : 1;
    size_t sort_bytes = 0;
    if (pwe_count > native_repairs::tile_capacity)
        gpu::check(native_repairs::radix::DeviceRadixSort::SortPairs(
            nullptr, sort_bytes, pwe_index, static_cast<uint32_t*>(nullptr),
            pwe_error, static_cast<T*>(nullptr), pwe_count, 0, end_bit, stream));
    if (qout_count > native_repairs::tile_capacity) {
        size_t bytes = 0;
        gpu::check(native_repairs::radix::DeviceRadixSort::SortPairs(
            nullptr, bytes, quant_index, static_cast<uint32_t*>(nullptr),
            quant_value, static_cast<int32_t*>(nullptr), qout_count, 0, end_bit, stream));
        sort_bytes = std::max(sort_bytes, bytes);
    }
    const size_t sort_at = align_bytes(required, 256);
    if (sort_at + sort_bytes > work_bytes) {
        if (sort_at + sort_bytes > storage.overflow_bytes) {
            if (storage.overflow) gpu::check(WALTZ_GPU(Free)(storage.overflow));
            storage.overflow = nullptr;
            storage.overflow_bytes = 0;
            gpu::check(WALTZ_GPU(Malloc)(&storage.overflow, sort_at + sort_bytes));
            storage.overflow_bytes = sort_at + sort_bytes;
        }
        work = storage.overflow;
    }
    gpu::Timer& pack_timer = storage.timers[4];
    unsigned packed_bytes = 0;
    uint8_t* slots = nullptr;
    unsigned* offsets = nullptr;
    if (pwe_count > 1) {
        gpu::check(native_repairs::write_pairs(pwe_index, pwe_error, pwe_count, end_bit,
            work, work + index_span, work + sort_at, sort_bytes, stream));
        pwe_index = reinterpret_cast<unsigned*>(work);
        pwe_error = reinterpret_cast<T*>(work + index_span);
        if (try_packing) {
            slots = work + native_bytes;
            unsigned* sizes = reinterpret_cast<unsigned*>(work + sizes_at);
            offsets = sizes + ng;
            if (!WALTZ_HIP || Waltz_report_enabled)
                pack_timer.start(stream);
            packed_pwe::encode_groups<T><<<ng,128,0,stream>>>(pwe_index, pwe_error, pwe_count, slots, sizes);
            packed_pwe::directory<<<1,256,0,stream>>>(sizes, offsets, ng);
            if (!WALTZ_HIP || Waltz_report_enabled)
                pack_timer.record_stop(stream);
        }
    }
    // Only tight buffers and oversized native sections need an early size read.
    if (preflight) {
        gpu::check(WALTZ_GPU(MemcpyAsync)(&packed_bytes, offsets + ng, sizeof(unsigned),
                                          WALTZ_GPU(MemcpyDeviceToHost), stream));
        gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
        if (value_bytes > UINT32_MAX && (!packed_bytes || align_bytes(packed_bytes) >= native_bytes))
            throw std::runtime_error("PWE section exceeds 32-bit archive size");
        if (!packed_bytes || align_bytes(packed_bytes) > capacity - fixed_bytes)
            throw std::runtime_error("GPU archive capacity too small");
    }
    if (qout_count > 1) {
        uint8_t* q = work + quant_at;
        gpu::check(native_repairs::write_pairs(quant_index, quant_value, qout_count, end_bit,
            q, q + quant_bytes, work + sort_at, sort_bytes, stream));
        quant_index = reinterpret_cast<const unsigned*>(q);
        quant_value = reinterpret_cast<const int*>(q + quant_bytes);
    }
    gather_sections<<<1 + ng + (qout_count + 255) / 256, 256, 0, stream>>>(
        static_cast<unsigned char*>(output), hdr, ng, slots, offsets, pwe_index, pwe_error,
        quant_index, quant_value);
    gpu::check(WALTZ_GPU(GetLastError)());
    if (offsets && !preflight)
        gpu::check(WALTZ_GPU(MemcpyAsync)(&packed_bytes, offsets + ng, sizeof(unsigned),
                                          WALTZ_GPU(MemcpyDeviceToHost), stream));
    gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
    if (offsets && (!WALTZ_HIP || Waltz_report_enabled))
        pack_ms = float(pack_timer.elapsed_ready());
    archive_bytes = fixed_bytes + (packed_bytes ? std::min(align_bytes(packed_bytes), native_bytes) : native_bytes);
}

// decompression: patch the q-outliers (mags clamped to 65535 in the u16 stream) with the
// exact magnitude -- the sign is taken from the already-dequantized (clamped) value.
template <typename T,bool Split=false>
__global__ void
apply_q_outliers(T* iq, const uint32_t* qidx, const int32_t* qval, uint32_t n, double q,T* coarse=nullptr,dim3 dims=dim3()) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const T v = static_cast<T>(qval[i]) * static_cast<T>(q);
        T* dst=iq+qidx[i];
        if constexpr(Split)dst=lossless::dyadic_coefficient(iq,coarse,dims,qidx[i]);
        *dst=(*dst<T(0)) ? -v : v;
    }
}

} // namespace WALTZ
