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

// Reuse only temporary storage, never coefficients or results. Calls already
// synchronize before returning; the next call overwrites all required contents.
class CompressionWorkspace {
    const unsigned timer_count;
    char* data = nullptr;
    size_t capacity = 0;
    int device = -1;

    void release() {
        if (data == nullptr)
            return;
        int previous = 0;
        if (WALTZ_GPU(GetDevice)(&previous) == WALTZ_GPU(Success)) {
            (void)WALTZ_GPU(SetDevice)(device);
            delete[] timers;
            (void)WALTZ_GPU(Free)(data);
            (void)WALTZ_GPU(SetDevice)(previous);
        }
        timers = nullptr;
        data = nullptr;
        capacity = 0;
    }

  public:
    gpu::Timer* timers = nullptr;
    // Dimensions of the rank or offset table stored at the start of this buffer.
    dim3 dims{0, 0, 0};
    uint32_t bz = 0;

    explicit CompressionWorkspace(unsigned count = 0) : timer_count(count) {}
    CompressionWorkspace(const CompressionWorkspace&) = delete;
    CompressionWorkspace& operator=(const CompressionWorkspace&) = delete;
    ~CompressionWorkspace() { release(); }

    char* reserve(size_t bytes) {
        int current = 0;
        gpu::check(WALTZ_GPU(GetDevice)(&current));
        if (device != current || capacity < bytes) {
            release();
            bz = 0;
            device = current;
            gpu::check(WALTZ_GPU(Malloc)(reinterpret_cast<void**>(&data), bytes));
            capacity = bytes;
        }
        if (timer_count && !timers) timers = new gpu::Timer[timer_count];
        return data;
    }
};

static thread_local CompressionWorkspace compression_workspace(WALTZ_HIP ? 3 : 2);

// The API joins this stream before returning. Reusing its handles does not
// cache reconstruction or coefficients, and avoids per-call create/destroy.
struct CompressionOverlap {
    gpu::Stream stream=nullptr;
    gpu::Event begin=nullptr, done=nullptr;
    int device=-1;
    void release() {
        if(device<0) return;
        int previous=0;
        if(WALTZ_GPU(GetDevice)(&previous)==WALTZ_GPU(Success)) {
            (void)WALTZ_GPU(SetDevice)(device);
            if(begin) (void)WALTZ_GPU(EventDestroy)(begin);
            if(done) (void)WALTZ_GPU(EventDestroy)(done);
            if(stream) (void)WALTZ_GPU(StreamDestroy)(stream);
            (void)WALTZ_GPU(SetDevice)(previous);
        }
        stream=nullptr;begin=nullptr;done=nullptr;device=-1;
    }
    ~CompressionOverlap(){release();}
    void ensure() {
        int current=-1;gpu::check(WALTZ_GPU(GetDevice)(&current));
        if(current==device && stream && begin && done) return;
        release();device=current;
        gpu::check(WALTZ_GPU(StreamCreateWithFlags)(&stream,WALTZ_GPU(StreamNonBlocking)));
        gpu::check(WALTZ_GPU(EventCreate)(&begin));
        gpu::check(WALTZ_GPU(EventCreate)(&done));
    }
};
static thread_local CompressionOverlap compression_overlap;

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

struct ArchiveSources {
    const unsigned char *slots;
    const unsigned *keys, *offsets, *qkeys;
    const void* values;
    const int* qvalues;
    unsigned slot_bytes;
};
__device__ inline void zero_padding(unsigned char* dst,size_t size) {
    if(threadIdx.x<align_bytes(size)-size)dst[size+threadIdx.x]=0;
}
// Size selection, directory placement and side-stream copies share the archive
// gather. The host reads the scalar result once, after all work is enqueued.
static __global__ void gather_sections(unsigned char* dst,WaltzBlobHeader h,ArchiveSources s,
                                       unsigned ng) {
    const unsigned t=threadIdx.x, block=blockIdx.x;
    if (block == 0) {
        zero_padding(dst + sizeof(h), h.mag_comp_bytes);
        if (t) return;
    }
    const unsigned width = h.element_bytes();
    const size_t index_bytes = size_t(h.n_pwe) * sizeof(uint32_t);
    const size_t error_bytes = size_t(h.n_pwe) * width;
    const size_t index_span = align_bytes(index_bytes, width);
    const size_t native_bytes = index_span + error_bytes;
    const unsigned candidate = s.offsets ? s.offsets[ng] : 0;
    const bool packed = candidate && align_bytes(candidate) < native_bytes;
    h.pwe_bytes = packed ? candidate : unsigned(error_bytes);
    if(packed)h.flags|=2u;
    if(!block) {*reinterpret_cast<WaltzBlobHeader*>(dst)=h;return;}
    auto* repairs=dst+sizeof(h)+align_bytes(h.mag_comp_bytes);
    const unsigned g=block-1;
    if(g<ng) {
        if(packed) {
            const unsigned off=s.offsets[g], len=s.offsets[g+1]-off;
            if (!t) reinterpret_cast<unsigned*>(repairs)[g] = off;
            auto* out=reinterpret_cast<uint32_t*>(repairs+off);
            const auto* in=reinterpret_cast<const uint32_t*>(s.slots+size_t(g)*s.slot_bytes);
            for(unsigned j=t;j<len/4;j+=blockDim.x)out[j]=in[j];
            if(g+1==ng)zero_padding(repairs,candidate);
        } else {
            const unsigned j=g*128+t;
            auto* values = repairs + index_span;
            if(t<128 && j<h.n_pwe) {
                reinterpret_cast<unsigned*>(repairs)[j]=s.keys[j];
                if(width==8)reinterpret_cast<uint64_t*>(values)[j]=static_cast<const uint64_t*>(s.values)[j];
                else reinterpret_cast<uint32_t*>(values)[j]=static_cast<const uint32_t*>(s.values)[j];
            }
            if (g + 1 == ng && t < index_span - index_bytes)
                repairs[index_bytes + t] = 0;
        }
        return;
    }
    const unsigned j = (g - ng) * blockDim.x + t;
    if (j >= h.n_qo) return;
    auto* qkeys = reinterpret_cast<uint32_t*>(repairs + (packed ? align_bytes(candidate) : native_bytes));
    auto* qvalues = reinterpret_cast<int32_t*>(qkeys + h.n_qo);
    qkeys[j] = s.qkeys[j];
    qvalues[j] = s.qvalues[j];
}

template <typename T>
static void compress_gather(void* output, size_t capacity, uint32_t element_count,
                            const WaltzBlobHeader& hdr, const uint32_t* pwe_index,
                            const T* pwe_error, const uint32_t* quant_index,
                            const int32_t* quant_value, gpu::Stream stream,
                            float& pack_ms, size_t& archive_bytes) {
    const uint32_t pwe_count = hdr.n_pwe;
    const uint32_t qout_count = hdr.n_qo;
    static thread_local CompressionWorkspace sort_scratch, packed_scratch, quant_scratch;
    const size_t value_bytes = size_t(pwe_count) * sizeof(T);
    const size_t index_span = align_bytes(size_t(pwe_count) * sizeof(uint32_t), alignof(T));
    const size_t native_bytes = index_span + value_bytes;
    const size_t quant_bytes = size_t(qout_count) * sizeof(uint32_t);
    const size_t fixed_bytes = sizeof(hdr) + align_bytes(hdr.mag_comp_bytes) + 2 * quant_bytes;
    if (fixed_bytes > capacity) throw std::runtime_error("GPU archive capacity too small");
    const bool preflight = native_bytes > capacity - fixed_bytes || value_bytes > UINT32_MAX;
    const bool try_packing = native_bytes > 24;
    if (preflight && !try_packing) throw std::runtime_error("GPU archive capacity too small");
    const unsigned ng=packed_pwe::groups(pwe_count);
    unsigned packed_bytes=0;
    uint8_t* slots=nullptr;
    unsigned* offsets=nullptr;
    if(pwe_count>1) {
        const size_t sizes_at = native_bytes + size_t(ng) * packed_pwe::slot_bytes<T>;
        const size_t scratch_bytes = try_packing ? sizes_at + (2 * size_t(ng) + 1) * 4 : native_bytes;
        auto* work = reinterpret_cast<uint8_t*>(packed_scratch.reserve(scratch_bytes));
        auto* keys = reinterpret_cast<unsigned*>(work);
        auto* vals = reinterpret_cast<T*>(work + index_span);
        gpu::check(native_repairs::write_pairs(pwe_index,pwe_error,pwe_count,element_count,
            work,work+index_span,sort_scratch,stream));
        pwe_index = keys;
        pwe_error = vals;
        if (try_packing) {
            slots = work + native_bytes;
            auto* sizes = reinterpret_cast<unsigned*>(work + sizes_at);
            offsets = sizes + ng;
            if (!WALTZ_HIP || Waltz_report_enabled)
                gpu::check(WALTZ_GPU(EventRecord)(compression_overlap.begin, stream));
            packed_pwe::encode_groups<T><<<ng,128,0,stream>>>(keys, vals, pwe_count, slots, sizes);
            packed_pwe::directory<<<1,256,0,stream>>>(sizes, offsets, ng);
            if (!WALTZ_HIP || Waltz_report_enabled)
                gpu::check(WALTZ_GPU(EventRecord)(compression_overlap.done, stream));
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
        auto* q = reinterpret_cast<uint8_t*>(quant_scratch.reserve(2 * quant_bytes));
        gpu::check(native_repairs::write_pairs(quant_index, quant_value, qout_count, element_count,
            q, q + quant_bytes, sort_scratch, stream));
        quant_index = reinterpret_cast<const unsigned*>(q);
        quant_value = reinterpret_cast<const int*>(q + quant_bytes);
    }
    const ArchiveSources sources{slots,
        pwe_index,offsets,quant_index,pwe_error,quant_value,packed_pwe::slot_bytes<T>};
    gather_sections<<<1+ng+(qout_count+255)/256,256,0,stream>>>(
        static_cast<unsigned char*>(output),hdr,sources,ng);
    gpu::check(WALTZ_GPU(GetLastError)());
    if(offsets && !preflight)gpu::check(WALTZ_GPU(MemcpyAsync)(&packed_bytes,offsets+ng,4,WALTZ_GPU(MemcpyDeviceToHost),stream));
    gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
    if (offsets && (!WALTZ_HIP || Waltz_report_enabled))
        gpu::check(WALTZ_GPU(EventElapsedTime)(&pack_ms, compression_overlap.begin, compression_overlap.done));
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
