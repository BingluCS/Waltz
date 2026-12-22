#pragma once

#include "format/Blob.hpp"
#include "workspace.cuh"
#include "wzp.hpp"
#include "packed_pwe.cuh"
#include "format/Constant.hpp"
#include <algorithm>
#include "Statistics.hpp"
#include <cmath>
#include <cstring>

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

__host__ __device__ inline size_t blob_align(size_t v) {
    return (v + 7) & ~static_cast<size_t>(7);
}

struct ArchiveSources {
    const unsigned char *slots;
    const unsigned *keys, *offsets, *qkeys;
    const void* values;
    const int* qvalues;
    unsigned slot_bytes;
};
__device__ inline void zero_padding(unsigned char* dst,size_t size) {
    if(threadIdx.x<blob_align(size)-size)dst[size+threadIdx.x]=0;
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
    const unsigned width=h.element_bytes();
    const size_t raw=size_t(h.n_pwe)*width, keys_bytes=size_t(h.n_pwe)*4;
    const size_t raw_extent=blob_align(raw)+blob_align(keys_bytes);
    const unsigned candidate=s.offsets?s.offsets[ng]:0;
    const bool packed=candidate && blob_align(candidate)<raw_extent;
    h.pwe_bytes=packed?candidate:unsigned(raw);
    if(packed)h.flags|=2u;
    if(!block) {*reinterpret_cast<WaltzBlobHeader*>(dst)=h;return;}
    auto* repairs=dst+sizeof(h)+blob_align(h.mag_comp_bytes);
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
            auto* values=repairs+blob_align(keys_bytes);
            if(t<128 && j<h.n_pwe) {
                reinterpret_cast<unsigned*>(repairs)[j]=s.keys[j];
                if(width==8)reinterpret_cast<uint64_t*>(values)[j]=static_cast<const uint64_t*>(s.values)[j];
                else reinterpret_cast<uint32_t*>(values)[j]=static_cast<const uint32_t*>(s.values)[j];
            }
            if(g+1==ng) {zero_padding(repairs,keys_bytes);zero_padding(values,raw);}
        }
        return;
    }
    const unsigned j=(g-ng)*blockDim.x+t;
    const size_t qbytes=size_t(h.n_qo)*4;
    auto* qkeys=repairs+(packed?blob_align(candidate):raw_extent);
    auto* qvalues=qkeys+blob_align(qbytes);
    if(j<h.n_qo) {reinterpret_cast<unsigned*>(qkeys)[j]=s.qkeys[j];
                  reinterpret_cast<int*>(qvalues)[j]=s.qvalues[j];}
    if(block+1==gridDim.x) {zero_padding(qkeys,qbytes);zero_padding(qvalues,qbytes);}
}


template <typename T>
static size_t Waltz_gather(void* output, size_t capacity, uint32_t element_count, bool use_dyadic,
                     uint32_t reorder_bz, uint8_t levels_xy, uint8_t levels_z,
                     double quantity, size_t mag_bytes,
                     uint32_t pwe_count, const uint32_t* pwe_index, const T* pwe_error,
                     uint32_t qout_count, const uint32_t* quant_index,
                     const int32_t* quant_value, gpu::Stream stream,
                     float& pack_ms) {
    WaltzBlobHeader hdr{};
    hdr.reorder_bz = static_cast<uint8_t>(reorder_bz);
    hdr.levels_xy = levels_xy;
    hdr.levels_z = levels_z;
    hdr.q = quantity;
    hdr.mag_comp_bytes = static_cast<uint64_t>(mag_bytes);
    hdr.n_pwe = pwe_count;
    hdr.n_qo = qout_count;
    static thread_local CompressionWorkspace sort_scratch, packed_scratch, quant_scratch;
    const size_t value_bytes=size_t(pwe_count)*sizeof(T), key_bytes=size_t(pwe_count)*4;
    const size_t keys_at = blob_align(value_bytes);
    const size_t native_bytes = keys_at + blob_align(key_bytes);
    const size_t fixed_bytes = sizeof(hdr) + blob_align(mag_bytes) + 2 * blob_align(size_t(qout_count) * 4);
    if (fixed_bytes > capacity) throw std::runtime_error("GPU archive capacity too small");
    const bool preflight = native_bytes > capacity - fixed_bytes || value_bytes > UINT32_MAX;
    if (preflight && pwe_count <= 1) throw std::runtime_error("GPU archive capacity too small");
    const unsigned ng=packed_pwe::groups(pwe_count);
    unsigned packed_bytes=0;
    uint8_t* slots=nullptr;
    unsigned* offsets=nullptr;
    if(pwe_count>1) {
        const size_t slots_at = native_bytes;
        const size_t sizes_at=slots_at+size_t(ng)*packed_pwe::slot_bytes<T>;
        const size_t scratch_bytes=sizes_at+(2*size_t(ng)+1)*4;
        auto* work=reinterpret_cast<uint8_t*>(packed_scratch.reserve(scratch_bytes));
        auto* keys=reinterpret_cast<unsigned*>(work+keys_at);
        auto* vals=reinterpret_cast<T*>(work);
        gpu::check(native_repairs::write_pairs(pwe_index,pwe_error,pwe_count,element_count,
            work+keys_at,work,sort_scratch,stream));
        pwe_index=keys;
        pwe_error=vals;
        slots=work+slots_at;
        auto* sizes=reinterpret_cast<unsigned*>(work+sizes_at);
        offsets=sizes+ng;
        if (!WALTZ_HIP || Waltz_report_enabled)
            gpu::check(WALTZ_GPU(EventRecord)(compression_overlap.begin, stream));
        packed_pwe::encode_groups<T><<<ng,128,0,stream>>>(keys,vals,pwe_count,slots,sizes);
        packed_pwe::directory<<<1,256,0,stream>>>(sizes,offsets,ng);
        if (!WALTZ_HIP || Waltz_report_enabled)
            gpu::check(WALTZ_GPU(EventRecord)(compression_overlap.done, stream));
    }
    // Only tight buffers and oversized native sections need an early size read.
    if (preflight) {
        gpu::check(WALTZ_GPU(MemcpyAsync)(&packed_bytes, offsets + ng, sizeof(unsigned),
                                          WALTZ_GPU(MemcpyDeviceToHost), stream));
        gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
        if (value_bytes > UINT32_MAX && (!packed_bytes || blob_align(packed_bytes) >= native_bytes))
            throw std::runtime_error("PWE section exceeds 32-bit archive size");
        if (!packed_bytes || blob_align(packed_bytes) > capacity - fixed_bytes)
            throw std::runtime_error("GPU archive capacity too small");
    }
    if(qout_count>1) {
        const size_t span=blob_align(size_t(qout_count)*4);
        auto* q=reinterpret_cast<uint8_t*>(quant_scratch.reserve(2*span));
        gpu::check(native_repairs::write_pairs(quant_index,quant_value,qout_count,element_count,
            q,q+span,sort_scratch,stream));
        quant_index=reinterpret_cast<const unsigned*>(q);
        quant_value=reinterpret_cast<const int*>(q+span);
    }
    hdr.flags=WaltzBlobHeader::pack_flags(use_dyadic,sizeof(T),PweEncoding::Native);
    const ArchiveSources sources{slots,
        pwe_index,offsets,quant_index,pwe_error,quant_value,packed_pwe::slot_bytes<T>};
    gather_sections<<<1+ng+(qout_count+255)/256,256,0,stream>>>(
        static_cast<unsigned char*>(output),hdr,sources,ng);
    gpu::check(WALTZ_GPU(GetLastError)());
    if(offsets && !preflight)gpu::check(WALTZ_GPU(MemcpyAsync)(&packed_bytes,offsets+ng,4,WALTZ_GPU(MemcpyDeviceToHost),stream));
    gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
    if (offsets && (!WALTZ_HIP || Waltz_report_enabled))
        gpu::check(WALTZ_GPU(EventElapsedTime)(&pack_ms, compression_overlap.begin, compression_overlap.done));
    return fixed_bytes + (packed_bytes ? std::min(blob_align(packed_bytes), native_bytes) : native_bytes);
}

struct BlobView {
    const unsigned char* magnitude;
    const unsigned char* pwe_index;
    const unsigned char* pwe_error;
    const unsigned char* quant_index;
    const unsigned char* quant_value;
    size_t bytes;
};

// Split the blob into device views, without allocating or copying payloads.
static BlobView Waltz_scatter(const void* input, const WaltzBlobHeader& hdr) {
    const auto* cmpdata = static_cast<const unsigned char*>(input);
    const size_t sizes[] = {
        static_cast<size_t>(hdr.mag_comp_bytes),
        hdr.pwe_encoding()==PweEncoding::Packed?0:size_t(hdr.n_pwe)*4,
        size_t(hdr.pwe_bytes),
        hdr.n_qo * sizeof(uint32_t),
        hdr.n_qo * sizeof(int32_t),
    };
    BlobView view{};
    const unsigned char** sections[] = {
        &view.magnitude, &view.pwe_index, &view.pwe_error,
        &view.quant_index, &view.quant_value,
    };
    size_t offset = blob_align(sizeof(hdr));
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        *sections[i] = cmpdata + offset;
        offset = blob_align(offset + sizes[i]);
    }
    view.bytes = offset;
    return view;
}

// Decompression: apply the exact, original-precision PWE error.
template <typename T>
__global__ void apply_pwe_outliers(T* x, const uint32_t* oidx, const T* oerr, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[oidx[i]] -= oerr[i];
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
