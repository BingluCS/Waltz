#include "lossless/reorder.hpp"
#include "lossless/wzp.hpp"
#include "transformers/all_halo.cuh"
#include "waltz.hpp"
#include "utils/Blob.hpp"
#include "utils/Timer.hpp"
#include "utils/Statistics.hpp"
#include "utils/def.hpp"
#include "packed_pwe.cuh"
#include "native_repairs.cuh"
#include "../../../src/constant.cuh"
#include <cfenv>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <memory>
#include <string>
#include <type_traits>

namespace WALTZ {

// Reuse only temporary storage, never coefficients or results. Calls already
// synchronize before returning; the next call overwrites all required contents.
class CompressionWorkspace {
    char* data = nullptr;
    size_t capacity = 0;
    int device = -1;

    void release() {
        if (data == nullptr)
            return;
        int previous = 0;
        if (hipGetDevice(&previous) == hipSuccess) {
            hipSetDevice(device);
            hipFree(data);
            hipSetDevice(previous);
        }
        data = nullptr;
        capacity = 0;
    }

  public:
    ~CompressionWorkspace() { release(); }

    char* reserve(size_t bytes, bool* reallocated = nullptr) {
        int current = 0;
        hipGetDevice(&current);
        const bool grow = device != current || capacity < bytes;
        if (reallocated) *reallocated = grow;
        if (grow) {
            release();
            device = current;
            if (hipMalloc(reinterpret_cast<void**>(&data), bytes) != hipSuccess)
                throw std::runtime_error("Waltz: cannot allocate compression workspace");
            capacity = bytes;
        }
        return data;
    }
};

static thread_local CompressionWorkspace compression_workspace;
// Rank data occupies the first aligned slice and is shared by both value types.
struct CompressionRankGeometry {
    dim3 dims{0,0,0};
    uint32_t bz = 0;
};
static thread_local CompressionRankGeometry compression_rank;

static inline size_t blob_align(size_t v) {
    return (v + 7) & ~static_cast<size_t>(7);
}

struct ArchiveSources {
    const unsigned char *wzp, *slots;
    const unsigned *keys, *offsets, *qkeys;
    const void* values;
    const int* qvalues;
    unsigned slot_bytes;
    double step;
};
__device__ inline size_t align_section(size_t n) {return (n+7)&~size_t(7);}
__device__ inline void zero_padding(unsigned char* dst,size_t size) {
    if(threadIdx.x<align_section(size)-size)dst[size+threadIdx.x]=0;
}
// Size selection, directory placement and side-stream copies share the archive
// gather. The host reads the scalar result once, after all work is enqueued.
static __global__ void gather_sections(unsigned char* dst,WaltzBlobHeader h,ArchiveSources s,
                                       unsigned wzp_blocks,unsigned ng) {
    const unsigned t=threadIdx.x, block=blockIdx.x;
    if(block<wzp_blocks) {
        const size_t mag=h.mag_comp_bytes,start=size_t(block)*4096+t*16;
        auto* out=dst+sizeof(h);
        if(start+16<=mag)
            *reinterpret_cast<uint4*>(out+start)=*reinterpret_cast<const uint4*>(s.wzp+start);
        else if(start<mag)for(size_t k=start;k<mag;++k)out[k]=s.wzp[k];
        if(block+1==wzp_blocks)zero_padding(out,mag);
        if(block || t)return;
    }
    const unsigned width=h.element_bytes();
    const size_t raw=size_t(h.n_pwe)*width, keys_bytes=size_t(h.n_pwe)*4;
    const size_t raw_extent=align_section(raw)+align_section(keys_bytes);
    const unsigned candidate=s.offsets?s.offsets[ng]:0;
    const bool packed=s.offsets && align_section(candidate)<raw_extent;
    h.pwe_bytes=packed?candidate:unsigned(raw);
    if(packed)h.flags|=2u;
    if(!block) {*reinterpret_cast<WaltzBlobHeader*>(dst)=h;return;}
    auto* repairs=dst+sizeof(h)+align_section(h.mag_comp_bytes);
    const unsigned g=block-wzp_blocks;
    if(g<ng) {
        if(packed) {
            const unsigned off=s.offsets[g], len=s.offsets[g+1]-off;
            if(!t) {reinterpret_cast<unsigned*>(repairs+8)[g]=off;
                    if(!g)memcpy(repairs,&s.step,8);}
            auto* out=reinterpret_cast<uint32_t*>(repairs+off);
            const auto* in=reinterpret_cast<const uint32_t*>(s.slots+size_t(g)*s.slot_bytes);
            for(unsigned j=t;j<len/4;j+=blockDim.x)out[j]=in[j];
            if(g+1==ng)zero_padding(repairs,candidate);
        } else {
            const unsigned j=g*128+t;
            auto* values=repairs+align_section(keys_bytes);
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
    auto* qkeys=repairs+(packed?align_section(candidate):raw_extent);
    auto* qvalues=qkeys+align_section(qbytes);
    if(j<h.n_qo) {reinterpret_cast<unsigned*>(qkeys)[j]=s.qkeys[j];
                  reinterpret_cast<int*>(qvalues)[j]=s.qvalues[j];}
    if(block+1==gridDim.x) {zero_padding(qkeys,qbytes);zero_padding(qvalues,qbytes);}
}

static void check_pwe_cuda(hipError_t status) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string("Waltz PWE: ") + hipGetErrorString(status));
}

// The API joins this stream before returning. Reusing its handles does not
// cache reconstruction or coefficients, and avoids per-call create/destroy.
struct CompressionOverlap {
    hipStream_t stream=nullptr;
    hipEvent_t begin=nullptr, done=nullptr;
    int device=-1;
    void release() {
        if(device<0) return;
        int previous=0;
        if(hipGetDevice(&previous)==hipSuccess) {
            hipSetDevice(device);
            if(begin) hipEventDestroy(begin);
            if(done) hipEventDestroy(done);
            if(stream) hipStreamDestroy(stream);
            hipSetDevice(previous);
        }
        stream=nullptr;begin=nullptr;done=nullptr;device=-1;
    }
    ~CompressionOverlap(){release();}
    void ensure() {
        int current=-1;check_pwe_cuda(hipGetDevice(&current));
        if(current==device && stream && begin && done) return;
        release();device=current;
        check_pwe_cuda(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        check_pwe_cuda(hipEventCreate(&begin));
        check_pwe_cuda(hipEventCreate(&done));
    }
};
static thread_local CompressionOverlap compression_overlap;

template <typename T>
static size_t Waltz_gather(void* output, uint32_t element_count, bool use_dyadic,
                     uint32_t reorder_bz, uint8_t levels_xy, uint8_t levels_z,
                     double quantity, size_t mag_bytes,
                     uint32_t pwe_count, const uint32_t* pwe_index, const T* pwe_error,
                     uint32_t qout_count, const uint32_t* quant_index,
                     const int32_t* quant_value, double repair_step, hipStream_t stream,
                     bool halo_inverse, bool all_levels, bool ordered, float& pack_ms) {
    WaltzBlobHeader hdr{};
    const auto synthesis = all_levels ? Synthesis::HaloAllLevels :
        halo_inverse ? Synthesis::HaloLifting3D : Synthesis::Convolution;
    hdr.reorder_bz = static_cast<uint8_t>(reorder_bz);
    hdr.levels_xy = levels_xy;
    hdr.levels_z = levels_z;
    hdr.q = quantity;
    hdr.mag_comp_bytes = static_cast<uint64_t>(mag_bytes);
    hdr.n_pwe = pwe_count;
    hdr.n_qo = qout_count;
    static thread_local CompressionWorkspace sort_scratch, packed_scratch, quant_scratch;
    const size_t value_bytes=size_t(pwe_count)*sizeof(T), key_bytes=size_t(pwe_count)*4;
    const size_t native_bytes=blob_align(value_bytes)+blob_align(key_bytes);
    const unsigned ng=packed_pwe::groups(pwe_count);
    unsigned packed_bytes=0;
    uint8_t* slots=nullptr;
    unsigned* offsets=nullptr;
    if(pwe_count>1) {
        // A finite quantization quantum can still have an overflowing 1.875x
        // repair step. Canonicalize the native pairs in that case as well.
        const bool can_pack=std::isfinite(repair_step);
        const size_t keys_at=blob_align(value_bytes);
        const size_t slots_at=keys_at+blob_align(key_bytes);
        const size_t sizes_at=slots_at+size_t(ng)*packed_pwe::slot_bytes<T>;
        const size_t scratch_bytes=can_pack?sizes_at+(2*size_t(ng)+1)*4:slots_at;
        auto* work=reinterpret_cast<uint8_t*>(packed_scratch.reserve(scratch_bytes));
        auto* keys=reinterpret_cast<unsigned*>(work+keys_at);
        auto* vals=reinterpret_cast<T*>(work);
        check_pwe_cuda(native_repairs::write_pairs(pwe_index,pwe_error,pwe_count,element_count,
            work+keys_at,work,sort_scratch,stream));
        pwe_index=keys;
        pwe_error=vals;
        if(can_pack) {
            slots=work+slots_at;
            auto* sizes=reinterpret_cast<unsigned*>(work+sizes_at);
            offsets=sizes+ng;
            if (Waltz_report_enabled) check_pwe_cuda(hipEventRecord(compression_overlap.begin,stream));
            packed_pwe::encode_groups<T><<<ng,128,0,stream>>>(keys,vals,pwe_count,repair_step,slots,sizes);
            packed_pwe::directory<<<1,256,0,stream>>>(sizes,offsets,ng);
            if (Waltz_report_enabled) check_pwe_cuda(hipEventRecord(compression_overlap.done,stream));
        }
    }
    if(ordered && qout_count>1) {
        const size_t span=blob_align(size_t(qout_count)*4);
        auto* q=reinterpret_cast<uint8_t*>(quant_scratch.reserve(2*span));
        check_pwe_cuda(native_repairs::write_pairs(quant_index,quant_value,qout_count,element_count,
            q,q+span,sort_scratch,stream));
        quant_index=reinterpret_cast<const unsigned*>(q);
        quant_value=reinterpret_cast<const int*>(q+span);
    }
    hdr.flags=WaltzBlobHeader::pack_flags(use_dyadic,sizeof(T),PweEncoding::Native,synthesis);
    const unsigned wzp_blocks=std::max(1u,unsigned((mag_bytes+4095)/4096));
    const ArchiveSources sources{static_cast<const unsigned char*>(lossless::wzp_encoded_buf()),slots,
        pwe_index,offsets,quant_index,pwe_error,quant_value,packed_pwe::slot_bytes<T>,repair_step};
    gather_sections<<<wzp_blocks+ng+(qout_count+255)/256,256,0,stream>>>(
        static_cast<unsigned char*>(output),hdr,sources,wzp_blocks,ng);
    check_pwe_cuda(hipGetLastError());
    if(offsets)check_pwe_cuda(hipMemcpyAsync(&packed_bytes,offsets+ng,4,hipMemcpyDeviceToHost,stream));
    check_pwe_cuda(hipStreamSynchronize(stream));
    if(offsets && Waltz_report_enabled)check_pwe_cuda(hipEventElapsedTime(&pack_ms,compression_overlap.begin,compression_overlap.done));
    const size_t repair_bytes=offsets && blob_align(packed_bytes)<native_bytes?blob_align(packed_bytes):native_bytes;
    const size_t offset=sizeof(hdr)+blob_align(mag_bytes)+repair_bytes+2*blob_align(size_t(qout_count)*4);
    return offset;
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
template <typename T>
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

// Tiny compression-result copies use this reusable pinned array so they can be
// queued together and completed by one synchronization.
static thread_local unsigned int* g_host_outlier_counts = nullptr;
static thread_local WaltzBlobHeader* g_pipeline_host_header = nullptr;

static uint8_t calculate_dwt_levels_1d(size_t len) {
    uint8_t levels = 0;
    while (len > 8 && levels < 5) {
        len = (len + 1) / 2;
        ++levels;
    }
    return levels;
}

void calculate_dwt_levels(dim3 data_dims, uint8_t& levels_xy, uint8_t& levels_z) {
    levels_xy = calculate_dwt_levels_1d(std::min(data_dims.x, data_dims.y));
    levels_z = calculate_dwt_levels_1d(data_dims.z);
}

template <typename T>
static size_t compress_impl(T* d_oridata, char* d_cmpData, const WALTZ::Config& config,
                            const char* cmpPath, void* stream, bool plane) {
    dim3 data_dims(config.dimx, config.dimy, config.dimz);
    uint32_t datasize = config.num;
    double real_error = config.absErrorBound;
    double quantity = 1.5 * real_error;
    constexpr bool all_levels=true, ordered=true, halo_inverse=false;
    if (!config.dimx || !config.dimy || !config.dimz || config.dimx>UINT32_MAX/2U ||
        config.dimy>(UINT32_MAX/2U)/config.dimx ||
        config.dimz>(UINT32_MAX/2U)/(config.dimx*config.dimy) ||
        config.num!=config.dimx*config.dimy*config.dimz || !d_oridata || !d_cmpData)
        throw std::invalid_argument("Waltz: invalid buffers or shape for WZP");
    const uintptr_t src_address=reinterpret_cast<uintptr_t>(d_oridata);
    const uintptr_t dst_address=reinterpret_cast<uintptr_t>(d_cmpData);
    const size_t dst_capacity = real_error == 0 ? constant::size : compressed_buffer_capacity<T>(config.num);
    if (src_address<=dst_address ? dst_address-src_address<config.num*sizeof(T)
                                 : src_address-dst_address<dst_capacity)
        throw std::invalid_argument("Waltz: input and output buffers overlap");
    if (real_error == 0) {
        static_assert(BlobSize == constant::size);
        const auto st = reinterpret_cast<hipStream_t>(stream);
        // Separate scratch: do not invalidate the cached transform offsets.
        static thread_local CompressionWorkspace constant_status;
        auto* invalid = reinterpret_cast<unsigned*>(constant_status.reserve(sizeof(unsigned)));
        check_pwe_cuda(hipMemsetAsync(invalid, 0, sizeof(unsigned), st));
        constant::encode<<<constant::blocks(datasize), 256, 0, st>>>(
            d_oridata, reinterpret_cast<unsigned char*>(d_cmpData), datasize, data_dims, invalid);
        check_pwe_cuda(hipGetLastError());
        unsigned bad;
        check_pwe_cuda(hipMemcpyAsync(&bad, invalid, sizeof(bad), hipMemcpyDeviceToHost, st));
        check_pwe_cuda(hipStreamSynchronize(st));
        if (bad) throw std::invalid_argument("Waltz: zero bound requires a finite constant field");
        return constant::size;
    }
    if (!(real_error>0) || !std::isfinite(quantity) || !(T(quantity)>0) ||
        !std::isfinite(T(quantity)) || !std::isfinite(T(1.0/quantity)) ||
        (ordered && std::fegetround()!=FE_TONEAREST))
        throw std::invalid_argument("Waltz: invalid bound or rounding mode");

    const hipStream_t cuda_stream = reinterpret_cast<hipStream_t>(stream);
    if (g_host_outlier_counts == nullptr)
        check_pwe_cuda(hipHostMalloc(reinterpret_cast<void**>(&g_host_outlier_counts), 4U * sizeof(unsigned int)));

    uint8_t levels_xy = 0, levels_z = 0;
    calculate_dwt_levels(data_dims, levels_xy, levels_z);
    // SPERR's dimension-only rule: equal levels use dyadic, otherwise XY+Z.
    // Both level counts are capped at 5, covering SPERR's >=5 exception too.
    const bool use_dyadic = levels_xy == levels_z;
    // The canonical CPU/CUDA/HIP encoder profile requires native residuals
    // (scale 0) and bit-identical all-level lifting, not CUDA-only convolution.
    constexpr bool fused_plane_z=false;
    const uint32_t reorder_bz = WALTZ::lossless::select_block_zband(data_dims, levels_z, use_dyadic != 0U);
    const uint32_t rank_shapes = (data_dims.x % 16U || data_dims.y % 16U || data_dims.z % reorder_bz) ? 8U : 1U;

    T* d_data = nullptr;
    T* tmp_data = nullptr;
    T* d_q = nullptr;
    uint16_t* d_q_abs = nullptr;
    uint32_t* d_q_sign = nullptr;
    uint32_t* d_qoi = nullptr;
    int32_t* d_qov = nullptr;
    uint32_t* d_poi = nullptr;
    T* d_poe = nullptr;
    uint16_t* d_tb = nullptr;
    unsigned int* d_cnt = nullptr;
    unsigned int* d_qoc = nullptr;
    const size_t bytes = static_cast<size_t>(datasize) * sizeof(T);
    const uint32_t qout_cap = std::min(datasize, 1U << 20U);
    const uint32_t pout_cap = std::min(datasize, 1U << 22U);
    const size_t mag_bytes = static_cast<size_t>(datasize) * sizeof(uint16_t);
    const size_t sb_bytes = ((static_cast<size_t>(datasize) + 8191) / 8192) * 1024;
    static thread_local GPUTimerCache<2> timer_cache;
    GPUTimer* const timers = timer_cache.get();
    GPUTimer& block_rank_timer = timers[0];

    // All scratch buffers have the same lifetime. Allocate once, preserving
    // hipMalloc's 256-byte alignment for every typed/vectorized view.
    const size_t scratch_sizes[] = {
        size_t(rank_shapes) * 16U * 16U * reorder_bz * sizeof(uint16_t),
        bytes, bytes, use_dyadic && !all_levels ? 0U : bytes, mag_bytes, sb_bytes,
        static_cast<size_t>(qout_cap) * (sizeof(uint32_t) + sizeof(int32_t)),
        static_cast<size_t>(pout_cap) * (sizeof(T) + sizeof(uint32_t)),
        4U * sizeof(unsigned int),
    };
    size_t scratch_bytes = 0;
    for (size_t size : scratch_sizes)
        scratch_bytes += (size + 255U) & ~size_t(255U);
    bool new_scratch = false;
    char* scratch = compression_workspace.reserve(scratch_bytes, &new_scratch);
    void* buffers[9];
    size_t offset = 0;
    for (size_t i = 0; i < 9; ++i) {
        buffers[i] = scratch + offset;
        offset += (scratch_sizes[i] + 255U) & ~size_t(255U);
    }
    d_tb = static_cast<uint16_t*>(buffers[0]);
    d_data = static_cast<T*>(buffers[1]);
    tmp_data = static_cast<T*>(buffers[2]);
    d_q = use_dyadic && !all_levels ? d_data : static_cast<T*>(buffers[3]);
    d_q_abs = static_cast<uint16_t*>(buffers[4]);
    d_q_sign = static_cast<uint32_t*>(buffers[5]);
    d_qoi = static_cast<uint32_t*>(buffers[6]);
    d_qov = reinterpret_cast<int32_t*>(d_qoi + qout_cap);
    d_poe = static_cast<T*>(buffers[7]);
    d_poi = reinterpret_cast<uint32_t*>(d_poe + pout_cap);
    d_cnt = static_cast<unsigned int*>(buffers[8]);
    d_qoc = d_cnt + 1;
    auto* packed_counter=d_cnt+2;
    const double repair_step=1.875*real_error;

    // Geometry-only lookup cache. Content-dependent coefficients/results are
    // recomputed on every call. API synchronization makes cross-stream reuse safe.
    const auto old_dims = compression_rank.dims;
    const bool build_rank = new_scratch || compression_rank.bz != reorder_bz ||
        old_dims.x != data_dims.x || old_dims.y != data_dims.y || old_dims.z != data_dims.z;
    if(build_rank) {
    if (Waltz_report_enabled) block_rank_timer.start(stream);
    WALTZ::lossless::d_build_block_rank<<<dim3(reorder_bz, rank_shapes), 256, 0, cuda_stream>>>
        (d_tb, 16U, 16U, reorder_bz, data_dims);
    if (Waltz_report_enabled) block_rank_timer.record_stop(stream);
    compression_rank = {data_dims, reorder_bz};
    }

    // The sparse emitter skips zero magnitudes; reconstructed coefficients are
    // still written at every finalized position. Sign bits use atomic OR.
    hipMemsetAsync(d_q_abs, 0, mag_bytes, cuda_stream);
    hipMemsetAsync(d_q_sign, 0, sb_bytes, cuda_stream);
    hipMemsetAsync(d_cnt, 0, 3U * sizeof(unsigned int), cuda_stream);

    CDF97::set_quant_params<T>(d_q_abs, d_q_sign, reinterpret_cast<T*>(d_q), d_tb,
        data_dims, reorder_bz, quantity, d_qoi, d_qov, d_qoc, qout_cap, cuda_stream);
    double gpu_predict_ms;
    size_t blob_bytes = 0; // assembled compressed-cmpdata size (returned)
    GPUTimer& timer = timers[1];
    if (Waltz_report_enabled) timer.start(stream);
    if(all_levels) {
        // The regular Morton emitter replaces Z division/modulo with bit
        // operations. Full bricks alone are insufficient: BZ must be a power
        // of two (e.g. 192^3 selects BZ=6 despite having no edge bricks).
        const bool regular=reorder_bz && (reorder_bz&(reorder_bz-1U))==0 &&
            (data_dims.x&15U)==0 && (data_dims.y&15U)==0 && data_dims.z%reorder_bz==0;
        if(regular) allhalo::forward<T,true,true>(d_oridata,d_data,tmp_data,d_q,data_dims,levels_xy,levels_z,use_dyadic,cuda_stream,fused_plane_z);
        else allhalo::forward<T,false,true>(d_oridata,d_data,tmp_data,d_q,data_dims,levels_xy,levels_z,use_dyadic,cuda_stream,fused_plane_z);
        check_pwe_cuda(hipGetLastError());
    }
    timer.record_stop(stream);

    // Error-bounded compression: lossless magnitude/sign runs on the main
    // stream while reconstruction runs on an independent stream.
    const double t_quant = 0.0;
    compression_overlap.ensure();
    const hipStream_t cuda_stream1=compression_overlap.stream;
    const hipEvent_t overlap_done=compression_overlap.done, overlap_begin=compression_overlap.begin;
    long long magc;
    double t_mag;

    WALTZ::lossless::wzp_encode_archive(d_q_abs, d_q_sign, datasize, cuda_stream, d_cnt + 3);

    hipStreamWaitEvent(cuda_stream1, timer.end, 0);
    if (Waltz_report_enabled) hipEventRecord(overlap_begin, cuda_stream1);
    if(ordered) {
        // Native repairs do not use the compact-payload counter. Check the
        // reconstructed value here; never decompress the completed archive.
        allhalo::inverse_layout<allhalo::CoefficientLayout::Compression>(d_q,d_data,tmp_data,data_dims,levels_xy,levels_z,use_dyadic,
            native_repairs::Emit<T>{d_oridata,real_error,T(real_error),d_cnt,d_poi,d_poe,pout_cap,packed_counter},
            cuda_stream1);
        check_pwe_cuda(hipGetLastError());
    }
    hipEventRecord(overlap_done, cuda_stream1);

    // One pinned copy joins both queues and publishes the three counters and WZP payload length.
    check_pwe_cuda(hipStreamWaitEvent(cuda_stream,overlap_done,0));
    check_pwe_cuda(hipMemcpyAsync(g_host_outlier_counts,d_cnt,4U*sizeof(unsigned int),hipMemcpyDeviceToHost,cuda_stream));
    check_pwe_cuda(hipStreamSynchronize(cuda_stream));
    magc = lossless::wzp_encoded_size(g_host_outlier_counts[3]);
    t_mag = Waltz_report_enabled ? lossless::wzp_elapsed() : 0;
    float overlap_ms = 0.0f;
    if (Waltz_report_enabled) hipEventElapsedTime(&overlap_ms, overlap_begin, overlap_done);
    const double t_idwt = overlap_ms;
    float pack_ms=0.0f;
    const unsigned int no = g_host_outlier_counts[0];
    const unsigned int nqo = g_host_outlier_counts[1];
    if (ordered && no > pout_cap)
        throw std::runtime_error("Waltz: PWE repair count " + std::to_string(no) +
                                 " exceeds capacity " + std::to_string(pout_cap));
    if (ordered && nqo > qout_cap)
        throw std::runtime_error("Waltz: quantization outlier count " + std::to_string(nqo) +
                                 " exceeds capacity " + std::to_string(qout_cap));
    if (ordered && g_host_outlier_counts[2])
        throw std::runtime_error("Waltz: nonfinite coefficient or unrepresentable pointwise repair");
    // The contiguous result-count copy above is a synchronization point.
    // Querying the already-complete events here preserves the
    // per-stage kernel timings without inserting bubbles between
    // dependent stages in the actual cE2E path.
    gpu_predict_ms = Waltz_report_enabled ? timer.elapsed_ready() : 0;
    const uint32_t pwe_count = min(no, pout_cap);
    const uint32_t qout_count = min(nqo, qout_cap);
    // ---- assemble the compressed blob into d_cmpData (header + sections) ----
    blob_bytes = Waltz_gather<T>(d_cmpData, datasize, use_dyadic, reorder_bz, levels_xy, levels_z, quantity,
        static_cast<size_t>(magc), pwe_count, d_poi, d_poe, qout_count, d_qoi, d_qov,
        repair_step,cuda_stream,halo_inverse,all_levels,ordered,pack_ms);

    Waltz_print_compression<T>(bytes,
        {build_rank && Waltz_report_enabled ? block_rank_timer.elapsed_ready() : 0.0, gpu_predict_ms, t_quant, t_mag, t_idwt, double(pack_ms)},
        static_cast<size_t>(magc), pwe_count, qout_count, blob_bytes);

    return blob_bytes;
}


template <typename T>
static size_t decompress_impl(char* d_cmpData, T* d_decData, const WALTZ::Config& config,
                              void* stream, bool plane) {
    if (!d_cmpData || !d_decData)
        throw std::invalid_argument("Waltz: null decode buffer");
    const hipStream_t cuda_stream = reinterpret_cast<hipStream_t>(stream);
    WaltzBlobHeader hdr{};
    if (g_pipeline_host_header == nullptr)
        check_pwe_cuda(hipHostMalloc(reinterpret_cast<void**>(&g_pipeline_host_header),
                                   sizeof(WaltzBlobHeader)));
    check_pwe_cuda(hipMemcpyAsync(g_pipeline_host_header, d_cmpData, sizeof(hdr),
                                    hipMemcpyDeviceToHost, cuda_stream));
    check_pwe_cuda(hipStreamSynchronize(cuda_stream));
    hdr = *g_pipeline_host_header;
    const uint32_t N = config.num;
    dim3 dims(config.dimx, config.dimy, config.dimz);
    if (constant::tagged(hdr.flags)) {
        if (!dims.x || !dims.y || !dims.z || dims.x > UINT32_MAX/2U/dims.y/dims.z ||
            config.num != dims.x*dims.y*dims.z)
            throw std::invalid_argument("Waltz: invalid constant output or dimensions");
        const T value = constant::unpack<T>(reinterpret_cast<const unsigned char*>(&hdr),
                                              dims.x, dims.y, dims.z);
        constant::fill<<<constant::blocks(N), 256, 0, cuda_stream>>>(d_decData, N, value);
        check_pwe_cuda(hipGetLastError());
        check_pwe_cuda(hipStreamSynchronize(cuda_stream));
        return size_t(N)*sizeof(T);
    }
    const bool fused_plane_z=(hdr.flags&WaltzBlobHeader::CudaFusedPlaneZ)!=0;
    hdr.flags &= ~WaltzBlobHeader::CudaFusedPlaneZ;
    if (!WaltzBlobHeader::valid_flags(hdr.flags) || hdr.element_bytes() != sizeof(T) ||
        hdr.n_pwe > N || hdr.n_qo > N)
        throw std::runtime_error("invalid Waltz archive header");
    if (hdr.pwe_encoding() == PweEncoding::Packed) {
        const size_t prefix=8+size_t(packed_pwe::groups(hdr.n_pwe))*4;
        if(!hdr.n_pwe || hdr.pwe_bytes<prefix ||
           blob_align(hdr.pwe_bytes)>=blob_align(size_t(hdr.n_pwe)*4)+blob_align(size_t(hdr.n_pwe)*sizeof(T)))
            throw std::runtime_error("invalid Waltz compact PWE size");
    } else if (hdr.pwe_bytes != size_t(hdr.n_pwe) * sizeof(T))
        throw std::runtime_error("invalid Waltz native PWE section");
    const bool dec_use_dyadic = hdr.use_dyadic();
    const bool all_levels=hdr.synthesis()==Synthesis::HaloAllLevels;
    const bool halo_inverse = hdr.synthesis() == Synthesis::HaloLifting3D;
    if(all_levels && (hdr.levels_xy>CDF97_MAX_LEVELS || hdr.levels_z>CDF97_MAX_LEVELS ||
        (dec_use_dyadic && hdr.levels_xy!=hdr.levels_z)))
        throw std::runtime_error("Waltz: invalid all-level halo metadata");
    if (plane && (!all_levels || fused_plane_z || hdr.levels_z || hdr.reorder_bz != 1 ||
                  hdr.levels_xy != calculate_dwt_levels_1d(std::min(dims.x, dims.y)) ||
                  dec_use_dyadic != (hdr.levels_xy == 0)))
        throw std::runtime_error("Waltz: invalid 2D synthesis metadata");
    if(fused_plane_z || !all_levels || halo_inverse) throw std::runtime_error("Unsupported non-portable synthesis profile");
    const uint32_t dec_quant_bz = hdr.reorder_bz;
    if (dec_quant_bz < 1U || dec_quant_bz > 32U)
        throw std::runtime_error("invalid Waltz reorder z-band");
    const BlobView sections = Waltz_scatter<T>(d_cmpData, hdr);

    const bool full_reorder_bricks = dims.x % 16U == 0U && dims.y % 16U == 0U &&
                                      dims.z % dec_quant_bz == 0U;
    const bool complete_bz2_layout = dec_quant_bz == 2U && full_reorder_bricks;
    const bool needs_offsets = !complete_bz2_layout &&
        !(std::is_same_v<T, float> && full_reorder_bricks && dec_quant_bz == 16U);

    // WZP always writes dequantized row-major coefficients directly, including edges.
    uint32_t* d_tb = nullptr;
    const uint32_t entries = 16U * 16U * dec_quant_bz;
    const uint32_t offset_shapes = full_reorder_bricks ? 1U : 8U;
    struct OffsetCache {
        CompressionWorkspace storage;
        dim3 dims{0U, 0U, 0U};
        uint32_t bz = 0;
        int device = -1;
    };
    static thread_local OffsetCache offsets;
    bool build_offsets = false;
    int current_device = -1;
    if (needs_offsets) {
        hipGetDevice(&current_device);
        d_tb = reinterpret_cast<uint32_t*>(offsets.storage.reserve(
            static_cast<size_t>(offset_shapes) * entries * sizeof(uint32_t)));
        build_offsets = offsets.device != current_device || offsets.bz != dec_quant_bz ||
            offsets.dims.x != dims.x || offsets.dims.y != dims.y || offsets.dims.z != dims.z;
    }

    static thread_local GPUTimerCache<4> timer_cache;
    GPUTimer* const timers = timer_cache.get();
    GPUTimer& block_offset_timer = timers[0];
    GPUTimer& unquant_timer = timers[1];
    GPUTimer& idwt_timer = timers[2];
    GPUTimer& pwe_timer = timers[3];
    // All-level synthesis keeps coefficients and coarse work separate from
    // the caller output. The explicit finest-only diagnostic retains its
    // previous IDWT workspace. Neither path permits in-place halo races.
    static thread_local CompressionWorkspace all_decode_storage;
    const size_t native_bytes=size_t(N)*sizeof(T);
    T* all_scratch=nullptr;
    if(all_levels)all_scratch=reinterpret_cast<T*>(all_decode_storage.reserve(2*native_bytes));
    T* const d_coeff=all_scratch;

    // A few bytes per XY brick summarize only this decode's nonzero chunks.
    // WZP's metadata prepass overwrites every flag inside the measured API.
    static thread_local CompressionWorkspace zero_column_storage;
    uint32_t* xy_nonzero = nullptr;
    uint32_t zero_columns = 0U;
    if (build_offsets) {
        if (Waltz_report_enabled) block_offset_timer.start(stream);
        WALTZ::lossless::d_build_block_ioffset<<<dim3(dec_quant_bz, offset_shapes), 256, 0, cuda_stream>>>(
            d_tb, 16U, 16U, dec_quant_bz, dims.x, static_cast<size_t>(dims.x) * dims.y, dims);
        if (Waltz_report_enabled) block_offset_timer.record_stop(stream);
        offsets.dims = dims;
        offsets.bz = dec_quant_bz;
        offsets.device = current_device;
    }
    const bool routed=all_levels && dec_use_dyadic && hdr.levels_xy>1;
    if(routed) {
        lossless::wzp_decode_dyadic(sections.magnitude, N, d_coeff, d_tb,
            static_cast<T>(hdr.q),dims,dec_quant_bz,cuda_stream);
    } else if constexpr (std::is_same_v<T, float>) {
        WALTZ::lossless::wzp_decode_reordered_float(sections.magnitude,
            N, d_coeff, d_tb, static_cast<float>(hdr.q), dims,
            dec_quant_bz, nullptr, cuda_stream, xy_nonzero, zero_columns);
    } else if constexpr (std::is_same_v<T, double>) {
        WALTZ::lossless::wzp_decode_reordered_double(
            sections.magnitude, N, d_coeff, d_tb,
            hdr.q, dims, dec_quant_bz, nullptr, cuda_stream, xy_nonzero, zero_columns);
    }
    if (hdr.n_qo) {
        if (Waltz_report_enabled) unquant_timer.start(stream); // Only quantization-outlier patches remain separate.
        const int tb2 = 256, gb2 = static_cast<int>((hdr.n_qo + tb2 - 1) / tb2);
        const auto* indices = reinterpret_cast<const uint32_t*>(sections.quant_index);
        const auto* values = reinterpret_cast<const int32_t*>(sections.quant_value);
        if (routed)
            apply_q_outliers<T,true><<<gb2,tb2,0,cuda_stream>>>(d_coeff, indices, values,
                hdr.n_qo, hdr.q, all_scratch+N, dims);
        else
            apply_q_outliers<T><<<gb2,tb2,0,cuda_stream>>>(d_coeff, indices, values, hdr.n_qo, hdr.q);
        if (Waltz_report_enabled) unquant_timer.record_stop(stream);
    }
    if (Waltz_report_enabled) idwt_timer.start(stream); // 5) IDWT (in place)
    if(all_levels) {
        allhalo::inverse_layout<allhalo::CoefficientLayout::Decode>(
            d_coeff,all_scratch+N,d_decData,dims,hdr.levels_xy,hdr.levels_z,dec_use_dyadic,
            allhalo::Store<T>{d_decData},cuda_stream,fused_plane_z);
        check_pwe_cuda(hipGetLastError());
    }
    if (Waltz_report_enabled) idwt_timer.record_stop(stream);
    if (Waltz_report_enabled) pwe_timer.start(stream); // 6) PWE outlier corrections
    if (hdr.n_pwe) {
        const int tb2 = 256;
        const int gb2 = static_cast<int>((hdr.n_pwe + tb2 - 1) / tb2);
        if (hdr.pwe_encoding() == PweEncoding::Packed) {
            packed_pwe::apply<T><<<packed_pwe::groups(hdr.n_pwe),128,0,cuda_stream>>>(
                d_decData,sections.pwe_error,hdr.n_pwe,hdr.pwe_bytes,N);
        } else apply_pwe_outliers<T><<<gb2, tb2, 0, cuda_stream>>>(d_decData,
                                           reinterpret_cast<const uint32_t*>(sections.pwe_index),
                                           reinterpret_cast<const T*>(sections.pwe_error),
                                           hdr.n_pwe);
    }
    if (Waltz_report_enabled) pwe_timer.record_stop(stream);
    check_pwe_cuda(hipStreamSynchronize(cuda_stream));
    // The final stream synchronization above is required by the public decode
    // contract.  Read all interval events only now, so timing instrumentation
    // adds no submission bubbles between decode stages.
    const double t_offset = build_offsets && Waltz_report_enabled ? block_offset_timer.elapsed_ready() : 0.0;
    const double t_wzp = Waltz_report_enabled ? WALTZ::lossless::wzp_decode_elapsed() : 0;
    const double t_uq = hdr.n_qo && Waltz_report_enabled ? unquant_timer.elapsed_ready() : 0.0;
    const double t_idwt = Waltz_report_enabled ? idwt_timer.elapsed_ready() : 0;
    const double t_pw = Waltz_report_enabled ? pwe_timer.elapsed_ready() : 0;
    const size_t orig = static_cast<size_t>(N) * sizeof(T);
    Waltz_print_decompression(orig, sections.bytes, {t_offset, t_wzp, t_uq, t_idwt, t_pw});

    return orig;
}

// GPU extrema scan used by callers to resolve REL before entering d_compress.
template <typename T>
void d_extrema(T* d_data, uint64_t n, double& out_min, double& out_max, void* stream) {
    T ext[2] = {T(0), T(0)};
    waltz::extrema_scan<T>(d_data, n, ext, reinterpret_cast<hipStream_t>(stream));
    out_min = static_cast<double>(ext[0]);
    out_max = static_cast<double>(ext[1]);
}
template void d_extrema<float>(float*, uint64_t, double&, double&, void*);
template void d_extrema<double>(double*, uint64_t, double&, double&, void*);

template <typename T>
static void check_plane(const Config& config) {
    if (config.ndims != 2 || config.dimz != 1 || !config.dimx || !config.dimy ||
        config.dimx > UINT32_MAX / sizeof(T) / config.dimy ||
        config.num != config.dimx * config.dimy)
        throw std::invalid_argument("Waltz: invalid native 2D shape");
}

template <typename T, int NDIMS>
size_t d_WALTZ_compress(T* input, char* archive, const Config& config, const char* path, void* stream) {
    static_assert(NDIMS == 2 || NDIMS == 3);
    if constexpr (NDIMS == 2) check_plane<T>(config);
    return compress_impl(input, archive, config, path, stream, NDIMS == 2);
}

template <typename T, int NDIMS>
size_t d_WALTZ_decompress(char* archive, T* output, const Config& config, const char* path, void* stream) {
    static_assert(NDIMS == 2 || NDIMS == 3);
    if constexpr (NDIMS == 2) check_plane<T>(config);
    const size_t bytes = decompress_impl(archive, output, config, stream, NDIMS == 2);
    if (path) { // Optional dump applies to constant and transformed fields alike.
        std::unique_ptr<T[]> host(new T[config.num]);
        check_pwe_cuda(hipMemcpy(host.get(), output, bytes, hipMemcpyDeviceToHost));
        WALTZ::writefile(path, host.get(), config.num);
    }
    return bytes;
}

template size_t d_WALTZ_compress<float, 2>(float*, char*, const Config&, const char*, void*);
template size_t d_WALTZ_compress<double, 2>(double*, char*, const Config&, const char*, void*);
template size_t d_WALTZ_decompress<float, 2>(char*, float*, const Config&, const char*, void*);
template size_t d_WALTZ_decompress<double, 2>(char*, double*, const Config&, const char*, void*);

template size_t d_WALTZ_compress<float, 3>(float*, char*, const WALTZ::Config&, const char*, void*);
template size_t
d_WALTZ_compress<double, 3>(double*, char*, const WALTZ::Config&, const char*, void*);
template size_t
d_WALTZ_decompress<float, 3>(char*, float*, const WALTZ::Config&, const char*, void*);
template size_t
d_WALTZ_decompress<double, 3>(char*, double*, const WALTZ::Config&, const char*, void*);

} // namespace WALTZ
