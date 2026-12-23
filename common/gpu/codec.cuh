#pragma once

#include "waltz.h"
#include "api.hpp"
#include "transform.cuh"
#include "archive.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

namespace WALTZ::gpu {

// Negative IEEE-754 values have reversed unsigned bit order.
template<class T>
__device__ inline void atomicMinFp(T* addr, T value) {
    using I = std::conditional_t<std::is_same_v<T, float>, int, long long>;
    using U = std::make_unsigned_t<I>;
    if (signbit(value))
        atomicMax(reinterpret_cast<U*>(addr), *reinterpret_cast<U*>(&value));
    else
        atomicMin(reinterpret_cast<I*>(addr), *reinterpret_cast<I*>(&value));
}

template<class T>
__device__ inline void atomicMaxFp(T* addr, T value) {
    using I = std::conditional_t<std::is_same_v<T, float>, int, long long>;
    using U = std::make_unsigned_t<I>;
    if (signbit(value))
        atomicMin(reinterpret_cast<U*>(addr), *reinterpret_cast<U*>(&value));
    else
        atomicMax(reinterpret_cast<I*>(addr), *reinterpret_cast<I*>(&value));
}

template <typename T>
__global__
#if WALTZ_HIP
__launch_bounds__(512)
#endif
void extrema_kernel(const T* in, uint64_t len, T* minel, T* maxel, int R) {
    __shared__ T shared_minv, shared_maxv;
    const T failsafe = in[0];
    const uint64_t entry =
        static_cast<uint64_t>(blockDim.x) * static_cast<uint64_t>(R) * blockIdx.x + threadIdx.x;
    T tp_minv = failsafe, tp_maxv = failsafe;
    bool has_nan = false;
    if (threadIdx.x == 0) {
        shared_minv = failsafe;
        shared_maxv = failsafe;
    }
    __syncthreads();
    for (int r = 0; r < R; ++r) {
        const uint64_t idx = entry + static_cast<uint64_t>(r) * blockDim.x;
        if (idx < len) {
            const T v = in[idx];
            has_nan |= isnan(v);
            tp_minv = min(tp_minv, v);
            tp_maxv = max(tp_maxv, v);
        }
    }
    __syncthreads();
    // Make an unordered sample visible even when min/max ignore it.
    atomicMinFp<T>(&shared_minv, has_nan ? -std::numeric_limits<T>::infinity() : tp_minv);
    atomicMaxFp<T>(&shared_maxv, tp_maxv);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicMinFp<T>(minel, shared_minv);
        atomicMaxFp<T>(maxel, shared_maxv);
    }
}

// Compute min/max of d_in[0..len) on the GPU.  result is a host array of 2: {min, max}.
template <typename T>
inline void extrema_scan(const T* d_in, uint64_t len, T* result, Stream stream) {
    constexpr int nworker = 512;
    constexpr uint64_t chunk = 32768;
    constexpr int R = static_cast<int>(chunk / nworker); // elements per thread
    const uint64_t grid64 = (len - 1) / chunk + 1;
    if (grid64 > std::numeric_limits<uint32_t>::max())
        throw std::length_error("Extrema grid exceeds uint32 capacity");
    const uint32_t grid = static_cast<uint32_t>(grid64);

    T* d_minel = nullptr;
    check(WALTZ_GPU(Malloc)(reinterpret_cast<void**>(&d_minel), 2U * sizeof(T)));
    T* d_maxel = d_minel + 1;
    check(WALTZ_GPU(MemcpyAsync)(d_minel, d_in, sizeof(T), WALTZ_GPU(MemcpyDeviceToDevice), stream));
    check(WALTZ_GPU(MemcpyAsync)(d_maxel, d_in, sizeof(T), WALTZ_GPU(MemcpyDeviceToDevice), stream));
    extrema_kernel<T>
        <<<grid, nworker, 0, stream>>>(d_in, len, d_minel, d_maxel, R);
    check(WALTZ_GPU(MemcpyAsync)(result, d_minel, 2U * sizeof(T), WALTZ_GPU(MemcpyDeviceToHost), stream));
    check(WALTZ_GPU(StreamSynchronize)(stream));
    check(WALTZ_GPU(Free)(d_minel));
}

} // namespace WALTZ::gpu

namespace WALTZ {

// Tiny host copies share a pinned buffer. HIP reads the WZP byte count
// together with the three repair counters, CUDA reads it on its own queue.
#if WALTZ_HIP
static thread_local unsigned* g_host_outlier_counts = nullptr;
#else
static unsigned* g_host_outlier_counts = nullptr;
#endif

template<class T>
static T* allocate_pinned(size_t count) {
    void* memory = nullptr;
#if WALTZ_HIP
    gpu::check(hipHostMalloc(&memory, count * sizeof(T)));
#else
    gpu::check(cudaMallocHost(&memory, count * sizeof(T)));
#endif
    return static_cast<T*>(memory);
}

#if !WALTZ_HIP
static sparse::Map proof_map(dim3 n,unsigned bz,bool enable,bool dyadic,int lx,cudaStream_t stream){
    if(!enable || lx<2 || n.x<64 || n.y<16 || (dyadic&&n.z<64) ||
       n.y>8*65535 || n.z>65535 || n.x>0x3fffffffu || n.y>0x3fffffffu)return {};
    static thread_local CompressionWorkspace flags;
    const unsigned bx=(n.x+15)/16,by=(n.y+15)/16;
    size_t size=size_t(bx)*by*((n.z+bz-1)/bz)*sizeof(unsigned);
    unsigned* active=(unsigned*)flags.reserve(size);
    auto err=cudaMemsetAsync(active,0,size,stream);
    if(err!=cudaSuccess)throw std::runtime_error("clear activity");
    return {active,n.x,n.y,bx,by,bz};
}
#endif

// WZP and verification consume the same forward transform. The backends
// choose which queue runs each task and how to collect its completion event.
template<class Verify>
static size_t encode_and_verify(const uint16_t* magnitudes, const uint32_t* signs, uint32_t count,
                                unsigned char* payload, size_t capacity, unsigned* counters,
                                Verify verify, gpu::Stream stream, gpu::Timer* timers,
                                double& wzp_ms, double& idwt_ms);

static size_t archive_capacity(const WaltzConfig& config) {
    const uint64_t num = config.num;
    const uint64_t width = unsigned(config.type);
    const uint64_t plane = uint64_t(config.dimx) * config.dimy;
    if (!num || num > UINT32_MAX / 2u || plane > num || plane * config.dimz != num)
        throw std::invalid_argument("Invalid GPU field size");
    if (config.ndims == 2 && num * width > UINT32_MAX)
        throw std::invalid_argument("Waltz 2D field exceeds section capacity");
    return archive_size_limit(uint32_t(num), config.type);
}

namespace gpu {

template<class T>
static double value_range(const T* input, size_t n, Stream stream) {
    if (!input || uintptr_t(input) % alignof(T) || !n || n > SIZE_MAX / sizeof(T))
        throw std::invalid_argument("Expected a nonempty device array");
    T extrema[2];
    gpu::extrema_scan(input, n, extrema, stream);
    const double lo = extrema[0], hi = extrema[1];
    if (!std::isfinite(lo) || !std::isfinite(hi) || hi < lo)
        throw std::invalid_argument("Invalid field extrema");
    const double range = hi - lo;
    if (!std::isfinite(range)) throw std::range_error("Field range exceeds double");
    return range == 0 ? 0.0 : range;
}

template<class T>
size_t decompress(const WaltzConfig& config, const char* d_comp_data, size_t bytes,
                  T* d_decomp_data, Stream stream, const void* host_archive) {
    WaltzHeader hdr;
    if (host_archive) {
        std::memcpy(&hdr, host_archive, sizeof(hdr));
    } else {
        if (!d_comp_data || !d_decomp_data || bytes < BlobSize || bytes > archive_capacity(config))
            return save_error("Invalid GPU decompression buffer");
        static thread_local AlignedBuffer buffer;
        unsigned char* host = buffer.get<unsigned char>(bytes);
        check(WALTZ_GPU(MemcpyAsync)(host, d_comp_data, bytes, WALTZ_GPU(MemcpyDeviceToHost), stream));
        check(WALTZ_GPU(StreamSynchronize)(stream));
        validate_archive<T>(host, bytes, config.dimx, config.dimy, config.dimz);
        std::memcpy(&hdr, host, sizeof(hdr));
    }
    const uint32_t N = config.num;
    dim3 dims(config.dimx, config.dimy, config.dimz);
    if (constant::tagged(hdr.flags)) {
        const T value = constant::unpack<T>(reinterpret_cast<const unsigned char*>(&hdr),
                                              dims.x, dims.y, dims.z);
        constant::fill<<<constant::blocks(N), 256, 0, stream>>>(d_decomp_data, N, value);
        gpu::check(WALTZ_GPU(GetLastError)());
        gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
        return size_t(N)*sizeof(T);
    }
    if (uintptr_t(d_comp_data) % 8 || hdr.wzp_bytes > lossless::wzp_maxsize(N))
        throw std::runtime_error("Invalid GPU archive alignment or magnitude size");
    const uint8_t levels_xy = wavelet_levels(std::min(config.dimx, config.dimy));
    const uint8_t levels_z = wavelet_levels(config.dimz);
    const bool dec_use_dyadic = levels_xy == levels_z;
    const uint32_t dec_quant_bz = morton_depth(config, dec_use_dyadic, levels_z);
    if (hdr.levels_xy != levels_xy || hdr.levels_z != levels_z ||
        hdr.dyadic() != dec_use_dyadic || hdr.reorder_bz != dec_quant_bz)
        throw std::runtime_error("Waltz: archive metadata does not match the shape");
    const uint8_t *d_wzp_data, *d_pwe_index, *d_pwe_error, *d_quant_index, *d_quant_value;
    decompress_scatter(d_comp_data, bytes, hdr, d_wzp_data, d_pwe_index, d_pwe_error,
                       d_quant_index, d_quant_value);

    const bool full_reorder_bricks = dims.x % 16U == 0U && dims.y % 16U == 0U &&
                                      dims.z % dec_quant_bz == 0U;
    const bool complete_bz2_layout = dec_quant_bz == 2U && full_reorder_bricks;
    const bool needs_offsets = !complete_bz2_layout &&
        !(std::is_same_v<T, float> && full_reorder_bricks && dec_quant_bz == 16U);

    // WZP always writes dequantized row-major coefficients directly, including edges.
    uint32_t* d_tb = nullptr;
    const uint32_t entries = 16U * 16U * dec_quant_bz;
    const uint32_t offset_shapes = full_reorder_bricks ? 1U : 8U;
    static thread_local CompressionWorkspace offsets;
    bool build_offsets = false;
    if (needs_offsets) {
        d_tb = reinterpret_cast<uint32_t*>(offsets.reserve(
            static_cast<size_t>(offset_shapes) * entries * sizeof(uint32_t)));
        build_offsets = offsets.bz != dec_quant_bz ||
            offsets.dims.x != dims.x || offsets.dims.y != dims.y || offsets.dims.z != dims.z;
    }

    // The two coefficient buffers stay separate from the caller's output.
    static thread_local CompressionWorkspace decode_storage(4);
    T* const d_coeff = reinterpret_cast<T*>(decode_storage.reserve(2 * size_t(N) * sizeof(T)));
    gpu::Timer& block_offset_timer = decode_storage.timers[0];
    gpu::Timer& unquant_timer = decode_storage.timers[1];
    gpu::Timer& idwt_timer = decode_storage.timers[2];
    gpu::Timer& pwe_timer = decode_storage.timers[3];

    if (build_offsets) {
        if (Waltz_report_enabled) block_offset_timer.start(stream);
        WALTZ::lossless::build_morton_table<true><<<dim3(dec_quant_bz, offset_shapes), 256, 0, stream>>>(
            d_tb, dec_quant_bz, dims);
        if (Waltz_report_enabled) block_offset_timer.record_stop(stream);
        offsets.dims = dims;
        offsets.bz = dec_quant_bz;
    }
#if !WALTZ_HIP
    // A quantizer exception may introduce a nonzero outside the payload map.
    sparse::ScopedMap active(proof_map(dims, dec_quant_bz,
        !hdr.num_quant_outliers && hdr.wzp_bytes < (size_t(N) + 7) / 8,
        dec_use_dyadic, hdr.levels_xy, stream));
#endif
    const bool routed=dec_use_dyadic && hdr.levels_xy>1;
    if(routed) {
        lossless::wzp_decode_dyadic(d_wzp_data, N, d_coeff, d_tb,
            static_cast<T>(hdr.q),dims,dec_quant_bz,stream);
    } else {
        lossless::wzp_decode_reordered<T>(d_wzp_data, N, d_coeff, d_tb,
            static_cast<T>(hdr.q), dims, dec_quant_bz, nullptr, stream);
    }
    if (hdr.num_quant_outliers) {
        if (Waltz_report_enabled) unquant_timer.start(stream); // Only quantization-outlier patches remain separate.
        const int tb2 = 256, gb2 = static_cast<int>((hdr.num_quant_outliers + tb2 - 1) / tb2);
        const uint32_t* indices = reinterpret_cast<const uint32_t*>(d_quant_index);
        const int32_t* values = reinterpret_cast<const int32_t*>(d_quant_value);
        if (routed)
            apply_q_outliers<T,true><<<gb2,tb2,0,stream>>>(d_coeff, indices, values,
                hdr.num_quant_outliers, hdr.q, d_coeff+N, dims);
        else
            apply_q_outliers<T><<<gb2,tb2,0,stream>>>(d_coeff, indices, values, hdr.num_quant_outliers, hdr.q);
        if (Waltz_report_enabled) unquant_timer.record_stop(stream);
    }
    if (Waltz_report_enabled) idwt_timer.start(stream);
    if (config.ndims == 2)
        allhalo::idwt2d<allhalo::CoefficientLayout::Decode>(
            d_coeff, d_coeff + N, d_decomp_data, dims, levels_xy, allhalo::Store<T>{d_decomp_data}, stream);
    else
        allhalo::idwt3d<allhalo::CoefficientLayout::Decode>(
            d_coeff, d_coeff + N, d_decomp_data, dims, levels_xy, levels_z, dec_use_dyadic,
            allhalo::Store<T>{d_decomp_data}, stream);
    gpu::check(WALTZ_GPU(GetLastError)());
    if (Waltz_report_enabled) idwt_timer.record_stop(stream);
    if (Waltz_report_enabled) pwe_timer.start(stream); // 6) PWE outlier corrections
    if (hdr.num_pwe) {
        const int tb2 = 256;
        const int gb2 = static_cast<int>((hdr.num_pwe + tb2 - 1) / tb2);
        if (hdr.packed()) {
            packed_pwe::apply<T><<<packed_pwe::groups(hdr.num_pwe),128,0,stream>>>(
                d_decomp_data, d_pwe_error, hdr.num_pwe, hdr.pwe_bytes, N);
        } else {
            native_repairs::apply<T><<<gb2, tb2, 0, stream>>>(d_decomp_data,
                reinterpret_cast<const uint32_t*>(d_pwe_index),
                reinterpret_cast<const T*>(d_pwe_error), hdr.num_pwe);
        }
    }
    if (Waltz_report_enabled) pwe_timer.record_stop(stream);
    gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
    // The final stream sync also makes the optional stage events ready.
    const size_t orig = static_cast<size_t>(N) * sizeof(T);
    if (Waltz_report_enabled) {
        Waltz_print_decompression(orig, bytes,
            {build_offsets ? block_offset_timer.elapsed_ready() : 0.0,
             lossless::wzp_elapsed(), hdr.num_quant_outliers ? unquant_timer.elapsed_ready() : 0.0,
             idwt_timer.elapsed_ready(), pwe_timer.elapsed_ready()});
    }
    return orig;
}

template size_t decompress<float>(const WaltzConfig&, const char*, size_t, float*, Stream, const void*);
template size_t decompress<double>(const WaltzConfig&, const char*, size_t, double*, Stream, const void*);

template<class T>
static size_t compress(const WaltzConfig& config, const T* d_ori_data, char* d_comp_data,
                       size_t capacity, Stream stream) {
    if (!d_ori_data || !d_comp_data) return save_error("Missing GPU compression buffer");
    const size_t limit = archive_capacity(config);
    if (config.errorBoundMode != WALTZ_ABS && config.errorBoundMode != WALTZ_REL)
        return save_error("Invalid error bound mode");

    double real_error = config.absErrorBound;
    if (config.errorBoundMode == WALTZ_REL) {
        if (!(config.relErrorBound > 0)) return save_error("REL bound must be positive");
        const double range = value_range(d_ori_data, config.num, stream);
        real_error = config.relErrorBound * range;
        if (!std::isfinite(real_error) || (range != 0 && real_error == 0))
            return save_error("REL bound is outside the absolute error range");
    }
    dim3 data_dims(config.dimx, config.dimy, config.dimz);
    const uint32_t datasize = config.num;
    const double quantity = 1.5 * real_error;
    const uintptr_t src_address=reinterpret_cast<uintptr_t>(d_ori_data);
    const uintptr_t dst_address=reinterpret_cast<uintptr_t>(d_comp_data);
    if (real_error != 0 && (dst_address & 7U))
        throw std::invalid_argument("Waltz: archive must be 8-byte aligned");
    // WZP writes directly to the caller. The side sections are checked once
    // their actual lengths are known, so smaller existing buffers still work.
    const size_t dst_capacity = real_error == 0 ? constant::size : std::min(capacity, limit);
    const size_t required = real_error == 0 ? constant::size : BlobSize + lossless::wzp_maxsize(datasize);
    if (capacity < required) throw std::invalid_argument("GPU archive capacity too small");
    if (src_address<=dst_address ? dst_address-src_address<config.num*sizeof(T)
                                 : src_address-dst_address<dst_capacity)
        throw std::invalid_argument("Waltz: input and output buffers overlap");
    if (real_error == 0) {
        static_assert(BlobSize == constant::size);
        // Separate scratch: do not invalidate the cached transform offsets.
        static thread_local CompressionWorkspace constant_status;
        auto* invalid = reinterpret_cast<unsigned*>(constant_status.reserve(sizeof(unsigned)));
        gpu::check(WALTZ_GPU(MemsetAsync)(invalid, 0, sizeof(unsigned), stream));
        constant::encode<<<constant::blocks(datasize), 256, 0, stream>>>(
            d_ori_data, reinterpret_cast<unsigned char*>(d_comp_data), datasize, data_dims, invalid);
        gpu::check(WALTZ_GPU(GetLastError)());
        unsigned bad;
        gpu::check(WALTZ_GPU(MemcpyAsync)(&bad, invalid, sizeof(bad), WALTZ_GPU(MemcpyDeviceToHost), stream));
        gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
        if (bad) throw std::invalid_argument("Waltz: zero bound requires a finite constant field");
        return constant::size;
    }
    if (!(real_error>0) || !std::isfinite(quantity) || !(T(quantity)>0) ||
        !std::isfinite(T(quantity)) || !std::isfinite(T(1.0/quantity)))
        throw std::invalid_argument("Waltz: invalid or unrepresentable bound");

    constexpr unsigned counter_count = WALTZ_HIP ? 4 : 3;
    if (!g_host_outlier_counts)
        g_host_outlier_counts = allocate_pinned<unsigned>(counter_count);

    const uint8_t levels_xy = wavelet_levels(std::min(config.dimx, config.dimy));
    const uint8_t levels_z = wavelet_levels(config.dimz);
    const bool use_dyadic = levels_xy == levels_z;
    const uint32_t reorder_bz = morton_depth(config, use_dyadic, levels_z);
    const uint32_t rank_shapes = (data_dims.x % 16U || data_dims.y % 16U || data_dims.z % reorder_bz) ? 8U : 1U;
    const size_t bytes = static_cast<size_t>(datasize) * sizeof(T);
    const size_t mag_bytes = static_cast<size_t>(datasize) * sizeof(uint16_t);
    const size_t sb_bytes = ((static_cast<size_t>(datasize) + 8191) / 8192) * 1024;

    // Initial reservations only. Both emitters count every record, including
    // those past their write limit. Cache growth for repeated calls.
    static thread_local uint32_t qout_reserve = 1u << 20;
    static thread_local uint32_t pwe_reserve = 1u << 22;
    const bool record_events = !WALTZ_HIP || Waltz_report_enabled;
    size_t magc = 0;
    double rank_ms = 0, dwt_ms = 0, t_mag = 0, t_idwt = 0;
    for (unsigned attempt = 0; ; ++attempt) {
        const bool retry = attempt != 0;
        const uint32_t qout_cap = std::min(datasize, qout_reserve);
        const uint32_t pout_cap = std::min(datasize, pwe_reserve);
        // All scratch buffers have the same lifetime. Allocate once, preserving
        // the allocator's 256-byte alignment for every typed/vectorized view.
        const size_t scratch_sizes[] = {
            size_t(rank_shapes) * 16U * 16U * reorder_bz * sizeof(uint16_t),
            bytes, bytes, bytes, mag_bytes, sb_bytes,
            static_cast<size_t>(qout_cap) * (sizeof(uint32_t) + sizeof(int32_t)),
            static_cast<size_t>(pout_cap) * (sizeof(T) + sizeof(uint32_t)),
            counter_count * sizeof(unsigned int),
        };
        size_t scratch_bytes = 0;
        for (size_t size : scratch_sizes)
            scratch_bytes += (size + 255U) & ~size_t(255U);
        char* scratch = compression_workspace.reserve(scratch_bytes);
        gpu::Timer* const timers = compression_workspace.timers;
        gpu::Timer& block_rank_timer = timers[0];
        constexpr size_t slots = sizeof(scratch_sizes) / sizeof(*scratch_sizes);
        void* buffers[slots];
        size_t offset = 0;
        for (size_t i = 0; i < slots; ++i) {
            buffers[i] = scratch + offset;
            offset += (scratch_sizes[i] + 255U) & ~size_t(255U);
        }
        auto* d_tb = static_cast<uint16_t*>(buffers[0]);
        auto* d_data = static_cast<T*>(buffers[1]);
        auto* tmp_data = static_cast<T*>(buffers[2]);
        auto* d_q = static_cast<T*>(buffers[3]);
        auto* d_q_abs = static_cast<uint16_t*>(buffers[4]);
        auto* d_q_sign = static_cast<uint32_t*>(buffers[5]);
        auto* d_qoi = static_cast<uint32_t*>(buffers[6]);
        auto* d_qov = reinterpret_cast<int32_t*>(d_qoi + qout_cap);
        auto* d_poe = static_cast<T*>(buffers[7]);
        auto* d_poi = reinterpret_cast<uint32_t*>(d_poe + pout_cap);
        auto* d_cnt = static_cast<unsigned int*>(buffers[8]);
        auto* d_qoc = d_cnt + 1;
        auto* packed_counter=d_cnt+2;

        // Geometry-only lookup cache. Content-dependent coefficients/results are
        // recomputed on every call. API synchronization makes cross-stream reuse safe.
        const auto old_dims = compression_workspace.dims;
        const bool build_rank = compression_workspace.bz != reorder_bz ||
            old_dims.x != data_dims.x || old_dims.y != data_dims.y || old_dims.z != data_dims.z;
        if (build_rank) {
            if (record_events) block_rank_timer.start(stream);
            lossless::build_morton_table<false><<<dim3(reorder_bz, rank_shapes), 256, 0, stream>>>(
                d_tb, reorder_bz, data_dims);
            if (record_events) block_rank_timer.record_stop(stream);
            compression_workspace.dims = data_dims;
            compression_workspace.bz = reorder_bz;
        }

        // The sparse emitter skips zero magnitudes. Sign bits use atomic OR.
        gpu::check(WALTZ_GPU(MemsetAsync)(d_q_abs, 0, mag_bytes, stream));
        gpu::check(WALTZ_GPU(MemsetAsync)(d_q_sign, 0, sb_bytes, stream));
#if WALTZ_HIP
        gpu::check(hipMemsetAsync(d_cnt, 0, 3 * sizeof(unsigned), stream));
#else
        // The independent repair stream clears its own count on the first pass.
        if (retry) gpu::check(cudaMemsetAsync(d_cnt, 0, sizeof(unsigned), stream));
        gpu::check(cudaMemsetAsync(d_qoc, 0, sizeof(unsigned), stream));
        gpu::check(cudaMemsetAsync(packed_counter, 0, sizeof(unsigned), stream));
#endif
        gpu::check(CDF97::set_quant_params<T>(d_q_abs, d_q_sign, d_q, d_tb,
            data_dims, reorder_bz, quantity, d_qoi, d_qov, d_qoc, qout_cap, stream));
        gpu::Timer& timer = timers[1];
        if (record_events) timer.start(stream);
        // CUDA also uses the DWT stop event to order the repair stream.
        const bool regular = rank_shapes == 1 && (reorder_bz & (reorder_bz - 1U)) == 0;
        if (config.ndims == 2) {
            if (regular)
                allhalo::dwt2d<T, true>(d_ori_data, d_data, tmp_data, data_dims, levels_xy, stream);
            else
                allhalo::dwt2d<T, false>(d_ori_data, d_data, tmp_data, data_dims, levels_xy, stream);
        } else {
            if (regular)
                allhalo::dwt3d<T, true>(d_ori_data, d_data, tmp_data, d_q, data_dims,
                                       levels_xy, levels_z, use_dyadic, stream);
            else
                allhalo::dwt3d<T, false>(d_ori_data, d_data, tmp_data, d_q, data_dims,
                                        levels_xy, levels_z, use_dyadic, stream);
        }
        gpu::check(WALTZ_GPU(GetLastError)());
        if (record_events) timer.record_stop(stream);

        compression_overlap.ensure();
        const native_repairs::Emit<T> repairs{
            d_ori_data, real_error, T(real_error), d_cnt, d_poi, d_poe, pout_cap, packed_counter};
        const auto verify = [&](gpu::Stream queue) {
            if (config.ndims == 2)
                allhalo::idwt2d<allhalo::CoefficientLayout::Compression>(
                    d_q, d_data, tmp_data, data_dims, levels_xy, repairs, queue);
            else
                allhalo::idwt3d<allhalo::CoefficientLayout::Compression>(
                    d_q, d_data, tmp_data, data_dims, levels_xy, levels_z, use_dyadic, repairs, queue);
            gpu::check(WALTZ_GPU(GetLastError)());
        };
        if (!retry) {
            unsigned char* payload = reinterpret_cast<unsigned char*>(d_comp_data) + BlobSize;
            magc = encode_and_verify(d_q_abs, d_q_sign, datasize, payload, dst_capacity - BlobSize,
                                     d_cnt, verify, stream, timers, t_mag, t_idwt);
        } else {
            // IDWT consumed the coefficients. Regenerate both lists in the new
            // slab, keeping the completed WZP payload in the caller's archive.
            if (record_events) gpu::check(WALTZ_GPU(EventRecord)(compression_overlap.begin, stream));
            verify(stream);
            if (record_events) gpu::check(WALTZ_GPU(EventRecord)(compression_overlap.done, stream));
            gpu::check(WALTZ_GPU(MemcpyAsync)(g_host_outlier_counts, d_cnt, 3 * sizeof(unsigned),
                                              WALTZ_GPU(MemcpyDeviceToHost), stream));
            gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
            if (record_events) {
                float elapsed = 0;
                gpu::check(WALTZ_GPU(EventElapsedTime)(&elapsed, compression_overlap.begin, compression_overlap.done));
                t_idwt += elapsed;
            }
        }
        const uint32_t pwe_count = g_host_outlier_counts[0];
        const uint32_t qout_count = g_host_outlier_counts[1];
        if (g_host_outlier_counts[2])
            throw std::runtime_error("Waltz: nonfinite coefficient or unrepresentable pointwise repair");
        if (record_events) {
            if (build_rank) rank_ms += block_rank_timer.elapsed_ready();
            dwt_ms += timer.elapsed_ready();
        }
        if (pwe_count > pout_cap || qout_count > qout_cap) {
            if (retry || pwe_count > datasize || qout_count > datasize)
                throw std::runtime_error("Waltz: inconsistent outlier counts");
            pwe_reserve = std::max(pwe_reserve, pwe_count);
            qout_reserve = std::max(qout_reserve, qout_count);
            continue;
        }
        WaltzHeader hdr{};
        hdr.flags = WaltzHeader::Magic | uint8_t(use_dyadic) | (std::is_same_v<T, double> ? 4u : 0u);
        hdr.levels_xy = levels_xy;
        hdr.levels_z = levels_z;
        hdr.reorder_bz = uint8_t(reorder_bz);
        hdr.q = quantity;
        hdr.wzp_bytes = magc;
        hdr.num_pwe = pwe_count;
        hdr.num_quant_outliers = qout_count;
        float pack_ms = 0;
        size_t archive_bytes;
        compress_gather(d_comp_data, dst_capacity, datasize, hdr, d_poi, d_poe, d_qoi, d_qov,
                        stream, pack_ms, archive_bytes);
        Waltz_print_compression<T>(bytes,
            {rank_ms, dwt_ms, 0.0, t_mag, t_idwt, double(pack_ms)},
            magc, pwe_count, qout_count, archive_bytes);
        return archive_bytes;
    }
}
} // namespace gpu
} // namespace WALTZ

const char* WALTZ_GPU_API(last_error)(void) {
    return last_error;
}

double WALTZ_GPU_API(value_range)(const void* input, size_t n, waltz_type type, void* stream) {
    return api_call([&] {
        const WALTZ::gpu::Stream queue = static_cast<WALTZ::gpu::Stream>(stream);
        if (type == FP32) return WALTZ::gpu::value_range(static_cast<const float*>(input), n, queue);
        if (type == FP64) return WALTZ::gpu::value_range(static_cast<const double*>(input), n, queue);
        throw std::invalid_argument("Invalid GPU sample type");
    }, -1.0);
}

size_t WALTZ_GPU_API(archive_size_limit)(const WaltzConfig* c) {
    return api_call([&] {
        if (!c) return save_error("Missing GPU configuration");
        c->validateShape();
        return WALTZ::archive_capacity(*c);
    });
}

size_t WALTZ_GPU_API(compressed_buffer_capacity)(const WaltzConfig* c) {
    return api_call([&] {
        if (!c) return save_error("Missing GPU configuration");
        c->validate();
        const size_t limit = WALTZ::archive_capacity(*c);
        return c->errorBoundMode == WALTZ_ABS && c->absErrorBound == 0 ? WALTZ::BlobSize : limit;
    });
}

size_t WALTZ_GPU_API(compress)(const WaltzConfig* c, const void* input, void* archive,
                               size_t capacity, void* stream) {
    return api_call([&] {
        if (!c) return save_error("Missing GPU configuration");
        const WALTZ::gpu::Stream queue = static_cast<WALTZ::gpu::Stream>(stream);
        char* out = static_cast<char*>(archive);
        if (c->type == FP32) return WALTZ::gpu::compress(*c, static_cast<const float*>(input), out, capacity, queue);
        if (c->type == FP64) return WALTZ::gpu::compress(*c, static_cast<const double*>(input), out, capacity, queue);
        return save_error("Invalid sample type");
    });
}

size_t WALTZ_GPU_API(decompress)(const WaltzConfig* c, const void* archive, size_t bytes,
                                 void* output, size_t output_bytes, void* stream) {
    return api_call([&] {
        if (!c) return save_error("Missing GPU configuration");
        if (output_bytes < c->bytes()) return save_error("Output capacity too small");
        const WALTZ::gpu::Stream queue = static_cast<WALTZ::gpu::Stream>(stream);
        const char* in = static_cast<const char*>(archive);
        if (c->type == FP32) return WALTZ::gpu::decompress(*c, in, bytes, static_cast<float*>(output), queue);
        if (c->type == FP64) return WALTZ::gpu::decompress(*c, in, bytes, static_cast<double*>(output), queue);
        return save_error("Invalid sample type");
    });
}
