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

    T* d_minel = reinterpret_cast<T*>(storage.reserve(256));
    T* d_maxel = d_minel + 1;
    check(WALTZ_GPU(MemcpyAsync)(d_minel, d_in, sizeof(T), WALTZ_GPU(MemcpyDeviceToDevice), stream));
    check(WALTZ_GPU(MemcpyAsync)(d_maxel, d_in, sizeof(T), WALTZ_GPU(MemcpyDeviceToDevice), stream));
    extrema_kernel<T>
        <<<grid, nworker, 0, stream>>>(d_in, len, d_minel, d_maxel, R);
    check(WALTZ_GPU(MemcpyAsync)(result, d_minel, 2U * sizeof(T), WALTZ_GPU(MemcpyDeviceToHost), stream));
    check(WALTZ_GPU(StreamSynchronize)(stream));
}

} // namespace WALTZ::gpu

namespace WALTZ {

// Each backend chooses which stream runs WZP and which runs verification.
template<class Verify>
static void encode_and_verify(const uint16_t* mag, const uint32_t* signs, uint32_t n,
                              uint8_t* archive, uint8_t* work, unsigned* counters,
                              Verify verify, gpu::Stream stream, gpu::Timer* timers);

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
        check(WALTZ_GPU(MemcpyAsync)(&hdr, d_comp_data, sizeof(hdr), WALTZ_GPU(MemcpyDeviceToHost), stream));
        check(WALTZ_GPU(StreamSynchronize)(stream));
    }
    const uint32_t n = config.num;
    dim3 dims(config.dimx, config.dimy, config.dimz);
    if (constant::tagged(hdr.flags)) {
        if (bytes != BlobSize) return save_error("Invalid constant archive size");
        const T value = constant::unpack<T>(reinterpret_cast<const unsigned char*>(&hdr),
                                              dims.x, dims.y, dims.z);
        constant::fill<<<constant::blocks(n), 256, 0, stream>>>(d_decomp_data, n, value);
        gpu::check(WALTZ_GPU(GetLastError)());
        gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
        return size_t(n) * sizeof(T);
    }
    if (!hdr.valid() || hdr.fp64() != std::is_same_v<T, double> || !(T(hdr.q) > 0) ||
        !std::isfinite(T(hdr.q)) || hdr.num_pwe > n || hdr.num_quant_outliers > n)
        return save_error("Invalid GPU archive header");
    const size_t groups = (n + 131071u) / 131072u;
    if (uintptr_t(d_comp_data) % 8 || hdr.wzp_bytes < groups * sizeof(uint32_t) ||
        hdr.wzp_bytes > lossless::wzp_maxsize(n))
        throw std::runtime_error("Invalid GPU archive alignment or magnitude size");
    const uint8_t lxy = wavelet_levels(std::min(config.dimx, config.dimy));
    const uint8_t lz = wavelet_levels(config.dimz);
    const bool dyadic = lxy == lz;
    const uint32_t bz = morton_depth(config, dyadic, lz);
    if (hdr.levels_xy != lxy || hdr.levels_z != lz ||
        hdr.dyadic() != dyadic || hdr.reorder_bz != bz)
        throw std::runtime_error("Waltz: archive metadata does not match the shape");
    const uint8_t *d_wzp_data, *d_pwe_index, *d_pwe_error, *d_quant_index, *d_quant_value;
    decompress_scatter(d_comp_data, bytes, hdr, d_wzp_data, d_pwe_index, d_pwe_error,
                       d_quant_index, d_quant_value);

    // The rank table precedes the offset table at the end of the allocation.
    const bool full = dims.x % 16 == 0 && dims.y % 16 == 0 && dims.z % bz == 0;
    const unsigned shapes = full ? 1 : 8;
    const size_t entries = size_t(shapes) * 16 * 16 * bz;
    const bool needs_offsets = !(full && (bz == 2 || (std::is_same_v<T, float> && bz == 16)));
    const size_t tables = 256 + entries * (sizeof(uint16_t) + sizeof(uint32_t));
    const size_t field_bytes = size_t(n) * sizeof(T);
    size_t mask_bytes = 0;
#if !WALTZ_HIP
    // Quantization exceptions can put a nonzero outside the WZP activity map.
    const unsigned bx = (dims.x + 15) / 16, by = (dims.y + 15) / 16;
    if (!hdr.num_quant_outliers && hdr.wzp_bytes < (size_t(n) + 7) / 8 && lxy >= 2 &&
        dims.x >= 64 && dims.y >= 16 && (!dyadic || dims.z >= 64) && dims.y <= 8 * 65535 &&
        dims.z <= 65535 && dims.x <= 0x3fffffffu)
        mask_bytes = size_t(bx) * by * ((dims.z + bz - 1) / bz) * sizeof(unsigned);
#endif
    char* base = storage.reserve(tables + 2 * field_bytes + mask_bytes, dims, bz);
    T* data = reinterpret_cast<T*>(base);
    T* scratch = data + n;
    uint32_t* offsets = needs_offsets
        ? reinterpret_cast<uint32_t*>(base + storage.capacity - entries * sizeof(uint32_t)) : nullptr;
    Timer& offset_timer = storage.timers[0];
    Timer& wzp_timer = storage.timers[1];
    Timer& quant_timer = storage.timers[2];
    Timer& idwt_timer = storage.timers[3];
    Timer& pwe_timer = storage.timers[4];

    const bool build_offsets = needs_offsets && !storage.has_offsets;
    if (build_offsets) {
        if (Waltz_report_enabled) offset_timer.start(stream);
        lossless::build_morton_table<true><<<dim3(bz, shapes), 256, 0, stream>>>(offsets, bz, dims);
        check(WALTZ_GPU(GetLastError)());
        if (Waltz_report_enabled) offset_timer.record_stop(stream);
        storage.has_offsets = true;
    }
#if !WALTZ_HIP
    unsigned* active = mask_bytes ? reinterpret_cast<unsigned*>(scratch + n) : nullptr;
    if (active) check(cudaMemsetAsync(active, 0, mask_bytes, stream));
    sparse::ScopedMap map({active, dims.x, dims.y, bx, by, bz});
#endif
    // WZP fuses sign expansion, inverse Morton and dequantization.
    T* low = dyadic && lxy > 1 ? scratch : nullptr;
    if (Waltz_report_enabled) wzp_timer.start(stream);
    lossless::wzp_decode(d_wzp_data, n, data, offsets, T(hdr.q), dims, bz, low, stream);
    if (Waltz_report_enabled) wzp_timer.record_stop(stream);
    if (hdr.num_quant_outliers) {
        if (Waltz_report_enabled) quant_timer.start(stream); // Only quantization-outlier patches remain separate.
        const unsigned blocks = (hdr.num_quant_outliers + 255) / 256;
        const uint32_t* indices = reinterpret_cast<const uint32_t*>(d_quant_index);
        const int32_t* values = reinterpret_cast<const int32_t*>(d_quant_value);
        if (low)
            apply_q_outliers<T, true><<<blocks, 256, 0, stream>>>(data, indices, values,
                hdr.num_quant_outliers, hdr.q, low, dims);
        else
            apply_q_outliers<T><<<blocks, 256, 0, stream>>>(data, indices, values, hdr.num_quant_outliers, hdr.q);
        if (Waltz_report_enabled) quant_timer.record_stop(stream);
    }
    if (Waltz_report_enabled) idwt_timer.start(stream);
    if (config.ndims == 2)
        allhalo::idwt2d<allhalo::CoefficientLayout::Decode>(
            data, scratch, d_decomp_data, dims, lxy, allhalo::Store<T>{d_decomp_data}, stream);
    else
        allhalo::idwt3d<allhalo::CoefficientLayout::Decode>(
            data, scratch, d_decomp_data, dims, lxy, lz, dyadic,
            allhalo::Store<T>{d_decomp_data}, stream);
    gpu::check(WALTZ_GPU(GetLastError)());
    if (Waltz_report_enabled) idwt_timer.record_stop(stream);
    if (Waltz_report_enabled) pwe_timer.start(stream);
    if (hdr.num_pwe) {
        if (hdr.packed()) {
            packed_pwe::apply<T><<<packed_pwe::groups(hdr.num_pwe), 128, 0, stream>>>(
                d_decomp_data, d_pwe_error, hdr.num_pwe, hdr.pwe_bytes, n);
        } else {
            native_repairs::apply<T><<<(hdr.num_pwe + 255) / 256, 256, 0, stream>>>(d_decomp_data,
                reinterpret_cast<const uint32_t*>(d_pwe_index),
                reinterpret_cast<const T*>(d_pwe_error), hdr.num_pwe);
        }
    }
    if (Waltz_report_enabled) pwe_timer.record_stop(stream);
    gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
    // The final stream sync also makes the optional stage events ready.
    if (Waltz_report_enabled) {
        Waltz_print_decompression(field_bytes, bytes,
            {build_offsets ? offset_timer.elapsed_ready() : 0.0,
             wzp_timer.elapsed_ready(), hdr.num_quant_outliers ? quant_timer.elapsed_ready() : 0.0,
             idwt_timer.elapsed_ready(), pwe_timer.elapsed_ready()});
    }
    return field_bytes;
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

    double bound = config.absErrorBound;
    if (config.errorBoundMode == WALTZ_REL) {
        if (!(config.relErrorBound > 0)) return save_error("REL bound must be positive");
        const double range = value_range(d_ori_data, config.num, stream);
        bound = config.relErrorBound * range;
        if (!std::isfinite(bound) || (range != 0 && bound == 0))
            return save_error("REL bound is outside the absolute error range");
    }
    dim3 dims(config.dimx, config.dimy, config.dimz);
    const uint32_t n = config.num;
    const double quantum = 1.5 * bound;
    const uintptr_t src_address = reinterpret_cast<uintptr_t>(d_ori_data);
    const uintptr_t dst_address = reinterpret_cast<uintptr_t>(d_comp_data);
    if (bound != 0 && (dst_address & 7U))
        throw std::invalid_argument("Waltz: archive must be 8-byte aligned");
    // WZP writes directly to the caller. The side sections are checked once
    // their actual lengths are known, so smaller existing buffers still work.
    const size_t dst_capacity = bound == 0 ? constant::size : std::min(capacity, limit);
    const size_t required = bound == 0 ? constant::size : BlobSize + lossless::wzp_maxsize(n);
    if (capacity < required) throw std::invalid_argument("GPU archive capacity too small");
    if (src_address <= dst_address ? dst_address - src_address < config.num * sizeof(T)
                                   : src_address - dst_address < dst_capacity)
        throw std::invalid_argument("Waltz: input and output buffers overlap");
    if (bound == 0) {
        static_assert(BlobSize == constant::size);
        unsigned* invalid = reinterpret_cast<unsigned*>(storage.reserve(256));
        gpu::check(WALTZ_GPU(MemsetAsync)(invalid, 0, sizeof(unsigned), stream));
        constant::encode<<<constant::blocks(n), 256, 0, stream>>>(
            d_ori_data, reinterpret_cast<unsigned char*>(d_comp_data), n, dims, invalid);
        gpu::check(WALTZ_GPU(GetLastError)());
        unsigned bad;
        gpu::check(WALTZ_GPU(MemcpyAsync)(&bad, invalid, sizeof(bad), WALTZ_GPU(MemcpyDeviceToHost), stream));
        gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
        if (bad) throw std::invalid_argument("Waltz: zero bound requires a finite constant field");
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
    const uint32_t bz = morton_depth(config, dyadic, hdr.levels_z);
    hdr.reorder_bz = uint8_t(bz);
    const unsigned shapes = (dims.x % 16 || dims.y % 16 || dims.z % bz) ? 8 : 1;
    const bool regular = shapes == 1 && (bz & (bz - 1)) == 0;
    const size_t entries = size_t(shapes) * 16 * 16 * bz;
    const size_t tables = 256 + entries * (sizeof(uint16_t) + sizeof(uint32_t));
    const size_t field_bytes = size_t(n) * sizeof(T);
    const size_t field_span = align_bytes(field_bytes, 256);
    const size_t mag_bytes = size_t(n) * sizeof(uint16_t);
    const size_t sign_bytes = ((size_t(n) + 8191) / 8192) * 1024;
    // WZP runs concurrently with IDWT, so their working areas must not overlap.
    const size_t wzp_at = 3 * field_span + align_bytes(mag_bytes, 256) + sign_bytes;
    const size_t work_bytes = wzp_at + align_bytes(lossless::wzp_work_bytes(n), 256);
    if (lossless::wzp_maxsize(n) > UINT32_MAX)
        throw std::invalid_argument("WZP section exceeds 32-bit size");

    // Initial reservations only. Both emitters count every record, including
    // those past their write limit. Cache growth for repeated calls.
    static thread_local uint32_t qout_reserve = 1u << 20;
    static thread_local uint32_t pwe_reserve = 1u << 22;
    const bool record_events = !WALTZ_HIP || Waltz_report_enabled;
    double rank_ms = 0, dwt_ms = 0, wzp_ms = 0, idwt_ms = 0;
    for (unsigned attempt = 0; ; ++attempt) {
        const bool retry = attempt != 0;
        const uint32_t quant_cap = std::min(n, qout_reserve);
        const uint32_t pwe_cap = std::min(n, pwe_reserve);
        const size_t quant_span = align_bytes(size_t(quant_cap) * (sizeof(uint32_t) + sizeof(int32_t)), 256);
        const size_t pwe_span = align_bytes(size_t(pwe_cap) * (sizeof(uint32_t) + sizeof(T)), 256);
        char* base = storage.reserve(tables + work_bytes + quant_span + pwe_span, dims, bz);
        if (!storage.stream)
            check(WALTZ_GPU(StreamCreateWithFlags)(&storage.stream, WALTZ_GPU(StreamNonBlocking)));
        if (!storage.counts) {
#if WALTZ_HIP
            check(hipHostMalloc(&storage.counts, 4 * sizeof(unsigned)));
#else
            check(cudaMallocHost(&storage.counts, 4 * sizeof(unsigned)));
#endif
        }
        unsigned* counts = storage.counts;
        char* metadata = base + storage.capacity - tables;
        unsigned* counters = reinterpret_cast<unsigned*>(metadata);
        uint16_t* rank = reinterpret_cast<uint16_t*>(metadata + 256);
        uint8_t* work = reinterpret_cast<uint8_t*>(base);
        T* data = reinterpret_cast<T*>(work);
        T* scratch = reinterpret_cast<T*>(work + field_span);
        T* coefficients = reinterpret_cast<T*>(work + 2 * field_span);
        uint16_t* mag = reinterpret_cast<uint16_t*>(work + 3 * field_span);
        uint32_t* signs = reinterpret_cast<uint32_t*>(work + wzp_at - sign_bytes);
        uint32_t* qidx = reinterpret_cast<uint32_t*>(work + work_bytes);
        int32_t* qval = reinterpret_cast<int32_t*>(qidx + quant_cap);
        T* errors = reinterpret_cast<T*>(work + work_bytes + quant_span);
        uint32_t* pidx = reinterpret_cast<uint32_t*>(errors + pwe_cap);

        Timer* timers = storage.timers;
        Timer& rank_timer = timers[0];
        Timer& dwt_timer = timers[1];
        Timer& wzp_timer = timers[2];
        Timer& idwt_timer = timers[3];
        const bool build_rank = !storage.has_rank;
        if (build_rank) {
            if (record_events) rank_timer.start(stream);
            lossless::build_morton_table<false><<<dim3(bz, shapes), 256, 0, stream>>>(rank, bz, dims);
            check(WALTZ_GPU(GetLastError)());
            if (record_events) rank_timer.record_stop(stream);
            storage.has_rank = true;
        }

        // Counts are PWE, quantization outliers, invalid values and encoded WZP bytes.
        check(WALTZ_GPU(MemsetAsync)(counters, 0, 4 * sizeof(unsigned), stream));
        check(WALTZ_GPU(MemsetAsync)(mag, 0, mag_bytes, stream));
        check(WALTZ_GPU(MemsetAsync)(signs, 0, sign_bytes, stream));
        check(CDF97::set_quant_params<T>(mag, signs, coefficients, rank, dims, bz, quantum,
                                         qidx, qval, counters + 1, quant_cap, stream));
        if (record_events) dwt_timer.start(stream);
        if (config.ndims == 2) {
            const auto dwt = regular ? allhalo::dwt2d<T, true> : allhalo::dwt2d<T, false>;
            dwt(d_ori_data, data, scratch, dims, hdr.levels_xy, stream);
        } else {
            const auto dwt = regular ? allhalo::dwt3d<T, true> : allhalo::dwt3d<T, false>;
            dwt(d_ori_data, data, scratch, coefficients, dims, hdr.levels_xy, hdr.levels_z, dyadic, stream);
        }
        check(WALTZ_GPU(GetLastError)());
        if (record_events) dwt_timer.record_stop(stream);

        const native_repairs::Emit<T> repairs{
            d_ori_data, bound, T(bound), counters, pidx, errors, pwe_cap, counters + 2};
        const auto verify = [&](Stream queue) {
            if (config.ndims == 2)
                allhalo::idwt2d<allhalo::CoefficientLayout::Compression>(
                    coefficients, data, scratch, dims, hdr.levels_xy, repairs, queue);
            else
                allhalo::idwt3d<allhalo::CoefficientLayout::Compression>(
                    coefficients, data, scratch, dims, hdr.levels_xy, hdr.levels_z, dyadic, repairs, queue);
            check(WALTZ_GPU(GetLastError)());
        };
        if (!retry) {
            uint8_t* archive = reinterpret_cast<uint8_t*>(d_comp_data) + BlobSize;
            encode_and_verify(mag, signs, n, archive, work + wzp_at, counters, verify, stream, timers);
        } else {
            // Keep the WZP payload in the caller's archive. Only the two lists need to grow.
            if (record_events) idwt_timer.start(stream);
            verify(stream);
            if (record_events) idwt_timer.record_stop(stream);
        }
        check(WALTZ_GPU(MemcpyAsync)(counts, counters, 4 * sizeof(unsigned), WALTZ_GPU(MemcpyDeviceToHost), stream));
        check(WALTZ_GPU(StreamSynchronize)(stream));
        const uint32_t pwe_count = counts[0], qout_count = counts[1];
        if (counts[2]) throw std::runtime_error("Waltz: nonfinite coefficient or unrepresentable pointwise repair");
        if (!retry) hdr.wzp_bytes = counts[3];
        if (record_events) {
            if (build_rank) rank_ms += rank_timer.elapsed_ready();
            dwt_ms += dwt_timer.elapsed_ready();
            if (!retry) wzp_ms = wzp_timer.elapsed_ready();
            idwt_ms += idwt_timer.elapsed_ready();
        }
        if (pwe_count > pwe_cap || qout_count > quant_cap) {
            if (retry || pwe_count > n || qout_count > n)
                throw std::runtime_error("Waltz: inconsistent outlier counts");
            pwe_reserve = std::max(pwe_reserve, pwe_count);
            qout_reserve = std::max(qout_reserve, qout_count);
            continue;
        }
        hdr.num_pwe = pwe_count;
        hdr.num_quant_outliers = qout_count;
        float pack_ms = 0;
        size_t archive_bytes;
        compress_gather(d_comp_data, dst_capacity, n, hdr, pidx, errors, qidx, qval,
                        work, work_bytes, stream, pack_ms, archive_bytes);
        Waltz_print_compression<T>(field_bytes, {rank_ms, dwt_ms, 0.0, wzp_ms, idwt_ms, double(pack_ms)},
                                    hdr.wzp_bytes, pwe_count, qout_count, archive_bytes);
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
