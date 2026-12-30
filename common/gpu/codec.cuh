#pragma once

#include "api.hpp"
#include "archive.cuh"
#include "transform.cuh"
#include "waltz.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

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
__global__
#if WALTZ_HIP
__launch_bounds__(512)
#endif
void extrema_kernel(const T* input, uint64_t n, T* minimum, T* maximum, int per_thread) {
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
    check(WALTZ_GPU(MemcpyAsync)(minimum, input, sizeof(T), WALTZ_GPU(MemcpyDeviceToDevice), stream));
    check(WALTZ_GPU(MemcpyAsync)(maximum, input, sizeof(T), WALTZ_GPU(MemcpyDeviceToDevice), stream));
    extrema_kernel<T><<<grid, threads, 0, stream>>>(input, n, minimum, maximum, per_thread);
    check(WALTZ_GPU(MemcpyAsync)(extrema, minimum, 2U * sizeof(T), WALTZ_GPU(MemcpyDeviceToHost), stream));
    check(WALTZ_GPU(StreamSynchronize)(stream));
}

} // namespace WALTZ::gpu

namespace WALTZ {

template <class Verify>
static void encode_and_verify(const uint16_t* mag, const uint32_t* signs, uint32_t n,
                              uint8_t* wzp_data, uint8_t* wzp_work, unsigned* device_counts,
                              Verify verify, gpu::Stream stream, gpu::Timer* timers);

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
        check(WALTZ_GPU(MemcpyAsync)(&hdr, archive, sizeof(hdr), WALTZ_GPU(MemcpyDeviceToHost), stream));
        check(WALTZ_GPU(StreamSynchronize)(stream));
    }

    const uint32_t n = uint32_t(config.num);
    const dim3 dims(config.dimx, config.dimy, config.dimz);
    if (constant::tagged(hdr.flags)) {
        if (bytes != BlobSize)
            throw std::runtime_error("Invalid constant archive size");
        const T value = constant::unpack<T>(
            reinterpret_cast<const unsigned char*>(&hdr), dims.x, dims.y, dims.z);
        constant::fill<<<constant::blocks(n), 256, 0, stream>>>(output, n, value);
        gpu::check(WALTZ_GPU(GetLastError)());
        gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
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
#if !WALTZ_HIP
    const uint32_t blocks_x = (dims.x + 15) / 16;
    const uint32_t blocks_y = (dims.y + 15) / 16;
    if (!hdr.num_quant_outliers && hdr.wzp_bytes < (size_t(n) + 7) / 8 && lxy >= 2 &&
        dims.x >= 64 && dims.y >= 16 && (!dyadic || dims.z >= 64) && dims.y <= 8 * 65535 &&
        dims.z <= 65535 && dims.x <= 0x3fffffffu) {
        mask_bytes = size_t(blocks_x) * blocks_y * ((dims.z + block_depth - 1) / block_depth) * sizeof(uint32_t);
    }
#endif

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
        lossless::build_morton_table<true><<<dim3(block_depth, shapes), 256, 0, stream>>>(offsets, block_depth, dims);
        check(WALTZ_GPU(GetLastError)());
        if (Waltz_report_enabled) offset_timer.record_stop(stream);
        storage.has_offsets = true;
    }

    uint32_t* active_blocks = nullptr;
#if !WALTZ_HIP
    if (mask_bytes) {
        active_blocks = reinterpret_cast<uint32_t*>(data + n);
        check(cudaMemsetAsync(active_blocks, 0, mask_bytes, stream));
    }
#endif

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
            coefficients, data, output, dims, lxy, allhalo::Store<T>{output}, stream, active_blocks, block_depth);
    else
        allhalo::idwt3d<allhalo::CoefficientLayout::Decode>(
            coefficients, data, output, dims, lxy, lz, dyadic,
            allhalo::Store<T>{output}, stream, active_blocks, block_depth);
    gpu::check(WALTZ_GPU(GetLastError)());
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
    gpu::check(WALTZ_GPU(StreamSynchronize)(stream));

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
        gpu::check(WALTZ_GPU(MemsetAsync)(invalid, 0, sizeof(unsigned), stream));
        constant::encode<<<constant::blocks(n), 256, 0, stream>>>(
            input, reinterpret_cast<unsigned char*>(archive), n, dims, invalid);
        gpu::check(WALTZ_GPU(GetLastError)());
        unsigned bad = 0;
        gpu::check(WALTZ_GPU(MemcpyAsync)(&bad, invalid, sizeof(bad), WALTZ_GPU(MemcpyDeviceToHost), stream));
        gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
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
    const bool record_events = !WALTZ_HIP || Waltz_report_enabled;
    double rank_ms = 0, dwt_ms = 0, wzp_ms = 0, idwt_ms = 0;

    for (unsigned attempt = 0;; ++attempt) {
        const bool retry = attempt != 0;
        const uint32_t quant_capacity = std::min(n, quant_reserve);
        const uint32_t pwe_capacity = std::min(n, pwe_reserve);
        const size_t quant_span = align_bytes(size_t(quant_capacity) * (sizeof(uint32_t) + sizeof(int32_t)), 256);
        const size_t pwe_span = align_bytes(size_t(pwe_capacity) * (sizeof(uint32_t) + sizeof(T)), 256);
        char* base = storage.reserve(tables + work_bytes + quant_span + pwe_span, dims, block_depth);

        if (!storage.stream)
            check(WALTZ_GPU(StreamCreateWithFlags)(&storage.stream, WALTZ_GPU(StreamNonBlocking)));
        if (!storage.host_counts) {
#if WALTZ_HIP
            check(hipHostMalloc(&storage.host_counts, 4 * sizeof(unsigned)));
#else
            check(cudaMallocHost(&storage.host_counts, 4 * sizeof(unsigned)));
#endif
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
            if (record_events) rank_timer.start(stream);
            lossless::build_morton_table<false><<<dim3(block_depth, shapes), 256, 0, stream>>>(rank, block_depth, dims);
            check(WALTZ_GPU(GetLastError)());
            if (record_events) rank_timer.record_stop(stream);
            storage.has_rank = true;
        }

        check(WALTZ_GPU(MemsetAsync)(device_counts, 0, 4 * sizeof(unsigned), stream));
        check(WALTZ_GPU(MemsetAsync)(mag, 0, mag_bytes, stream));
        check(WALTZ_GPU(MemsetAsync)(signs, 0, sign_bytes, stream));
        check(CDF97::set_quant_params<T>(
            mag, signs, coefficients, rank, dims, block_depth, quantum,
            quant_index, quant_value, device_counts + 1, quant_capacity, stream));

        if (record_events) dwt_timer.start(stream);
        if (config.ndims == 2) {
            const auto dwt = regular ? allhalo::dwt2d<T, true> : allhalo::dwt2d<T, false>;
            dwt(input, data, scratch, dims, hdr.levels_xy, stream);
        } else {
            const auto dwt = regular ? allhalo::dwt3d<T, true> : allhalo::dwt3d<T, false>;
            dwt(input, data, scratch, coefficients, dims, hdr.levels_xy, hdr.levels_z, dyadic, stream);
        }
        check(WALTZ_GPU(GetLastError)());
        if (record_events) dwt_timer.record_stop(stream);

        const native_repairs::Emit<T> repairs{
            input, bound, T(bound), device_counts, pwe_index, pwe_error, pwe_capacity, device_counts + 2};
        const auto verify = [&](Stream verify_stream) {
            if (config.ndims == 2)
                allhalo::idwt2d<allhalo::CoefficientLayout::Compression>(
                    coefficients, data, scratch, dims, hdr.levels_xy, repairs, verify_stream);
            else
                allhalo::idwt3d<allhalo::CoefficientLayout::Compression>(
                    coefficients, data, scratch, dims, hdr.levels_xy, hdr.levels_z, dyadic, repairs, verify_stream);
            check(WALTZ_GPU(GetLastError)());
        };

        if (!retry) {
            auto* wzp_data = reinterpret_cast<uint8_t*>(archive) + BlobSize;
            encode_and_verify(mag, signs, n, wzp_data, work + wzp_at, device_counts, verify, stream, timers);
        } else {
            if (record_events) idwt_timer.start(stream);
            verify(stream);
            if (record_events) idwt_timer.record_stop(stream);
        }

        check(WALTZ_GPU(MemcpyAsync)(host_counts, device_counts, 4 * sizeof(unsigned),
                                     WALTZ_GPU(MemcpyDeviceToHost), stream));
        check(WALTZ_GPU(StreamSynchronize)(stream));
        const uint32_t num_pwe = host_counts[0];
        const uint32_t num_quant_outliers = host_counts[1];
        if (host_counts[2])
            throw std::runtime_error("Waltz: nonfinite coefficient or unrepresentable pointwise repair");
        if (!retry) hdr.wzp_bytes = host_counts[3];
        if (record_events) {
            if (build_rank) rank_ms += rank_timer.elapsed_ready();
            dwt_ms += dwt_timer.elapsed_ready();
            if (!retry) wzp_ms = wzp_timer.elapsed_ready();
            idwt_ms += idwt_timer.elapsed_ready();
        }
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

const char* WALTZ_GPU_API(last_error)(void) {
    return last_error;
}

double WALTZ_GPU_API(value_range)(const void* input, size_t n, waltz_type type, void* stream) {
    return api_call([&] {
        if (type == FP32)
            return WALTZ::gpu::value_range(static_cast<const float*>(input), n, static_cast<WALTZ::gpu::Stream>(stream));
        if (type == FP64)
            return WALTZ::gpu::value_range(static_cast<const double*>(input), n, static_cast<WALTZ::gpu::Stream>(stream));
        throw std::invalid_argument("Invalid GPU sample type");
    }, -1.0);
}

size_t WALTZ_GPU_API(archive_size_limit)(const WaltzConfig* config) {
    return api_call([&] {
        if (!config) throw std::invalid_argument("Missing GPU configuration");
        config->validateShape();
        return WALTZ::archive_capacity(*config);
    });
}

size_t WALTZ_GPU_API(compressed_buffer_capacity)(const WaltzConfig* config) {
    return api_call([&] {
        if (!config) throw std::invalid_argument("Missing GPU configuration");
        config->validate();
        const size_t limit = WALTZ::archive_capacity(*config);
        return config->errorBoundMode == WALTZ_ABS && config->absErrorBound == 0 ? WALTZ::BlobSize : limit;
    });
}

size_t WALTZ_GPU_API(compress)(const WaltzConfig* config, const void* input, void* archive,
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

size_t WALTZ_GPU_API(decompress)(const WaltzConfig* config, const void* archive, size_t bytes,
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
