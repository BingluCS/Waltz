#include "codec.hpp"
#include "api.hpp"
#include "waltz.h"
#include "format/Layout.hpp"
#include "format/Archive.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace waltz_cpu_detail;
using namespace WALTZ;

[[noreturn]] void fail(const char* message) {
    throw std::runtime_error(message);
}

size_t archive_capacity(const WaltzConfig& config) {
    if (config.bytes() > UINT32_MAX) fail("volume exceeds section limits");
    return archive_size_limit(uint32_t(config.num), config.type);
}

void check_buffers(const WaltzConfig& config, const void* field, const void* archive, size_t bytes) {
    if (!field || !archive) fail("missing field or archive buffer");
    if (!config.num || config.num > UINT32_MAX / unsigned(config.type)) fail("invalid field size");
    const uint64_t stridez = uint64_t(config.dimx) * config.dimy;
    if (stridez > config.num || stridez * config.dimz != config.num) fail("field size disagrees with dimensions");
    const size_t field_bytes = config.bytes();
    const uintptr_t field_addr = reinterpret_cast<uintptr_t>(field);
    const uintptr_t archive_addr = reinterpret_cast<uintptr_t>(archive);
    if (field_bytes > UINTPTR_MAX - field_addr || bytes > UINTPTR_MAX - archive_addr) fail("pointer range overflow");
    if (field_addr < archive_addr + bytes && archive_addr < field_addr + field_bytes)
        fail("input and output must not overlap");
}

#ifdef __AVX2__
template <class T>
using scanvec = std::conditional_t<std::is_same_v<T, float>, __m256, __m256d>;
#endif

template <class T>
bool all_equal(const T* input, size_t n, T value) {
    size_t i = 0;
#ifdef __AVX2__
    constexpr size_t simd_width = sizeof(scanvec<T>) / sizeof(T);
    for (; i + simd_width <= n; i += simd_width) {
        scanvec<T> vec;
        std::memcpy(&vec, input + i, sizeof(vec));
        if (_mm256_movemask_epi8(reinterpret_cast<__m256i>(vec != value))) return false;
    }
#endif
    for (; i < n; ++i)
        if (input[i] != value) return false;
    return true;
}

template <class T>
bool scan_extrema(const T* input, size_t n, T& lo, T& hi) {
    lo = hi = input[0];
    size_t i = 0;
#ifdef __AVX2__
    constexpr size_t simd_width = sizeof(scanvec<T>) / sizeof(T);
    // Scan independent contiguous spans to overlap loads and min/max reductions.
    constexpr size_t spans = 3;
    const size_t length = n / (spans * simd_width) * simd_width;
    if (length) {
        scanvec<T> minima[spans], maxima[spans];
        for (size_t part = 0; part < spans; ++part) {
            if constexpr (std::is_same_v<T, float>)
                minima[part] = maxima[part] = _mm256_set1_ps(lo);
            else
                minima[part] = maxima[part] = _mm256_set1_pd(lo);
        }
        __m256i has_nan = _mm256_setzero_si256();
        for (size_t offset = 0; offset < length; offset += simd_width) {
            for (size_t part = 0; part < spans; ++part) {
                scanvec<T> values;
                std::memcpy(&values, input + part * length + offset, sizeof(values));
                has_nan = _mm256_or_si256(has_nan, reinterpret_cast<__m256i>(values != values));
                minima[part] = minima[part] < values ? minima[part] : values;
                maxima[part] = maxima[part] > values ? maxima[part] : values;
            }
        }
        if (!_mm256_testz_si256(has_nan, has_nan)) return false;
        for (size_t part = 0; part < spans; ++part) {
            for (size_t lane = 0; lane < simd_width; ++lane) {
                lo = std::min(lo, minima[part][lane]);
                hi = std::max(hi, maxima[part][lane]);
            }
        }
        i = spans * length;
    }
#endif
    for (; i < n; ++i) {
        const T sample = input[i];
        if (!std::isfinite(sample)) return false;
        lo = std::min(lo, sample);
        hi = std::max(hi, sample);
    }
    if (!std::isfinite(lo) || !std::isfinite(hi))
        return false;
    return true;
}

template <class T>
double value_range(const T* input, size_t n) {
    if (!input || uintptr_t(input) % alignof(T) || !n || n > SIZE_MAX / sizeof(T))
        throw std::invalid_argument("Expected a nonempty CPU array");
    T lo = input[0], hi = input[0];
    const int threads = std::min<size_t>(omp_get_max_threads(), 1 + (n - 1) / 65536);
    int invalid = 0;
    if (threads == 1) {
        invalid = !scan_extrema(input, n, lo, hi);
    } else {
        const size_t span = (n - 1) / threads + 1;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(min : lo) reduction(max : hi) reduction(| : invalid)
        for (int part = 0; part < threads; ++part) {
            const size_t offset = size_t(part) * span;
            T lower, upper;
            if (!scan_extrema(input + offset, std::min(span, n - offset), lower, upper)) {
                invalid = 1;
            } else {
                lo = std::min(lo, lower);
                hi = std::max(hi, upper);
            }
        }
    }
    if (invalid) throw std::invalid_argument("Non-finite input");
    const double range = double(hi) - double(lo);
    if (!std::isfinite(range))
        throw std::range_error("Field range exceeds double");
    return range == 0 ? 0.0 : range;
}

void build_morton_ranks(uint16_t* rank, const WaltzConfig& config, uint32_t block_depth) {
    for (unsigned shape_id = 0; shape_id < 8; ++shape_id) {
        const uint32_t nx = (shape_id & 1) ? config.dimx % 16 : 16;
        const uint32_t ny = (shape_id & 2) ? config.dimy % 16 : 16;
        const uint32_t nz = (shape_id & 4) ? config.dimz % block_depth : block_depth;
        for (uint32_t z = 0; z < nz; ++z)
            for (uint32_t y = 0; y < ny; ++y)
                for (uint32_t x = 0; x < nx; ++x)
                    rank[shape_id * 8192 + (z * ny + y) * nx + x] = morton_rank(x, y, z, nx, ny, nz);
    }
}

thread_local AlignedBuffer storage;
thread_local uint32_t rank_x = 0, rank_y = 0, rank_z = 0, rank_block_depth = 0;

template <class T>
void allocate(const WaltzConfig& config, const WaltzHeader& hdr, T*& transform_scratch, size_t& thread_stride,
              T*& data, T*& scratch, T*& pwe_error, uint16_t*& mag,
              uint32_t*& signs, uint32_t*& quant_index, uint32_t*& quant_value, uint32_t*& pwe_index,
              uint8_t*& outlier_flags, uint16_t*& rank, uint8_t*& active_blocks, bool decoding = false) {
    const uint32_t block_depth = hdr.reorder_bz;
    const uint64_t n = config.num;
    const uint64_t data_span = align_bytes(n * sizeof(T), 64);
    const uint64_t mag_span = align_bytes(n * sizeof(uint16_t), 64);
    const uint64_t sign_span = align_bytes((n + 31) / 32 * sizeof(uint32_t), 64);
    const uint64_t index_span = align_bytes(n * sizeof(uint32_t), 64);
    constexpr size_t rank_bytes = 8 * 8192 * sizeof(uint16_t);

    const uint64_t blocks_x = (uint64_t(config.dimx) + 15) / 16;
    const uint64_t blocks_y = (uint64_t(config.dimy) + 15) / 16;
    const uint64_t blocks_z = (uint64_t(config.dimz) + block_depth - 1) / block_depth;
    const uint64_t outlier_flag_span = align_bytes(n, 64);
    const uint64_t block_flag_span = align_bytes(blocks_x * blocks_y * blocks_z, 64);

    const uint64_t transform_bytes = transform_work_bytes<T>(config, hdr.dyadic(), thread_stride);
    const uint64_t shared_span = std::max(2 * data_span, align_bytes(wzp_work_bytes(n), 64));
    // During decode, Morton storage is dead before IDWT needs its low bands.
    const uint64_t repair_count = decoding ? hdr.num_pwe : n;
    const uint64_t error_span = align_bytes(repair_count * sizeof(T), 64);
    const uint64_t repair_span = align_bytes(repair_count * sizeof(uint32_t), 64);
    const uint64_t morton_span = decoding ? std::max(data_span, mag_span + sign_span)
                                          : mag_span + sign_span + 2 * index_span;
    const uint64_t total = rank_bytes + shared_span + error_span + morton_span + repair_span +
                           (decoding ? 0 : outlier_flag_span) + block_flag_span + transform_bytes;
    if (total > SIZE_MAX) fail("workspace exceeds address space");
    if (total > storage.capacity) rank_block_depth = 0;

    uint8_t* ptr = storage.get<uint8_t>(total);
    rank = reinterpret_cast<uint16_t*>(ptr);
    if (rank_block_depth != block_depth || rank_x != config.dimx || rank_y != config.dimy || rank_z != config.dimz) {
        build_morton_ranks(rank, config, block_depth);
        rank_x = config.dimx;
        rank_y = config.dimy;
        rank_z = config.dimz;
        rank_block_depth = block_depth;
    }
    ptr += rank_bytes;
    data = reinterpret_cast<T*>(ptr);
    scratch = reinterpret_cast<T*>(ptr + data_span);
    ptr += shared_span;
    pwe_error = reinterpret_cast<T*>(ptr);
    ptr += error_span;
    mag = reinterpret_cast<uint16_t*>(ptr);
    signs = reinterpret_cast<uint32_t*>(ptr + mag_span);
    quant_index = reinterpret_cast<uint32_t*>(decoding ? ptr : ptr + mag_span + sign_span);
    quant_value = decoding ? nullptr : reinterpret_cast<uint32_t*>(ptr + mag_span + sign_span + index_span);
    ptr += morton_span;
    pwe_index = reinterpret_cast<uint32_t*>(ptr);
    ptr += repair_span;
    // Index checks finish before the first use of synthesis scratch.
    outlier_flags = decoding ? reinterpret_cast<uint8_t*>(scratch) : ptr;
    active_blocks = decoding ? ptr : ptr + outlier_flag_span;
    transform_scratch = reinterpret_cast<T*>(active_blocks + block_flag_span);
}

void sort_pairs(uint32_t* quant_index, uint32_t* quant_value, uint32_t count) {
    auto sift = [&](uint32_t root, uint32_t end) {
        while (root < end / 2) {
            uint32_t child = root * 2 + 1;
            if (child + 1 < end && quant_index[child] < quant_index[child + 1]) ++child;
            if (quant_index[root] >= quant_index[child]) break;
            std::swap(quant_index[root], quant_index[child]);
            std::swap(quant_value[root], quant_value[child]);
            root = child;
        }
    };
    for (uint32_t i = count / 2; i > 0; --i) sift(i - 1, count);
    for (uint32_t end = count; end > 1; --end) {
        std::swap(quant_index[0], quant_index[end - 1]);
        std::swap(quant_value[0], quant_value[end - 1]);
        sift(0, end - 1);
    }
}

template <class T>
void order_quant_outliers(uint32_t* quant_index, uint32_t* quant_value, uint32_t n, uint32_t num_quant_outliers,
                          uint8_t* outlier_flags, T* scratch) {
    if (num_quant_outliers <= n / 64) {
        sort_pairs(quant_index, quant_value, num_quant_outliers);
    } else {
        std::memset(outlier_flags, 0, n);
        auto* scratch_bytes = reinterpret_cast<uint8_t*>(scratch);
        for (uint32_t i = 0; i < num_quant_outliers; ++i) {
            outlier_flags[quant_index[i]] = 1;
            std::memcpy(scratch_bytes + size_t(quant_index[i]) * 4, quant_value + i, 4);
        }
        uint32_t out_pos = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (outlier_flags[i]) {
                quant_index[out_pos] = i;
                std::memcpy(quant_value + out_pos, scratch_bytes + size_t(i) * 4, 4);
                ++out_pos;
            }
        }
    }
}

template <class T>
void compress_gather(uint8_t* archive, size_t capacity, WaltzHeader hdr, const uint32_t* pwe_index, const T* pwe_error,
                     const uint32_t* quant_index, const uint32_t* quant_value, size_t& archive_bytes) {
    const uint64_t index_bytes = uint64_t(hdr.num_pwe) * sizeof(uint32_t);
    const uint64_t index_span = align_bytes(index_bytes, sizeof(T));
    const uint64_t error_bytes = uint64_t(hdr.num_pwe) * sizeof(T);
    const uint64_t native_bytes = index_span + error_bytes;
    const uint64_t quant_bytes = uint64_t(hdr.num_quant_outliers) * sizeof(uint32_t);
    const uint64_t pwe_offset = BlobSize + align_bytes(hdr.wzp_bytes);
    const uint64_t fixed_bytes = pwe_offset + 2 * quant_bytes;
    if (fixed_bytes > capacity) fail("archive capacity too small");

    uint8_t* pwe_section = archive + pwe_offset;
    size_t packed_bytes = 0;
    if (native_bytes > 24) {
        const uint64_t available = (capacity - fixed_bytes) & ~uint64_t(7);
        const size_t budget = std::min<uint64_t>({native_bytes - 8, available, UINT32_MAX});
        packed_bytes = pack_pwe(pwe_index, pwe_error, hdr.num_pwe, pwe_section, budget);
    }
    const bool packed = packed_bytes != 0;
    const uint64_t pwe_span = packed ? align_bytes(packed_bytes) : native_bytes;
    if (pwe_span > capacity - fixed_bytes) fail("archive capacity too small");
    if (!packed && error_bytes > UINT32_MAX) fail("PWE section exceeds 32-bit archive size");

    if (packed) hdr.flags |= 2u;
    hdr.pwe_bytes = uint32_t(packed ? packed_bytes : error_bytes);
    std::memcpy(archive, &hdr, sizeof(hdr));
    std::fill(archive + BlobSize + hdr.wzp_bytes, pwe_section, uint8_t(0));

    if (packed) {
        std::fill(pwe_section + packed_bytes, pwe_section + pwe_span, uint8_t(0));
    } else {
        std::memcpy(pwe_section, pwe_index, index_bytes);
        std::fill(pwe_section + index_bytes, pwe_section + index_span, uint8_t(0));
        std::memcpy(pwe_section + index_span, pwe_error, error_bytes);
    }
    uint8_t* quant_section = pwe_section + pwe_span;
    std::memcpy(quant_section, quant_index, quant_bytes);
    std::memcpy(quant_section + quant_bytes, quant_value, quant_bytes);
    archive_bytes = fixed_bytes + pwe_span;
}

template <class T>
size_t compress(const WaltzConfig& config, const T* input, uint8_t* archive, size_t capacity) {
    const uint32_t n = uint32_t(config.num);
    const uint64_t stridez = uint64_t(config.dimx) * config.dimy;
    if (stridez > n || stridez * config.dimz != config.num) fail("field size disagrees with dimensions");
    if (capacity < BlobSize) fail("archive capacity too small");
    const bool relative = config.errorBoundMode == WALTZ_REL;
    if (!relative && config.errorBoundMode != WALTZ_ABS) fail("invalid error bound mode");

    double bound = config.absErrorBound;
    if (relative) {
        if (!(config.relErrorBound > 0)) fail("REL bound must be positive");
        const double range = value_range(input, n);
        bound = config.relErrorBound * range;
        if (!std::isfinite(bound) || (range != 0 && bound == 0))
            fail("REL bound is outside the absolute error range");
    }
    if (bound == 0) {
        const T first = input[0];
        if (!relative && (!std::isfinite(first) || !all_equal(input, n, first)))
            fail("zero bound requires a finite constant field");
        static_assert(BlobSize == constant::size);
        constant::pack(archive, first, config.dimx, config.dimy, config.dimz);
        return BlobSize;
    }

    WaltzHeader hdr{};
    hdr.levels_xy = wavelet_levels(std::min(config.dimx, config.dimy));
    hdr.levels_z = wavelet_levels(config.dimz);
    const bool dyadic = hdr.levels_xy == hdr.levels_z;
    hdr.flags = WaltzHeader::Magic | uint8_t(dyadic) | (std::is_same_v<T, double> ? 4u : 0u);
    hdr.reorder_bz = uint8_t(morton_depth(config, dyadic, hdr.levels_z));

    T *transform_scratch, *data, *scratch, *pwe_error;
    size_t thread_stride;
    uint16_t *mag, *rank;
    uint32_t *signs, *quant_index, *quant_value, *pwe_index;
    uint8_t *outlier_flags, *active_blocks;
    allocate(config, hdr, transform_scratch, thread_stride, data, scratch, pwe_error, mag, signs,
             quant_index, quant_value, pwe_index, outlier_flags, rank, active_blocks);

    hdr.q = 1.5 * bound;
    const T q = T(hdr.q);
    const T inv_q = T(1.0 / hdr.q);
    if (!(q > T(0)) || !std::isfinite(q) || !std::isfinite(inv_q))
        fail("quantum not representable in native type");

    // Before PWE collection, pwe_error holds low bands and SIMD quantization uses pwe_index for strip counts.
    if (config.ndims == 2)
        dwt2d(input, data, pwe_error, config, hdr.levels_xy, transform_scratch, thread_stride);
    else
        dwt3d(input, data, scratch, pwe_error, config, hdr.levels_xy, hdr.levels_z, dyadic,
              transform_scratch, thread_stride);

    uint8_t* wire = nullptr;
    size_t wire_bytes = 0;
#ifdef __AVX2__
    if (omp_get_max_threads() == 1 && capacity - BlobSize >= wzp_max_bytes(n))
        wire = archive + BlobSize;
#endif
    hdr.num_quant_outliers = quantize_morton(data, scratch, config, hdr.reorder_bz, q, inv_q,
                                             rank, mag, signs, quant_index, quant_value, pwe_index, active_blocks, wire, &wire_bytes);
    const T* reference = hdr.levels_xy ? input : nullptr;
    auto* counts = reinterpret_cast<uint32_t*>(outlier_flags);
    const T* reconstructed = config.ndims == 2
        ? idwt2d<T>(data, scratch, pwe_error, active_blocks, config, hdr.levels_xy, transform_scratch, thread_stride,
                    nullptr, reference, bound, pwe_index, counts)
        : idwt3d<T>(data, scratch, pwe_error, active_blocks, hdr.reorder_bz, config, hdr.levels_xy, hdr.levels_z,
                    dyadic, transform_scratch, thread_stride, nullptr, reference, bound, pwe_index, counts);

    if (reference) {
        // Final synthesis emitted one sorted run per strip. Flatten in index order.
        const uint32_t width = counts[0];
        const uint32_t runs = (stridez - 1) / width + 1;
        uint32_t written = 0;
        for (uint32_t z = 0; z < config.dimz; ++z) {
            for (uint32_t run = 0; run < runs; ++run) {
                const uint32_t count = counts[1 + size_t(z) * runs + run];
                if (count == UINT32_MAX) fail("nonfinite or unrecoverable repair");
                if (count) {
                    const uint32_t offset = z * stridez + run * width;
                    for (uint32_t i = 0; i < count; ++i)
                        pwe_index[written + i] = offset + pwe_index[offset + i];
                    std::memcpy(pwe_error + written, reconstructed + offset, size_t(count) * sizeof(T));
                    written += count;
                }
            }
        }
        hdr.num_pwe = written;
    } else {
        hdr.num_pwe = collect_pwe(input, reconstructed, n, bound, pwe_index, pwe_error, outlier_flags);
    }
    order_quant_outliers(quant_index, quant_value, n, hdr.num_quant_outliers, outlier_flags, scratch);
    if (!wire)
        wire_bytes = wzp_encode(mag, signs, n, archive + BlobSize, capacity - BlobSize,
                                reinterpret_cast<uint8_t*>(data));
    hdr.wzp_bytes = uint32_t(wire_bytes);

    size_t archive_bytes;
    compress_gather(archive, capacity, hdr, pwe_index, pwe_error, quant_index, quant_value, archive_bytes);
    return archive_bytes;
}

void validate_indices(const uint8_t* indices, uint32_t count, uint32_t n, uint8_t* outlier_flags) {
    bool ordered = true;
    uint32_t previous = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t index = planes::read<uint32_t>(indices + size_t(i) * 4);
        if (index >= n) fail("outlier index exceeds volume");
        if (i && index <= previous) ordered = false;
        previous = index;
    }
    if (!ordered) {
        std::memset(outlier_flags, 0, n);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t index = planes::read<uint32_t>(indices + size_t(i) * 4);
            if (outlier_flags[index]) fail("duplicate outlier index");
            outlier_flags[index] = 1;
        }
    }
}

template <class T>
void apply_pwe(T* reconstructed, const uint32_t* pwe_index, const T* pwe_error, uint32_t num_pwe) {
    for (uint32_t i = 0; i < num_pwe; ++i)
        reconstructed[pwe_index[i]] -= pwe_error[i];
}

template <class T>
size_t decompress(const WaltzConfig& config, const uint8_t* archive, size_t bytes, T* output) {
    check_buffers(config, output, archive, bytes);
    const uint32_t n = uint32_t(config.num);
    if (bytes >= BlobSize && constant::tagged(archive[0])) {
        if (bytes != BlobSize) fail("invalid constant archive length");
        const T value = constant::unpack<T>(archive, config.dimx, config.dimy, config.dimz);
        auto* dst = reinterpret_cast<unsigned char*>(output);
        for (uint32_t i = 0; i < n; ++i)
            std::memcpy(dst + size_t(i) * sizeof(T), &value, sizeof(T));
        return config.bytes();
    }
    if (bytes < BlobSize) fail("invalid Waltz archive header");

    WaltzHeader hdr;
    std::memcpy(&hdr, archive, sizeof(hdr));
    if (!hdr.valid() || hdr.fp64() != std::is_same_v<T, double>)
        fail("invalid Waltz archive header");

    const uint8_t lxy = wavelet_levels(std::min(config.dimx, config.dimy));
    const uint8_t lz = wavelet_levels(config.dimz);
    const bool dyadic = lxy == lz;
    const uint32_t block_depth = morton_depth(config, dyadic, lz);
    if (lxy != hdr.levels_xy || lz != hdr.levels_z || dyadic != hdr.dyadic() || block_depth != hdr.reorder_bz)
        fail("archive metadata does not match the shape");

    const T q = T(hdr.q);
    if (!(hdr.q > 0) || !std::isfinite(hdr.q) || !(q > T(0)) || !std::isfinite(q))
        fail("invalid quantum");
    if (hdr.num_pwe > n || hdr.num_quant_outliers > n)
        fail("invalid section counts");

    const uint8_t *wzp_data, *pwe_index_data, *pwe_error_data, *quant_index_data, *quant_value_data;
    decompress_scatter(archive, bytes, hdr, wzp_data, pwe_index_data, pwe_error_data,
                       quant_index_data, quant_value_data);

    T *transform_scratch, *data, *scratch, *pwe_error;
    size_t thread_stride;
    uint16_t *mag, *rank;
    uint32_t *signs, *quant_index, *quant_value, *pwe_index;
    uint8_t *outlier_flags, *active_blocks;
    allocate(config, hdr, transform_scratch, thread_stride, data, scratch, pwe_error, mag, signs,
             quant_index, quant_value, pwe_index, outlier_flags, rank, active_blocks, true);

#ifdef __AVX2__
    if (omp_get_max_threads() == 1) {
        decode_morton_stream(data, config, block_depth, q, rank, mag, signs, active_blocks, wzp_data, hdr.wzp_bytes);
    } else
#endif
    {
        wzp_decode(wzp_data, hdr.wzp_bytes, n, mag, signs);
        dequantize_morton(data, config, block_depth, q, rank, mag, signs, active_blocks);
    }

    validate_indices(quant_index_data, hdr.num_quant_outliers, n, outlier_flags);
    for (uint32_t i = 0; i < hdr.num_quant_outliers; ++i) {
        const uint32_t idx = planes::read<uint32_t>(quant_index_data + size_t(i) * 4);
        const uint32_t outlier_mag = planes::read<uint32_t>(quant_value_data + size_t(i) * 4);
        if (outlier_mag <= 65535 || outlier_mag > INT32_MAX) fail("invalid quantization outlier");
        const T val = T(outlier_mag) * q;
        data[idx] = data[idx] < T(0) ? -val : val;
    }

    if (hdr.packed()) {
        unpack_pwe(pwe_error_data, hdr.pwe_bytes, hdr.num_pwe, n, pwe_index, pwe_error);
    } else {
        validate_indices(pwe_index_data, hdr.num_pwe, n, outlier_flags);
        std::memcpy(pwe_index, pwe_index_data, size_t(hdr.num_pwe) * sizeof(uint32_t));
        std::memcpy(pwe_error, pwe_error_data, hdr.pwe_bytes);
        if (!all_finite(pwe_error, hdr.num_pwe)) fail("nonfinite correction");
    }

    constexpr T largest = std::numeric_limits<T>::max();
    bool direct = uintptr_t(output) % alignof(T) == 0 && q <= std::ldexp(largest, -33 - 5 * (2 * lxy + lz));
    for (uint32_t i = 0; direct && i < hdr.num_pwe; ++i)
        direct = std::fabs(pwe_error[i]) <= largest / 2;
    T* direct_output = direct ? output : nullptr;

    // Reuse the decoded magnitude and sign storage for low bands.
    T* bands = reinterpret_cast<T*>(quant_index);
    T* reconstructed = config.ndims == 2
        ? idwt2d(data, scratch, bands, active_blocks, config, lxy, transform_scratch, thread_stride, direct_output)
        : idwt3d(data, scratch, bands, active_blocks, block_depth, config, lxy, lz, dyadic,
                 transform_scratch, thread_stride, direct_output);
    apply_pwe(reconstructed, pwe_index, pwe_error, hdr.num_pwe);
    if (reconstructed != output) {
        if (!all_finite(reconstructed, n)) fail("nonfinite reconstruction");
        std::memcpy(output, reconstructed, config.bytes());
    }
    return config.bytes();
}

} // namespace

const char* Waltz_cpu_last_error(void) {
    return last_error;
}

double Waltz_cpu_value_range(const void* input, size_t n, waltz_type type) {
    return api_call([&] {
        if (type == FP32) return value_range(static_cast<const float*>(input), n);
        if (type == FP64) return value_range(static_cast<const double*>(input), n);
        fail("invalid sample type");
    }, -1.0);
}

size_t Waltz_cpu_archive_size_limit(const WaltzConfig* config) {
    return api_call([&] {
        if (!config) fail("missing CPU configuration");
        config->validateShape();
        return archive_capacity(*config);
    });
}

size_t Waltz_cpu_compressed_buffer_capacity(const WaltzConfig* config) {
    return api_call([&] {
        if (!config) fail("missing CPU configuration");
        config->validate();
        const size_t limit = archive_capacity(*config);
        return config->errorBoundMode == WALTZ_ABS && config->absErrorBound == 0 ? BlobSize : limit;
    });
}

size_t Waltz_cpu_compress(const WaltzConfig* config, const void* input, void* archive, size_t capacity) {
    return api_call([&] {
        if (!config) fail("missing CPU configuration");
        if (!input || !archive || input == archive || !config->num) fail("Invalid CPU buffers");
        auto* archive_data = static_cast<uint8_t*>(archive);
        if (config->type == FP32) return compress(*config, static_cast<const float*>(input), archive_data, capacity);
        if (config->type == FP64) return compress(*config, static_cast<const double*>(input), archive_data, capacity);
        fail("invalid sample type");
    });
}

size_t Waltz_cpu_decompress(const WaltzConfig* config, const void* archive, size_t bytes,
                            void* output, size_t output_bytes) {
    return api_call([&] {
        if (!config) fail("missing CPU configuration");
        if (output_bytes < config->bytes()) fail("output capacity too small");
        const auto* archive_data = static_cast<const uint8_t*>(archive);
        if (config->type == FP32) return decompress(*config, archive_data, bytes, static_cast<float*>(output));
        if (config->type == FP64) return decompress(*config, archive_data, bytes, static_cast<double*>(output));
        fail("invalid sample type");
    });
}

namespace waltz_cpu_detail {

// Exact TwoDiff error-bound check for rounding-boundary ties.
inline bool within_bound(double a, double b, double bound) {
    const double high = a - b;
    const double magnitude = std::fabs(high);
    if (!std::isfinite(high) || magnitude > bound) return false;
    if (magnitude < bound) return true;
    const double bv = a - high;
    const double av = high + bv;
    const double br = bv - b;
    const double ar = a - av;
    const double low = ar + br;
    return !((high > 0 && low > 0) || (high < 0 && low < 0));
}

namespace {

template <class T>
bool finite_one(T value) noexcept {
    if constexpr (std::is_same_v<T, float>) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
    } else {
        uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
    }
}

template <class T>
bool scalar_repairs(const T* input, const T* reconstructed, uint32_t begin,
                    uint32_t n, double bound, uint32_t* pwe_index,
                    T* pwe_error, uint32_t& count) noexcept {
    const T native_bound = T(bound);
    for (uint32_t i = begin; i < n; ++i) {
        T value = reconstructed[i];
        const T error = value - input[i];
        if (!finite_one(value) || !finite_one(error)) return false;
        if (std::fabs(error) > native_bound) {
            pwe_index[count] = i;
            pwe_error[count++] = error;
            value = value - error;
        }
        if (!finite_one(value) || !within_bound(double(value), double(input[i]), bound))
            return false;
    }
    return true;
}

template <class T>
bool scalar_finite(const T* values, uint32_t begin, uint32_t n) noexcept {
    for (uint32_t i = begin; i < n; ++i)
        if (!finite_one(values[i])) return false;
    return true;
}

#ifdef __AVX2__
struct alignas(32) Mask8 {
    int32_t lanes[256][8]{};
    uint8_t count[256]{};
};

constexpr Mask8 make_mask8() {
    Mask8 table{};
    for (unsigned mask = 0; mask < 256; ++mask) {
        unsigned count = 0;
        for (unsigned lane = 0; lane < 8; ++lane)
            if (mask & (1U << lane)) table.lanes[mask][count++] = int32_t(lane);
        table.count[mask] = uint8_t(count);
    }
    return table;
}

struct alignas(32) Mask4 {
    int32_t lanes[16][4]{};
    int32_t words[16][8]{};
    uint8_t count[16]{};
};

constexpr Mask4 make_mask4() {
    Mask4 table{};
    for (unsigned mask = 0; mask < 16; ++mask) {
        unsigned count = 0;
        for (unsigned lane = 0; lane < 4; ++lane) {
            if (mask & (1U << lane)) {
                table.lanes[mask][count] = int32_t(lane);
                table.words[mask][2 * count] = int32_t(2 * lane);
                table.words[mask][2 * count + 1] = int32_t(2 * lane + 1);
                ++count;
            }
        }
        table.count[mask] = uint8_t(count);
    }
    return table;
}

constexpr Mask8 masks8 = make_mask8();
constexpr Mask4 masks4 = make_mask4();

inline bool finite8(__m256 values) noexcept {
    const __m256i exponent = _mm256_set1_epi32(0x7f800000);
    const __m256i bad = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(values), exponent), exponent);
    return !_mm256_movemask_ps(_mm256_castsi256_ps(bad));
}

inline bool finite4(__m256d values) noexcept {
    const __m256i exponent = _mm256_set1_epi64x(INT64_C(0x7ff0000000000000));
    const __m256i bad = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(values), exponent), exponent);
    return !_mm256_movemask_pd(_mm256_castsi256_pd(bad));
}

bool vector_repairs(const float* input, const float* reconstructed, uint32_t n,
                    double bound, uint32_t* pwe_index, float* pwe_error, uint32_t& count) noexcept {
    const float native_bound = float(bound);
    const __m256 patch_bound = _mm256_set1_ps(native_bound);
    const __m256 safe_bound = _mm256_set1_ps(
        native_bound > 0 ? native_bound : std::numeric_limits<float>::denorm_min());
    const __m256 sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(INT32_MAX));
    const __m256i lane_indices = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const uint32_t end = n & ~7u;
    uint32_t i = 0;

    for (; i < end; i += 8) {
        const __m256 source = _mm256_loadu_ps(input + i);
        const __m256 rec_val = _mm256_loadu_ps(reconstructed + i);
        const __m256 error = _mm256_sub_ps(rec_val, source);
        if (!finite8(rec_val) || !finite8(error)) return false;

        const __m256 magnitude = _mm256_and_ps(error, sign_clear);
        const __m256 patch = _mm256_cmp_ps(magnitude, patch_bound, _CMP_GT_OQ);
        const unsigned patch_mask = unsigned(_mm256_movemask_ps(patch));
        __m256 value = rec_val;
        __m256 check_error = error;
        if (patch_mask) {
            value = _mm256_sub_ps(value, _mm256_and_ps(error, patch));
            if (!finite8(value)) return false;
            check_error = _mm256_sub_ps(value, source);
        }

        const __m256 check_magnitude = _mm256_and_ps(check_error, sign_clear);
        unsigned uncertain = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(check_magnitude, safe_bound, _CMP_NLT_UQ)));
        if (uncertain) {
            float values[8];
            _mm256_storeu_ps(values, value);
            do {
                const unsigned lane = unsigned(__builtin_ctz(uncertain));
                if (!within_bound(double(values[lane]), double(input[i + lane]), bound)) return false;
                uncertain &= uncertain - 1;
            } while (uncertain);
        }
        if (patch_mask) {
            const __m256i at = _mm256_add_epi32(_mm256_set1_epi32(int32_t(i)), lane_indices);
            const __m256i perm = _mm256_load_si256(reinterpret_cast<const __m256i*>(masks8.lanes[patch_mask]));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(pwe_index + count), _mm256_permutevar8x32_epi32(at, perm));
            _mm256_storeu_ps(pwe_error + count, _mm256_permutevar8x32_ps(error, perm));
            count += masks8.count[patch_mask];
        }
    }
    return scalar_repairs(input, reconstructed, i, n, bound, pwe_index, pwe_error, count);
}

bool vector_repairs(const double* input, const double* reconstructed, uint32_t n,
                    double bound, uint32_t* pwe_index, double* pwe_error, uint32_t& count) noexcept {
    const __m256d patch_bound = _mm256_set1_pd(bound);
    const __m256d sign_clear = _mm256_castsi256_pd(_mm256_set1_epi64x(INT64_MAX));
    const __m128i lane_indices = _mm_setr_epi32(0, 1, 2, 3);
    const uint32_t end = n & ~3u;
    uint32_t i = 0;

    for (; i < end; i += 4) {
        const __m256d source = _mm256_loadu_pd(input + i);
        const __m256d rec_val = _mm256_loadu_pd(reconstructed + i);
        const __m256d error = _mm256_sub_pd(rec_val, source);
        if (!finite4(rec_val) || !finite4(error)) return false;

        const __m256d magnitude = _mm256_and_pd(error, sign_clear);
        const __m256d patch = _mm256_cmp_pd(magnitude, patch_bound, _CMP_GT_OQ);
        const unsigned patch_mask = unsigned(_mm256_movemask_pd(patch));
        __m256d value = rec_val;
        __m256d check_error = error;
        if (patch_mask) {
            value = _mm256_sub_pd(value, _mm256_and_pd(error, patch));
            if (!finite4(value)) return false;
            check_error = _mm256_sub_pd(value, source);
        }

        const __m256d check_magnitude = _mm256_and_pd(check_error, sign_clear);
        unsigned uncertain = unsigned(_mm256_movemask_pd(_mm256_cmp_pd(check_magnitude, patch_bound, _CMP_NLT_UQ)));
        if (uncertain) {
            double values[4];
            _mm256_storeu_pd(values, value);
            do {
                const unsigned lane = unsigned(__builtin_ctz(uncertain));
                if (!within_bound(values[lane], input[i + lane], bound)) return false;
                uncertain &= uncertain - 1;
            } while (uncertain);
        }
        if (patch_mask) {
            const __m128i at = _mm_add_epi32(_mm_set1_epi32(int32_t(i)), lane_indices);
            const __m128i perm = _mm_load_si128(reinterpret_cast<const __m128i*>(masks4.lanes[patch_mask]));
            const __m256i words = _mm256_load_si256(reinterpret_cast<const __m256i*>(masks4.words[patch_mask]));
            const __m128i packed_at = _mm_castps_si128(_mm_permutevar_ps(_mm_castsi128_ps(at), perm));
            const __m256i packed_error = _mm256_permutevar8x32_epi32(_mm256_castpd_si256(error), words);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(pwe_index + count), packed_at);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(pwe_error + count), packed_error);
            count += masks4.count[patch_mask];
        }
    }
    return scalar_repairs(input, reconstructed, i, n, bound, pwe_index, pwe_error, count);
}

bool vector_finite(const float* values, uint32_t n) noexcept {
    const uint32_t end = n & ~7u;
    uint32_t i = 0;
    for (; i < end; i += 8)
        if (!finite8(_mm256_loadu_ps(values + i))) return false;
    return scalar_finite(values, i, n);
}

bool vector_finite(const double* values, uint32_t n) noexcept {
    const uint32_t end = n & ~3u;
    uint32_t i = 0;
    for (; i < end; i += 4)
        if (!finite4(_mm256_loadu_pd(values + i))) return false;
    return scalar_finite(values, i, n);
}
#endif

} // namespace

// Strict native-bound SIMD repair scan. Returns false if a rounded tie exceeds
// the exact double bound so collect_pwe can emit an explicit repair for that tie.
template <class T>
bool collect_repairs(const T* input, const T* reconstructed, uint32_t n, double bound,
                     uint32_t* pwe_index, T* pwe_error, uint32_t* count) noexcept {
    if (!count) return false;
    *count = 0;
    if (!n) return true;
    if (!input || !reconstructed || !pwe_index || !pwe_error || !(bound > 0) ||
        !finite_one(bound) || !environment_ok())
        return false;
#ifdef __AVX2__
    return vector_repairs(input, reconstructed, n, bound, pwe_index, pwe_error, *count);
#else
    return scalar_repairs(input, reconstructed, 0, n, bound, pwe_index, pwe_error, *count);
#endif
}

template <class T>
static bool scalar_pwe(const T* input, const T* reconstructed, uint32_t begin, uint32_t end,
                       double bound, uint32_t* pwe_index, T* pwe_error, uint32_t& count) {
    count = 0;
    const T threshold = T(bound);
    for (uint32_t i = begin; i < end; ++i) {
        const T value = reconstructed[i];
        const T error = value - input[i];
        const T magnitude = std::fabs(error);
        if (!std::isfinite(error)) return false;
        const bool ok = magnitude < threshold ||
                        (magnitude == threshold && within_bound(double(value), double(input[i]), bound));
        if (!ok) {
            if (!within_bound(double(T(value - error)), double(input[i]), bound))
                return false;
            pwe_index[count] = i;
            pwe_error[count++] = error;
        }
    }
    return true;
}

template <class T>
uint32_t collect_segment(const T* input, const T* values, uint32_t n, double bound,
                         uint32_t* indices, T* errors) noexcept {
    uint32_t count = 0;
    if (!collect_repairs(input, values, n, bound, indices, errors, &count) &&
        !scalar_pwe(input, values, 0, n, bound, indices, errors, count))
        return UINT32_MAX;
    return count;
}

template uint32_t collect_segment(const float*, const float*, uint32_t, double, uint32_t*, float*) noexcept;
template uint32_t collect_segment(const double*, const double*, uint32_t, double, uint32_t*, double*) noexcept;

template <class T>
uint32_t collect_pwe(const T* input, const T* reconstructed, uint32_t n, double bound,
                     uint32_t* pwe_index, T* pwe_error, uint8_t* outlier_flags) {
    uint32_t num_pwe = 0;
#ifdef __AVX2__
    constexpr uint32_t chunk = 65536;
    const size_t num_chunks = (size_t(n) + chunk - 1) / chunk;
    auto* counts = reinterpret_cast<uint32_t*>(outlier_flags);
    int bad = 0;
#pragma omp parallel for schedule(static) reduction(| : bad)
    for (size_t j = 0; j < num_chunks; ++j) {
        const uint32_t offset = uint32_t(j * chunk);
        const uint32_t len = std::min(chunk, n - offset);
        uint32_t* chunk_idx = pwe_index + offset;
        T* chunk_err = pwe_error + offset;
        uint32_t count = 0;
        if (collect_repairs(input + offset, reconstructed + offset, len, bound, chunk_idx, chunk_err, &count)) {
            for (uint32_t i = 0; i < count; ++i) chunk_idx[i] += offset;
        } else {
            bad |= !scalar_pwe(input, reconstructed, offset, offset + len, bound, chunk_idx, chunk_err, count);
        }
        counts[j] = count;
    }
    if (bad) throw std::runtime_error("nonfinite or unrecoverable repair");
    for (size_t j = 0; j < num_chunks; ++j) {
        const uint32_t count = counts[j];
        if (count) {
            std::memmove(pwe_index + num_pwe, pwe_index + j * chunk, count * sizeof(uint32_t));
            std::memmove(pwe_error + num_pwe, pwe_error + j * chunk, count * sizeof(T));
            num_pwe += count;
        }
    }
#else
    if (!scalar_pwe(input, reconstructed, 0, n, bound, pwe_index, pwe_error, num_pwe))
        throw std::runtime_error("nonfinite or unrecoverable repair");
#endif
    return num_pwe;
}

template <class T>
bool all_finite(const T* values, uint32_t n) noexcept {
    if (!n) return true;
    if (!values) return false;
#ifdef __AVX2__
    return vector_finite(values, n);
#else
    return scalar_finite(values, 0, n);
#endif
}

template bool collect_repairs(const float*, const float*, uint32_t, double, uint32_t*, float*, uint32_t*) noexcept;
template bool collect_repairs(const double*, const double*, uint32_t, double, uint32_t*, double*, uint32_t*) noexcept;
template uint32_t collect_pwe(const float*, const float*, uint32_t, double, uint32_t*, float*, uint8_t*);
template uint32_t collect_pwe(const double*, const double*, uint32_t, double, uint32_t*, double*, uint8_t*);
template bool all_finite(const float*, uint32_t) noexcept;
template bool all_finite(const double*, uint32_t) noexcept;

} // namespace waltz_cpu_detail
