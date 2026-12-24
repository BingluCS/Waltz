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
[[noreturn]] void fail(const char *message) {
    throw std::runtime_error(message);
}
size_t archive_capacity(const WaltzConfig& c) {
    if (c.bytes() > UINT32_MAX) fail("volume exceeds section limits");
    return archive_size_limit(uint32_t(c.num), c.type);
}
void check_buffers(const WaltzConfig& c, const void *a, const void *b, size_t bs) {
    if (!a || !b) fail("missing field or archive buffer");
    if (!c.num || c.num > UINT32_MAX / unsigned(c.type)) fail("invalid field size");
    const uint64_t plane = uint64_t(c.dimx) * c.dimy;
    if (plane > c.num || plane * c.dimz != c.num) fail("field size disagrees with dimensions");
    const size_t as = c.bytes();
    uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    if (as > UINTPTR_MAX - x || bs > UINTPTR_MAX - y) fail("pointer range overflow");
    if (x < y + bs && y < x + as) fail("input and output must not overlap");
}
// Only the caller prepares the table. OpenMP workers read the same pointer.
void ranks(uint16_t *rank, const WaltzConfig& c, uint32_t block_depth) {
    for (unsigned s = 0; s < 8; ++s) {
        const uint32_t nx = s & 1 ? c.dimx % 16 : 16;
        const uint32_t ny = s & 2 ? c.dimy % 16 : 16;
        const uint32_t nz = s & 4 ? c.dimz % block_depth : block_depth;
        for (uint32_t z = 0; z < nz; ++z)
            for (uint32_t y = 0; y < ny; ++y)
                for (uint32_t x = 0; x < nx; ++x)
                    rank[s * 8192 + (z * ny + y) * nx + x] = morton_rank(x, y, z, nx, ny, nz);
    }
}

thread_local AlignedBuffer storage;
thread_local uint32_t rank_x = 0, rank_y = 0, rank_z = 0, rank_block_depth = 0;

// One aligned allocation per calling thread, shared by FP32 and FP64.
// Its first 128 KiB hold Morton ranks for regular and clipped Morton blocks.
template<class T>
void allocate(const WaltzConfig& c, const WaltzHeader& hdr, T*& transform_scratch, size_t& thread_stride,
              T*& data, T*& scratch, T*& errors, uint16_t*& mag,
              uint32_t*& signs, uint32_t*& qidx, uint32_t*& qval, uint32_t*& pidx,
              uint8_t*& outlier_flags, uint16_t*& rank, uint8_t*& active_blocks) {
    const uint32_t block_depth = hdr.reorder_bz;
    const uint64_t n = c.num;
    const uint64_t field_bytes = n * sizeof(T);
    const uint64_t data_span = align_bytes(field_bytes, 64);
    const uint64_t mag_span = align_bytes(n * sizeof(uint16_t), 64);
    const uint64_t sign_span = align_bytes((n + 31) / 32 * sizeof(uint32_t), 64);
    const uint64_t index_span = align_bytes(n * sizeof(uint32_t), 64);
    constexpr size_t rank_bytes = 8 * 8192 * sizeof(uint16_t);

    const uint64_t blocks_x = (uint64_t(c.dimx) + 15) / 16;
    const uint64_t blocks_y = (uint64_t(c.dimy) + 15) / 16;
    const uint64_t blocks_z = (uint64_t(c.dimz) + block_depth - 1) / block_depth;
    const uint64_t block_count = blocks_x * blocks_y * blocks_z;
    // One flag per element for outlier indices and one per Morton block for sparse IDWT.
    const uint64_t outlier_flag_span = align_bytes(n, 64);
    const uint64_t block_flag_span = align_bytes(block_count, 64);

    // WZP reuses data and scratch after the last transform and outlier sort.
    const uint64_t transform_bytes = transform_work_bytes<T>(c, hdr.dyadic(), thread_stride);
    const uint64_t shared = std::max(2 * data_span, align_bytes(wzp_work_bytes(n), 64));
    const uint64_t total = rank_bytes + shared + data_span + mag_span + sign_span +
                           3 * index_span + outlier_flag_span + block_flag_span + transform_bytes;
    if (total > SIZE_MAX) fail("workspace exceeds address space");
    if (total > storage.capacity) rank_block_depth = 0;
    uint8_t* p = storage.get<uint8_t>(total);
    rank = reinterpret_cast<uint16_t*>(p);
    if (rank_block_depth != block_depth || rank_x != c.dimx || rank_y != c.dimy || rank_z != c.dimz) {
        ranks(rank, c, block_depth);
        rank_x = c.dimx;
        rank_y = c.dimy;
        rank_z = c.dimz;
        rank_block_depth = block_depth;
    }
    p += rank_bytes;
    data = reinterpret_cast<T*>(p);
    scratch = reinterpret_cast<T*>(p + data_span);
    p += shared;
    errors = reinterpret_cast<T*>(p);
    p += data_span;
    mag = reinterpret_cast<uint16_t*>(p);
    p += mag_span;
    signs = reinterpret_cast<uint32_t*>(p);
    p += sign_span;
    qidx = reinterpret_cast<uint32_t*>(p);
    p += index_span;
    qval = reinterpret_cast<uint32_t*>(p);
    p += index_span;
    pidx = reinterpret_cast<uint32_t*>(p);
    outlier_flags = p + index_span;
    active_blocks = outlier_flags + outlier_flag_span;
    transform_scratch = reinterpret_cast<T*>(active_blocks + block_flag_span);
}

void sort_pairs(uint32_t *index, uint32_t *value, uint32_t count) {
    auto sift = [&](uint32_t root, uint32_t end) {
        while (root < end / 2) {
            uint32_t child = root * 2 + 1;
            if (child + 1 < end && index[child] < index[child + 1]) ++child;
            if (index[root] >= index[child]) break;
            std::swap(index[root], index[child]);
            std::swap(value[root], value[child]);
            root = child;
        }
    };
    for (uint32_t i = count / 2; i > 0; --i) sift(i - 1, count);
    for (uint32_t end = count; end > 1; --end) {
        std::swap(index[0], index[end - 1]);
        std::swap(value[0], value[end - 1]);
        sift(0, end - 1);
    }
}

template<class T>
void order_quant_outliers(uint32_t* qidx, uint32_t* qval, uint32_t n, uint32_t num_quant_outliers,
                          uint8_t* outlier_flags, T* scratch) {
    // Morton traversal is not native index order. Portable side channels are
    // built in row-major order below, with no comparison-sort allocation.
    if (num_quant_outliers <= n / 64) {
        // Sparse or absent side channels should not require a full-volume scan.
        sort_pairs(qidx, qval, num_quant_outliers);
    } else {
        std::memset(outlier_flags, 0, n);
        for (uint32_t i = 0; i < num_quant_outliers; ++i) {
            outlier_flags[qidx[i]] = 1;
        }
        // Preserve magnitudes by row-major slot in scratch, whose transform use has
        // ended for now. uint32 accesses use memcpy to avoid strict-aliasing UB.
        for (uint32_t i = 0; i < num_quant_outliers; ++i)
            std::memcpy(reinterpret_cast<uint8_t *>(scratch) + size_t(qidx[i]) * 4, qval + i, 4);
        uint32_t qi = 0;
        for (uint32_t i = 0; i < n; ++i)
            if (outlier_flags[i]) {
                qidx[qi] = i;
                std::memcpy(qval + qi, reinterpret_cast<uint8_t *>(scratch) + size_t(i) * 4, 4);
                ++qi;
            }
    }
}

// WZP is already in its final position immediately after the header.
template<class T>
void compress_gather(uint8_t* out, size_t cap, WaltzHeader hdr, const uint32_t* pidx, const T* errors,
                     const uint32_t* qidx, const uint32_t* qval, size_t& archive_bytes) {
    const uint64_t index_bytes = uint64_t(hdr.num_pwe) * sizeof(uint32_t);
    const uint64_t index_span = align_bytes(index_bytes, sizeof(T));
    const uint64_t error_bytes = uint64_t(hdr.num_pwe) * sizeof(T);
    const uint64_t native_bytes = index_span + error_bytes;
    const uint64_t quant_bytes = uint64_t(hdr.num_quant_outliers) * sizeof(uint32_t);
    const uint64_t pwe_offset = BlobSize + align_bytes(hdr.wzp_bytes);
    const uint64_t fixed_bytes = pwe_offset + 2 * quant_bytes;
    if (fixed_bytes > cap) fail("archive capacity too small");

    uint8_t* pwe = out + pwe_offset;
    // The smallest aligned packed section is 24 bytes for both FP32 and FP64.
    size_t packed_bytes = 0;
    if (native_bytes > 24) {
        const uint64_t available = (cap - fixed_bytes) & ~uint64_t(7);
        const size_t budget = std::min<uint64_t>({native_bytes - 8, available, UINT32_MAX});
        packed_bytes = pack_pwe(pidx, errors, hdr.num_pwe, pwe, budget);
    }
    const bool packed = packed_bytes != 0;
    const uint64_t pwe_span = packed ? align_bytes(packed_bytes) : native_bytes;
    if (pwe_span > cap - fixed_bytes) fail("archive capacity too small");
    if (!packed && error_bytes > UINT32_MAX) fail("PWE section exceeds 32-bit archive size");

    if (packed) hdr.flags |= 2u;
    hdr.pwe_bytes = uint32_t(packed ? packed_bytes : error_bytes);
    std::memcpy(out, &hdr, sizeof(hdr));
    std::fill(out + BlobSize + hdr.wzp_bytes, pwe, uint8_t(0));

    if (packed) {
        std::fill(pwe + packed_bytes, pwe + pwe_span, uint8_t(0));
    } else {
        std::memcpy(pwe, pidx, index_bytes);
        std::fill(pwe + index_bytes, pwe + index_span, uint8_t(0));
        std::memcpy(pwe + index_span, errors, error_bytes);
    }
    uint8_t* quant = pwe + pwe_span;
    std::memcpy(quant, qidx, quant_bytes);
    std::memcpy(quant + quant_bytes, qval, quant_bytes);
    archive_bytes = fixed_bytes + pwe_span;
}

template <class T>
size_t compress(const WaltzConfig& c, const T *input, uint8_t *out, size_t cap) {
    const uint32_t n = uint32_t(c.num);
    const uint64_t plane = uint64_t(c.dimx) * c.dimy;
    if (plane > n || plane * c.dimz != c.num) fail("field size disagrees with dimensions");
    if (cap < BlobSize) fail("archive capacity too small");
    const bool relative = c.errorBoundMode == WALTZ_REL;
    if (!relative && c.errorBoundMode != WALTZ_ABS) fail("invalid error bound mode");

    double bound = c.absErrorBound;
    if (relative) {
        if (!(c.relErrorBound > 0)) fail("REL bound must be positive");
        const double range = value_range(input, n);
        bound = c.relErrorBound * range;
        if (!std::isfinite(bound) || (range != 0 && bound == 0))
            fail("REL bound is outside the absolute error range");
    }
    if (bound == 0) {
        const T first = input[0];
        if (!relative && (!std::isfinite(first) || !all_equal(input, n, first)))
            fail("zero bound requires a finite constant field");
        static_assert(BlobSize == constant::size);
        constant::pack(out, first, c.dimx, c.dimy, c.dimz);
        return BlobSize;
    }
    // Temporarily skip the separate input scan for positive ABS bounds.
    // if (!relative) {
    //     int bad = 0;
    // #ifdef _OPENMP
    // #pragma omp parallel for schedule(static) reduction(| : bad)
    // #endif
    //     for (size_t i = 0; i < n; i += 32768)
    //         bad |= !all_finite(input + i, std::min<size_t>(32768, n - i));
    //     if (bad) fail("nonfinite input is unsupported");
    // }
    WaltzHeader hdr{};
    hdr.levels_xy = wavelet_levels(std::min(c.dimx, c.dimy));
    hdr.levels_z = wavelet_levels(c.dimz);
    const bool dyadic = hdr.levels_xy == hdr.levels_z;
    hdr.flags = WaltzHeader::Magic | uint8_t(dyadic) | (std::is_same_v<T, double> ? 4u : 0u);
    hdr.reorder_bz = uint8_t(morton_depth(c, dyadic, hdr.levels_z));
    T *transform_scratch, *data, *scratch, *errors;
    size_t thread_stride;
    uint16_t *mag, *rank;
    uint32_t *signs, *qidx, *qval, *pidx;
    uint8_t *outlier_flags, *active_blocks;
    allocate(c, hdr, transform_scratch, thread_stride, data, scratch, errors, mag, signs,
             qidx, qval, pidx, outlier_flags, rank, active_blocks);
    hdr.q = 1.5 * bound;
    const T q = T(hdr.q);
    const T inv_q = T(1.0 / hdr.q);
    if (!(q > T(0)) || !std::isfinite(q) || !std::isfinite(inv_q))
        fail("quantum not representable in native type");

    // Quantization also reconstructs the coefficients used by the verification IDWT.
    if (c.ndims == 2)
        dwt2d(input, data, errors, c, hdr.levels_xy, transform_scratch, thread_stride);
    else
        dwt3d(input, data, scratch, errors, c, hdr.levels_xy, hdr.levels_z, dyadic,
              transform_scratch, thread_stride);
    hdr.num_quant_outliers = quantize_morton(data, scratch, c, hdr.reorder_bz, q, inv_q,
                                             rank, mag, signs, qidx, qval, pidx, active_blocks);
    const T* reconstructed = c.ndims == 2
        ? idwt2d(data, scratch, errors, active_blocks, c, hdr.levels_xy, transform_scratch, thread_stride)
        : idwt3d(data, scratch, errors, active_blocks, hdr.reorder_bz, c, hdr.levels_xy, hdr.levels_z,
                 dyadic, transform_scratch, thread_stride);
    hdr.num_pwe = collect_pwe(input, reconstructed, n, bound, pidx, errors, outlier_flags);
    order_quant_outliers(qidx, qval, n, hdr.num_quant_outliers, outlier_flags, scratch);
    hdr.wzp_bytes = wzp_encode(mag, signs, n, out + BlobSize, cap - BlobSize, reinterpret_cast<uint8_t*>(data));

    size_t archive_bytes;
    compress_gather(out, cap, hdr, pidx, errors, qidx, qval, archive_bytes);
    return archive_bytes;
}

void validate_indices(const uint8_t *indices, uint32_t count, uint32_t n, uint8_t *outlier_flags) {
    // Canonical archives are strictly increasing. Validate this common case
    // without clearing/touching a volume-sized duplicate-detection bitmap.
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

template<class T>
void apply_pwe(T *data, const uint32_t *indices, const T *errors, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) data[indices[i]] -= errors[i];
}

template <class T>
size_t decompress(const WaltzConfig& c, const uint8_t *in, size_t size, T *out) {
    check_buffers(c, out, in, size);
    const uint32_t n = uint32_t(c.num);
    if (size >= BlobSize && constant::tagged(in[0])) {
        if (size != BlobSize) fail("invalid constant archive length");
        const T value = constant::unpack<T>(in, c.dimx, c.dimy, c.dimz);
        // The API permits unaligned byte buffers for decoded output.
        auto *dst = reinterpret_cast<unsigned char *>(out);
        for (uint32_t i = 0; i < n; ++i) std::memcpy(dst + size_t(i) * sizeof(T), &value, sizeof(T));
        return c.bytes();
    }
    if (size < BlobSize) fail("invalid Waltz archive header");
    WaltzHeader hdr;
    std::memcpy(&hdr, in, sizeof(hdr));
    if (!hdr.valid() || hdr.fp64() != std::is_same_v<T, double>)
        fail("invalid Waltz archive header");
    const uint8_t lxy = wavelet_levels(std::min(c.dimx, c.dimy));
    const uint8_t lz = wavelet_levels(c.dimz);
    const bool dyadic = lxy == lz;
    const uint32_t block_depth = morton_depth(c, dyadic, lz);
    if (lxy != hdr.levels_xy || lz != hdr.levels_z || dyadic != hdr.dyadic() || block_depth != hdr.reorder_bz)
        fail("archive metadata does not match the shape");
    const T q = T(hdr.q);
    if (!(hdr.q > 0) || !std::isfinite(hdr.q) || !(q > T(0)) || !std::isfinite(q))
        fail("invalid quantum");
    if (hdr.num_pwe > n || hdr.num_quant_outliers > n) fail("invalid section counts");

    const uint8_t *wzp_data, *pwe_index, *pwe_error, *quant_index, *quant_value;
    decompress_scatter(in, size, hdr, wzp_data, pwe_index, pwe_error, quant_index, quant_value);
    T *transform_scratch, *data, *scratch, *errors;
    size_t thread_stride;
    uint16_t *mag, *rank;
    uint32_t *signs, *qidx, *qval, *pidx;
    uint8_t *outlier_flags, *active_blocks;
    allocate(c, hdr, transform_scratch, thread_stride, data, scratch, errors, mag, signs,
             qidx, qval, pidx, outlier_flags, rank, active_blocks);
    wzp_decode(wzp_data, hdr.wzp_bytes, n, mag, signs);
    dequantize_morton(data, c, block_depth, q, rank, mag, signs, active_blocks);

    validate_indices(quant_index, hdr.num_quant_outliers, n, outlier_flags);
    for (uint32_t i = 0; i < hdr.num_quant_outliers; ++i) {
        const uint32_t idx = planes::read<uint32_t>(quant_index + size_t(i) * 4);
        const uint32_t mag = planes::read<uint32_t>(quant_value + size_t(i) * 4);
        if (mag <= 65535 || mag > INT32_MAX) fail("invalid quantization outlier");
        const T x = T(mag) * q;
        data[idx] = data[idx] < T(0) ? -x : x;
    }
    // Validate repairs before synthesis or exposing caller output.
    if (hdr.packed()) {
        unpack_pwe(pwe_error, hdr.pwe_bytes, hdr.num_pwe, n, pidx, errors);
    } else {
        validate_indices(pwe_index, hdr.num_pwe, n, outlier_flags);
        std::memcpy(pidx, pwe_index, size_t(hdr.num_pwe) * sizeof(uint32_t));
        std::memcpy(errors, pwe_error, hdr.pwe_bytes);
        if (!all_finite(errors, hdr.num_pwe)) fail("nonfinite correction");
    }

    // Direct writes require aligned output and enough headroom for IDWT and PWE.
    // Reserve 31 magnitude bits, two guard bits and five bits per inverse axis.
    constexpr T largest = std::numeric_limits<T>::max();
    bool direct = uintptr_t(out) % alignof(T) == 0 && q <= std::ldexp(largest, -33 - 5 * (2 * lxy + lz));
    for (uint32_t i = 0; direct && i < hdr.num_pwe; ++i)
        direct = std::fabs(errors[i]) <= largest / 2;
    T *dst = direct ? out : nullptr;

    // The two quantization outlier arrays can now serve as IDWT low-band storage.
    T *bands = reinterpret_cast<T *>(qidx);
    T* reconstructed = c.ndims == 2
        ? idwt2d(data, scratch, bands, active_blocks, c, lxy, transform_scratch, thread_stride, dst)
        : idwt3d(data, scratch, bands, active_blocks, block_depth, c, lxy, lz, dyadic,
                 transform_scratch, thread_stride, dst);
    apply_pwe(reconstructed, pidx, errors, hdr.num_pwe);
    if (reconstructed != out) {
        if (!all_finite(reconstructed, n)) fail("nonfinite reconstruction");
        std::memcpy(out, reconstructed, c.bytes());
    }
    return c.bytes();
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

size_t Waltz_cpu_archive_size_limit(const WaltzConfig* c) {
    return api_call([&] {
        if (!c) fail("missing CPU configuration");
        c->validateShape();
        return archive_capacity(*c);
    });
}

size_t Waltz_cpu_compressed_buffer_capacity(const WaltzConfig* c) {
    return api_call([&] {
        if (!c) fail("missing CPU configuration");
        c->validate();
        const size_t limit = archive_capacity(*c);
        return c->errorBoundMode == WALTZ_ABS && c->absErrorBound == 0 ? BlobSize : limit;
    });
}

size_t Waltz_cpu_compress(const WaltzConfig* c, const void* input, void* archive, size_t capacity) {
    return api_call([&] {
        if (!c) return save_error("missing CPU configuration");
        if (!input || !archive || input == archive || !c->num) return save_error("Invalid CPU buffers");
        uint8_t* out = static_cast<uint8_t*>(archive);
        if (c->type == FP32) return compress(*c, static_cast<const float*>(input), out, capacity);
        if (c->type == FP64) return compress(*c, static_cast<const double*>(input), out, capacity);
        return save_error("invalid sample type");
    });
}

size_t Waltz_cpu_decompress(const WaltzConfig* c, const void* archive, size_t bytes,
                            void* output, size_t output_bytes) {
    return api_call([&] {
        if (!c) return save_error("missing CPU configuration");
        if (output_bytes < c->bytes()) return save_error("output capacity too small");
        const uint8_t* in = static_cast<const uint8_t*>(archive);
        if (c->type == FP32) return decompress(*c, in, bytes, static_cast<float*>(output));
        if (c->type == FP64) return decompress(*c, in, bytes, static_cast<double*>(output));
        return save_error("invalid sample type");
    });
}

namespace waltz_cpu_detail {
inline bool within_bound(double a, double b, double bound) {
    // Compare the exact native difference to the double bound, independently
    // of whether the host long double has 64, 80, or 128 bits. TwoDiff's tail
    // matters only when the rounded high part equals the bound.
    double high = a - b, magnitude = std::fabs(high);
    if (!std::isfinite(high) || magnitude > bound) return false;
    if (magnitude < bound) return true;
    double bv = a - high, av = high + bv, br = bv - b, ar = a - av, low = ar + br;
    return !((high > 0 && low > 0) || (high < 0 && low < 0));
}

// Collect pointwise corrections in sample order.
namespace {

template <class T>
bool finite_one(T value) noexcept {
    if constexpr (std::is_same_v<T, float>) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
    } else {
        std::uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
    }
}

template <class T>
bool scalar_repairs(const T* original, const T* reconstructed, std::uint32_t begin,
                      std::uint32_t n, double bound, std::uint32_t* indices,
                      T* errors, std::uint32_t& count) noexcept {
    const T native_bound = T(bound);
    for (std::uint32_t i = begin; i < n; ++i) {
        T value = reconstructed[i];
        const T error = value - original[i];
        if (!finite_one(value) || !finite_one(error)) return false;
        if (std::fabs(error) > native_bound) {
            indices[count] = i;
            errors[count++] = error;
            value = value - error;
        }
        if (!finite_one(value) || !within_bound(double(value), double(original[i]), bound)) return false;
    }
    return true;
}

template <class T>
bool scalar_finite(const T* values, std::uint32_t begin, std::uint32_t n) noexcept {
    for (std::uint32_t i = begin; i < n; ++i) if (!finite_one(values[i])) return false;
    return true;
}

#ifdef __AVX2__
struct alignas(32) Mask8 {
    std::int32_t lanes[256][8]{};
    std::uint8_t count[256]{};
};
constexpr Mask8 make_mask8() {
    Mask8 table{};
    for (unsigned mask = 0; mask < 256; ++mask) {
        unsigned count = 0;
        for (unsigned lane = 0; lane < 8; ++lane)
            if (mask & (1U << lane)) table.lanes[mask][count++] = std::int32_t(lane);
        table.count[mask] = std::uint8_t(count);
    }
    return table;
}
struct alignas(32) Mask4 {
    std::int32_t lanes[16][4]{};
    std::int32_t words[16][8]{};
    std::uint8_t count[16]{};
};
constexpr Mask4 make_mask4() {
    Mask4 table{};
    for (unsigned mask = 0; mask < 16; ++mask) {
        unsigned count = 0;
        for (unsigned lane = 0; lane < 4; ++lane) if (mask & (1U << lane)) {
            table.lanes[mask][count] = std::int32_t(lane);
            table.words[mask][2 * count] = std::int32_t(2 * lane);
            table.words[mask][2 * count + 1] = std::int32_t(2 * lane + 1);
            ++count;
        }
        table.count[mask] = std::uint8_t(count);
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

bool vector_repairs(const float* original, const float* reconstructed, std::uint32_t n,
                          double bound, std::uint32_t* indices, float* errors,
                          std::uint32_t& count) noexcept {
    const float native_bound = float(bound);
    const __m256 patch_bound = _mm256_set1_ps(native_bound);
    const __m256 safe_bound = _mm256_set1_ps(native_bound > 0 ? native_bound : std::numeric_limits<float>::denorm_min());
    const __m256 sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(INT32_MAX));
    const __m256i lane_indices = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const std::uint32_t end = n & ~std::uint32_t(7);
    std::uint32_t i = 0;
    for (; i < end; i += 8) {
        const __m256 source = _mm256_loadu_ps(original + i);
        const __m256 reconstructed_value = _mm256_loadu_ps(reconstructed + i);
        const __m256 error = _mm256_sub_ps(reconstructed_value, source);
        if (!finite8(reconstructed_value) || !finite8(error)) return false;
        const __m256 magnitude = _mm256_and_ps(error, sign_clear);
        const __m256 patch = _mm256_cmp_ps(magnitude, patch_bound, _CMP_GT_OQ);
        const unsigned patch_mask = unsigned(_mm256_movemask_ps(patch));
        __m256 value = reconstructed_value, check_error = error;
        if (patch_mask) {
            // Unpatched lanes subtract +0, which preserves even -0 under the
            // required nearest-even mode; patched lanes perform native rec-e.
            value = _mm256_sub_ps(value, _mm256_and_ps(error, patch));
            if (!finite8(value)) return false;
            check_error = _mm256_sub_ps(value, source);
        }
        const __m256 check_magnitude = _mm256_and_ps(check_error, sign_clear);
        unsigned uncertain = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(check_magnitude, safe_bound, _CMP_NLT_UQ)));
        if (uncertain) {
            // Under nearest-even, native |difference| < float(bound) implies
            // exact |difference| <= bound: the previous float's rounding cell
            // ends no later than the lower cell edge of float(bound). For an
            // underflowed native bound only exact native zero is accepted.
            // All other lanes use the scalar TwoDiff test, not an epsilon.
            float values[8];
            _mm256_storeu_ps(values, value);
            do {
                const unsigned lane = unsigned(__builtin_ctz(uncertain));
                if (!within_bound(double(values[lane]), double(original[i + lane]), bound)) return false;
                uncertain &= uncertain - 1;
            } while (uncertain);
        }
        if (patch_mask) {
            const __m256i at = _mm256_add_epi32(_mm256_set1_epi32(std::int32_t(i)), lane_indices);
            const __m256i permutation = _mm256_load_si256(reinterpret_cast<const __m256i*>(masks8.lanes[patch_mask]));
            const __m256i packed_at = _mm256_permutevar8x32_epi32(at, permutation);
            const __m256 packed_error = _mm256_permutevar8x32_ps(error, permutation);
            // count<=i and i+8<=n: complete stores remain within n-entry
            // capacity, including spare lanes after the logical count.
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(indices + count), packed_at);
            _mm256_storeu_ps(errors + count, packed_error);
            count += masks8.count[patch_mask];
        }
    }
    return scalar_repairs(original, reconstructed, i, n, bound, indices, errors, count);
}

bool vector_repairs(const double* original, const double* reconstructed, std::uint32_t n,
                          double bound, std::uint32_t* indices, double* errors,
                          std::uint32_t& count) noexcept {
    const __m256d patch_bound = _mm256_set1_pd(bound);
    const __m256d sign_clear = _mm256_castsi256_pd(_mm256_set1_epi64x(INT64_MAX));
    const __m128i lane_indices = _mm_setr_epi32(0, 1, 2, 3);
    const std::uint32_t end = n & ~std::uint32_t(3);
    std::uint32_t i = 0;
    for (; i < end; i += 4) {
        const __m256d source = _mm256_loadu_pd(original + i);
        const __m256d reconstructed_value = _mm256_loadu_pd(reconstructed + i);
        const __m256d error = _mm256_sub_pd(reconstructed_value, source);
        if (!finite4(reconstructed_value) || !finite4(error)) return false;
        const __m256d magnitude = _mm256_and_pd(error, sign_clear);
        const __m256d patch = _mm256_cmp_pd(magnitude, patch_bound, _CMP_GT_OQ);
        const unsigned patch_mask = unsigned(_mm256_movemask_pd(patch));
        __m256d value = reconstructed_value, check_error = error;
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
                if (!within_bound(values[lane], original[i + lane], bound)) return false;
                uncertain &= uncertain - 1;
            } while (uncertain);
        }
        if (patch_mask) {
            const __m128i at = _mm_add_epi32(_mm_set1_epi32(std::int32_t(i)), lane_indices);
            const __m128i permutation = _mm_load_si128(reinterpret_cast<const __m128i*>(masks4.lanes[patch_mask]));
            const __m256i words = _mm256_load_si256(reinterpret_cast<const __m256i*>(masks4.words[patch_mask]));
            const __m128i packed_at = _mm_castps_si128(_mm_permutevar_ps(_mm_castsi128_ps(at), permutation));
            const __m256i packed_error = _mm256_permutevar8x32_epi32(_mm256_castpd_si256(error), words);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(indices + count), packed_at);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(errors + count), packed_error);
            count += masks4.count[patch_mask];
        }
    }
    return scalar_repairs(original, reconstructed, i, n, bound, indices, errors, count);
}

bool vector_finite(const float* values, std::uint32_t n) noexcept {
    const std::uint32_t end = n & ~std::uint32_t(7);
    std::uint32_t i = 0;
    for (; i < end; i += 8) if (!finite8(_mm256_loadu_ps(values + i))) return false;
    return scalar_finite(values, i, n);
}
bool vector_finite(const double* values, std::uint32_t n) noexcept {
    const std::uint32_t end = n & ~std::uint32_t(3);
    std::uint32_t i = 0;
    for (; i < end; i += 4) if (!finite4(_mm256_loadu_pd(values + i))) return false;
    return scalar_finite(values, i, n);
}
#endif

} // namespace

template<class T>
bool collect_repairs(const T* original, const T* reconstructed, uint32_t n, double bound,
                     uint32_t* indices, T* errors, uint32_t* count) noexcept {
    if (!count) return false;
    *count = 0;
    if (!n) return true;
    if (!original || !reconstructed || !indices || !errors || !(bound > 0) ||
        !finite_one(bound) || !environment_ok()) return false;
#ifdef __AVX2__
    return vector_repairs(original, reconstructed, n, bound, indices, errors, *count);
#else
    return scalar_repairs(original, reconstructed, 0, n, bound, indices, errors, *count);
#endif
}

// Also used for SIMD chunks with a difference on the rounded error bound.
template<class T>
static bool scalar_pwe(const T *input, const T *reconstructed, uint32_t begin, uint32_t end,
                double bound, uint32_t *indices, T *errors, uint32_t& count) {
    count = 0;
    const T threshold = T(bound);
    for (uint32_t i = begin; i < end; ++i) {
        const T value = reconstructed[i], error = value - input[i], magnitude = std::fabs(error);
        if (!std::isfinite(error)) return false;
        if (magnitude < threshold ||
            (magnitude == threshold && within_bound(double(value), double(input[i]), bound)))
            continue;
        if (!within_bound(double(T(value - error)), double(input[i]), bound))
            return false;
        indices[count] = i;
        errors[count++] = error;
    }
    return true;
}

template<class T>
uint32_t collect_pwe(const T* input, const T* reconstructed, uint32_t n, double bound,
                     uint32_t* pidx, T* residuals, uint8_t* outlier_flags) {
    uint32_t num_pwe = 0;
#ifdef __AVX2__
    // Each chunk writes to its own slice, then the slices are compacted in input order.
    constexpr uint32_t chunk = 65536;
    const size_t chunks = (size_t(n) + chunk - 1) / chunk;
    // Reuse the flag array for per-chunk PWE counts before sorting quantization outliers.
    uint32_t* counts = reinterpret_cast<uint32_t*>(outlier_flags);
    int bad = 0;
#pragma omp parallel for schedule(static) reduction(| : bad)
    for (size_t j = 0; j < chunks; ++j) {
        const uint32_t off = j * chunk;
        const uint32_t len = std::min(chunk, n - off);
        uint32_t *indices = pidx + off;
        T *errors = residuals + off;
        uint32_t count = 0;
        if (collect_repairs(input + off, reconstructed + off, len, bound, indices, errors, &count)) {
            for (uint32_t i = 0; i < count; ++i) indices[i] += off;
        } else {
            bad |= !scalar_pwe(input, reconstructed, off, off + len, bound, indices, errors, count);
        }
        counts[j] = count;
    }
    if (bad) throw std::runtime_error("nonfinite or unrecoverable repair");
    for (size_t j = 0; j < chunks; ++j) {
        const uint32_t count = counts[j];
        if (!count) continue;
        std::memmove(pidx + num_pwe, pidx + j * chunk, count * sizeof(uint32_t));
        std::memmove(residuals + num_pwe, residuals + j * chunk, count * sizeof(T));
        num_pwe += count;
    }
#else
    if (!scalar_pwe(input, reconstructed, 0, n, bound, pidx, residuals, num_pwe))
        throw std::runtime_error("nonfinite or unrecoverable repair");
#endif
    return num_pwe;
}

template<class T>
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
