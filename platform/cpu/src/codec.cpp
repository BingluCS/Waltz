#include "codec.hpp"
#include "api.hpp"
#include "wzp_cpu.hpp"
#include "format/Layout.hpp"
#include "format/Blob.hpp"
#include "format/Constant.hpp"
#include "packed_pwe.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>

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
void ranks(uint16_t *rank, const WaltzConfig& c, uint32_t bz) {
    for (unsigned s = 0; s < 8; ++s) {
        uint32_t nx = s & 1 ? c.dimx % 16 : 16, ny = s & 2 ? c.dimy % 16 : 16, nz = s & 4 ? c.dimz % bz : bz;
        for (uint32_t z = 0; z < nz; ++z)
            for (uint32_t y = 0; y < ny; ++y)
                for (uint32_t x = 0; x < nx; ++x)
                    rank[s * 8192 + (z * ny + y) * nx + x] = morton_rank(x, y, z, nx, ny, nz);
    }
}

// One aligned allocation per calling thread, shared by FP32 and FP64.
// Its first 128 KiB hold Morton ranks for regular and clipped bricks.
struct AlignedBuffer {
    void *data = nullptr;
    size_t capacity = 0;
    uint32_t dimx = 0, dimy = 0, dimz = 0, bz = 0;
    ~AlignedBuffer() { std::free(data); }
};
thread_local AlignedBuffer storage;

template <class T> Buffers<T> buffers(const WaltzConfig& c, uint32_t bz) {
    const uint64_t n = c.num;
    const uint64_t field_bytes = n * sizeof(T);
    const uint64_t scratch_bytes = uint64_t(waltz_cpu::workspace_elements(c)) * sizeof(T);
    const uint64_t sizes[] = {field_bytes, scratch_bytes, field_bytes, n * sizeof(uint16_t),
                              ((n + 31) / 32) * 4, n * 4, n * 4, n * 4, n};
    constexpr size_t rank_bytes = 8 * 8192 * sizeof(uint16_t);
    uint64_t total = rank_bytes;
    for (uint64_t bytes : sizes) total += align_bytes(bytes, 64);
    if (total > SIZE_MAX) fail("workspace exceeds address space");
    if (total > storage.capacity) {
        void *p = std::aligned_alloc(64, total);
        if (!p) throw std::bad_alloc();
        std::free(storage.data);
        storage.data = p;
        storage.capacity = total;
        storage.bz = 0;
    }
    uint16_t *rank = static_cast<uint16_t *>(storage.data);
    if (storage.bz != bz || storage.dimx != c.dimx || storage.dimy != c.dimy || storage.dimz != c.dimz) {
        ranks(rank, c, bz);
        storage.dimx = c.dimx;
        storage.dimy = c.dimy;
        storage.dimz = c.dimz;
        storage.bz = bz;
    }
    uint8_t *p = static_cast<uint8_t *>(storage.data) + rank_bytes;
    void *starts[9];
    for (unsigned i = 0; i < 9; ++i) {
        starts[i] = p;
        p += align_bytes(sizes[i], 64);
    }
    return {static_cast<T *>(starts[0]),        static_cast<T *>(starts[1]),
            static_cast<T *>(starts[2]),        static_cast<uint16_t *>(starts[3]),
            static_cast<uint32_t *>(starts[4]), static_cast<uint32_t *>(starts[5]),
            static_cast<uint32_t *>(starts[6]), static_cast<uint32_t *>(starts[7]),
            static_cast<uint8_t *>(starts[8]), rank};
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
void order_quant_outliers(Buffers<T> b, uint32_t n, uint32_t num_quant_outliers) {
    // Morton traversal is not native index order. Portable side channels are
    // built in row-major order below, with no comparison-sort allocation.
    if (num_quant_outliers <= n / 64) {
        // Sparse or absent side channels should not require a full-volume scan.
        sort_pairs(b.qidx, b.qval, num_quant_outliers);
    } else {
        std::memset(b.seen, 0, n);
        for (uint32_t i = 0; i < num_quant_outliers; ++i) {
            b.seen[b.qidx[i]] = 1;
        }
        // Preserve magnitudes by row-major slot in scratch, whose transform use has
        // ended for now. uint32 accesses use memcpy to avoid strict-aliasing UB.
        for (uint32_t i = 0; i < num_quant_outliers; ++i)
            std::memcpy(reinterpret_cast<uint8_t *>(b.scratch) + size_t(b.qidx[i]) * 4, b.qval + i, 4);
        uint32_t qi = 0;
        for (uint32_t i = 0; i < n; ++i)
            if (b.seen[i]) {
                b.qidx[qi] = i;
                std::memcpy(b.qval + qi, reinterpret_cast<uint8_t *>(b.scratch) + size_t(i) * 4, 4);
                ++qi;
            }
    }
}

// WZP is already in its final position immediately after the header.
template<class T>
void compress_gather(uint8_t* out, size_t cap, const Buffers<T>& b, WaltzBlobHeader hdr,
                     size_t& archive_bytes) {
    const uint64_t index_bytes = uint64_t(hdr.n_pwe) * sizeof(uint32_t);
    const uint64_t index_span = align_bytes(index_bytes, sizeof(T));
    const uint64_t error_bytes = uint64_t(hdr.n_pwe) * sizeof(T);
    const uint64_t native_bytes = index_span + error_bytes;
    const uint64_t quant_bytes = uint64_t(hdr.n_qo) * sizeof(uint32_t);
    const uint64_t pwe_offset = BlobSize + align_bytes(hdr.mag_comp_bytes);
    const uint64_t fixed_bytes = pwe_offset + 2 * quant_bytes;
    if (fixed_bytes > cap) fail("archive capacity too small");

    uint8_t* pwe = out + pwe_offset;
    // The smallest aligned packed section is 24 bytes for both FP32 and FP64.
    size_t packed_bytes = 0;
    if (native_bytes > 24) {
        const uint64_t available = (cap - fixed_bytes) & ~uint64_t(7);
        const size_t budget = std::min<uint64_t>({native_bytes - 8, available, UINT32_MAX});
        packed_bytes = pack_pwe(b.pidx, b.errors, hdr.n_pwe, pwe, budget);
    }
    const bool packed = packed_bytes != 0;
    const uint64_t pwe_span = packed ? align_bytes(packed_bytes) : native_bytes;
    if (pwe_span > cap - fixed_bytes) fail("archive capacity too small");
    if (!packed && error_bytes > UINT32_MAX) fail("PWE section exceeds 32-bit archive size");

    hdr.flags = WaltzBlobHeader::pack_flags(hdr.levels_xy == hdr.levels_z, sizeof(T),
                                           packed ? PweEncoding::Packed : PweEncoding::Native);
    hdr.pwe_bytes = uint32_t(packed ? packed_bytes : error_bytes);
    std::memcpy(out, &hdr, sizeof(hdr));
    std::fill(out + BlobSize + hdr.mag_comp_bytes, pwe, uint8_t(0));

    if (packed) {
        std::fill(pwe + packed_bytes, pwe + pwe_span, uint8_t(0));
    } else {
        std::memcpy(pwe, b.pidx, index_bytes);
        std::fill(pwe + index_bytes, pwe + index_span, uint8_t(0));
        std::memcpy(pwe + index_span, b.errors, error_bytes);
    }
    uint8_t* quant = pwe + pwe_span;
    std::memcpy(quant, b.qidx, quant_bytes);
    std::memcpy(quant + quant_bytes, b.qval, quant_bytes);
    archive_bytes = fixed_bytes + pwe_span;
}

template <class T>
size_t compress(const WaltzConfig& c, const T *input, uint8_t *out, size_t cap) {
    const uint32_t n = uint32_t(c.num);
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
    WaltzBlobHeader hdr{};
    hdr.levels_xy = wavelet_levels(std::min(c.dimx, c.dimy));
    hdr.levels_z = wavelet_levels(c.dimz);
    const bool dyadic = hdr.levels_xy == hdr.levels_z;
    hdr.reorder_bz = uint8_t(morton_depth(c, dyadic, hdr.levels_z));
    Buffers<T> b = buffers<T>(c, hdr.reorder_bz);
    hdr.q = 1.5 * bound;
    const T q = T(hdr.q);
    const T inv_q = T(1.0 / hdr.q);
    if (!(q > T(0)) || !std::isfinite(q) || !std::isfinite(inv_q))
        fail("quantum not representable in native type");

    // Quantization also reconstructs the coefficients used by the verification IDWT.
    dwt(input, b, c, hdr.levels_xy, hdr.levels_z, dyadic);
    hdr.n_qo = quantize_morton(b, c, hdr.reorder_bz, q, inv_q);
    const T* reconstructed = idwt(b, c, hdr.levels_xy, hdr.levels_z, dyadic, b.errors);
    hdr.n_pwe = collect_pwe(input, reconstructed, n, bound, b);
    order_quant_outliers(b, n, hdr.n_qo);
    hdr.mag_comp_bytes = wzp_encode(b.mag, b.sign, n, out + BlobSize, cap - BlobSize);

    size_t archive_bytes;
    compress_gather(out, cap, b, hdr, archive_bytes);
    return archive_bytes;
}

void validate_indices(const uint8_t *indices, uint32_t count, uint32_t n, uint8_t *seen) {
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
        std::memset(seen, 0, n);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t index = planes::read<uint32_t>(indices + size_t(i) * 4);
            if (seen[index]) fail("duplicate outlier index");
            seen[index] = 1;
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
    WaltzBlobHeader hdr;
    std::memcpy(&hdr, in, sizeof(hdr));
    if (!hdr.valid_flags(hdr.flags) || hdr.element_bytes() != sizeof(T))
        fail("invalid Waltz archive header");
    const uint8_t lx = wavelet_levels(std::min(c.dimx, c.dimy));
    const uint8_t lz = wavelet_levels(c.dimz);
    const bool dyadic = lx == lz;
    const uint32_t bz = morton_depth(c, dyadic, lz);
    if (lx != hdr.levels_xy || lz != hdr.levels_z || dyadic != hdr.use_dyadic() || bz != hdr.reorder_bz)
        fail("archive metadata does not match the shape");
    const T q = T(hdr.q);
    if (!(hdr.q > 0) || !std::isfinite(hdr.q) || !(q > T(0)) || !std::isfinite(q))
        fail("invalid quantum");
    if (hdr.n_pwe > n || hdr.n_qo > n) fail("invalid section counts");

    const uint8_t *wzp_data, *pwe_index, *pwe_error, *quant_index, *quant_value;
    decompress_scatter(in, size, hdr, wzp_data, pwe_index, pwe_error, quant_index, quant_value);
    Buffers<T> b = buffers<T>(c, bz);
    wzp_decode(wzp_data, hdr.mag_comp_bytes, n, b.mag, b.sign);
    dequantize_morton(b, c, bz, q);

    validate_indices(quant_index, hdr.n_qo, n, b.seen);
    for (uint32_t i = 0; i < hdr.n_qo; ++i) {
        const uint32_t idx = planes::read<uint32_t>(quant_index + size_t(i) * 4);
        const uint32_t mag = planes::read<uint32_t>(quant_value + size_t(i) * 4);
        if (mag <= 65535 || mag > INT32_MAX) fail("invalid quantization outlier");
        const T x = T(mag) * q;
        b.data[idx] = b.data[idx] < T(0) ? -x : x;
    }
    // Validate repairs before synthesis or exposing caller output.
    if (hdr.pwe_encoding() == PweEncoding::Packed) {
        unpack_pwe(pwe_error, hdr.pwe_bytes, hdr.n_pwe, n, b.pidx, b.errors);
    } else {
        validate_indices(pwe_index, hdr.n_pwe, n, b.seen);
        std::memcpy(b.pidx, pwe_index, size_t(hdr.n_pwe) * sizeof(uint32_t));
        std::memcpy(b.errors, pwe_error, hdr.pwe_bytes);
        if (!all_finite(b.errors, hdr.n_pwe)) fail("nonfinite correction");
    }

    // The two quantization outlier arrays can now serve as IDWT low-band storage.
    T *bands = reinterpret_cast<T *>(b.qidx);
    T *dst = direct_output(out, q, lx, lz, b.errors, hdr.n_pwe);
    T *reconstructed = idwt(b, c, lx, lz, dyadic, bands, dst);
    apply_pwe(reconstructed, b.pidx, b.errors, hdr.n_pwe);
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
