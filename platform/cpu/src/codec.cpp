#include "backend.hpp"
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
size_t add(size_t a, size_t b) {
    if (b > SIZE_MAX - a) fail("size overflow");
    return a + b;
}
size_t mul(size_t a, size_t b) {
    if (a && b > SIZE_MAX / a) fail("size overflow");
    return a * b;
}
size_t align(size_t a, size_t by = 8) {
    return add(a, by - 1) & ~(by - 1);
}
uint32_t rd32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
void wr32(uint8_t *p, uint32_t v) {
    for (unsigned i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8 * i));
}
size_t archive_capacity(const WaltzConfig& c) {
    if (c.bytes() > UINT32_MAX) fail("volume exceeds section limits");
    const uint32_t n = uint32_t(c.num);
    size_t z = add(BlobSize, align(wzp_max_bytes(n)));
    z = add(z, align(c.bytes()));
    for (int i = 0; i < 3; ++i) z = add(z, align(mul(n, 4)));
    return z;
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

template <class F> void traverse(const uint16_t *rank, const WaltzConfig& c, uint32_t bz, F fn) {
    size_t base = 0, plane = size_t(c.dimx) * c.dimy;
    for (uint32_t z0 = 0; z0 < c.dimz; z0 += bz)
        for (uint32_t y0 = 0; y0 < c.dimy; y0 += 16)
            for (uint32_t x0 = 0; x0 < c.dimx; x0 += 16) {
                uint32_t nx = std::min(16U, c.dimx - x0), ny = std::min(16U, c.dimy - y0),
                         nz = std::min(bz, c.dimz - z0);
                unsigned s = unsigned(nx != 16) | (unsigned(ny != 16) << 1) | (unsigned(nz != bz) << 2);
                const uint16_t *r = rank + s * 8192;
                for (uint32_t z = 0; z < nz; ++z)
                    for (uint32_t y = 0; y < ny; ++y)
                        for (uint32_t x = 0; x < nx; ++x)
                            fn((z0 + z) * plane + size_t(y0 + y) * c.dimx + x0 + x,
                               base + r[(z * ny + y) * nx + x]);
                base += size_t(nx) * ny * nz;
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
    const uint32_t n = uint32_t(c.num);
    size_t sizes[] = {mul(n, sizeof(T)),
                      mul(waltz_cpu::workspace_elements(c), sizeof(T)),
                      mul(n, sizeof(T)),
                      mul(n, 2),
                      mul((size_t(n) + 31) / 32, 4),
                      mul(n, 4),
                      mul(n, 4),
                      mul(n, 4),
                      n};
    constexpr size_t rank_bytes = 8 * 8192 * sizeof(uint16_t);
    size_t total = rank_bytes;
    for (size_t size : sizes) total = add(total, align(size, 64));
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
        p += align(sizes[i], 64);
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
double value_range(const T* input, size_t n) {
    if (!input || uintptr_t(input) % alignof(T) || !n || n > SIZE_MAX / sizeof(T))
        throw std::invalid_argument("Expected a nonempty CPU array");
    T lo = input[0], hi = input[0];
#ifdef __AVX2__
    size_t i = simd::extrema(input, n, lo, hi);
#else
    size_t i = 0;
#endif
    for (; i < n; ++i) {
        const T x = input[i];
        if (!std::isfinite(x)) throw std::invalid_argument("Non-finite input");
        lo = std::min(lo, x);
        hi = std::max(hi, x);
    }
    if (!std::isfinite(lo) || !std::isfinite(hi)) throw std::invalid_argument("Non-finite input");
    const double range = double(hi) - double(lo);
    if (!std::isfinite(range)) throw std::range_error("Field range exceeds double");
    return range == 0 ? 0.0 : range;
}

template <class T>
size_t compress(const WaltzConfig& c, const T *input, uint8_t *out, size_t cap) try {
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
        if (!relative) {
#ifdef __AVX2__
            const bool same = simd::all_equal(input, n, first);
#else
            const bool same = std::all_of(input + 1, input + n, [first](T v) { return v == first; });
#endif
            if (!std::isfinite(first) || !same) fail("zero bound requires a finite constant field");
        }
        static_assert(BlobSize == constant::size);
        constant::pack(out, first, c.dimx, c.dimy, c.dimz);
        return BlobSize;
    }
    if (!relative) {
        int bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : bad)
#endif
        for (size_t i = 0; i < n; i += 32768)
            bad |= !all_finite(input + i, std::min<size_t>(32768, n - i));
        if (bad) fail("nonfinite input is unsupported");
    }
    const uint8_t lx = wavelet_levels(std::min(c.dimx, c.dimy));
    const uint8_t lz = wavelet_levels(c.dimz);
    const bool dyadic = lx == lz;
    const uint32_t bz = morton_depth(c, dyadic, lz);
    Buffers<T> b = buffers<T>(c, bz);
    const double quantum = 1.5 * bound;
    T q = T(quantum), inv = T(1.0 / quantum);
    if (!(q > T(0)) || !std::isfinite(q) || !std::isfinite(inv))
        fail("quantum not representable in native type");
    uint32_t nq = 0, np = 0;
#ifdef __AVX2__
    simd::forward(b, c, bz, lx, lz, dyadic, input, q, inv, bound, nq, np);
#else
    std::memcpy(b.data, input, size_t(n) * sizeof(T));
    waltz_cpu::transform<T, false>(b.data, b.scratch, c, lx, lz, dyadic);
    std::memset(b.sign, 0, ((size_t(n) + 31) / 32) * 4);
    traverse(b.rank, c, bz, [&](size_t at, size_t packed) {
        int32_t code;
        if (!quantize_one(b.data[at], q, inv, code)) fail("coefficient exceeds quantization range");
        const uint32_t mag = uint32_t(std::abs(code));
        b.mag[packed] = uint16_t(std::min(mag, 65535u));
        if (code < 0) b.sign[packed / 32] |= 1U << (packed % 32);
        if (mag > 65535) {
            b.qidx[nq] = uint32_t(at);
            b.qval[nq++] = uint32_t(mag);
        }
    });
#endif
    // Morton traversal is not native index order. Portable side channels are
    // built in row-major order below, with no comparison-sort allocation.
    if (nq <= n / 64) {
        // Sparse or absent side channels should not require a full-volume scan.
        sort_pairs(b.qidx, b.qval, nq);
    } else {
        std::memset(b.seen, 0, n);
        for (uint32_t i = 0; i < nq; ++i) {
            b.seen[b.qidx[i]] = 1;
        }
        // Preserve magnitudes by row-major slot in scratch, whose transform use has
        // ended for now. uint32 accesses use memcpy to avoid strict-aliasing UB.
        for (uint32_t i = 0; i < nq; ++i)
            std::memcpy(reinterpret_cast<uint8_t *>(b.scratch) + size_t(b.qidx[i]) * 4, b.qval + i, 4);
        uint32_t qi = 0;
        for (uint32_t i = 0; i < n; ++i)
            if (b.seen[i]) {
                b.qidx[qi] = i;
                std::memcpy(b.qval + qi, reinterpret_cast<uint8_t *>(b.scratch) + size_t(i) * 4, 4);
                ++qi;
            }
    }
#ifndef __AVX2__
    waltz_cpu::transform<T, true>(b.data, b.scratch, c, lx, lz, dyadic);
    const T threshold = T(bound);
    for (uint32_t i = 0; i < n; ++i) {
        const T value = b.data[i], error = value - input[i], magnitude = std::fabs(error);
        if (!std::isfinite(error)) fail("nonfinite synthesis/correction unsupported in portable profile");
        if (magnitude < threshold ||
            (magnitude == threshold && within_bound(double(value), double(input[i]), bound)))
            continue;
        if (!within_bound(double(T(value - error)), double(input[i]), bound))
            fail("native repair cannot meet strict bound for this input");
        b.pidx[np] = i;
        b.errors[np++] = error;
    }
#endif
    // Match the existing GPU's finite auxiliary-buffer domain explicitly.
    if (nq > max_quant_outliers || np > max_pwe_count) fail("portable GPU side-channel capacity exceeded");
    const size_t wb = wzp_encode(b.mag, b.sign, n, out + BlobSize, cap - BlobSize);
    const double repair_step = bound * 1.875;
    const size_t raw = mul(np, sizeof(T)), native = align(mul(np, 4)) + align(raw);
    const size_t candidate = np > 1 && std::isfinite(repair_step)
                                 ? pack_repairs(b.pidx, b.errors, np, repair_step, nullptr)
                                 : native;
    const bool packed = align(candidate) < native;
    const size_t pb = packed ? candidate : raw;
    size_t pi = align(add(BlobSize, wb)), pe = align(add(pi, packed ? 0 : mul(np, 4))),
           qo = align(add(pe, pb)), qv = align(add(qo, mul(nq, 4))), end = align(add(qv, mul(nq, 4)));
    if (end > cap) fail("archive capacity too small");
    out[0] =
        WaltzBlobHeader::pack_flags(dyadic, sizeof(T), packed ? PweEncoding::Packed : PweEncoding::Native);
    out[1] = lx;
    out[2] = lz;
    out[3] = uint8_t(bz);
    wr32(out + BlobPweBytes, uint32_t(pb));
    pw::put(out + BlobQuantum, pw::raw(quantum), sizeof(quantum));
    pw::put(out + BlobWzpBytes, wb, sizeof(uint64_t));
    wr32(out + BlobPweCount, np);
    wr32(out + BlobQoutCount, nq);
    std::memset(out + BlobSize + wb, 0, pi - BlobSize - wb);
    std::memset(out + pi, 0, end - pi);
    if (packed)
        pack_repairs(b.pidx, b.errors, np, repair_step, out + pe);
    else
        for (uint32_t i = 0; i < np; ++i) {
            wr32(out + pi + size_t(i) * 4, b.pidx[i]);
            pw::put(out + pe + size_t(i) * sizeof(T), pw::raw(b.errors[i]), sizeof(T));
        }
    for (uint32_t i = 0; i < nq; ++i) {
        wr32(out + qo + size_t(i) * 4, b.qidx[i]);
        wr32(out + qv + size_t(i) * 4, b.qval[i]);
    }
    return end;
} catch (...) {
    return save_error();
}

void validate_indices(const uint8_t *indices, uint32_t count, uint32_t n, uint8_t *seen) {
    // Canonical archives are strictly increasing. Validate this common case
    // without clearing/touching a volume-sized duplicate-detection bitmap.
    bool ordered = true;
    uint32_t previous = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t index = rd32(indices + size_t(i) * 4);
        if (index >= n) fail("outlier index exceeds volume");
        if (i && index <= previous) ordered = false;
        previous = index;
    }
    if (!ordered) {
        std::memset(seen, 0, n);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t index = rd32(indices + size_t(i) * 4);
            if (seen[index]) fail("duplicate outlier index");
            seen[index] = 1;
        }
    }
}
template <class T>
size_t decompress(const WaltzConfig& c, const uint8_t *in, size_t size, T *out) try {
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
    if (size < BlobSize || !WaltzBlobHeader::valid_flags(in[0]) || WaltzBlobHeader::width(in[0]) != sizeof(T))
        fail("invalid Waltz archive header");
    const bool compact = WaltzBlobHeader::repair_of(in[0]) == PweEncoding::Packed;
    const uint8_t lx = wavelet_levels(std::min(c.dimx, c.dimy));
    const uint8_t lz = wavelet_levels(c.dimz);
    const bool dyadic = lx == lz;
    const uint32_t bz = morton_depth(c, dyadic, lz);
    if (lx != in[1] || lz != in[2] || dyadic != bool(in[0] & 1) || bz != in[3])
        fail("archive metadata does not match the shape");
    const double quantum = pw::real<double>(pw::get(in + BlobQuantum, sizeof(double)));
    T q = T(quantum);
    if (!(quantum > 0) || !std::isfinite(quantum) || !(q > T(0)) || !std::isfinite(q))
        fail("invalid quantum");
    const uint64_t w64 = pw::get(in + BlobWzpBytes, sizeof(uint64_t));
    uint32_t np = rd32(in + BlobPweCount), nq = rd32(in + BlobQoutCount), pb = rd32(in + BlobPweBytes);
    if (w64 > UINT32_MAX || np > n || nq > n) fail("invalid section counts");
    size_t wb = size_t(w64), pi = align(add(BlobSize, wb)), pe = align(add(pi, compact ? 0 : mul(np, 4))),
           qo = align(add(pe, pb)), qv = align(add(qo, mul(nq, 4))), end = align(add(qv, mul(nq, 4)));
    if (end != size) fail("truncated archive or trailing data");
    if (!compact && pb != size_t(np) * sizeof(T)) fail("invalid native correction section");
    if (compact && (!np || pb < 8 + size_t(pw::groups(np)) * 4 ||
                    align(pb) >= align(mul(np, 4)) + align(mul(np, sizeof(T)))))
        fail("invalid compact correction section");
    Buffers<T> b = buffers<T>(c, bz);
    wzp_decode(in + BlobSize, wb, n, b.mag, b.sign);
#ifdef __AVX2__
    simd::restore(b, c, bz, q);
#else
    traverse(b.rank, c, bz, [&](size_t at, size_t packed) {
        const T value = T(b.mag[packed]) * q;
        b.data[at] = (b.sign[packed / 32] >> (packed % 32) & 1U) ? -value : value;
    });
#endif
    validate_indices(in + qo, nq, n, b.seen);
    for (uint32_t i = 0; i < nq; ++i) {
        uint32_t idx = rd32(in + qo + size_t(i) * 4), v = rd32(in + qv + size_t(i) * 4);
        if (v <= 65535 || v > INT32_MAX) fail("invalid quantization outlier");
        T x = T(v) * q;
        b.data[idx] = b.data[idx] < T(0) ? -x : x;
    }
    // Validate repairs before synthesis or exposing caller output.
    if (compact)
        unpack_repairs(in + pe, pb, np, n, b.pidx, b.errors);
    else {
        validate_indices(in + pi, np, n, b.seen);
        for (uint32_t i = 0; i < np; ++i) {
            b.pidx[i] = rd32(in + pi + size_t(i) * 4);
            b.errors[i] = pw::real<T>(pw::get(in + pe + size_t(i) * sizeof(T), sizeof(T)));
            if (!std::isfinite(b.errors[i])) fail("nonfinite correction");
        }
    }
#ifdef __AVX2__
    // Write directly only if the synthesis cannot overflow. Each inverse
    // axis (scaling and four lifting steps) grows the infinity norm by
    // less than 32. Allow 31 bits for signed magnitudes plus headroom
    // for rounding and the final repair. Keep suspect streams in scratch
    // so the caller's output remains unchanged on failure.
    const T largest = std::numeric_limits<T>::max();
    bool direct = !(uintptr_t(out) % alignof(T)) && q <= std::ldexp(largest, -33 - 5 * (2 * lx + lz));
    for (uint32_t i = 0; direct && i < np; i++) direct = std::fabs(b.errors[i]) <= largest / 2;
    T *dst = direct ? out : (!dyadic && lz && lx ? b.data : b.scratch);
    simd::inverse(b, c, lx, lz, dyadic, dst);
    b.data = dst;
#else
    waltz_cpu::transform<T, true>(b.data, b.scratch, c, lx, lz, dyadic);
#endif
    for (uint32_t i = 0; i < np; ++i) b.data[b.pidx[i]] = b.data[b.pidx[i]] - b.errors[i];
#ifdef __AVX2__
    if (direct) return c.bytes();
#endif
    if (!all_finite(b.data, n)) fail("nonfinite reconstruction");
    if (out != b.data) std::memcpy(out, b.data, c.bytes());
    return c.bytes();
} catch (...) {
    return save_error();
}
} // namespace

const char* Waltz_cpu_last_error(void) {
    return last_error;
}

double Waltz_cpu_value_range(const void* input, size_t n, waltz_type type) try {
    last_error[0] = 0;
    if (type == FP32) return value_range(static_cast<const float*>(input), n);
    if (type == FP64) return value_range(static_cast<const double*>(input), n);
    fail("invalid sample type");
} catch (...) {
    save_error();
    return -1.0;
}

size_t Waltz_cpu_archive_size_limit(const WaltzConfig* c) try {
    last_error[0] = 0;
    if (!c) fail("missing CPU configuration");
    c->validateShape();
    return archive_capacity(*c);
} catch (...) {
    return save_error();
}

size_t Waltz_cpu_compressed_buffer_capacity(const WaltzConfig* c) try {
    last_error[0] = 0;
    if (!c) fail("missing CPU configuration");
    c->validate();
    const size_t limit = archive_capacity(*c);
    return c->errorBoundMode == WALTZ_ABS && c->absErrorBound == 0 ? BlobSize : limit;
} catch (...) {
    return save_error();
}

size_t Waltz_cpu_compress(const WaltzConfig* c, const void* input, void* archive, size_t capacity) {
    last_error[0] = 0;
    if (!c) return save_error("missing CPU configuration");
    if (!input || !archive || input == archive || !c->num) return save_error("Invalid CPU buffers");
    uint8_t* out = static_cast<uint8_t*>(archive);
    if (c->type == FP32) return compress(*c, static_cast<const float*>(input), out, capacity);
    if (c->type == FP64) return compress(*c, static_cast<const double*>(input), out, capacity);
    return save_error("invalid sample type");
}

size_t Waltz_cpu_decompress(const WaltzConfig* c, const void* archive, size_t bytes,
                            void* output, size_t output_bytes) {
    last_error[0] = 0;
    if (!c) return save_error("missing CPU configuration");
    if (output_bytes < c->bytes()) return save_error("output capacity too small");
    const uint8_t* in = static_cast<const uint8_t*>(archive);
    if (c->type == FP32) return decompress(*c, in, bytes, static_cast<float*>(output));
    if (c->type == FP64) return decompress(*c, in, bytes, static_cast<double*>(output));
    return save_error("invalid sample type");
}
