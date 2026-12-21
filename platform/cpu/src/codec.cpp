#include "backend.hpp"
#include "waltz.hpp"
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
#include <type_traits>

namespace {
using waltz_cpu::Shape;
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
uint64_t rd64(const uint8_t *p) {
    return rd32(p) | (uint64_t(rd32(p + 4)) << 32);
}
void wr32(uint8_t *p, uint32_t v) {
    for (unsigned i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8 * i));
}
void wr64(uint8_t *p, uint64_t v) {
    wr32(p, uint32_t(v));
    wr32(p + 4, uint32_t(v >> 32));
}
template <class T> T read_real(const uint8_t *p) {
    T v;
    if constexpr (sizeof(T) == 4) {
        uint32_t u = rd32(p);
        std::memcpy(&v, &u, 4);
    } else {
        uint64_t u = rd64(p);
        std::memcpy(&v, &u, 8);
    }
    return v;
}
template <class T> void write_real(uint8_t *p, T v) {
    if constexpr (sizeof(T) == 4) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        wr32(p, u);
    } else {
        uint64_t u;
        std::memcpy(&u, &v, 8);
        wr64(p, u);
    }
}
uint32_t checked_count(const Config& config, bool encoding) {
    if (encoding) config.validate();
    else config.validateShape();
    if (config.bytes() > UINT32_MAX) fail("volume exceeds section limits");
    return uint32_t(config.num);
}
Config validate(const waltz_cpu_config *c, bool encoding) {
    if (!c) fail("missing CPU configuration");
    Config config(c->nx, c->ny, c->nz);
    config.type = c->type;
    if (encoding) config.absErrorBound = c->absolute_error;
    if (c->backend < WALTZ_CPU_AUTO || c->backend > WALTZ_CPU_AVX2) fail("invalid backend");
    if (c->backend == WALTZ_CPU_AVX2 && waltz_cpu_detail::best_isa() == waltz_cpu_detail::Isa::Scalar)
        fail("AVX2/FMA and BMI2 backend unavailable");
    checked_count(config, encoding);
    return config;
}
size_t archive_capacity(uint32_t n, waltz_type type) {
    size_t z = add(BlobSize, align(wzp_max_bytes(n)));
    z = add(z, align(mul(n, unsigned(type))));
    for (int i = 0; i < 3; ++i) z = add(z, align(mul(n, 4)));
    return z;
}
void disjoint(const void *a, size_t as, const void *b, size_t bs) {
    uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    if (as > UINTPTR_MAX - x || bs > UINTPTR_MAX - y) fail("pointer range overflow");
    if (x < y + bs && y < x + as) fail("input and output must not overlap");
}
// Only the caller prepares the table. OpenMP workers read the same pointer.
void ranks(uint16_t *rank, Shape d, uint32_t bz) {
    for (unsigned s = 0; s < 8; ++s) {
        uint32_t nx = s & 1 ? d.nx % 16 : 16, ny = s & 2 ? d.ny % 16 : 16, nz = s & 4 ? d.nz % bz : bz;
        for (uint32_t z = 0; z < nz; ++z)
            for (uint32_t y = 0; y < ny; ++y)
                for (uint32_t x = 0; x < nx; ++x)
                    rank[s * 8192 + (z * ny + y) * nx + x] = morton_rank(x, y, z, nx, ny, nz);
    }
}

template <class F> void traverse(const uint16_t *rank, Shape d, uint32_t bz, F fn) {
    size_t base = 0, plane = size_t(d.nx) * d.ny;
    for (uint32_t z0 = 0; z0 < d.nz; z0 += bz)
        for (uint32_t y0 = 0; y0 < d.ny; y0 += 16)
            for (uint32_t x0 = 0; x0 < d.nx; x0 += 16) {
                uint32_t nx = std::min(16U, d.nx - x0), ny = std::min(16U, d.ny - y0),
                         nz = std::min(bz, d.nz - z0);
                unsigned s = unsigned(nx != 16) | (unsigned(ny != 16) << 1) | (unsigned(nz != bz) << 2);
                const uint16_t *r = rank + s * 8192;
                for (uint32_t z = 0; z < nz; ++z)
                    for (uint32_t y = 0; y < ny; ++y)
                        for (uint32_t x = 0; x < nx; ++x)
                            fn((z0 + z) * plane + size_t(y0 + y) * d.nx + x0 + x,
                               base + r[(z * ny + y) * nx + x]);
                base += size_t(nx) * ny * nz;
            }
}

// One aligned allocation per calling thread, shared by FP32 and FP64.
// Its first 128 KiB hold Morton ranks for regular and clipped bricks.
struct AlignedBuffer {
    void *data = nullptr;
    size_t capacity = 0;
    Shape shape{};
    uint32_t bz = 0;
    ~AlignedBuffer() { std::free(data); }
};
thread_local AlignedBuffer storage;

template <class T> Buffers<T> buffers(uint32_t n, Shape d, uint32_t bz) {
    size_t sizes[] = {mul(n, sizeof(T)),
                      mul(waltz_cpu::workspace_elements(d), sizeof(T)),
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
    const Shape prev = storage.shape;
    if (storage.bz != bz || prev.nx != d.nx || prev.ny != d.ny || prev.nz != d.nz) {
        ranks(rank, d, bz);
        storage.shape = d;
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
template <class T>
size_t encode(const Config& c, const T *input, uint8_t *out, size_t cap, waltz_cpu_backend mode) {
    const uint32_t n = uint32_t(c.num);
    disjoint(input, size_t(n) * sizeof(T), out, cap);
    double bound = c.absErrorBound;
    if (c.errorBoundMode == WALTZ_REL) {
        const double range = WALTZ::cpu::value_range(input, n);
        bound = c.relErrorBound * range;
        if (!std::isfinite(bound) || (range != 0 && bound == 0))
            throw std::range_error("REL bound is outside the absolute error range");
    }
    if (bound == 0) {
        static_assert(BlobSize == constant::size);
        if (cap < BlobSize) fail("archive capacity too small");
        const T first = input[0];
        if (!std::isfinite(first) || !std::all_of(input + 1, input + n, [first](T v) { return v == first; }))
            fail("zero bound requires a finite constant field");
        constant::pack(out, first, c.dimx, c.dimy, c.dimz);
        return BlobSize;
    }
    Shape s{c.dimx, c.dimy, c.dimz};
    const auto [lx, lz, dyadic, bz] = transform_layout(c.dimx, c.dimy, c.dimz);
    Buffers<T> b = buffers<T>(n, s, bz);
    double quantum = 1.5 * bound;
    T q = T(quantum), inv = T(1.0 / quantum);
    if (!(q > T(0)) || !std::isfinite(q) || !std::isfinite(inv))
        fail("quantum not representable in native type");
    uint32_t nq = 0, np = 0;
    const auto backend = select_backend<T>(mode);
    if (backend.forward) {
        backend.forward(b, s, bz, lx, lz, dyadic, input, q, inv, bound, nq, np);
    } else {
        for (uint32_t i = 0; i < n; ++i)
            if (!std::isfinite(input[i])) fail("nonfinite input is unsupported");
        std::memcpy(b.data, input, size_t(n) * sizeof(T));
        waltz_cpu::transform<T, false>(b.data, b.scratch, s, lx, lz, dyadic);
        std::memset(b.sign, 0, ((size_t(n) + 31) / 32) * 4);
        traverse(b.rank, s, bz, [&](size_t at, size_t packed) {
            bool negative;
            int32_t mag;
            {
                T scaled = b.data[at] * inv;
                if (!std::isfinite(scaled) ||
                    std::fabs(static_cast<long double>(scaled)) >= 9223372036854775808.0L)
                    fail("coefficient exceeds portable integer conversion domain");
                long long v = std::llrint(scaled);
                negative = v < 0;
                uint64_t mag64 = uint64_t(negative ? -v : v);
                mag = int32_t(std::min<uint64_t>(mag64, INT32_MAX));
                b.data[at] = mag ? T(negative ? -mag : mag) * q : T(0);
            }
            b.mag[packed] = uint16_t(std::min(mag, 65535));
            if (negative && mag) b.sign[packed / 32] |= 1U << (packed % 32);
            if (mag > 65535) {
                b.qidx[nq] = uint32_t(at);
                b.qval[nq++] = uint32_t(mag);
            }
        });
    }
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
    if (!backend.forward) {
        waltz_cpu::transform<T, true>(b.data, b.scratch, s, lx, lz, dyadic);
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
    }
    // Match the existing GPU's finite auxiliary-buffer domain explicitly.
    if (nq > (1U << 20) || np > (1U << 22)) fail("portable GPU side-channel capacity exceeded");
    if (cap < BlobSize) fail("archive capacity too small");
    size_t wb = wzp_encode(b.mag, b.sign, n, out + BlobSize, cap - BlobSize, backend.forward != nullptr);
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
    write_real(out + BlobQuantum, quantum);
    wr64(out + BlobWzpBytes, wb);
    wr32(out + BlobPweCount, np);
    wr32(out + BlobQoutCount, nq);
    std::memset(out + BlobSize + wb, 0, pi - BlobSize - wb);
    std::memset(out + pi, 0, end - pi);
    if (packed)
        pack_repairs(b.pidx, b.errors, np, repair_step, out + pe);
    else
        for (uint32_t i = 0; i < np; ++i) {
            wr32(out + pi + size_t(i) * 4, b.pidx[i]);
            write_real(out + pe + size_t(i) * sizeof(T), b.errors[i]);
        }
    for (uint32_t i = 0; i < nq; ++i) {
        wr32(out + qo + size_t(i) * 4, b.qidx[i]);
        wr32(out + qv + size_t(i) * 4, b.qval[i]);
    }
    return end;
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
void decode(const Config& c, const uint8_t *in, size_t size, T *out, waltz_cpu_backend mode) {
    const uint32_t n = uint32_t(c.num);
    disjoint(in, size, out, size_t(n) * sizeof(T));
    if (size >= BlobSize && constant::tagged(in[0])) {
        if (size != BlobSize) fail("invalid constant archive length");
        const T value = constant::unpack<T>(in, c.dimx, c.dimy, c.dimz);
        // The API permits unaligned byte buffers for decoded output.
        auto *dst = reinterpret_cast<unsigned char *>(out);
        for (uint32_t i = 0; i < n; ++i) std::memcpy(dst + size_t(i) * sizeof(T), &value, sizeof(T));
        return;
    }
    if (size < BlobSize || !WaltzBlobHeader::valid_flags(in[0]) || WaltzBlobHeader::width(in[0]) != sizeof(T))
        fail("invalid Waltz archive header");
    const bool compact = WaltzBlobHeader::repair_of(in[0]) == PweEncoding::Packed;
    const auto [lx, lz, dyadic, bz] = transform_layout(c.dimx, c.dimy, c.dimz);
    if (lx != in[1] || lz != in[2] || dyadic != bool(in[0] & 1) || bz != in[3])
        fail("archive metadata does not match the shape");
    double quantum = read_real<double>(in + BlobQuantum);
    T q = T(quantum);
    if (!(quantum > 0) || !std::isfinite(quantum) || !(q > T(0)) || !std::isfinite(q))
        fail("invalid quantum");
    uint64_t w64 = rd64(in + BlobWzpBytes);
    uint32_t np = rd32(in + BlobPweCount), nq = rd32(in + BlobQoutCount), pb = rd32(in + BlobPweBytes);
    if (w64 > UINT32_MAX || np > n || nq > n) fail("invalid section counts");
    size_t wb = size_t(w64), pi = align(add(BlobSize, wb)), pe = align(add(pi, compact ? 0 : mul(np, 4))),
           qo = align(add(pe, pb)), qv = align(add(qo, mul(nq, 4))), end = align(add(qv, mul(nq, 4)));
    if (end != size) fail("truncated archive or trailing data");
    if (!compact && pb != size_t(np) * sizeof(T)) fail("invalid native correction section");
    if (compact && (!np || pb < 8 + size_t(pw::groups(np)) * 4 ||
                    align(pb) >= align(mul(np, 4)) + align(mul(np, sizeof(T)))))
        fail("invalid compact correction section");
    Shape s{c.dimx, c.dimy, c.dimz};
    Buffers<T> b = buffers<T>(n, s, bz);
    const auto backend = select_backend<T>(mode);
    wzp_decode(in + BlobSize, wb, n, b.mag, b.sign, backend.restore != nullptr);
    if (backend.restore) {
        backend.restore(b, s, bz, q);
    } else {
        traverse(b.rank, s, bz, [&](size_t at, size_t packed) {
            const T value = T(b.mag[packed]) * q;
            b.data[at] = (b.sign[packed / 32] >> (packed % 32) & 1U) ? -value : value;
        });
    }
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
            b.errors[i] = read_real<T>(in + pe + size_t(i) * sizeof(T));
            if (!std::isfinite(b.errors[i])) fail("nonfinite correction");
        }
    }
    bool direct = false;
    if (backend.inverse) {
        // Write directly only if the synthesis cannot overflow. Each inverse
        // axis (scaling and four lifting steps) grows the infinity norm by
        // less than 32. Allow 31 bits for signed magnitudes plus headroom
        // for rounding and the final repair. Keep suspect streams in scratch
        // so the caller's output remains unchanged on failure.
        const T largest = std::numeric_limits<T>::max();
        direct = !(uintptr_t(out) % alignof(T)) && q <= std::ldexp(largest, -33 - 5 * (2 * lx + lz));
        for (uint32_t i = 0; direct && i < np; i++) direct = std::fabs(b.errors[i]) <= largest / 2;
        T *dst = direct ? out : (!dyadic && lz && lx ? b.data : b.scratch);
        backend.inverse(b, s, lx, lz, dyadic, dst);
        b.data = dst;
    } else
        waltz_cpu::transform<T, true>(b.data, b.scratch, s, lx, lz, dyadic);
    for (uint32_t i = 0; i < np; ++i) b.data[b.pidx[i]] = b.data[b.pidx[i]] - b.errors[i];
    // The direct path proved bounded synthesis and at most one bounded
    // correction per output. Only unproven reconstructions need a scan.
    if (direct) return;
    if (backend.inverse) {
        bool finite;
        if constexpr (sizeof(T) == 4)
            finite = finite_f32(b.data, n);
        else
            finite = finite_f64(b.data, n);
        if (!finite) fail("nonfinite reconstruction");
    } else
        for (uint32_t i = 0; i < n; ++i)
            if (!std::isfinite(b.data[i])) fail("nonfinite reconstruction");
    if (out != b.data) std::memcpy(out, b.data, size_t(n) * sizeof(T));
}
thread_local char last_error[256];
} // namespace

extern "C" {
const char *waltz_cpu_last_error(void) {
    return last_error;
}
int waltz_cpu_has_avx2(void) {
    return waltz_cpu_detail::best_isa() != waltz_cpu_detail::Isa::Scalar;
}
size_t waltz_cpu_max_compressed_bytes(const waltz_cpu_config *c) {
    try {
        const Config config = validate(c, true);
        if (c->absolute_error == 0) return BlobSize;
        return archive_capacity(config.num, config.type);
    } catch (...) {
        return 0;
    }
}
int waltz_cpu_compress(const waltz_cpu_config *c, const void *input, void *archive,
                       size_t cap, size_t *written) {
    if (written) *written = 0;
    try {
        if (!input || !archive || !written) fail("null argument");
        last_error[0] = 0;
        const Config config = validate(c, true);
        if (reinterpret_cast<uintptr_t>(input) % unsigned(c->type))
            fail("input must have native type alignment");
        *written =
            c->type == FP32
                ? encode(config, static_cast<const float *>(input), static_cast<uint8_t *>(archive), cap, c->backend)
                : encode(config, static_cast<const double *>(input), static_cast<uint8_t *>(archive), cap, c->backend);
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(last_error, sizeof(last_error), "%s", e.what());
        return -1;
    } catch (...) {
        std::snprintf(last_error, sizeof(last_error), "unknown compression error");
        return -1;
    }
}
int waltz_cpu_decompress(const waltz_cpu_config *c, const void *archive, size_t bytes,
                         void *output, size_t output_bytes) {
    try {
        if (!archive || !output) fail("null argument");
        last_error[0] = 0;
        const Config config = validate(c, false);
        if (output_bytes < config.bytes()) fail("output capacity too small");
        if (c->type == FP32)
            decode(config, static_cast<const uint8_t *>(archive), bytes, static_cast<float *>(output), c->backend);
        else
            decode(config, static_cast<const uint8_t *>(archive), bytes, static_cast<double *>(output), c->backend);
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(last_error, sizeof(last_error), "%s", e.what());
        return -1;
    } catch (...) {
        std::snprintf(last_error, sizeof(last_error), "unknown decompression error");
        return -1;
    }
}
}

namespace WALTZ::cpu {

size_t archive_size_limit(const Config& c) {
    return archive_capacity(checked_count(c, false), c.type);
}

size_t compressed_buffer_capacity(const Config& c) {
    const uint32_t n = checked_count(c, true);
    if (c.errorBoundMode == WALTZ_ABS && c.absErrorBound == 0) return BlobSize;
    return archive_capacity(n, c.type);
}

template<class T>
double value_range(const T* input, size_t n) {
    if (!input || uintptr_t(input) % alignof(T) || !n || n > SIZE_MAX / sizeof(T))
        throw std::invalid_argument("Expected a nonempty CPU array");
    T lo = input[0], hi = input[0];
    const auto extrema = waltz_cpu_detail::select_backend<T>(WALTZ_CPU_AUTO).extrema;
    size_t i = extrema ? extrema(input, n, lo, hi) : 0;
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

template<class T>
size_t compress(const Config& c, const T* input, char* archive, size_t capacity) {
    c.checkType<T>();
    checked_count(c, true);
    if (!input || uintptr_t(input) % alignof(T) || !archive)
        throw std::invalid_argument("Expected aligned CPU input and an archive buffer");
    return encode(c, input, reinterpret_cast<uint8_t*>(archive), capacity, WALTZ_CPU_AUTO);
}

template<class T>
size_t decompress(const Config& c, const char* archive, size_t bytes, T* output) {
    c.checkType<T>();
    checked_count(c, false);
    if (!archive || !output) throw std::invalid_argument("Missing CPU decode buffer");
    decode(c, reinterpret_cast<const uint8_t*>(archive), bytes, output, WALTZ_CPU_AUTO);
    return c.bytes();
}

template double value_range<float>(const float*, size_t);
template double value_range<double>(const double*, size_t);
template size_t compress<float>(const Config&, const float*, char*, size_t);
template size_t compress<double>(const Config&, const double*, char*, size_t);
template size_t decompress<float>(const Config&, const char*, size_t, float*);
template size_t decompress<double>(const Config&, const char*, size_t, double*);
} // namespace WALTZ::cpu
