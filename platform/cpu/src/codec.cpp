#include "waltz_cpu.h"
#include "waltz.hpp"
#include "backend.hpp"
#include "transform.hpp"
#include "wzp_cpu.hpp"
#include "quantize_avx2.hpp"
#include "morton_decode_avx2.hpp"
#include "repair_avx2.hpp"
#include "format/Blob.hpp"
#include "format/Constant.hpp"
#include "packed_pwe.hpp"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif

// The workspace caches one aligned allocation and eight bounded Morton tables.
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
struct FPGuard {
    fenv_t old;
#if defined(__x86_64__) || defined(__i386__)
    unsigned csr;
#endif
    FPGuard() {
        if (std::fegetenv(&old)) fail("cannot save floating point environment");
#if defined(__x86_64__) || defined(__i386__)
        csr = _mm_getcsr();
#endif
        if (std::fesetround(FE_TONEAREST)) fail("cannot set nearest-even rounding");
#if defined(__x86_64__) || defined(__i386__)
        _mm_setcsr(_mm_getcsr() & ~unsigned((1U << 15) | (1U << 6)));
#endif
    }
    ~FPGuard() {
        std::fesetenv(&old);
#if defined(__x86_64__) || defined(__i386__)
        _mm_setcsr(csr);
#endif
    }
};
uint32_t checked_count(const Config& config) {
    if (config.bytes() > UINT32_MAX) fail("volume exceeds section limits");
    return uint32_t(config.num);
}
uint32_t validate(const waltz_cpu_config *c, bool encoding) {
    if (!c) fail("missing CPU configuration");
    Config config(c->nx, c->ny, c->nz);
    config.type = c->type;
    if (encoding) {
        config.absErrorBound = c->absolute_error;
        config.validate();
    }
    if (c->backend < WALTZ_CPU_AUTO || c->backend > WALTZ_CPU_AVX2) fail("invalid backend");
    if (c->backend == WALTZ_CPU_AVX2 && waltz_cpu_detail::best_isa() == waltz_cpu_detail::Isa::Scalar)
        fail("AVX2/FMA and BMI2 backend unavailable");
    return checked_count(config);
}
size_t archive_capacity(uint32_t n, waltz_type type) {
    size_t z = add(BlobSize, align(wzp_max_bytes(n)));
    z = add(z, align(mul(n, unsigned(type))));
    for (int i = 0; i < 3; ++i) z = add(z, align(mul(n, 4)));
    return z;
}
bool use_avx(const waltz_cpu_config &c) {
    return c.backend != WALTZ_CPU_SCALAR && best_isa() != Isa::Scalar;
}
void disjoint(const void *a, size_t as, const void *b, size_t bs) {
    uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    if (as > UINTPTR_MAX - x || bs > UINTPTR_MAX - y) fail("pointer range overflow");
    if (x < y + bs && y < x + as) fail("input and output must not overlap");
}
uint8_t levels(uint32_t n) {
    uint8_t l = 0;
    while (n > 8 && l < 5) {
        n = n / 2 + n % 2;
        ++l;
    }
    return l;
}
uint32_t zband(Shape d, uint8_t lz, bool dyadic) {
    if (dyadic) return std::min(16U, (d.nz + ((1U << lz) - 1U)) >> lz);
    if (d.nz < 4) return d.nz;
    uint64_t blocks = uint64_t((d.nx + 15U) / 16) * ((d.ny + 15U) / 16);
    uint64_t full = uint64_t(d.nx / 16) * (d.ny / 16);
    return (blocks - full) * 32 >= blocks ? 4 : 2;
}
uint16_t morton(uint32_t x, uint32_t y, uint32_t z, uint32_t nx, uint32_t ny, uint32_t nz) {
    uint32_t rank = 0;
    while (nx > 1 || ny > 1 || nz > 1) {
        uint32_t sx[2] = {nx - nx / 2, nx / 2}, sy[2] = {ny - ny / 2, ny / 2}, sz[2] = {nz - nz / 2, nz / 2};
        unsigned cx = x >= sx[0], cy = y >= sy[0], cz = z >= sz[0];
        if (cz) rank += sz[0] * nx * ny;
        if (cy) rank += sz[cz] * sy[0] * nx;
        if (cx) rank += sz[cz] * sy[cy] * sx[0];
        if (cx) x -= sx[0];
        if (cy) y -= sy[0];
        if (cz) z -= sz[0];
        nx = sx[cx];
        ny = sy[cy];
        nz = sz[cz];
    }
    return uint16_t(rank);
}
void ranks(waltz_cpu_workspace &w, Shape d, uint32_t bz) {
    if (w.nx == d.nx && w.ny == d.ny && w.nz == d.nz && w.bz == bz) return;
    for (unsigned s = 0; s < 8; ++s) {
        uint32_t nx = s & 1 ? d.nx % 16 : 16, ny = s & 2 ? d.ny % 16 : 16, nz = s & 4 ? d.nz % bz : bz;
        for (uint32_t z = 0; z < nz; ++z)
            for (uint32_t y = 0; y < ny; ++y)
                for (uint32_t x = 0; x < nx; ++x)
                    w.rank[s * 8192 + (z * ny + y) * nx + x] = morton(x, y, z, nx, ny, nz);
    }
    w.nx = d.nx;
    w.ny = d.ny;
    w.nz = d.nz;
    w.bz = bz;
}
template <class F> void traverse(waltz_cpu_workspace &w, Shape d, uint32_t bz, F fn) {
    ranks(w, d, bz);
    size_t base = 0, plane = size_t(d.nx) * d.ny;
    for (uint32_t z0 = 0; z0 < d.nz; z0 += bz)
        for (uint32_t y0 = 0; y0 < d.ny; y0 += 16)
            for (uint32_t x0 = 0; x0 < d.nx; x0 += 16) {
                uint32_t nx = std::min(16U, d.nx - x0), ny = std::min(16U, d.ny - y0),
                         nz = std::min(bz, d.nz - z0);
                unsigned s = unsigned(nx != 16) | (unsigned(ny != 16) << 1) | (unsigned(nz != bz) << 2);
                const uint16_t *r = w.rank + s * 8192;
                for (uint32_t z = 0; z < nz; ++z)
                    for (uint32_t y = 0; y < ny; ++y)
                        for (uint32_t x = 0; x < nx; ++x)
                            fn((z0 + z) * plane + size_t(y0 + y) * d.nx + x0 + x,
                               base + r[(z * ny + y) * nx + x]);
                base += size_t(nx) * ny * nz;
            }
}
template <class T>
void inverse_reorder(waltz_cpu_workspace &w, Shape d, uint32_t bz, const uint16_t *mag, const uint32_t *sign,
                     T *output, T q, bool avx) {
    ranks(w, d, bz);
    size_t base = 0, plane = size_t(d.nx) * d.ny;
    for (uint32_t z0 = 0; z0 < d.nz; z0 += bz)
        for (uint32_t y0 = 0; y0 < d.ny; y0 += 16)
            for (uint32_t x0 = 0; x0 < d.nx; x0 += 16) {
                const uint32_t nx = std::min(16U, d.nx - x0), ny = std::min(16U, d.ny - y0),
                               nz = std::min(bz, d.nz - z0);
                const unsigned s = unsigned(nx != 16) | (unsigned(ny != 16) << 1) | (unsigned(nz != bz) << 2);
                const uint16_t *r = w.rank + s * 8192;
                T *tile = output + size_t(z0) * plane + size_t(y0) * d.nx + x0;
                bool done = false;
                if (avx) {
                    if constexpr (sizeof(T) == 4)
                        done = morton_decode_f32(r, mag + base, sign, base, tile, d.nx, plane, nx, ny, nz, q);
                    else
                        done = morton_decode_f64(r, mag + base, sign, base, tile, d.nx, plane, nx, ny, nz, q);
                }
                if (!done)
                    for (uint32_t z = 0; z < nz; ++z)
                        for (uint32_t y = 0; y < ny; ++y)
                            for (uint32_t x = 0; x < nx; ++x) {
                                const size_t packed = base + r[(z * ny + y) * nx + x];
                                T v = T(mag[packed]) * q;
                                tile[size_t(z) * plane + size_t(y) * d.nx + x] =
                                    (sign[packed / 32] >> (packed % 32) & 1U) ? -v : v;
                            }
                base += size_t(nx) * ny * nz;
            }
}
template <class T> Buffers<T> buffers(waltz_cpu_workspace &w, uint32_t n, Shape d) {
    size_t sizes[] = {mul(n, sizeof(T)),
                      mul(waltz_cpu::workspace_elements(d), sizeof(T)),
                      mul(n, sizeof(T)),
                      mul(n, 2),
                      mul((size_t(n) + 31) / 32, 4),
                      mul(n, 4),
                      mul(n, 4),
                      mul(n, 4),
                      n};
    size_t total = 0;
    for (size_t s : sizes) total = add(total, align(s, 64));
    if (total > w.capacity) {
        void *p = std::aligned_alloc(64, align(total, 64));
        if (!p) throw std::bad_alloc();
        std::free(w.memory);
        w.memory = p;
        w.capacity = total;
    }
    uint8_t *p = static_cast<uint8_t *>(w.memory);
    void *starts[9];
    for (unsigned i = 0; i < 9; ++i) {
        starts[i] = p;
        p += align(sizes[i], 64);
    }
    return {static_cast<T *>(starts[0]),        static_cast<T *>(starts[1]),
            static_cast<T *>(starts[2]),        static_cast<uint16_t *>(starts[3]),
            static_cast<uint32_t *>(starts[4]), static_cast<uint32_t *>(starts[5]),
            static_cast<uint32_t *>(starts[6]), static_cast<uint32_t *>(starts[7]),
            static_cast<uint8_t *>(starts[8])};
}
template <class T>
void transform(T *data, T *tmp, Shape s, uint8_t lx, uint8_t lz, bool dyadic, bool avx, bool inverse) {
    if constexpr (sizeof(T) == 4) {
        if (inverse)
            waltz_cpu::inverse_f32(data, tmp, s, lx, lz, dyadic, avx);
        else
            waltz_cpu::forward_f32(data, tmp, s, lx, lz, dyadic, avx);
    } else {
        if (inverse)
            waltz_cpu::inverse_f64(data, tmp, s, lx, lz, dyadic, avx);
        else
            waltz_cpu::forward_f64(data, tmp, s, lx, lz, dyadic, avx);
    }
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
size_t encode(waltz_cpu_workspace &w, const waltz_cpu_config &c, const T *input, uint8_t *out, size_t cap,
              uint32_t n) {
    if (c.absolute_error == 0) {
        static_assert(BlobSize == constant::size);
        if (cap < BlobSize) fail("archive capacity too small");
        const T first = input[0];
        if (!std::isfinite(first) || !std::all_of(input + 1, input + n, [first](T v) { return v == first; }))
            fail("zero bound requires a finite constant field");
        constant::pack(out, first, c.nx, c.ny, c.nz);
        return BlobSize;
    }
    Shape s{c.nx, c.ny, c.nz};
    auto b = buffers<T>(w, n, s);
    bool avx = use_avx(c);
    uint8_t lx = levels(std::min(c.nx, c.ny)), lz = levels(c.nz);
    bool dyadic = lx == lz;
    uint32_t bz = zband(s, lz, dyadic);
    double quantum = 1.5 * c.absolute_error;
    T q = T(quantum), inv = T(1.0 / quantum);
    if (!(q > T(0)) || !std::isfinite(q) || !std::isfinite(inv))
        fail("quantum not representable in native type");
    uint32_t nq = 0, np = 0;
    const auto backend = select_backend<T>(c.backend);
    if (backend.forward) {
        ranks(w, s, bz);
        backend.forward(w, b, s, bz, lx, lz, dyadic, input, q, inv, c.absolute_error, nq, np);
    } else {
        for (uint32_t i = 0; i < n; ++i)
            if (!std::isfinite(input[i])) fail("nonfinite input is unsupported");
        std::memcpy(b.data, input, size_t(n) * sizeof(T));
        transform(b.data, b.scratch, s, lx, lz, dyadic, avx, false);
        std::memset(b.sign, 0, ((size_t(n) + 31) / 32) * 4);
        traverse(w, s, bz, [&](size_t at, size_t packed) {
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
        transform(b.data, b.scratch, s, lx, lz, dyadic, false, true);
        const T threshold = T(c.absolute_error);
        for (uint32_t i = 0; i < n; ++i) {
            const T value = b.data[i], error = value - input[i], magnitude = std::fabs(error);
            if (!std::isfinite(error)) fail("nonfinite synthesis/correction unsupported in portable profile");
            if (magnitude < threshold ||
                (magnitude == threshold && within_bound(double(value), double(input[i]), c.absolute_error)))
                continue;
            if (!within_bound(double(T(value - error)), double(input[i]), c.absolute_error))
                fail("native repair cannot meet strict bound for this input");
            b.pidx[np] = i;
            b.errors[np++] = error;
        }
    }
    // Match the existing GPU's finite auxiliary-buffer domain explicitly.
    if (nq > (1U << 20) || np > (1U << 22)) fail("portable GPU side-channel capacity exceeded");
    if (cap < BlobSize) fail("archive capacity too small");
    size_t wb = wzp_encode(b.mag, b.sign, n, out + BlobSize, cap - BlobSize, avx);
    const double repair_step = c.absolute_error * 1.875;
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
void decode(waltz_cpu_workspace &w, const waltz_cpu_config &c, const uint8_t *in, size_t size, T *out,
            uint32_t n) {
    if (size >= BlobSize && constant::tagged(in[0])) {
        if (size != BlobSize) fail("invalid constant archive length");
        const T value = constant::unpack<T>(in, c.nx, c.ny, c.nz);
        // The API permits unaligned byte buffers for decoded output.
        auto *dst = reinterpret_cast<unsigned char *>(out);
        for (uint32_t i = 0; i < n; ++i) std::memcpy(dst + size_t(i) * sizeof(T), &value, sizeof(T));
        return;
    }
    if (size < BlobSize || !WaltzBlobHeader::valid_flags(in[0]) || WaltzBlobHeader::width(in[0]) != sizeof(T))
        fail("invalid Waltz archive header");
    const bool compact = WaltzBlobHeader::repair_of(in[0]) == PweEncoding::Packed;
    uint8_t lx = in[1], lz = in[2], bz = in[3];
    bool dyadic = in[0] & 1;
    if (lx != levels(std::min(c.nx, c.ny)) || lz != levels(c.nz) || dyadic != (lx == lz) ||
        bz != zband({c.nx, c.ny, c.nz}, lz, dyadic))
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
    Shape s{c.nx, c.ny, c.nz};
    auto b = buffers<T>(w, n, s);
    const bool avx = use_avx(c);
    wzp_decode(in + BlobSize, wb, n, b.mag, b.sign, avx);
    const auto backend = select_backend<T>(c.backend);
    if (backend.restore) {
        ranks(w, s, bz);
        backend.restore(w, b, s, bz, q);
    } else
        inverse_reorder(w, s, bz, b.mag, b.sign, b.data, q, false);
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
        transform(b.data, b.scratch, s, lx, lz, dyadic, false, true);
    for (uint32_t i = 0; i < np; ++i) b.data[b.pidx[i]] = b.data[b.pidx[i]] - b.errors[i];
    // The direct path proved bounded synthesis and at most one bounded
    // correction per output. Only unproven reconstructions need a scan.
    if (direct) return;
    if (avx) {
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
void error(waltz_cpu_workspace *w, const char *s) {
    if (w) std::snprintf(w->error, sizeof(w->error), "%s", s);
}
}
extern "C" {
waltz_cpu_workspace *waltz_cpu_create(void) {
    return static_cast<waltz_cpu_workspace *>(std::calloc(1, sizeof(waltz_cpu_workspace)));
}
void waltz_cpu_destroy(waltz_cpu_workspace *w) {
    if (w) {
        std::free(w->memory);
        std::free(w);
    }
}
const char *waltz_cpu_last_error(const waltz_cpu_workspace *w) {
    return w ? w->error : "null workspace";
}
int waltz_cpu_has_avx2(void) {
    return waltz_cpu_detail::best_isa() != waltz_cpu_detail::Isa::Scalar;
}
size_t waltz_cpu_max_compressed_bytes(const waltz_cpu_config *c) {
    try {
        uint32_t n = validate(c, true);
        if (c->absolute_error == 0) return BlobSize;
        return archive_capacity(n, c->type);
    } catch (...) {
        return 0;
    }
}
int waltz_cpu_compress(waltz_cpu_workspace *w, const waltz_cpu_config *c, const void *input, void *archive,
                       size_t cap, size_t *written) {
    if (written) *written = 0;
    try {
        if (!w || !input || !archive || !written) fail("null argument");
        w->error[0] = 0;
        uint32_t n = validate(c, true);
        if (reinterpret_cast<uintptr_t>(input) % unsigned(c->type))
            fail("input must have native type alignment");
        disjoint(input, size_t(n) * unsigned(c->type), archive, cap);
        FPGuard guard;
        *written =
            c->type == FP32
                ? encode(*w, *c, static_cast<const float *>(input), static_cast<uint8_t *>(archive), cap, n)
                : encode(*w, *c, static_cast<const double *>(input), static_cast<uint8_t *>(archive), cap, n);
        return 0;
    } catch (const std::exception &e) {
        error(w, e.what());
        return -1;
    } catch (...) {
        error(w, "unknown compression error");
        return -1;
    }
}
int waltz_cpu_decompress(waltz_cpu_workspace *w, const waltz_cpu_config *c, const void *archive, size_t bytes,
                         void *output, size_t output_bytes) {
    try {
        if (!w || !archive || !output) fail("null argument");
        w->error[0] = 0;
        uint32_t n = validate(c, false);
        size_t needed = size_t(n) * unsigned(c->type);
        if (output_bytes < needed) fail("output capacity too small");
        disjoint(archive, bytes, output, needed);
        FPGuard guard;
        if (c->type == FP32)
            decode(*w, *c, static_cast<const uint8_t *>(archive), bytes, static_cast<float *>(output), n);
        else
            decode(*w, *c, static_cast<const uint8_t *>(archive), bytes, static_cast<double *>(output), n);
        return 0;
    } catch (const std::exception &e) {
        error(w, e.what());
        return -1;
    } catch (...) {
        error(w, "unknown decompression error");
        return -1;
    }
}
}

namespace WALTZ::cpu {
namespace {
waltz_cpu_workspace* workspace() {
    static thread_local std::unique_ptr<waltz_cpu_workspace, decltype(&waltz_cpu_destroy)>
        cached(waltz_cpu_create(), waltz_cpu_destroy);
    if (!cached) throw std::bad_alloc();
    return cached.get();
}
} // namespace

size_t archive_size_limit(const Config& c) {
    return archive_capacity(checked_count(c), c.type);
}

size_t compressed_buffer_capacity(const Config& c) {
    c.validate();
    const uint32_t n = checked_count(c);
    if (c.errorBoundMode == WALTZ_ABS && c.absErrorBound == 0) return BlobSize;
    return archive_capacity(n, c.type);
}

template<class T>
Config resolve(const Config& c, const T* input) {
    c.checkType<T>();
    c.validate();
    const uint32_t n = checked_count(c);
    if (!input || uintptr_t(input) % alignof(T))
        throw std::invalid_argument("Expected aligned CPU input");
    if (c.errorBoundMode == WALTZ_ABS) return c;
    FPGuard guard;
    const auto extrema = std::minmax_element(input, input + n);
    return c.resolved(*extrema.first, *extrema.second);
}

template<class T>
size_t compress(const Config& c, const T* input, char* archive, size_t capacity) {
    const auto resolved = resolve(c, input);
    const waltz_cpu_config cfg{c.dimx, c.dimy, c.dimz, c.type, resolved.absErrorBound, WALTZ_CPU_AUTO};
    auto* ws = workspace();
    size_t written = 0;
    if (waltz_cpu_compress(ws, &cfg, input, archive, capacity, &written))
        throw std::runtime_error(waltz_cpu_last_error(ws));
    return written;
}

template<class T>
size_t decompress(const Config& c, const char* archive, size_t bytes, T* output) {
    c.checkType<T>();
    const size_t required = c.bytes();
    const waltz_cpu_config cfg{c.dimx, c.dimy, c.dimz, c.type, 0, WALTZ_CPU_AUTO};
    auto* ws = workspace();
    if (waltz_cpu_decompress(ws, &cfg, archive, bytes, output, required))
        throw std::runtime_error(waltz_cpu_last_error(ws));
    return required;
}

template Config resolve<float>(const Config&, const float*);
template Config resolve<double>(const Config&, const double*);
template size_t compress<float>(const Config&, const float*, char*, size_t);
template size_t compress<double>(const Config&, const double*, char*, size_t);
template size_t decompress<float>(const Config&, const char*, size_t, float*);
template size_t decompress<double>(const Config&, const char*, size_t, double*);
} // namespace WALTZ::cpu
