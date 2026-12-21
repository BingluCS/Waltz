#include "backend.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include "blocked_transform.hpp"

namespace waltz_cpu_detail::simd {
[[noreturn]] static void fail(const char *s) {
    throw std::runtime_error(s);
}
using U = uint32_t;
using H = uint16_t;
// Workers own whole XY brick rows. A clipped brick can share its
// first or last sign word with a neighbor. Only those words need an OR.
template <class T> U pack_q(Buffers<T> b, const WaltzConfig& cfg, U bz, T q, T inv) {
    const U n = U(cfg.num);
    size_t plane = size_t(cfg.dimx) * cfg.dimy;
    U bx = (cfg.dimx + 15) / 16, by = (cfg.dimy + 15) / 16, bricks = bx * by * ((cfg.dimz + bz - 1) / bz);
    auto live = tile::activity.nz.data();

    int bad = 0;
    auto codes = reinterpret_cast<int32_t *>(b.scratch);
    std::vector<std::vector<std::pair<U, U>>> excess(omp_get_max_threads());
#pragma omp parallel reduction(| : bad)
    {
#pragma omp for schedule(static)
        for (size_t i = 0; i < (size_t(n) + 31) / 32; i += 8192)
            memset(b.sign + i, 0, 4 * std::min<size_t>(8192, (size_t(n) + 31) / 32 - i));
        auto &ex = excess[omp_get_thread_num()];
#pragma omp for schedule(static)
        for (U row = 0; row < bricks / bx; row++) {
            U y0 = row % by * 16, z0 = row / by * bz;
            U h = std::min(16U, cfg.dimy - y0), dep = std::min(bz, cfg.dimz - z0);
            for (U z = 0; z < dep; z++) {
                size_t a = plane * (z0 + z) + size_t(cfg.dimx) * y0;
                U len = cfg.dimx * h;
                bad |= !quantize(b.data + a, len, q, inv, codes + a);
            }
            if (bad) continue; // The quantizer may have stopped before filling codes.
            for (U x0 = 0; x0 < cfg.dimx; x0 += 16) {
                U dx = std::min(16U, cfg.dimx - x0), dy = std::min(16U, cfg.dimy - y0), dz = std::min(bz, cfg.dimz - z0);
                size_t base = plane * z0 + size_t(y0) * cfg.dimx * dz + size_t(x0) * dy * dz;
                U slot = (dx != 16) + 2 * (dy != 16) + 4 * (dz != bz), len = dx * dy * dz, shift = base & 31;
                const H *ranks = b.rank + 8192 * slot;
                H *dst = b.mag + base;
                memset(dst, 0, len * 2);
                U any = 0;
                U sign[129];
                memset(sign, 0, 4 * ((len + shift + 31) / 32));
                for (U z = 0; z < dz; z++)
                    for (U y = 0; y < dy; y++) {
                        size_t at = plane * (z + z0) + size_t(y + y0) * cfg.dimx + x0;
                        auto r = ranks + (z * dy + y) * dx;
                        int32_t *v = codes + at;
#ifdef __AVX512F__
                        if (dx == 16 && !(y & 1) && y + 1 < dy) {
                            auto a0 = _mm512_loadu_si512(v), a1 = _mm512_loadu_si512(v + cfg.dimx);
                            auto mask =
                                _mm512_test_epi32_mask(_mm512_or_si512(a0, a1), _mm512_or_si512(a0, a1));
                            if (!mask) {
                                y++;
                                continue;
                            }
                            auto m0 = _mm512_abs_epi32(a0), m1 = _mm512_abs_epi32(a1);
                            auto over =
                                _mm512_cmpgt_epi32_mask(_mm512_max_epi32(m0, m1), _mm512_set1_epi32(65535));
                            // Morton ranks of even and odd X are consecutive. Each lane
                            // writes two u16 magnitudes in one 32-bit scatter.
                            if (!over) {
                                any |= mask;
                                auto indices =
                                    _mm512_and_si512(_mm512_loadu_si512(r), _mm512_set1_epi32(65535));
                                auto values =
                                    _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(m0)),
                                                       _mm512_cvtepi32_epi16(m1), 1);
                                _mm512_mask_i32scatter_epi32(dst, _mm512_test_epi32_mask(values, values),
                                                             indices, values, 2);
                                U neg = U(_mm512_movepi32_mask(a0)) | (U(_mm512_movepi32_mask(a1)) << 16);
                                while (neg) {
                                    U b = r[__builtin_ctz(neg)] + shift;
                                    neg &= neg - 1;
                                    sign[b >> 5] |= 1u << (b & 31);
                                }
                                ++y;
                                continue;
                            }
                        }
#endif
                        U nz;
                        if (dx == 16) {
#ifdef __AVX512F__
                            nz = _mm512_test_epi32_mask(_mm512_loadu_si512(v), _mm512_loadu_si512(v));
#else
                            auto z0 = _mm256_setzero_si256();
                            auto m0 = _mm256_cmpeq_epi32(z0, _mm256_loadu_si256((__m256i *)v));
                            auto m1 = _mm256_cmpeq_epi32(z0, _mm256_loadu_si256((__m256i *)(v + 8)));
                            nz = 65535 ^ (_mm256_movemask_ps(_mm256_castsi256_ps(m0)) |
                                          (_mm256_movemask_ps(_mm256_castsi256_ps(m1)) << 8));
#endif
                        } else
                            nz = (1u << dx) - 1;
                        any |= nz;
                        while (nz) {
                            U j = __builtin_ctz(nz);
                            nz &= nz - 1;
                            int t = v[j];
                            U m = std::abs(t), a = r[j];
                            dst[a] = std::min(65535U, m);
                            sign[(a + shift) >> 5] |= U(t < 0) << ((a + shift) & 31);
                            if (m > 65535) ex.emplace_back(at + j, m);
                        }
                    }
                live[row * bx + x0 / 16] = any != 0;
                U *sg = b.sign + (base >> 5);
                for (U j = 0; j < (len + shift + 31) / 32; j++) {
                    if ((shift && j == 0) || 32 * (j + 1) > len + shift)
                        __atomic_fetch_or(sg + j, sign[j], __ATOMIC_RELAXED);
                    else
                        sg[j] = sign[j];
                }
            }
        }
    }
    if (bad) fail("coefficient out of domain");
    U nq = 0;
    for (auto &v : excess)
        for (auto p : v) {
            b.qidx[nq] = p.first;
            b.qval[nq++] = p.second;
        }
    return nq;
}
template <class T> struct Repair {
    const T *in;
    T *rec;
    double bound;
    Buffers<T> b;
    U n;
    int bx;
    std::vector<U> counts;
    std::atomic<bool> bad{false};
    Repair(const T *in, T *rec, double d, Buffers<T> b, U n, int x)
        : in(in), rec(rec), bound(d), b(b), n(n), bx(x), counts((size_t(n) + x - 1) / x) {}
    void collect(U off, U count, U slot) {
        U m = 0;
        if (collect_repairs(in + off, rec + off, count, bound, b.pidx + off, b.errors + off, &m)) {
            for (U i = 0; i < m; i++) b.pidx[off + i] += off;
        } else {
            m = 0;
            for (U i = off; i < off + count; i++) {
                T v = rec[i], e = v - in[i];
                if (!std::isfinite(e)) {
                    bad = true;
                    break;
                }
                if (std::fabs(e) < T(bound) || (std::fabs(e) == T(bound) && within_bound(v, in[i], bound)))
                    continue;
                if (!within_bound(T(v - e), in[i], bound)) {
                    bad = true;
                    break;
                }
                b.pidx[off + m] = i;
                b.errors[off + m++] = e;
            }
        }
        counts[slot] = m;
    }
    U merge(U stride) {
        if (bad.load()) fail("nonfinite or unrecoverable repair");
        U np = 0, cols = tile::ceildiv(stride, bx);
        for (U j = 0; j < counts.size(); j++)
            if (U m = counts[j]) {
                U off = j / cols * stride + j % cols * bx;
                memmove(b.pidx + np, b.pidx + off, 4 * m);
                memmove(b.errors + np, b.errors + off, sizeof(T) * m);
                np += m;
            }
        return np;
    }
};
template <class T>
void inverse_reorder(const uint16_t *ranks, const WaltzConfig& cfg, uint32_t bz, const uint16_t *mag, const uint32_t *sign,
                     T *output, T q) {
    size_t plane = size_t(cfg.dimx) * cfg.dimy;
    uint32_t bx = (cfg.dimx + 15) / 16, by = (cfg.dimy + 15) / 16, bricks = bx * by * ((cfg.dimz + bz - 1) / bz);
    auto live = tile::activity.nz.data();
#pragma omp parallel for schedule(static)
    for (uint32_t k = 0; k < bricks; k++) {
        uint32_t x0 = k % bx * 16, y0 = k / bx % by * 16, z0 = k / (bx * by) * bz;
        uint32_t dy = std::min(16U, cfg.dimy - y0), dz = std::min(bz, cfg.dimz - z0);
        size_t base = plane * z0 + size_t(y0) * cfg.dimx * dz + size_t(x0) * dy * dz;
        const uint32_t nx = std::min(16U, cfg.dimx - x0), ny = std::min(16U, cfg.dimy - y0),
                       nz = std::min(bz, cfg.dimz - z0);
        const unsigned s = unsigned(nx != 16) | (unsigned(ny != 16) << 1) | (unsigned(nz != bz) << 2);
        const uint16_t *r = ranks + s * 8192;
        T *tile = output + size_t(z0) * plane + size_t(y0) * cfg.dimx + x0;
        live[k] = 1;
        bool done = false;
        {
#ifdef __AVX512F__
            if (nx == 16 && ny % 2 == 0) {
                __m512i acc = _mm512_setzero_si512();
                for (uint32_t j = 0; j < nx * ny * nz; j += 32)
                    acc = _mm512_or_si512(acc, _mm512_loadu_si512(mag + base + j));
                if (!_mm512_test_epi64_mask(acc, acc)) {
                    live[k] = 0;
                    for (uint32_t z = 0; z < nz; z++)
                        for (uint32_t y = 0; y < ny; y++)
                            memset(tile + plane * z + cfg.dimx * y, 0, 16 * sizeof(T));
                    continue;
                }
                // For a power-of-two X extent inside a brick, every even/odd
                // X pair is adjacent in Morton order. Gather *pairs*, never
                // read past the last u16. Read bit pairs only on aligned bases.
                if (!(base & 31)) {
                    for (uint32_t z = 0; z < nz; z++)
                        for (uint32_t y = 0; y < ny; y += 2) {
                            auto rank = _mm512_and_si512(_mm512_loadu_si512(r + (z * ny + y) * 16),
                                                         _mm512_set1_epi32(65535));
                            auto val = _mm512_i32gather_epi32(rank, mag + base, 2);
                            auto word =
                                _mm512_i32gather_epi32(_mm512_srli_epi32(rank, 5), sign + base / 32, 4);
                            auto pair =
                                _mm512_srlv_epi32(word, _mm512_and_si512(rank, _mm512_set1_epi32(31)));
                            auto neg = _mm512_movepi16_mask(_mm512_or_si512(
                                _mm512_slli_epi32(_mm512_and_si512(pair, _mm512_set1_epi32(1)), 15),
                                _mm512_slli_epi32(pair, 30)));
                            for (int h = 0; h < 2; h++) {
                                auto u = _mm512_cvtepu16_epi32(h ? _mm512_extracti64x4_epi64(val, 1)
                                                                 : _mm512_castsi512_si256(val));
                                auto c = _mm512_mask_sub_epi32(u, neg >> (16 * h), _mm512_setzero_si512(), u);
                                T *p = tile + plane * z + cfg.dimx * (y + h);
                                if constexpr (sizeof(T) == 4)
                                    _mm512_storeu_ps(p,
                                                     _mm512_mul_ps(_mm512_cvtepi32_ps(c), _mm512_set1_ps(q)));
                                else {
                                    _mm512_storeu_pd(
                                        p, _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_castsi512_si256(c)),
                                                         _mm512_set1_pd(q)));
                                    _mm512_storeu_pd(
                                        p + 8,
                                        _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(c, 1)),
                                                      _mm512_set1_pd(q)));
                                }
                            }
                        }
                    continue;
                }
#else
            __m256i acc = _mm256_setzero_si256();
            if (nx == 16) {
                for (uint32_t j = 0; j < nx * ny * nz; j += 16)
                    acc = _mm256_or_si256(acc, _mm256_loadu_si256((__m256i *)(mag + base + j)));
                if (_mm256_testz_si256(acc, acc)) {
                    live[k] = 0;
                    for (uint32_t z = 0; z < nz; z++)
                        for (uint32_t y = 0; y < ny; y++)
                            memset(tile + plane * z + cfg.dimx * y, 0, 16 * sizeof(T));
                    continue;
                }
#endif
            }
            done = morton_decode(r, mag + base, sign, base, tile, cfg.dimx, plane, nx, ny, nz, q);
        }
        if (!done)
            for (uint32_t z = 0; z < nz; ++z)
                for (uint32_t y = 0; y < ny; ++y)
                    for (uint32_t x = 0; x < nx; ++x) {
                        const size_t packed = base + r[(z * ny + y) * nx + x];
                        T v = T(mag[packed]) * q;
                        tile[size_t(z) * plane + size_t(y) * cfg.dimx + x] =
                            (sign[packed / 32] >> (packed % 32) & 1U) ? -v : v;
                    }
    }
}

template <class T>
void forward(Buffers<T> b, const WaltzConfig& cfg, U bz, int lx, int lz, bool dyadic, const T *input,
             T q, T inv, double bound, U &nq, U &np) {
    const U n = U(cfg.num);
    // Repair values are collected only after both transforms finish.
    tile::run<T, false>(input, b.data, b.scratch, cfg, lx, lz, dyadic, tile::NoHook{}, nullptr, b.errors);
    tile::activity.init(cfg, bz);
    nq = pack_q(b, cfg, bz, q, inv);
    T *target = (!dyadic && lz && lx) ? b.data : b.scratch;
    tile::run<T, true>(b.data, b.data, b.scratch, cfg, lx, lz, dyadic, tile::NoHook{}, target, b.errors);
    constexpr U chunk = 65536;
    Repair<T> r(input, target, bound, b, n, chunk);
#pragma omp parallel for schedule(static)
    for (size_t j = 0; j < r.counts.size(); j++) r.collect(j * chunk, std::min<U>(chunk, n - j * chunk), j);
    np = r.merge(chunk);
}
template <class T> void restore(Buffers<T> b, const WaltzConfig& cfg, U bz, T q) {
    tile::activity.init(cfg, bz);
    inverse_reorder(b.rank, cfg, bz, b.mag, b.sign, b.data, q);
}
template <class T> void inverse(Buffers<T> b, const WaltzConfig& cfg, int lx, int lz, bool dyadic, T *out) {
    // During decompression the two consecutive n * sizeof(uint32_t)
    // outlier slots in the aligned slab are unused, even for FP64.
    auto *bands = reinterpret_cast<T *>(b.qidx);
    tile::run<T, true>(b.data, b.data, b.scratch, cfg, lx, lz, dyadic, tile::NoHook{}, out, bands);
}

template <class T> bool all_equal(const T *input, size_t n, T value) {
    using V = typename tile::Vec<T>::V;
    constexpr size_t lanes = tile::Vec<T>::W;
    size_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        const V x = tile::Vec<T>::load(input + i);
#ifdef __AVX512F__
        if constexpr (std::is_same_v<T, float>) {
            if (_mm512_cmp_ps_mask(x, _mm512_set1_ps(value), _CMP_NEQ_UQ)) return false;
        } else {
            if (_mm512_cmp_pd_mask(x, _mm512_set1_pd(value), _CMP_NEQ_UQ)) return false;
        }
#else
        if (_mm256_movemask_epi8(reinterpret_cast<__m256i>(x != value))) return false;
#endif
    }
    for (; i < n; ++i)
        if (input[i] != value) return false;
    return true;
}

// Reduce full vectors. The scalar path handles the remaining samples.
template <class T> size_t extrema(const T *input, size_t n, T &lo, T &hi) {
    using V = typename tile::Vec<T>::V;
    constexpr size_t lanes = tile::Vec<T>::W;
    const size_t end = n - n % lanes;
    if (!end) return 0;
    V low = tile::Vec<T>::load(input);
    V high = low;
    auto nan = low != low;
    for (size_t i = lanes; i < end; i += lanes) {
        const V x = tile::Vec<T>::load(input + i);
        nan |= x != x; // A later minimum or maximum can hide a NaN.
        low = low < x ? low : x;
        high = high > x ? high : x;
    }
    for (size_t i = 0; i < lanes; ++i) {
        if (nan[i]) throw std::invalid_argument("Non-finite input");
        lo = std::min(lo, low[i]);
        hi = std::max(hi, high[i]);
    }
    return end;
}

template void forward<float>(Buffers<float>, const WaltzConfig&, U, int, int, bool, const float *,
                            float, float, double, U &, U &);
template void restore<float>(Buffers<float>, const WaltzConfig&, U, float);
template void inverse<float>(Buffers<float>, const WaltzConfig&, int, int, bool, float *);
template bool all_equal<float>(const float *, size_t, float);
template size_t extrema<float>(const float *, size_t, float &, float &);

template void forward<double>(Buffers<double>, const WaltzConfig&, U, int, int, bool, const double *,
                            double, double, double, U &, U &);
template void restore<double>(Buffers<double>, const WaltzConfig&, U, double);
template void inverse<double>(Buffers<double>, const WaltzConfig&, int, int, bool, double *);
template bool all_equal<double>(const double *, size_t, double);
template size_t extrema<double>(const double *, size_t, double &, double &);
} // namespace waltz_cpu_detail::simd
