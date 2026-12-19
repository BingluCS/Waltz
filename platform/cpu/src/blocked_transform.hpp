#pragma once
#include "runtime.hpp"
#include <unistd.h>
#include <immintrin.h>
#include <vector>
#include <algorithm>
#include <type_traits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "transform.hpp"
namespace waltz_cpu_detail::WALTZ_BACKEND::tile {
using std::min;
using waltz_cpu::Shape;
inline int half(int n) {
    return (n + 1) / 2;
}
inline int ceildiv(int n, int q) {
    return (n + q - 1) / q;
}
inline int mirror(int i, int n) {
    if (unsigned(i) < unsigned(n)) return i;
    if (n <= 1) return 0;
    long long j = std::abs((long long)i);
    if (j >= 2LL * n - 2) j %= 2LL * n - 2;
    return j < n ? j : 2LL * n - 2 - j;
}
inline int band(int p, int n) {
    return (p >> 1) + (p & 1 ? half(n) : 0);
}
template <bool inv> inline int load_index(int i, int n) {
    int p = mirror(i, n);
    return inv ? band(p, n) : p;
}
// Cache extents only group work. The 56 x 8 lifting tile and its
// reflected endpoints are independent of cache size and vector width.
struct Options {
    int bx = 224, by = 64, bz = 16;
    explicit Options(int bytes = 4) {
#if defined(_SC_LEVEL2_CACHE_SIZE) && defined(_SC_LEVEL3_CACHE_SIZE)
        static const long l2 = sysconf(_SC_LEVEL2_CACHE_SIZE);
        static const long llc = sysconf(_SC_LEVEL3_CACHE_SIZE);
#else
        constexpr long l2 = 0, llc = 0;
#endif
        const int n = omp_get_max_threads();
        if (n == 1 && l2 >= 2 * 1024 * 1024 && llc >= 16 * 1024 * 1024) {
            bx = 448;
            by = 64;
            bz = bytes == 4 ? 32 : 16;
        } else if (l2 >= 1024 * 1024) {
            bx = 448;
            by = 32;
            bz = 16;
        } else {
            bx = 224;
            by = 32;
            bz = 16;
        }
    }
};
using u32 = uint32_t;
template <class T> struct Vec {
    using V = typename std::conditional<sizeof(T) == 4, __m256, __m256d>::type;
    static constexpr int W = 32 / sizeof(T);
    static inline V load(const T *p) {
        V v;
        memcpy(&v, p, 32);
        return v;
    }
    static inline void store(T *p, V v) { memcpy(p, &v, 32); }
    static inline V fill(T a) { return V{} + a; }
    static inline V fma(T a, V x, V y) {
        if constexpr (sizeof(T) == 4)
            return _mm256_fmadd_ps(_mm256_set1_ps(a), x, y);
        else
            return _mm256_fmadd_pd(_mm256_set1_pd(a), x, y);
    }
    static constexpr T a = T(-1.586134342059924), b = T(-0.052980118572961), g = T(0.882911075530934),
                       d = T(0.443506852043971), k = T(1.1496043988602418), ik = T(1) / k;
#if WALTZ_WIDE
    static inline void put(T *p, V v, int n) {
        if (n >= W)
            store(p, v);
        else if (n > 0) {
            const unsigned mask = (1u << n) - 1;
            if constexpr (sizeof(T) == 4)
                _mm256_mask_storeu_ps(p, mask, v);
            else
                _mm256_mask_storeu_pd(p, mask, v);
        }
    }
#else
    static inline void put(T *p, V v, int n) {
        if (n >= W)
            store(p, v);
        else if (n > 0)
            memcpy(p, &v, n * sizeof(T));
    }
#endif
    // Forward/inverse streaming lifting. Only a single previous value of each
    // dependency is live. Never extend a Y/Z numerical tile into the next one.
    template <bool I, int N, class Load, class Save>
    __attribute__((always_inline)) static inline void vertical(Load in, Save out) {
        constexpr int P = N / 2 + 4;
        V e{}, o{}, f{}, r{};
        if constexpr (!I) {
#if WALTZ_WIDE
            e = in(0);
            o = fma(a, e + in(2), in(1));
            e = in(2);
            V x = fma(a, e + in(4), in(3));
            f = fma(b, o + x, e);
            e = in(4);
            o = x;
            V y = fma(a, e + in(6), in(5));
            V h = fma(b, o + y, e);
            r = fma(g, f + h, o);
            e = in(6);
            o = y;
            f = h;
#pragma GCC unroll 16
            for (int j = 3; j < P - 1; j++) {
                V en = in(2 * j + 2), on = fma(a, e + en, in(2 * j + 1));
                V fn = fma(b, o + on, e), rn = fma(g, f + fn, o);
                out(2 * j - 6, fma(d, r + rn, f) * k, rn * (-ik));
                e = en;
                o = on;
                f = fn;
                r = rn;
#else
            e = in(0);
#pragma GCC unroll 16
            for (int j = 0; j < P - 1; j++) {
                V en = in(2 * j + 2), on = fma(a, e + en, in(2 * j + 1));
                if (j >= 1) {
                    V fn = fma(b, o + on, e);
                    if (j >= 2) {
                        V rn = fma(g, f + fn, o);
                        if (j >= 3) out(2 * j - 6, fma(d, r + rn, f) * k, rn * (-ik));
                        r = rn;
                    }
                    f = fn;
#endif
            }
#if !WALTZ_WIDE
            e = en;
            o = on;
        }
#endif
    }
    else {
#if WALTZ_WIDE
        o = in(3) * (-k);
        e = fma(-d, fma(-k, in(1), o), in(2) * ik);
        V x = in(5) * (-k), h = fma(-d, o + x, in(4) * ik);
        f = fma(-g, e + h, o);
        e = h;
        o = x;
        V y = in(7) * (-k), t = fma(-d, o + y, in(6) * ik), u = fma(-g, e + t, o);
        r = fma(-b, f + u, e);
        e = t;
        o = y;
        f = u;
#pragma GCC unroll 16
        for (int j = 4; j < P; j++) {
            V raw = in(2 * j + 1), on = raw * (-k);
            V sum = j == P - 1 ? fma(-k, raw, o) : o + on;
            V en = fma(-d, sum, in(2 * j) * ik);
            V fn = fma(-g, e + en, o), rn = fma(-b, f + fn, e);
            out(2 * j - 8, r, fma(-a, r + rn, f));
            e = en;
            o = on;
            f = fn;
            r = rn;
#else
                V first = in(1);
                o = first * (-k);
#pragma GCC unroll 16
                for (int j = 1; j < P; j++) {
                    V raw = in(2 * j + 1), on = raw * (-k);
                    V sum = j == 1 ? fma(-k, first, on) : j == P - 1 ? fma(-k, raw, o) : o + on;
                    V en = fma(-d, sum, in(2 * j) * ik);
                    if (j >= 2) {
                        V fn = fma(-g, e + en, o);
                        if (j >= 3) {
                            V rn = fma(-b, f + fn, e);
                            if (j >= 4) out(2 * j - 8, r, fma(-a, r + rn, f));
                            r = rn;
                        }
                        f = fn;
#endif
        }
#if !WALTZ_WIDE
        o = on;
        e = en;
    }
#endif
}
}
// Consecutive X cores can share interior pair calculations since X has
// no contracted endpoint. Two discarded pairs remain on either side.
#if WALTZ_WIDE
static inline V back(V a, V b) {
    return (V)_mm256_alignr_epi32((__m256i)b, (__m256i)a, 8 - sizeof(T) / 4);
}
static inline V joined(V a, V b) {
    if constexpr (W == 4)
        return b;
    else
        return (V)_mm256_alignr_epi32((__m256i)b, (__m256i)a, sizeof(T));
}
template <int B> static inline V split(V x, V y) {
    if constexpr (sizeof(T) == 4)
        return (V)_mm256_permutex2var_epi32(
            (__m256i)x,
            _mm256_setr_epi32((0 + B), (2 + B), (4 + B), (6 + B), (8 + B), (10 + B), (12 + B), (14 + B)),
            (__m256i)y);
    else
        return (V)_mm256_permutex2var_epi64(
            (__m256i)x, _mm256_setr_epi64x((0 + B), (2 + B), (4 + B), (6 + B)), (__m256i)y);
#else
            static inline V back(V a, V b) {
                auto low = _mm256_permute2x128_si256((__m256i)a, (__m256i)b, 0x21);
                return (V)_mm256_alignr_epi8((__m256i)b, low, 16 - sizeof(T));
#endif
}
#if WALTZ_WIDE
template <int B> static inline V merge(V x, V y) {
    if constexpr (sizeof(T) == 4)
        return (V)_mm256_permutex2var_epi32((__m256i)x,
                                            _mm256_setr_epi32((0 + B * 4), (8 + B * 4), (1 + B * 4),
                                                              (9 + B * 4), (2 + B * 4), (10 + B * 4),
                                                              (3 + B * 4), (11 + B * 4)),
                                            (__m256i)y);
    else
        return (V)_mm256_permutex2var_epi64(
            (__m256i)x, _mm256_setr_epi64x((0 + B * 2), (4 + B * 2), (1 + B * 2), (5 + B * 2)), (__m256i)y);
#else
            static inline V joined(V a, V b) {
                if constexpr (W == 8)
                    return _mm256_permute2f128_ps(a, b, 0x21);
                else
                    return b;
#endif
}
template <bool I, bool OnlyLow = false>
static inline void horizontal(const T *__restrict p, T *__restrict q, int n, const T *hi = nullptr) {
    V e{}, o{}, va{}, vb{}, vg{}, vd{}, vf{};
    int m = n / 2;
    for (int i = 0; i <= m; i += W) {
        V en, on, an, bn, gn, dn, fn;
        if constexpr (I) {
            en = load(p + i) * ik;
            on = OnlyLow ? V{} * (-k) : load((hi ? hi : p + m + 4) + i) * (-k);
            V op = back(o, on);
            an = fma(-d, op + on, en);
            V ap = back(va, an);
            bn = fma(-g, ap + an, op);
            V bp = back(vb, bn);
            gn = fma(-b, bp + bn, ap);
            dn = back(vg, gn);
            fn = fma(-a, dn + gn, bp);
            if (i) {
                V a0 = joined(vd, dn), a1 = joined(vf, fn);
#if WALTZ_WIDE
                store(q + 2 * (i - W), merge<0>(a0, a1));
                store(q + 2 * (i - W) + W, merge<1>(a0, a1));
#else
                            if constexpr (W == 8) {
                                V l = _mm256_unpacklo_ps(a0, a1), h = _mm256_unpackhi_ps(a0, a1);
                                store(q + 2 * (i - W), _mm256_permute2f128_ps(l, h, 0x20));
                                store(q + 2 * (i - W) + W, _mm256_permute2f128_ps(l, h, 0x31));
                            } else {
                                V l = _mm256_unpacklo_pd(a0, a1), h = _mm256_unpackhi_pd(a0, a1);
                                store(q + 2 * (i - W), _mm256_permute2f128_pd(l, h, 0x20));
                                store(q + 2 * (i - W) + W, _mm256_permute2f128_pd(l, h, 0x31));
                            }
#endif
            }
        } else {
            V x = load(p + 2 * i), y = load(p + 2 * i + W);
#if WALTZ_WIDE
            en = split<0>(x, y);
            on = split<1>(x, y);
            V ep = back(e, en);
            an = fma(a, ep + en, back(o, on));
            V ap = back(va, an);
            bn = fma(b, ap + an, ep);
            V bp = back(vb, bn);
            gn = fma(g, bp + bn, ap);
            dn = fma(d, back(vg, gn) + gn, bp);
            fn = gn;
            if (i) {
                store(q + i - W, joined(vd, dn) * k);
                store(q + m + i - W, joined(vf, fn) * (-ik));
#else
                        if constexpr (W == 8) {
                            V l = _mm256_permute2f128_ps(x, y, 0x20), h = _mm256_permute2f128_ps(x, y, 0x31);
                            en = _mm256_shuffle_ps(l, h, 0x88);
                            on = _mm256_shuffle_ps(l, h, 0xdd);
                        } else {
                            V l = _mm256_permute2f128_pd(x, y, 0x20), h = _mm256_permute2f128_pd(x, y, 0x31);
                            en = _mm256_unpacklo_pd(l, h);
                            on = _mm256_unpackhi_pd(l, h);
#endif
            }
#if WALTZ_WIDE
        }
        e = en;
        o = on;
        va = an;
        vb = bn;
        vg = gn;
        vd = dn;
        vf = fn;
    }
}
}
;
template <class T> struct Wide {
    using V = typename std::conditional<sizeof(T) == 4, __m512, __m512d>::type;
    static constexpr int W = 64 / sizeof(T);
    static inline V load(const T *p) {
        V v;
        memcpy(&v, p, 64);
        return v;
    }
    static inline void store(T *p, V v) { memcpy(p, &v, 64); }
    static inline V fill(T a) { return V{} + a; }
    static inline V fma(T a, V x, V y) {
        if constexpr (sizeof(T) == 4)
            return _mm512_fmadd_ps(_mm512_set1_ps(a), x, y);
        else
            return _mm512_fmadd_pd(_mm512_set1_pd(a), x, y);
    }
    static constexpr T a = T(-1.586134342059924), b = T(-0.052980118572961), g = T(0.882911075530934),
                       d = T(0.443506852043971), k = T(1.1496043988602418), ik = T(1) / k;
    static inline void put(T *p, V v, int n) {
        if (n >= W)
            store(p, v);
        else if (n > 0) {
            const unsigned mask = (1u << n) - 1;
            if constexpr (sizeof(T) == 4)
                _mm512_mask_storeu_ps(p, mask, v);
            else
                _mm512_mask_storeu_pd(p, mask, v);
        }
    }
    // Forward/inverse streaming lifting. Only a single previous value of each
    // dependency is live. Never extend a Y/Z numerical tile into the next one.
    template <bool I, int N, class Load, class Save>
    __attribute__((always_inline)) static inline void vertical(Load in, Save out) {
        constexpr int P = N / 2 + 4;
        V e{}, o{}, f{}, r{};
        if constexpr (!I) {
            e = in(0);
            o = fma(a, e + in(2), in(1));
            e = in(2);
            V x = fma(a, e + in(4), in(3));
            f = fma(b, o + x, e);
            e = in(4);
            o = x;
            V y = fma(a, e + in(6), in(5));
            V h = fma(b, o + y, e);
            r = fma(g, f + h, o);
            e = in(6);
            o = y;
            f = h;
#pragma GCC unroll 16
            for (int j = 3; j < P - 1; j++) {
                V en = in(2 * j + 2), on = fma(a, e + en, in(2 * j + 1));
                V fn = fma(b, o + on, e), rn = fma(g, f + fn, o);
                out(2 * j - 6, fma(d, r + rn, f) * k, rn * (-ik));
                e = en;
                o = on;
                f = fn;
                r = rn;
            }
        } else {
            o = in(3) * (-k);
            e = fma(-d, fma(-k, in(1), o), in(2) * ik);
            V x = in(5) * (-k), h = fma(-d, o + x, in(4) * ik);
            f = fma(-g, e + h, o);
            e = h;
            o = x;
            V y = in(7) * (-k), t = fma(-d, o + y, in(6) * ik), u = fma(-g, e + t, o);
            r = fma(-b, f + u, e);
            e = t;
            o = y;
            f = u;
#pragma GCC unroll 16
            for (int j = 4; j < P; j++) {
                V raw = in(2 * j + 1), on = raw * (-k);
                V sum = j == P - 1 ? fma(-k, raw, o) : o + on;
                V en = fma(-d, sum, in(2 * j) * ik);
                V fn = fma(-g, e + en, o), rn = fma(-b, f + fn, e);
                out(2 * j - 8, r, fma(-a, r + rn, f));
                e = en;
                o = on;
                f = fn;
                r = rn;
            }
        }
    }
    // Consecutive X cores can share interior pair calculations since X has
    // no contracted endpoint. Two discarded pairs remain on either side.
    static inline V back(V a, V b) {
        return (V)_mm512_alignr_epi32((__m512i)b, (__m512i)a, 16 - sizeof(T) / 4);
    }
    static inline V joined(V a, V b) {
        if constexpr (W == 4)
            return b;
        else
            return (V)_mm512_alignr_epi32((__m512i)b, (__m512i)a, sizeof(T));
    }
    template <int B> static inline V split(V x, V y) {
        if constexpr (sizeof(T) == 4)
            return (V)_mm512_permutex2var_epi32((__m512i)x,
                                                _mm512_setr_epi32((0 + B), (2 + B), (4 + B), (6 + B), (8 + B),
                                                                  (10 + B), (12 + B), (14 + B), (16 + B),
                                                                  (18 + B), (20 + B), (22 + B), (24 + B),
                                                                  (26 + B), (28 + B), (30 + B)),
                                                (__m512i)y);
        else
            return (V)_mm512_permutex2var_epi64(
                (__m512i)x,
                _mm512_setr_epi64((0 + B), (2 + B), (4 + B), (6 + B), (8 + B), (10 + B), (12 + B), (14 + B)),
                (__m512i)y);
    }
    template <int B> static inline V merge(V x, V y) {
        if constexpr (sizeof(T) == 4)
            return (V)_mm512_permutex2var_epi32(
                (__m512i)x,
                _mm512_setr_epi32((0 + B * 8), (16 + B * 8), (1 + B * 8), (17 + B * 8), (2 + B * 8),
                                  (18 + B * 8), (3 + B * 8), (19 + B * 8), (4 + B * 8), (20 + B * 8),
                                  (5 + B * 8), (21 + B * 8), (6 + B * 8), (22 + B * 8), (7 + B * 8),
                                  (23 + B * 8)),
                (__m512i)y);
        else
            return (V)_mm512_permutex2var_epi64((__m512i)x,
                                                _mm512_setr_epi64((0 + B * 4), (8 + B * 4), (1 + B * 4),
                                                                  (9 + B * 4), (2 + B * 4), (10 + B * 4),
                                                                  (3 + B * 4), (11 + B * 4)),
                                                (__m512i)y);
    }
    template <bool I, bool OnlyLow = false>
    static inline void horizontal(const T *__restrict p, T *__restrict q, int n, const T *hi = nullptr) {
        V e{}, o{}, va{}, vb{}, vg{}, vd{}, vf{};
        int m = n / 2;
        for (int i = 0; i <= m; i += W) {
            V en, on, an, bn, gn, dn, fn;
            if constexpr (I) {
                en = load(p + i) * ik;
                on = OnlyLow ? V{} * (-k) : load((hi ? hi : p + m + 4) + i) * (-k);
                V op = back(o, on);
                an = fma(-d, op + on, en);
                V ap = back(va, an);
                bn = fma(-g, ap + an, op);
                V bp = back(vb, bn);
                gn = fma(-b, bp + bn, ap);
                dn = back(vg, gn);
                fn = fma(-a, dn + gn, bp);
                if (i) {
                    V a0 = joined(vd, dn), a1 = joined(vf, fn);
                    store(q + 2 * (i - W), merge<0>(a0, a1));
                    store(q + 2 * (i - W) + W, merge<1>(a0, a1));
                }
            } else {
                V x = load(p + 2 * i), y = load(p + 2 * i + W);
                en = split<0>(x, y);
                on = split<1>(x, y);
#endif
                V ep = back(e, en);
                an = fma(a, ep + en, back(o, on));
                V ap = back(va, an);
                bn = fma(b, ap + an, ep);
                V bp = back(vb, bn);
                gn = fma(g, bp + bn, ap);
                dn = fma(d, back(vg, gn) + gn, bp);
                fn = gn;
                if (i) {
                    store(q + i - W, joined(vd, dn) * k);
                    store(q + m + i - W, joined(vf, fn) * (-ik));
                }
            }
            e = en;
            o = on;
            va = an;
            vb = bn;
            vg = gn;
            vd = dn;
            vf = fn;
        }
    }
};
// Prepared in existing quantization/reordering loops. A missing flag
// proves all coefficients in its 16 x 16 x bz brick are +0.
struct Activity {
    std::vector<unsigned char> nz;
    int bx, by, bz;
    void init(Shape s, int d) {
        bx = ceildiv(s.nx, 16);
        by = ceildiv(s.ny, 16);
        bz = d;
        nz.resize(size_t(bx) * by * ceildiv(s.nz, d));
    }
    bool rect(int x0, int x1, int y0, int y1, int z0, int z1) const {
        for (int z = z0 / bz; z <= z1 / bz; z++)
            for (int y = y0 / 16; y <= y1 / 16; y++) {
                auto p = nz.data() + (size_t(z) * by + y) * bx;
#if WALTZ_WIDE
                int a = x0 / 16, b = x1 / 16;
                unsigned n = b - a + 1;
                if (n <= 64) {
                    __mmask64 m = n == 64 ? ~0ull : (1ull << n) - 1;
                    auto bytes = _mm512_maskz_loadu_epi8(m, p + a);
                    if (_mm512_test_epi64_mask(bytes, bytes)) return true;
                } else
                    for (int x = a; x <= b; x++)
                        if (p[x]) return true;
#else
                        for (int x = x0 / 16; x <= x1 / 16; x++)
                            if (p[x]) return true;
#endif
            }
        return false;
    }
};
inline thread_local Activity activity;

struct Region {
    int x, y, z, w, h, l;
};
#if WALTZ_WIDE
template <class T> static inline auto gather_edge(const T *p, const int *idx) {
    if constexpr (sizeof(T) == 4)
        return _mm512_i32gather_ps(_mm512_loadu_si512(idx), p, 4);
    else
        return _mm512_i32gather_pd(_mm256_loadu_si256((const __m256i *)idx), p, 8);
}
template <class T> struct Block : Wide<T> {
    using S = Wide<T>;
    using V = typename S::V;
    static constexpr int W = S::W;
#else
        template <class T> struct Block : Vec<T> {
            using S = Vec<T>;
            using V = typename S::V;
            static constexpr int W = S::W;
#endif
    const Activity *const mask = &activity;
    const T *src;
    T *dst;
    T *low = nullptr;
    int nx, ny, nz;
    size_t stride, plane;
    Block(const T *in, T *out, Shape d, Shape ac)
        : src(in), dst(out), nx(ac.nx), ny(ac.ny), nz(ac.nz), stride(d.nx), plane(size_t(d.nx) * d.ny) {}
    size_t at(int x, int y, int z) const { return x + stride * y + plane * z; }
    template <bool I> inline V rowread(const T *p, int x) const {
        if (x >= 0 && x + W <= nx) return S::load(p + x);
        T v[W];
        for (int j = 0; j < W; j++) v[j] = p[mirror(x + j, nx)];
        return S::load(v);
    }
    template <bool I, int Z> void zonly(Region r) const {
        for (int u = 0; u < r.l; u += Z) {
            size_t off[Z + 8];
            for (int j = 0; j < Z + 8; j++) off[j] = plane * load_index<I>(r.z + u + j - 4, nz);
            for (int y = r.y; y < r.y + r.h; y++) {
                auto xy = at(r.x, y, 0);
                for (int x = 0; x + W <= r.w; x += W) {
                    S::template vertical<I, Z>(
                        [&](int i) { return S::load(src + off[i] + xy + x); },
                        [&](int j, V a, V b) {
                            int z = r.z + u + j;
                            if (z >= nz) return;
                            S::store(dst + xy + x + plane * (I ? z : z / 2), a);
                            if (z + 1 < nz)
                                S::store(dst + xy + x + plane * (I ? z + 1 : (z / 2 + half(nz))), b);
                        });
                }
                if (int x = r.w - r.w % W; x != r.w) {
                    S::template vertical<I, Z>(
                        [&](int i) {
                            auto p = src + off[i] + xy + x;
                            if (x + W <= r.w) return S::load(p);
                            V v{};
                            memcpy(&v, p, (r.w - x) * sizeof(T));
                            return v;
                        },
                        [&](int j, V a, V b) {
                            int z = r.z + u + j;
                            if (z >= nz) return;
                            if constexpr (I) {
                                S::put(dst + xy + x + plane * z, a, r.w - x);
                                if (z + 1 < nz) S::put(dst + xy + x + plane * (z + 1), b, r.w - x);
                            } else {
                                S::put(dst + xy + x + plane * (z / 2), a, r.w - x);
                                if (z + 1 < nz) S::put(dst + xy + x + plane * (z / 2 + half(nz)), b, r.w - x);
                            }
                        });
                }
            }
        }
    }
    template <bool XYZ> void analysis(Region r, T *buf) const {
        constexpr int Z = sizeof(T) == 4 ? 8 : 4;
        int X = ceildiv(r.w, 2 * W) * 2 * W, Y = ceildiv(r.h, 8) * 8, L = XYZ ? ceildiv(r.l, Z) * Z + 8 : r.l;
#if WALTZ_WIDE
        int pitch = X + 2 * W, area = X * Y + 64 / sizeof(T);
#else
                int pitch = X + 16, area = X * Y;
#endif
        constexpr int strip = 8;
        constexpr int depth = Z + 8;
        if constexpr (XYZ) area = X * strip + 64 / sizeof(T);
        T *rows = buf + (XYZ ? depth : L) * area;
#if WALTZ_WIDE
        int ix[512];
        for (int x = 0; x < X + 2 * W; x += W) {
            if (r.x + x >= 4 && r.x + x - 4 + W <= nx) continue;
            for (int k = 0; k < W; k++) ix[x + k] = mirror(r.x + x - 4 + k, nx);
        }
#endif
        size_t ys[136];
        for (int j = 0; j < Y + 8; j++) ys[j] = stride * mirror(r.y + j - 4, ny);
        auto produce = [&](int t, int y0, int height) {
            int z = XYZ ? mirror(r.z + t - 4, nz) : r.z + t;
            auto base = src + plane * z;
            for (int h = y0; h < y0 + height; h += 8) {
#if WALTZ_WIDE
                for (int x = 0; x < X + 2 * W; x += W) {
#else
                        for (int x = 0; x < X + 8; x += W) {
#endif
                    if (r.x + x >= 4 && r.x + x - 4 + W <= nx) {
                        S::template vertical<false, 8>(
                            [&](int j) { return S::load(base + ys[h + j] + r.x + x - 4); },
                            [&](int j, V a, V b) {
                                S::store(rows + j * pitch + x, a);
                                S::store(rows + (j + 1) * pitch + x, b);
                            });
#if WALTZ_WIDE
                    } else
                        S::template vertical<false, 8>(
                            [&](int j) { return gather_edge(base + ys[h + j], ix + x); },
#else
                            } else
                                S::template vertical<false, 8>(
                                    [&](int j) { return rowread<false>(base + ys[h + j], r.x + x - 4); },
#endif
                            [&](int j, V a, V b) {
                                S::store(rows + j * pitch + x, a);
                                S::store(rows + (j + 1) * pitch + x, b);
                            });
                }
                for (int j = 0; j < 8; j++)
                    S::template horizontal<false>(rows + j * pitch, buf + (XYZ ? t % depth : t) * area + (h - y0 + j) * X, X);
            }
        };
        auto consume = [&](int y, int y0, int t) {
            int oy = band(r.y + y, ny);
            for (int side = 0; side < 2; side++) {
                int x0 = r.x / 2 + side * half(nx), w = (r.w + 1 - side) / 2;
                auto base = buf + X * (y - y0) + side * (X / 2);
                auto low_dst = low && !side && !((r.y + y) & 1) ? low : dst;
                if constexpr (!XYZ) {
                    if (w) memcpy(low_dst + at(x0, oy, r.z + t), base + t * area, w * sizeof(T));
                } else {
                    for (int x = 0; x < w; x += W) {
                        auto p = base + x;
                        S::template vertical<false, Z>(
                            [&](int j) { return S::load(p + ((t + j) % depth) * area); },
                            [&](int j, V a, V b) {
                                int z = r.z + t + j;
                                if (z >= nz) return;
                                S::put(low_dst + at(x0 + x, oy, z / 2), a, w - x);
                                if (z + 1 < nz) S::put(dst + at(x0 + x, oy, z / 2 + half(nz)), b, w - x);
                            });
                    }
                }
            }
        };
        if constexpr (XYZ) {
            // The ring retains all eight overlapping planes while Z advances
            // by one numerical tile. Each XY plane is produced only once.
            for (int y0 = 0; y0 < Y; y0 += strip) {
                int height = min(Y - y0, strip);
                for (int t = 0; t < r.l; t += Z) {
                    for (int j = t ? 8 : 0; j < depth; ++j) produce(t + j, y0, height);
                    for (int y = y0; y < min(y0 + height, r.h); ++y) consume(y, y0, t);
                }
            }
        } else {
            for (int t = 0; t < L; ++t) produce(t, 0, Y);
            for (int y = 0; y < r.h; ++y)
                for (int t = 0; t < r.l; ++t) consume(y, 0, t);
        }
    }
    template <bool XYZ, bool Sparse = false> void synthesis(Region r, T *buf) const {
        constexpr int Z = sizeof(T) == 4 ? 16 : 8;
        int X = ceildiv(r.w, 2 * W) * 2 * W, Y = ceildiv(r.h, 8) * 8, L = XYZ ? ceildiv(r.l, Z) * Z : r.l;
#if WALTZ_WIDE
        int pitch = X + (XYZ ? 2 * W : 8), area = pitch * (Y + 8) + 64 / sizeof(T);
#else
                int pitch = X + 8, area = pitch * (Y + 8);
#endif
        int col[480];
        for (int j = 0; j < pitch / 2; j++) {
            col[j] = load_index<true>(r.x - 4 + 2 * j, nx);
            col[j + pitch / 2] = load_index<true>(r.x - 3 + 2 * j, nx);
        }
        unsigned char regular[480] = {};
#if WALTZ_WIDE
        for (int j = 0; j + W <= pitch; j += W) {
#else
                for (int j = 0; j < pitch; j += W) {
#endif
            bool ok = true;
            for (int i = 1; i < W; i++) ok &= col[j + i] == col[j] + i;
            regular[j] = ok;
        }
        size_t ys[136];
        for (int j = 0; j < Y + 8; j++) ys[j] = stride * load_index<true>(r.y + j - 4, ny);
        int xmin[2], xmax[2], ymin[2], ymax[2];
        if constexpr (Sparse) {
            for (int b = 0; b < 2; b++) {
#if WALTZ_WIDE
                auto p = col + b * pitch / 2;
                auto q = std::minmax_element(p, p + X / 2 + 4);
#else
                        auto p = col + b * pitch / 2;
                        auto q = std::minmax_element(p, p + pitch / 2);
#endif
                xmin[b] = *q.first;
                xmax[b] = *q.second;
                ymin[b] = ny;
                ymax[b] = 0;
                for (int j = b; j < Y + 8; j += 2) {
                    int y = ys[j] / stride;
                    ymin[b] = min(ymin[b], y);
                    ymax[b] = std::max(ymax[b], y);
                }
            }
        }
        unsigned live[64] = {};
        if constexpr (Sparse) {
            for (int t = 0; t < r.l; t += XYZ ? Z : 1) {
                unsigned bits = 1; // the overwritten low block must always be read
                for (int d = 0; d < (XYZ ? 2 : 1); d++) {
                    int zmin = r.z + t, zmax = zmin;
                    if constexpr (XYZ) {
                        zmin = nz;
                        zmax = 0;
                        for (int j = d; j < Z + 8; j += 2) {
                            int z = load_index<true>(r.z + t - 4 + j, nz);
                            zmin = min(zmin, z);
                            zmax = std::max(zmax, z);
                        }
                    }
                    for (int b = 0; b < 2; b++)
                        for (int a = 0; a < 2; a++) {
                            int key = 4 * d + 2 * b + a;
                            if (key && mask->rect(xmin[a], xmax[a], ymin[b], ymax[b], zmin, zmax))
                                bits |= 1u << key;
                        }
                }
                live[t / (XYZ ? Z : 1)] = bits;
            }
        }
#if WALTZ_WIDE
        // The last pair in each strip is n=1 mod 4 relative to its next
        // output group. At this cut only (o_1, d_1, g_0, b_0) remain live.
        // Evaluating the two edge FMAs for their own consumers is essential.
        auto retire = [&](int first, int t, T *state, const T *rows) {
            auto advance = [&](auto prime, auto finish) {
                for (int x = 0; x < r.w; x += W) {
                    V e[4], o[4], raw[4], d[4], g[4], b[4];
                    T *edge = state + size_t(t) * (4 * X + W) + x;
#pragma GCC unroll 4
                    for (int i = 0; i < 4; i++) {
                        raw[i] = S::load(rows + (2 * i + 1) * X + x);
                        o[i] = raw[i] * (-S::k);
                        e[i] = i == 0 && !first ? V{} : S::load(rows + 2 * i * X + x) * S::ik;
                    }
                    const V mid = S::fma(-S::d, o[1] + o[2], e[2]);
                    if constexpr (!prime.value) {
                        V lasto = S::load(edge), lastd = S::load(edge + X), lastg = S::load(edge + 2 * X),
                          lastb = S::load(edge + 3 * X);
#pragma GCC unroll 4
                        for (int i = 0; i < 4; i++) {
                            const V os = i == 3 ? S::fma(-S::k, raw[3], o[2]) : ((i ? o[i - 1] : lasto) + o[i]);
                            d[i] = i == 2 ? mid : S::fma(-S::d, os, e[i]);
                            g[i] = S::fma(-S::g, (i ? d[i - 1] : lastd) + d[i], i ? o[i - 1] : lasto);
                            b[i] = S::fma(-S::b, (i ? g[i - 1] : lastg) + g[i], i ? d[i - 1] : lastd);
                            const V low = i ? b[i - 1] : lastb;
                            const V high = S::fma(-S::a, low + b[i], i ? g[i - 1] : lastg);
                            const int y = r.y + first - 8 + 2 * i;
                            if (y < ny)
                                S::put(dst + at(r.x + x, y, r.z + t), low, r.w - x);
                            if (y + 1 < ny)
                                S::put(dst + at(r.x + x, y + 1, r.z + t), high, r.w - x);
                        }
                    }
                    if constexpr (!finish.value) {
                        // Recreate both receiving endpoints. Reusing an already rounded
                        // scale product here can perturb b-1, b and b+1 at the seam.
                        const V left = S::fma(-S::d, S::fma(-S::k, raw[0], o[1]), e[1]);
                        const V right = S::fma(-S::d, o[2] + o[3], e[3]);
                        const V l = S::fma(-S::g, left + mid, o[1]), h = S::fma(-S::g, mid + right, o[2]);
                        S::store(edge, o[3]);
                        S::store(edge + X, right);
                        S::store(edge + 2 * X, h);
                        S::store(edge + 3 * X, S::fma(-S::b, l + h, mid));
                    }
                }
            };
            if (!first)
                advance(std::true_type{}, std::false_type{});
            else if (first == Y)
                advance(std::false_type{}, std::true_type{});
            else
                advance(std::false_type{}, std::false_type{});
        };
        if constexpr (XYZ)
            if (L == Z) {
                area = 8 * pitch + W;
                T *state = buf + Z * area;
                T *bank = state + Z * (4 * X + W);
                for (int first = 0; first <= Y; first += 8) {
                    for (int t = 0; t < r.l; t += Z) {
                        size_t off[Z + 8];
                        for (int j = 0; j < Z + 8; j++)
                            off[j] = plane * load_index<true>(r.z + t + j - 4, nz);
                        for (int y = std::max(1, first); y < first + 8; ++y) {
                            const T *p = src + ys[y];
                            for (int x = 0; x < pitch; x += W) {
                                unsigned qbits = 3;
                                if constexpr (Sparse) {
                                    unsigned h = 2 * (y & 1) + (x >= pitch / 2);
                                    if (x >= pitch / 2 || x + W <= pitch / 2)
                                        qbits = (live[t / Z] >> h) & 17;
                                    else
                                        qbits = 17;
                                }
                                auto load = [&](int j) {
                                    auto line = low && !(y & 1) && x < pitch / 2 && !(j & 1) ? low + ys[y] : p;
                                    if (regular[x])
                                        return S::load(line + off[j] + col[x]);
                                    return gather_edge(line + off[j], col + x);
                                };
                                T *q = buf + (y - first) * pitch + x;
                                if constexpr (Sparse) {
                                    if (!qbits) {
                                        // Each half is exactly W aligned. The X pass does not read
                                        // missing detail; only missing low paired with live high needs zero.
                                        unsigned high = 2 * (y & 1) + 1;
                                        if (x >= pitch / 2 || !((live[t / Z] >> high) & 17))
                                            continue;
                                        for (int u = 0; u < Z; u++)
                                            S::store(q + u * area, V{});
                                        continue;
                                    }
                                    if (qbits == 1) {
                                        S::template vertical<true, Z>(
                                            [&](int j) { return (j & 1) ? V{} : load(j); },
                                            [&](int j, V a, V b) {
                                                S::store(q + j * area, a);
                                                S::store(q + (j + 1) * area, b);
                                            });
                                        continue;
                                    }
                                }
                                S::template vertical<true, Z>(load, [&](int j, V a, V b) {
                                    S::store(q + j * area, a);
                                    S::store(q + (j + 1) * area, b);
                                });
                            }
                        }
                    }
                    for (int t = 0; t < r.l; t++) {
                        T *rows = bank;
                        unsigned bands = 15;
                        if constexpr (Sparse) {
                            unsigned q = live[t / Z];
                            bands = (q | (q >> 4)) & 15;
                        }
                        {
                            for (int y = first ? 0 : 1; y < 8; y++) {
                                if constexpr (Sparse) {
                                    unsigned k = bands >> (2 * (y & 1));
                                    if (!(k & 3)) {
                                        memset(rows + y * X, 0, sizeof(T) * X);
                                        continue;
                                    }
                                    if (!(k & 2)) {
                                        S::template horizontal<true, true>(
                                            buf + t * area + y * pitch, rows + y * X, X,
                                            buf + t * area + y * pitch + pitch / 2);
                                        continue;
                                    }
                                }
                                S::template horizontal<true>(buf + t * area + y * pitch, rows + y * X, X,
                                                             buf + t * area + y * pitch + pitch / 2);
                            }
                        }
                        // Pair index in the fresh stripe: i = 2..5 relative to the outgoing
                        // 8-pixel tile; in the receiving tile it is -2..1.
                        // Keep only the four values crossing the vertical lifting frontier.
                        retire(first, t, state, rows);
                    }
                }
                return;
            }
        if constexpr (!XYZ)
            if (nz == 1) {
                // No preceding Z step. Keep one X frontier per active slice.
                T *state = buf + 2 * X + 2 * W;
                T *rows = state + 4 * X + W;
                constexpr int t = 0;
                unsigned bands = 15;
                if constexpr (Sparse)
                    bands = live[0] & 15;
                for (int first = 0; first <= Y; first += 8) {
                    int start = r.x / 2 - 2, count = X / 2 + 4, n0 = half(nx);
                    int lo = std::max(0, -start), end = min(count, nx / 2 - start);
                    for (int y = first ? first : 1; y < first + 8; y++) {
                        auto p = src + ys[y] + plane * (r.z + t);
                        auto pl = (low && !(y & 1)) ? low + ys[y] + plane * (r.z + t) : p;
                        if constexpr (Sparse) {
                            unsigned k = bands >> (2 * (y & 1));
                            if (!(k & 3)) {
                                memset(rows + (y - first) * X, 0, sizeof(T) * X);
                                continue;
                            }
                            if (!(k & 2) && start >= 0 && start + X / 2 + W <= nx / 2) {
                                S::template horizontal<true, true>(pl + start, rows + (y - first) * X, X);
                                continue;
                            }
                        }
                        if (start >= 0 && start + X / 2 + W <= nx / 2)
                            S::template horizontal<true>(pl + start, rows + (y - first) * X, X, p + start + n0);
                        else {
                            int j = 0;
                            for (; j < lo; j++) {
                                buf[j] = pl[col[j]];
                                buf[j + count] = p[col[j + count]];
                            }
                            if (end > lo) {
                                memcpy(buf + lo, pl + (start + lo), sizeof(T) * (end - lo));
                                memcpy(buf + count + lo, p + (start + lo + n0), sizeof(T) * (end - lo));
                                j = end;
                            }
                            for (; j < count; j++) {
                                buf[j] = pl[col[j]];
                                buf[j + count] = p[col[j + count]];
                            }
                            S::template horizontal<true>(buf, rows + (y - first) * X, X);
                        }
                    }
                    retire(first, t, state, rows);
                }
                return;
            }
#endif
        T *rows = buf + L * area;
        if constexpr (XYZ)
            for (int t = 0; t < r.l; t += Z) {
                size_t off[Z + 8];
                if constexpr (XYZ)
                    for (int j = 0; j < Z + 8; j++) off[j] = plane * load_index<true>(r.z + t + j - 4, nz);
                else
                    off[0] = plane * (r.z + t);
#if WALTZ_WIDE
                for (int y = 1; y < Y + 8; y++) {
#else
                        for (int y = 0; y < Y + 8; y++) {
#endif
                    const T *p = src + ys[y];
                    for (int x = 0; x < pitch; x += W) {
                        unsigned qbits = 3;
                        if constexpr (Sparse) {
                            unsigned h = 2 * (y & 1) + (x >= pitch / 2);
                            if (x >= pitch / 2 || x + W <= pitch / 2)
                                qbits = (live[t / Z] >> h) & 17;
                            else
                                qbits = 17;
                        }
                        auto load = [&](int j) {
                            auto line = low && !(y & 1) && x < pitch / 2 && !(j & 1)
                                          ? low + ys[y] : p;
                            if (regular[x]) return S::load(line + off[j] + col[x]);
#if WALTZ_WIDE
                            return gather_edge(line + off[j], col + x);
#else
                                    T q[W];
                                    for (int l = 0; l < W; l++) q[l] = p[off[j] + col[x + l]];
                                    return S::load(q);
#endif
                        };
                        T *q = buf + t * area + y * pitch + x;
                        if constexpr (Sparse) {
                            if (!qbits) {
#if WALTZ_WIDE
                                // Each half is exactly W aligned. The X pass does not read
                                // missing detail; only missing low paired with live high needs zero.
                                unsigned high = 2 * (y & 1) + 1;
                                if (x >= pitch / 2 || !((live[t / Z] >> high) & 17)) continue;
#endif
                                for (int u = 0; u < Z; u++) S::store(q + u * area, V{});
                                continue;
                            }
                            if (qbits == 1) {
                                S::template vertical<true, Z>([&](int j) { return (j & 1) ? V{} : load(j); },
                                                              [&](int j, V a, V b) {
                                                                  S::store(q + j * area, a);
                                                                  S::store(q + (j + 1) * area, b);
                                                              });
                                continue;
                            }
                        }
                        if constexpr (XYZ)
                            S::template vertical<true, Z>(load, [&](int j, V a, V b) {
                                S::store(q + j * area, a);
                                S::store(q + (j + 1) * area, b);
                            });
                        else
                            S::store(q, load(0));
                    }
                }
            }
        for (int t = 0; t < r.l; t++) {
            unsigned bands = 15;
            if constexpr (Sparse) {
                unsigned q = live[t / (XYZ ? Z : 1)];
                bands = (q | (q >> 4)) & 15;
            }
            if constexpr (XYZ) {
#if WALTZ_WIDE
                for (int y = 1; y < Y + 8; y++) {
#else
                        for (int y = 0; y < Y + 8; y++) {
#endif
                    if constexpr (Sparse) {
                        unsigned k = bands >> (2 * (y & 1));
                        if (!(k & 3)) {
                            memset(rows + y * X, 0, sizeof(T) * X);
                            continue;
                        }
#if WALTZ_WIDE
                        if (!(k & 2)) {
                            S::template horizontal<true, true>(buf + t * area + y * pitch, rows + y * X, X,
                                                               buf + t * area + y * pitch + pitch / 2);
                            continue;
                        }
#else
                                if (!(k & 2)) {
                                    S::template horizontal<true, true>(buf + t * area + y * pitch,
                                                                       rows + y * X, X);
                                    continue;
                                }
#endif
                    }
#if WALTZ_WIDE
                    S::template horizontal<true>(buf + t * area + y * pitch, rows + y * X, X,
                                                 buf + t * area + y * pitch + pitch / 2);
#else
                            S::template horizontal<true>(buf + t * area + y * pitch, rows + y * X, X);
#endif
                }
            } else {
                int start = r.x / 2 - 2, count = X / 2 + 4, n0 = half(nx);
                int lo = std::max(0, -start), end = min(count, nx / 2 - start);
#if WALTZ_WIDE
                for (int y = 1; y < Y + 8; y++) {
#else
                        for (int y = 0; y < Y + 8; y++) {
#endif
                    auto p = src + ys[y] + plane * (r.z + t);
                    auto pl = (low && !(y & 1)) ? low + ys[y] + plane * (r.z + t) : p;
                    if constexpr (Sparse) {
                        unsigned k = bands >> (2 * (y & 1));
                        if (!(k & 3)) {
                            memset(rows + y * X, 0, sizeof(T) * X);
                            continue;
                        }
                        if (!(k & 2) && start >= 0 && start + X / 2 + W <= nx / 2) {
                            S::template horizontal<true, true>(pl + start, rows + y * X, X);
                            continue;
                        }
                    }
                    if (start >= 0 && start + X / 2 + W <= nx / 2)
                        S::template horizontal<true>(pl + start, rows + y * X, X, p + start + n0);
                    else {
                        int j = 0;
                        for (; j < lo; j++) {
                            buf[j] = pl[col[j]];
                            buf[j + count] = p[col[j + count]];
                        }
                        if (end > lo) {
                            memcpy(buf + lo, pl + (start + lo), sizeof(T) * (end - lo));
                            memcpy(buf + count + lo, p + (start + lo + n0), sizeof(T) * (end - lo));
                            j = end;
                        }
                        for (; j < count; j++) {
                            buf[j] = pl[col[j]];
                            buf[j + count] = p[col[j + count]];
                        }
                        S::template horizontal<true>(buf, rows + y * X, X);
                    }
                }
            }
            for (int h = 0; h < r.h; h += 8)
                for (int x = 0; x < r.w; x += W) {
                    S::template vertical<true, 8>([&](int j) { return S::load(rows + (h + j) * X + x); },
                                                  [&](int j, V a, V b) {
                                                      int y = r.y + h + j;
                                                      if (y >= ny) return;
                                                      S::put(dst + at(r.x + x, y, r.z + t), a, r.w - x);
                                                      if (y + 1 < ny)
                                                          S::put(dst + at(r.x + x, y + 1, r.z + t), b,
                                                                 r.w - x);
                                                  });
                }
        }
    }
};
enum Pass { XYZ, XY, Zonly };
struct NoHook {
    void operator()(Region) const {}
};
template <class T, bool I, class Hook = NoHook>
void apply(const T *src, T *dst, Shape full, Shape ac, Pass mode, Options opt, Hook hook = {}, T *low = nullptr) {
    constexpr int Z = sizeof(T) == 4 ? 16 : 8;
    int bx = opt.bx, by = opt.by, bz = mode == XY ? 1 : mode == Zonly || I ? std::max(Z, opt.bz) : opt.bz;
    if (mode == Zonly || I) bz = ceildiv(bz, Z) * Z;
    if (mode == XY) bz = 1;
#if WALTZ_WIDE
    // The 8-row Z producer and the 16-row Y window do not grow with by.
    if constexpr (I)
        if (mode == XYZ && omp_get_max_threads() == 1) bz = Z;
#endif
    int sx = ceildiv(ac.nx, bx), sy = ceildiv(ac.ny, by), sz = ceildiv(ac.nz, bz);
    Block<T> b(src, dst, full, ac);
    b.low = low;
    int count = sx * sy * sz;
#pragma omp parallel if (count > 1)
    {
        static thread_local std::vector<T> pool;
#if WALTZ_WIDE
        size_t need = size_t(bx + 64) * (by + 8) * (bz + 10) + 64;
        if constexpr (I)
            if (mode == XYZ && bz == Z)
                need = size_t(12 * bx + 18 * Wide<T>::W) * Z + 8 * bx;
        if constexpr (!I)
            if (mode == XYZ) need = size_t(bx * 8 + 64 / sizeof(T)) * (Z / 2 + 8) + 8 * (bx + 2 * Wide<T>::W);
        if constexpr (I)
            if (mode == XY && ac.nz == 1)
                need = size_t(14 * bx + 3 * Wide<T>::W);
        if (mode != Zonly && pool.size() < need + 64 / sizeof(T)) pool.resize(need + 64 / sizeof(T));
        T *buf = reinterpret_cast<T *>((uintptr_t(pool.data()) + 63) & ~uintptr_t(63));
#else
                size_t need = (bx + 24) * (by + 8) * (bz + 10) + 64;
                if (mode != Zonly && pool.size() < need) pool.resize(need);
#endif
#pragma omp for schedule(static)
        for (int k = 0; k < count; k++) {
            int x = (k % sx) * bx, y = (k / sx % sy) * by, z = (k / (sx * sy)) * bz;
            Region r{x, y, z, min(bx, int(ac.nx) - x), min(by, int(ac.ny) - y), min(bz, int(ac.nz) - z)};
            if (mode == Zonly)
                b.template zonly<I, Z>(r);
            else if constexpr (I) {
                if (ac.nx == full.nx && ac.ny == full.ny && ac.nz == full.nz && bz <= 64 * Z) {
#if WALTZ_WIDE
                    if (mode == XYZ)
                        b.template synthesis<true, true>(r, buf);
                    else
                        b.template synthesis<false, true>(r, buf);
                } else if (mode == XYZ)
                    b.template synthesis<true>(r, buf);
                else
                    b.template synthesis<false>(r, buf);
#else
                            if (mode == XYZ)
                                b.template synthesis<true, true>(r, pool.data());
                            else
                                b.template synthesis<false, true>(r, pool.data());
                        } else if (mode == XYZ)
                            b.template synthesis<true>(r, pool.data());
                        else
                            b.template synthesis<false>(r, pool.data());
#endif
            } else {
#if WALTZ_WIDE
                if (mode == XYZ)
                    b.template analysis<true>(r, buf);
                else
                    b.template analysis<false>(r, buf);
#else
                        if (mode == XYZ)
                            b.template analysis<true>(r, pool.data());
                        else
                            b.template analysis<false>(r, pool.data());
#endif
            }
            hook(r);
        }
    }
}
// Plane transform. Keep the nested low coefficients for a short run of X
// in the worker's private cache, stream the detail bands once.
template <class T, bool I, class Hook>
void zstack(const T *src, T *dst, Shape s, int levels, int bx, Hook hook) {
#if WALTZ_WIDE
    using S = Wide<T>;
    using V = typename S::V;
#else
            using S = Vec<T>;
            using V = typename S::V;
#endif
    constexpr int Z = sizeof(T) == 4 ? 16 : 8, W = S::W;
    size_t plane = size_t(s.nx) * s.ny;
    constexpr bool linear=std::is_same_v<Hook,NoHook>;
    int n[6]={int(s.nz)};
    if constexpr(linear) {
        // Treat XY as a single vector of independent Z columns. In
        // serial execution pair two X cache strips without changing
        // the microtile length along Z. Repeated (x,y) boundary tails
        // collapse to a single masked vector for the full XY domain.
        if (omp_get_max_threads()==1) bx*=2;

    }
    const size_t chunks=linear ? (plane+bx-1)/bx : size_t(s.ny)*ceildiv(s.nx,bx);
    for (int i = 0; i < levels; i++) n[i + 1] = half(n[i]);
#pragma omp parallel
    {
        static thread_local std::vector<T> pool;
        size_t cap = size_t(n[1]) * bx;
#if WALTZ_WIDE
        if (pool.size() < cap * 2 + 64 / sizeof(T)) pool.resize(cap * 2 + 64 / sizeof(T));
#else
                if (pool.size() < cap * 2) pool.resize(cap * 2);
#endif
#pragma omp for schedule(static)
        for (size_t row=0;row<chunks;row++){
            int x0=0,y=0,w;
            size_t base;
            if constexpr(linear){
                base=row*bx;w=int(min(size_t(bx),plane-base));
            } else {
                int cols=ceildiv(s.nx,bx);
                y=row/cols;x0=row%cols*bx;
                w=min(bx,int(s.nx)-x0);
                base=size_t(y)*s.nx+x0;
            }
#if WALTZ_WIDE
            T *prior = reinterpret_cast<T *>((uintptr_t(pool.data()) + 63) & ~uintptr_t(63)),
              *next = prior + cap;
#else
                    T *prior = pool.data(), *next = prior + cap;
#endif
            for (int k = 0; k < levels; k++) {
                int l = I ? levels - 1 - k : k, lo = n[l + 1];
                for (int u = 0; u < n[l]; u += Z) {
                    const T *ip[Z + 8];
                    T *op[Z];
                    for (int j = 0; j < Z + 8; j++) {
                        int z = load_index<I>(u + j - 4, n[l]);
                        ip[j] = k == 0 || (I && z >= lo) ? src + base + z * plane : prior + size_t(z) * bx;
                    }
                    int len = min(Z, n[l] - u);
                    for (int j = 0; j < len; j++) {
                        int z = I ? u + j : band(u + j, n[l]);
                        op[j] = k == levels - 1 || (!I && z >= lo) ? dst + base + z * plane
                                                                   : next + size_t(z) * bx;
                    }
                    int x = 0;
                    if (len == Z)
                        for (; x + W <= w; x += W)
                            S::template vertical<I, Z>([&](int j) { return S::load(ip[j] + x); },
                                                       [&](int j, V a, V b) {
                                                           S::store(op[j] + x, a);
                                                           S::store(op[j + 1] + x, b);
                                                       });
                    for (; x + W <= w; x += W) {
                        V v[Z];
                        S::template vertical<I, Z>([&](int j) { return S::load(ip[j] + x); },
                                                   [&](int j, V a, V b) {
                                                       v[j] = a;
                                                       v[j + 1] = b;
                                                   });
                        for (int j = 0; j < len; j++) S::store(op[j] + x, v[j]);
                    }
                    for (; x < w; x += W) {
                        V v[Z];
                        S::template vertical<I, Z>(
                            [&](int j) {
                                V a{};
                                memcpy(&a, ip[j] + x, sizeof(T) * min(W, w - x));
                                return a;
                            },
                            [&](int j, V a, V b) {
                                v[j] = a;
                                v[j + 1] = b;
                            });
                        for (int j = 0; j < len; j++) S::put(op[j] + x, v[j], w - x);
                    }
                }
                std::swap(prior, next);
            }
            if constexpr (I && !linear) hook({x0, y, 0, w, 1, int(s.nz)});
        }
    }
}
template <class T, bool I, class Hook = NoHook>
void run(const T *in, T *data, T *tmp, Shape full, int lx, int lz, bool dyadic, Hook hook = {},
         T *final = nullptr, T *bands = nullptr) {
    if (!final) final = tmp;
    Shape shape = full, sz[10];
    Pass kind[10];
    int n = 0;
    Options opt(sizeof(T));
    auto record = [&](Pass mode) {
        kind[n] = mode;
        sz[n++] = shape;
        if (mode != XY) shape.nz = half(shape.nz);
        if (mode != Zonly) {
            shape.nx = half(shape.nx);
            shape.ny = half(shape.ny);
        }
    };
    if (dyadic)
        for (int j = 0; j < lx; j++) record(XYZ);
    else {
        for (int j = 0; j < lx; j++) record(XY);
    }
    if (!dyadic && lz) {
        if constexpr (!I) {
            zstack<T, false>(in, lx ? tmp : data, full, lz, opt.bx, NoHook{});
            in = tmp;
        }
        if (!lx) {
            if constexpr (I) zstack<T, true>(data, final, full, lz, opt.bx, hook);
            return;
        }
    }
    if (!n) {
        memcpy(I ? final : data, in, sizeof(T) * full.nx * full.ny * full.nz);
        hook({0, 0, 0, int(full.nx), int(full.ny), int(full.nz)});
        return;
    }
    // Two disjoint X ranges at the full pitch hold alternating low bands.
    // Each detail is written only at its final location.
    T *prior = nullptr;
    // The wide kernel aligns each inverse X half to a vector. Keep the
    // contiguous input for narrower kernels whose vectors can straddle it.
    if (!WALTZ_WIDE || n < 2) bands = nullptr;
    for (int k = 0; k < n; k++) {
        int j = I ? n - 1 - k : k;
        Shape s = sz[j];
        if constexpr (I) {
            if (j == 0) {
                if (!dyadic && lz) {
                    apply<T, true>(data, tmp, full, s, kind[j], opt, NoHook{}, prior);
                    if (final != tmp) {
                        zstack<T, true>(tmp, final, full, lz, opt.bx, hook);
                        break;
                    }
                    zstack<T, true>(tmp, data, full, lz, opt.bx, NoHook{});
#pragma omp parallel for schedule(static)
                    for (int y = 0; y < int(full.ny); y++) {
                        for (unsigned z = 0; z < full.nz; z++) {
                            size_t a = (size_t(z) * full.ny + y) * full.nx;
                            memcpy(tmp + a, data + a, full.nx * sizeof(T));
                        }
                        for (int x = 0; x < int(full.nx); x += opt.bx)
                            hook({x, y, 0, min(opt.bx, int(full.nx) - x), 1, int(full.nz)});
                    }
                } else
                    apply<T, true>(data, final, full, s, kind[j], opt, hook, prior);
                break;
            }
        }
        if (bands) {
            T *next = bands + (((I ? j - 1 : j) & 1) ? half(full.nx) : 0);
            if constexpr (I)
                apply<T, true>(data, next, full, s, kind[j], opt, NoHook{}, prior);
            else
                apply<T, false>(k ? prior : in, data, full, s, kind[j], opt, NoHook{}, k + 1 < n ? next : nullptr);
            prior = next;
            continue;
        }
        bool first = !I && k == 0;
        apply<T, I>(first ? in : data, first ? data : tmp, full, s, kind[j], opt);
        if (!first) {
            size_t plane = size_t(full.nx) * full.ny;
#pragma omp parallel for schedule(static)
            for (int i = 0; i < int(s.ny * s.nz); i++) {
                size_t off = (i / s.ny) * plane + (i % s.ny) * full.nx;
                memcpy(data + off, tmp + off, s.nx * sizeof(T));
            }
        }
    }
}
}
