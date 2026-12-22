#include "codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#ifdef __AVX2__
#include <unistd.h>
#endif

namespace waltz_cpu_detail {
// Each low-pass step keeps ceil(n / 2) samples. Dimensions are positive.
inline std::uint32_t level_size(std::uint32_t n, unsigned level) {
    return 1 + ((n - 1) >> level);
}
} // namespace waltz_cpu_detail

#ifdef __AVX2__
// Tiled AVX2 and AVX-512 lifting.
namespace waltz_cpu_detail::tile {
using std::min;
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
struct CacheTile {
    static constexpr int max_bx = 448;
    int bx, by, bz;
    explicit CacheTile(int bytes) {
#if defined(_SC_LEVEL2_CACHE_SIZE) && defined(_SC_LEVEL3_CACHE_SIZE)
        static const long l2 = sysconf(_SC_LEVEL2_CACHE_SIZE);
        static const long llc = sysconf(_SC_LEVEL3_CACHE_SIZE);
#else
        constexpr long l2 = 0, llc = 0;
#endif
        const int n = omp_get_max_threads();
        if (n == 1 && l2 >= 2 * 1024 * 1024 && llc >= 16 * 1024 * 1024) {
            bx = max_bx;
            by = 64;
            bz = bytes == 4 ? 32 : 16;
        } else if (l2 >= 1024 * 1024) {
            bx = max_bx;
            by = 32;
            bz = 16;
        } else {
            bx = 224;
            by = 32;
            bz = 16;
        }
    }
};

// AVX2 and AVX-512 use the same lifting order. Only the vector operations differ.
template <class T> struct Vec {
    using V = SampleVector<T>;
    static constexpr int W = sizeof(V) / sizeof(T);
    static inline V load(const T *p) {
        V v;
        memcpy(&v, p, sizeof(V));
        return v;
    }
    static inline void store(T *p, V v) { memcpy(p, &v, sizeof(V)); }
    static constexpr T a = T(-1.586134342059924), b = T(-0.052980118572961), g = T(0.882911075530934),
                       d = T(0.443506852043971), k = T(1.1496043988602418), ik = T(1) / k;
#ifdef __AVX512F__
    static inline V fma(T a, V x, V y) {
        if constexpr (sizeof(T) == 4)
            return _mm512_fmadd_ps(_mm512_set1_ps(a), x, y);
        else
            return _mm512_fmadd_pd(_mm512_set1_pd(a), x, y);
    }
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
#else
    static inline V fma(T a, V x, V y) {
        if constexpr (sizeof(T) == 4)
            return _mm256_fmadd_ps(_mm256_set1_ps(a), x, y);
        else
            return _mm256_fmadd_pd(_mm256_set1_pd(a), x, y);
    }
    static inline void put(T *p, V v, int n) {
        if (n >= W)
            store(p, v);
        else if (n > 0)
            memcpy(p, &v, n * sizeof(T));
    }
#endif
    // Forward/inverse streaming lifting. Only a single previous value of each
    // dependency is live. Inverse Y/Z endpoints must keep their own FMA rounding.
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
#ifdef __AVX512F__
    static inline V back(V a, V b) {
        return (V)_mm512_alignr_epi32((__m512i)b, (__m512i)a, 16 - sizeof(T) / 4);
    }
    static inline V joined(V a, V b) {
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
#else
    static inline V back(V a, V b) {
        const __m256i low = _mm256_permute2x128_si256((__m256i)a, (__m256i)b, 0x21);
        return (V)_mm256_alignr_epi8((__m256i)b, low, 16 - sizeof(T));
    }
    static inline V joined(V a, V b) {
        if constexpr (W == 8)
            return _mm256_permute2f128_ps(a, b, 0x21);
        else
            return b;
    }
#endif
    template <bool I, bool OnlyLow = false>
    static inline void horizontal(const T *__restrict p, T *__restrict q, int n, const T *hi = nullptr, T *detail = nullptr) {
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
#ifdef __AVX512F__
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
#ifdef __AVX512F__
                en = split<0>(x, y);
                on = split<1>(x, y);
#else
                if constexpr (W == 8) {
                    V l = _mm256_permute2f128_ps(x, y, 0x20), h = _mm256_permute2f128_ps(x, y, 0x31);
                    en = _mm256_shuffle_ps(l, h, 0x88);
                    on = _mm256_shuffle_ps(l, h, 0xdd);
                } else {
                    V l = _mm256_permute2f128_pd(x, y, 0x20), h = _mm256_permute2f128_pd(x, y, 0x31);
                    en = _mm256_unpacklo_pd(l, h);
                    on = _mm256_unpackhi_pd(l, h);
                }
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
                    store((detail ? detail : q + m) + i - W, joined(vf, fn) * (-ik));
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

struct Region {
    int x, y, z, w, h, l;
};
template <class T> static inline typename Vec<T>::V gather_edge(const T *p, const int *idx) {
#ifdef __AVX512F__
    if constexpr (sizeof(T) == 4)
        return _mm512_i32gather_ps(_mm512_loadu_si512(idx), p, 4);
    else
        return _mm512_i32gather_pd(_mm256_loadu_si256((const __m256i *)idx), p, 8);
#else
    if constexpr (sizeof(T) == 4)
        return _mm256_i32gather_ps(p, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(idx)), 4);
    else
        return _mm256_i32gather_pd(p, _mm_loadu_si128(reinterpret_cast<const __m128i *>(idx)), 8);
#endif
}

template <class T> struct Block {
    using S = Vec<T>;
    using V = typename S::V;
    static constexpr int W = S::W;
    const T *src;
    T *dst;
    T *low = nullptr;
    int nx, ny, nz;
    size_t stride, plane;
    const uint8_t *active_bricks;
    int bricks_x, bricks_y, brick_depth;

    Block(const T *in, T *out, const WaltzConfig& full, int x, int y, int z, const Buffers<T>& buffers)
        : src(in), dst(out), nx(x), ny(y), nz(z), stride(full.dimx), plane(size_t(full.dimx) * full.dimy),
          active_bricks(buffers.active_bricks), bricks_x(ceildiv(full.dimx, 16)), bricks_y(ceildiv(full.dimy, 16)),
          brick_depth(buffers.brick_depth) {}

    // The finest IDWT may skip a region only if every overlapping brick is zero.
    bool has_active_brick(int x0, int x1, int y0, int y1, int z0, int z1) const {
        for (int z = z0 / brick_depth; z <= z1 / brick_depth; z++)
            for (int y = y0 / 16; y <= y1 / 16; y++) {
                const uint8_t *p = active_bricks + (size_t(z) * bricks_y + y) * bricks_x;
#ifdef __AVX512F__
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

    size_t at(int x, int y, int z) const { return x + stride * y + plane * z; }
    // A forward strip can span multiple eight-row numerical tiles.
    // No edge contraction occurs in forward lifting.
    static constexpr int strip_rows = 8 * (sizeof(V) / 32);
    template <bool XYZ> void analysis(Region r, T *buf) const {
        constexpr int Z = sizeof(T) == 4 ? 8 : 4, strip = strip_rows;
        int X = ceildiv(r.w, 2 * W) * 2 * W, Y = ceildiv(r.h, strip) * strip;
        int pitch = X + 2 * W, area = X + 64 / sizeof(T);

        constexpr int depth = Z + 8;
        if constexpr (XYZ) area = X * strip + 64 / sizeof(T);
        T *rows = buf + (XYZ ? depth : r.l) * area;
        int ix[2 * CacheTile::max_bx + 2 * W];
        for (int x = 0; x < X + 2 * W; x += W) {
            if (r.x + x >= 4 && r.x + x - 4 + W <= nx) continue;
            for (int k = 0; k < W; k++) ix[x + k] = mirror(r.x + x - 4 + k, nx);
        }
        size_t ys[136];
        for (int j = 0; j < Y + 8; j++) ys[j] = stride * mirror(r.y + j - 4, ny);
        auto produce = [&](int t, int y0, int height) {
            int z = XYZ ? mirror(r.z + t - 4, nz) : r.z + t;
            auto base = src + plane * z;
            for (int h = y0; h < y0 + height; h += strip) {
                for (int x = 0; x < X + 2 * W; x += W) {
                    if (r.x + x >= 4 && r.x + x - 4 + W <= nx) {
                        S::template vertical<false, strip>(
                            [&](int j) { return S::load(base + ys[h + j] + r.x + x - 4); },
                            [&](int j, V a, V b) {
                                S::store(rows + j * pitch + x, a);
                                S::store(rows + (j + 1) * pitch + x, b);
                            });
                    } else
                        S::template vertical<false, strip>(
                            [&](int j) { return gather_edge(base + ys[h + j], ix + x); },
                            [&](int j, V a, V b) {
                                S::store(rows + j * pitch + x, a);
                                S::store(rows + (j + 1) * pitch + x, b);
                            });
                }
                if constexpr (XYZ) {
                    for (int j = 0; j < strip; ++j)
                        S::template horizontal<false>(rows + j * pitch, buf + (t % depth) * area + (h - y0 + j) * X, X);
                } else {
                    // Direct XY output for complete vectors. A partial final
                    // vector must not overwrite its neighbor's coefficients.
                    for (int j = 0; j < strip && h + j < r.h; ++j) {
                        int row = r.y + h + j;
                        size_t offset = at(r.x / 2, band(row, ny), r.z + t);
                        T *l = (low && !(row & 1) ? low : dst) + offset;
                        T *d = dst + offset + half(nx);
                        if (r.w == X) {
                            S::template horizontal<false>(rows + j * pitch, l, X, nullptr, d);
                        } else {
                            S::template horizontal<false>(rows + j * pitch, buf, X);
                            memcpy(l, buf, half(r.w) * sizeof(T));
                            if (r.w > 1) memcpy(d, buf + X / 2, (r.w / 2) * sizeof(T));
                        }
                    }
                }
            }
        };
        auto consume = [&](int y, int y0, int t) {
            int oy = band(r.y + y, ny);
            for (int side = 0; side < 2; side++) {
                int x0 = r.x / 2 + side * half(nx), w = (r.w + 1 - side) / 2;
                auto base = buf + X * (y - y0) + side * (X / 2);
                auto low_dst = low && !side && !((r.y + y) & 1) ? low : dst;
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
            for (int t = 0; t < r.l; ++t) produce(t, 0, Y);
        }
    }
    template <bool XYZ, bool Sparse = false> void synthesis(Region r, T *buf) const {
        constexpr int Z = sizeof(T) == 4 ? 16 : 8;
        int X = ceildiv(r.w, 2 * W) * 2 * W, Y = ceildiv(r.h, 8) * 8, L = XYZ ? ceildiv(r.l, Z) * Z : r.l;
        int pitch = X + (XYZ ? 2 * W : 8), area = pitch * (Y + 8) + 64 / sizeof(T);
        int col[2 * CacheTile::max_bx + 2 * W];
        for (int j = 0; j < pitch / 2; j++) {
            col[j] = load_index<true>(r.x - 4 + 2 * j, nx);
            col[j + pitch / 2] = load_index<true>(r.x - 3 + 2 * j, nx);
        }
        unsigned char regular[2 * CacheTile::max_bx + 2 * W] = {};
        for (int j = 0; j + W <= pitch; j += W) {
            bool ok = true;
            for (int i = 1; i < W; i++) ok &= col[j + i] == col[j] + i;
            regular[j] = ok;
        }
        size_t ys[136];
        for (int j = 0; j < Y + 8; j++) ys[j] = stride * load_index<true>(r.y + j - 4, ny);
        int xmin[2], xmax[2], ymin[2], ymax[2];
        if constexpr (Sparse) {
            for (int b = 0; b < 2; b++) {
                auto p = col + b * pitch / 2;
                auto q = std::minmax_element(p, p + X / 2 + 4);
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
                            if (key && has_active_brick(xmin[a], xmax[a], ymin[b], ymax[b], zmin, zmax))
                                bits |= 1u << key;
                        }
                }
                live[t / (XYZ ? Z : 1)] = bits;
            }
        }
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
        T *rows = buf + L * area;
        if constexpr (XYZ)
            for (int t = 0; t < r.l; t += Z) {
                size_t off[Z + 8];
                if constexpr (XYZ)
                    for (int j = 0; j < Z + 8; j++) off[j] = plane * load_index<true>(r.z + t + j - 4, nz);
                else
                    off[0] = plane * (r.z + t);
                for (int y = 1; y < Y + 8; y++) {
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
                            return gather_edge(line + off[j], col + x);
                        };
                        T *q = buf + t * area + y * pitch + x;
                        if constexpr (Sparse) {
                            if (!qbits) {
                                // Each half is exactly W aligned. The X pass does not read
                                // missing detail; only missing low paired with live high needs zero.
                                unsigned high = 2 * (y & 1) + 1;
                                if (x >= pitch / 2 || !((live[t / Z] >> high) & 17)) continue;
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
                for (int y = 1; y < Y + 8; y++) {
                    if constexpr (Sparse) {
                        unsigned k = bands >> (2 * (y & 1));
                        if (!(k & 3)) {
                            memset(rows + y * X, 0, sizeof(T) * X);
                            continue;
                        }
                        if (!(k & 2)) {
                            S::template horizontal<true, true>(buf + t * area + y * pitch, rows + y * X, X,
                                                               buf + t * area + y * pitch + pitch / 2);
                            continue;
                        }
                    }
                    S::template horizontal<true>(buf + t * area + y * pitch, rows + y * X, X,
                                                 buf + t * area + y * pitch + pitch / 2);
                }
            } else {
                int start = r.x / 2 - 2, count = X / 2 + 4, n0 = half(nx);
                int lo = std::max(0, -start), end = min(count, nx / 2 - start);
                for (int y = 1; y < Y + 8; y++) {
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

template <class T, bool I>
void apply(const T *src, T *dst, const WaltzConfig& full, int nx, int ny, int nz,
           bool dyadic, const CacheTile& opt, const Buffers<T>& buffers, T *low = nullptr) {
    constexpr int Z = sizeof(T) == 4 ? 16 : 8;
    const int threads = omp_get_max_threads();
    // Use wider X regions for the streaming paths. Keep independent
    // inverse tasks for a multi-threaded team.
    int bx = opt.bx, by = opt.by, bz = opt.bz;
    if (!dyadic) bz = 1;
    else if (I) bz = ceildiv(bz, Z) * Z;
    if constexpr (I) {
        if (threads == 1) {
            bx *= 2;
            if (dyadic) bz = Z;
        }
    } else {
        bx *= 2;
        if (dyadic) bz = Z / 2;
    }
    const int sx = ceildiv(nx, bx), sy = ceildiv(ny, by), sz = ceildiv(nz, bz);
    const int tiles = sx * sy * sz;
    const bool stream = !I && dyadic;
    Block<T> b(src, dst, full, nx, ny, nz, buffers);
    b.low = low;
    const int count = stream ? min(threads, tiles) : tiles;
#pragma omp parallel if (count > 1)
    {
        static thread_local std::vector<T> pool;
        size_t need;
        if constexpr (I) {
            if (dyadic && bz == Z)
                need = size_t(12 * bx + 18 * Block<T>::W) * Z + 8 * bx;
            else if (!dyadic && nz == 1)
                need = size_t(14 * bx + 3 * Block<T>::W);
            else
                need = size_t(bx + 64) * (by + 8) * (bz + 10) + 64;
        } else {
            constexpr int H = Block<T>::strip_rows;
            need = (dyadic ? size_t(bx * H + 64 / sizeof(T)) * (Z / 2 + 8)
                                : size_t(bx) + 64 / sizeof(T))
                 + H * (bx + 2 * Block<T>::W);
        }
        if (pool.size() < need + 64 / sizeof(T)) pool.resize(need + 64 / sizeof(T));
        T *buf = reinterpret_cast<T *>((uintptr_t(pool.data()) + 63) & ~uintptr_t(63));
#pragma omp for schedule(static)
        for (int k = 0; k < count; k++) {
            if constexpr (!I) {
                if (stream) {
                    // Flatten with Z fastest; grant each worker a contiguous interval.
                    // Merge consecutive steps for the same XY tile before lifting.
                    // At most one new Z seam per worker boundary, even on short grids.
                    int first = int(int64_t(k) * tiles / count);
                    const int end = int(int64_t(k + 1) * tiles / count);
                    while (first < end) {
                        const int col = first / sz;
                        const int stop = min(end, (col + 1) * sz);
                        const int x = (col % sx) * bx, y = (col / sx) * by, z = (first % sz) * bz;
                        Region r{x, y, z, min(bx, nx - x), min(by, ny - y),
                                 min((stop - first) * bz, nz - z)};
                        b.template analysis<true>(r, buf);
                        first = stop;
                    }
                    continue;
                }
            }
            int x = (k % sx) * bx, y = (k / sx % sy) * by, z = (k / (sx * sy)) * bz;
            Region r{x, y, z, min(bx, nx - x), min(by, ny - y), min(bz, nz - z)};
            if constexpr (I) {
                if (nx == int(full.dimx) && ny == int(full.dimy) && nz == int(full.dimz) && bz <= 64 * Z) {
                    if (dyadic)
                        b.template synthesis<true, true>(r, buf);
                    else
                        b.template synthesis<false, true>(r, buf);
                } else if (dyadic)
                    b.template synthesis<true>(r, buf);
                else
                    b.template synthesis<false>(r, buf);
            } else {
                b.template analysis<false>(r, buf);
            }
        }
    }
}
// Plane transform. Keep the nested low coefficients for a short run of X
// in the worker's private cache, stream the detail bands once.
template <class T, bool I>
void zstack(const T *src, T *dst, const WaltzConfig& cfg, int levels, int bx) {
    using S = Vec<T>;
    using V = typename S::V;
    constexpr int Z = sizeof(T) == 4 ? 16 : 8, W = S::W;
    // Flatten independent XY columns so only the final vector needs a tail.
    const size_t plane = size_t(cfg.dimx) * cfg.dimy;
    if (omp_get_max_threads() == 1) bx *= 2;
    const size_t chunks = (plane + bx - 1) / bx;
    int n[6] = {int(cfg.dimz)};
    for (int i = 0; i < levels; i++) n[i + 1] = half(n[i]);
#pragma omp parallel
    {
        static thread_local std::vector<T> pool;
        size_t cap = size_t(n[1]) * bx;
#ifdef __AVX512F__
        if (pool.size() < cap * 2 + 64 / sizeof(T)) pool.resize(cap * 2 + 64 / sizeof(T));
#else
        if (pool.size() < cap * 2) pool.resize(cap * 2);
#endif
#pragma omp for schedule(static)
        for (size_t row = 0; row < chunks; ++row) {
            const size_t base = row * bx;
            const int w = int(min(size_t(bx), plane - base));
#ifdef __AVX512F__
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
        }
    }
}

// Only low bands feed the next level. Details are written at their final offsets.
template <class T, bool I>
void run(const T *in, Buffers<T> b, const WaltzConfig& full, int lx, int lz, bool dyadic,
         T *final, T *bands) {
    T *data = b.data;
    T *tmp = b.scratch;
    const CacheTile opt(sizeof(T));
    if (!dyadic && lz) {
        if constexpr (!I) {
            zstack<T, false>(in, lx ? tmp : data, full, lz, opt.bx);
            in = tmp;
        }
        if (!lx) {
            if constexpr (I) zstack<T, true>(data, final, full, lz, opt.bx);
            return;
        }
    }
    if (!lx) {
        memcpy(I ? final : data, in, sizeof(T) * full.num);
        return;
    }
    // Two disjoint X ranges at the full pitch hold alternating low bands.
    // Each detail is written only at its final location.
    T *prior = nullptr;
    for (int k = 0; k < lx; k++) {
        const int j = I ? lx - 1 - k : k;
        const int nx = level_size(full.dimx, j);
        const int ny = level_size(full.dimy, j);
        const int nz = dyadic ? level_size(full.dimz, j) : full.dimz;
        if constexpr (I) {
            if (j == 0) {
                if (!dyadic && lz) {
                    apply<T, true>(data, tmp, full, nx, ny, nz, dyadic, opt, b, prior);
                    zstack<T, true>(tmp, final, full, lz, opt.bx);
                } else
                    apply<T, true>(data, final, full, nx, ny, nz, dyadic, opt, b, prior);
                break;
            }
        }
        if constexpr (I) {
            T *next = bands + (((j - 1) & 1) ? half(full.dimx) : 0);
            apply<T, true>(data, next, full, nx, ny, nz, dyadic, opt, b, prior);
            prior = next;
        } else {
            T *next = j + 1 < lx ? bands + ((j & 1) ? half(full.dimx) : 0) : nullptr;
            apply<T, false>(j ? prior : in, data, full, nx, ny, nz, dyadic, opt, b, next);
            prior = next;
        }
    }
}
} // namespace waltz_cpu_detail::tile
#endif

namespace waltz_cpu_detail {

template<class T>
void dwt(const T* input, Buffers<T> b, const WaltzConfig& c, int lx, int lz, bool dyadic) {
#ifdef __AVX2__
    // Reuse the repair buffer for low bands before PWE collection.
    tile::run<T, false>(input, b, c, lx, lz, dyadic, nullptr, b.errors);
#else
    std::memcpy(b.data, input, c.num * sizeof(T));
    scalar_transform<T, false>(b.data, b.scratch, c, lx, lz, dyadic);
#endif
}

template<class T>
T* direct_output(T* out, T q, int lx, int lz, const T* errors, uint32_t num_pwe) {
#ifdef __AVX2__
    // Each inverse axis grows the infinity norm by less than 32. Reserve
    // 31 bits for magnitude plus two bits for rounding and the final repair.
    const T largest = std::numeric_limits<T>::max();
    if (uintptr_t(out) % alignof(T) || !(q <= std::ldexp(largest, -33 - 5 * (2 * lx + lz))))
        return nullptr;
    for (uint32_t i = 0; i < num_pwe; ++i)
        if (!(std::fabs(errors[i]) <= largest / 2)) return nullptr;
    return out;
#else
    return nullptr; // Scalar lifting transforms the coefficient array in place.
#endif
}

template<class T>
T* idwt(Buffers<T> b, const WaltzConfig& c, int lx, int lz, bool dyadic, T* bands, T* output) {
#ifdef __AVX2__
    // Plane synthesis with both passes uses scratch for the intermediate XY result.
    if (!output) output = (!dyadic && lz && lx) ? b.data : b.scratch;
    tile::run<T, true>(b.data, b, c, lx, lz, dyadic, output, bands);
    return output;
#else
    scalar_transform<T, true>(b.data, b.scratch, c, lx, lz, dyadic);
    return b.data;
#endif
}

template void dwt(const float*, Buffers<float>, const WaltzConfig&, int, int, bool);
template float* direct_output(float*, float, int, int, const float*, uint32_t);
template float* idwt(Buffers<float>, const WaltzConfig&, int, int, bool, float*, float*);
template void dwt(const double*, Buffers<double>, const WaltzConfig&, int, int, bool);
template double* direct_output(double*, double, int, int, const double*, uint32_t);
template double* idwt(Buffers<double>, const WaltzConfig&, int, int, bool, double*, double*);

} // namespace waltz_cpu_detail

// Scalar builds use the axis-by-axis transform. SIMD builds keep it only
// as a reference for the transform tests.
#if !defined(__AVX2__) || defined(WALTZ_CPU_BUILD_TESTS)

// This arithmetic profile matches the production CUDA 13.1 default-fmad PTX.
// Besides warp97's explicit madd, NVCC contracts two one-use halo endpoint
// normalizations into their following sum (see halo's folded_endpoints).
// Keep those contractions explicit here; build without implicit contraction
// or fast-math. std::fma keeps the scalar path correctly rounded even when
// the baseline architecture does not have a hardware FMA.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace waltz_cpu_detail {
namespace {

template<class T> struct Constants {
    static constexpr T a = T(-1.586134342059924);
    static constexpr T b = T(-0.052980118572961);
    static constexpr T g = T(0.882911075530934);
    static constexpr T d = T(0.443506852043971);
    static constexpr T k = T(1.1496043988602418);
    static constexpr T ik = T(1) / k;
};

enum Axis { X, Y, Z };

std::uint32_t half(std::uint32_t n) { return n / 2 + n % 2; }

std::uint32_t reflect(std::int64_t p, std::uint32_t n) {
    if (n <= 1) return 0;
    const std::int64_t period = 2 * std::int64_t(n) - 2;
    std::int64_t r = p % period;
    if (r < 0) r += period;
    return std::uint32_t(r < n ? r : period - r);
}

std::uint32_t coefficient(std::int64_t p, std::uint32_t n) {
    const std::uint32_t r = reflect(p, n);
    return r / 2 + (r % 2 ? half(n) : 0);
}

std::size_t line_stride(const WaltzConfig& full, Axis axis) {
    return axis == X ? 1 : axis == Y ? full.dimx : std::size_t(full.dimx) * full.dimy;
}

std::size_t line_offset(const WaltzConfig& full, unsigned row, Axis axis, std::size_t line) {
    const std::size_t outer = line / row, inner = line % row;
    if (axis == X) return (outer * full.dimy + inner) * full.dimx;
    if (axis == Y) return outer * full.dimx * full.dimy + inner;
    return outer * full.dimx + inner;
}

// These restricted loop bounds intentionally match the *local halo* lifting
// schedules, rather than a conventional whole-line CDF boundary treatment.
// In particular an odd or length-one axis must reflect the original spatial
// coordinate before looking up its split low/high coefficient.
template<class T, bool Inverse>
void halo(T* e, T* o, int pairs, bool folded_endpoints) {
    using C = Constants<T>;
    if constexpr (Inverse) {
        const T first_odd=o[0],last_odd=o[pairs-1];
        for (int j = 0; j < pairs; ++j) { e[j] *= C::ik; o[j] *= -C::k; }
        for (int j = 1; j < pairs; ++j) {
            // In the unrolled CUDA Y/Z halo, o[0] and o[pairs-1] are each
            // consumed once. Production PTX therefore uses fma(raw,-K,
            // scaled_neighbor), not add(mul(raw,-K),scaled_neighbor).
            // Warp-shuffled X has no such one-use values and must not fold.
            const T sum=folded_endpoints&&j==1?std::fma(first_odd,-C::k,o[1]):
                        folded_endpoints&&j==pairs-1?std::fma(last_odd,-C::k,o[pairs-2]):
                        o[j-1]+o[j];
            e[j] = std::fma(-C::d, sum, e[j]);
        }
        for (int j = 1; j < pairs-1; ++j)
            o[j] = std::fma(-C::g, e[j] + e[j+1], o[j]);
        for (int j = 2; j < pairs-1; ++j)
            e[j] = std::fma(-C::b, o[j-1] + o[j], e[j]);
        for (int j = 2; j < pairs-2; ++j)
            o[j] = std::fma(-C::a, e[j] + e[j+1], o[j]);
    } else {
        for (int j = 0; j < pairs-1; ++j)
            o[j] = std::fma(C::a, e[j] + e[j+1], o[j]);
        for (int j = 1; j < pairs-1; ++j)
            e[j] = std::fma(C::b, o[j-1] + o[j], e[j]);
        for (int j = 1; j < pairs-2; ++j)
            o[j] = std::fma(C::g, e[j] + e[j+1], o[j]);
        for (int j = 2; j < pairs-2; ++j)
            e[j] = std::fma(C::d, o[j-1] + o[j], e[j]);
        for (int j = 2; j < pairs-2; ++j) { e[j] *= C::k; o[j] *= -C::ik; }
    }
}

template<class T, bool Inverse>
void axis_scalar(T* data, T* scratch, const WaltzConfig& full, unsigned n, unsigned row,
                 std::size_t count, Axis axis, int tile) {
    const std::size_t stride = line_stride(full, axis);
    const int pairs = tile / 2 + 4;
    for (std::size_t line = 0; line < count; ++line) {
        T* const destination = data + line_offset(full, row, axis, line);
        for (std::uint32_t p = 0; p < n; ++p) scratch[p] = destination[std::size_t(p) * stride];
        for (std::uint64_t start = 0; start < n; start += unsigned(tile)) {
            T e[32], o[32];
            for (int j = 0; j < pairs; ++j) {
                const std::int64_t p = std::int64_t(start) - 4 + 2*j;
                const auto a = Inverse ? coefficient(p, n) : reflect(p, n);
                const auto b = Inverse ? coefficient(p+1, n) : reflect(p+1, n);
                e[j] = scratch[a]; o[j] = scratch[b];
            }
            halo<T, Inverse>(e, o, pairs, axis!=X);
            for (int j = 2; j < pairs-2; ++j) {
                const std::uint64_t p = start + 2*unsigned(j-2);
                if (p < n) {
                    const std::size_t at = Inverse ? std::size_t(p) : std::size_t(p/2);
                    destination[at*stride] = e[j];
                }
                if (p+1 < n) {
                    const std::size_t at = Inverse ? std::size_t(p+1) : std::size_t(half(n)+p/2);
                    destination[at*stride] = o[j];
                }
            }
        }
    }
}

template<class T, bool Inverse>
void axis_transform(T* data, T* scratch, const WaltzConfig& full, unsigned xy_level,
                    unsigned z_level, Axis axis, int tile) {
    const unsigned nx = level_size(full.dimx, xy_level);
    const unsigned ny = level_size(full.dimy, xy_level);
    const unsigned nz = level_size(full.dimz, z_level);
    const unsigned n = axis == X ? nx : axis == Y ? ny : nz;
    // Enumerate lines over the two axes perpendicular to the transform.
    const unsigned row = axis == X ? ny : nx;
    const std::size_t count = std::size_t(row) * (axis == Z ? ny : nz);
    axis_scalar<T,Inverse>(data, scratch, full, n, row, count, axis, tile);
}

} // namespace

template<class T, bool Inverse>
void scalar_transform(T* data, T* scratch, const WaltzConfig& full, unsigned lxy, unsigned lz, bool dyadic) {
    (void)workspace_elements(full);
    if (!data || !scratch || data == scratch)
        throw std::invalid_argument("Waltz CPU: nonoverlapping data and scratch are required");
    if (lxy > 5 || lz > 5 || (dyadic && lxy != lz))
        throw std::invalid_argument("Waltz CPU: invalid transform levels");

    constexpr int ztile = sizeof(T) == 4 ? 16 : 8;
    const auto plane_z = [&]() {
        if (dyadic || full.dimz == 1) return;
        for (unsigned step = 0; step < lz; ++step) {
            const unsigned level = Inverse ? lz - 1 - step : step;
            axis_transform<T,Inverse>(data, scratch, full, 0, level, Z, ztile);
        }
    };

    if constexpr (!Inverse) plane_z();
    for (unsigned step = 0; step < lxy; ++step) {
        const unsigned xy = Inverse ? lxy - 1 - step : step;
        const unsigned z = dyadic ? xy : 0;
        if constexpr (Inverse) {
            if (dyadic) axis_transform<T,true>(data, scratch, full, xy, z, Z, ztile);
            axis_transform<T,true>(data, scratch, full, xy, z, X, 56);
            axis_transform<T,true>(data, scratch, full, xy, z, Y, 8);
        } else {
            axis_transform<T,false>(data, scratch, full, xy, z, Y, 8);
            axis_transform<T,false>(data, scratch, full, xy, z, X, 56);
            if (dyadic) axis_transform<T,false>(data, scratch, full, xy, z, Z, ztile / 2);
        }
    }
    if constexpr (Inverse) plane_z();
}

template void scalar_transform<float, false>(float*, float*, const WaltzConfig&, unsigned, unsigned, bool);
template void scalar_transform<float, true>(float*, float*, const WaltzConfig&, unsigned, unsigned, bool);
template void scalar_transform<double, false>(double*, double*, const WaltzConfig&, unsigned, unsigned, bool);
template void scalar_transform<double, true>(double*, double*, const WaltzConfig&, unsigned, unsigned, bool);
} // namespace waltz_cpu_detail
#endif
