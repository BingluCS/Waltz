#include "codec.hpp"
#include "format/Layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace waltz_cpu_detail {
// Each low-pass step keeps ceil(n / 2) samples. Dimensions are positive.
inline std::uint32_t level_size(std::uint32_t n, unsigned level) {
    return 1 + ((n - 1) >> level);
}

namespace {
using std::min;

inline int half(int n) {
    return (n + 1) / 2;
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

constexpr int cache_width = 512;
template <class T> constexpr int lanes = sizeof(SimdVec<T>) / sizeof(T);
// Each row needs four neighbors on both sides, even for scalar loads.
template <class T> constexpr int x_padding = std::max(8, 2 * lanes<T>);
#ifdef __AVX512F__
constexpr int strip_rows = 16;
#else
constexpr int strip_rows = 8;
#endif

template <class T> inline SimdVec<T> load_vector(const T* p) {
    SimdVec<T> v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

template <class T> inline void store_vector(T* p, SimdVec<T> v) {
    std::memcpy(p, &v, sizeof(v));
}

template <class T> inline SimdVec<T> fmadd(T a, SimdVec<T> x, SimdVec<T> y) {
#ifdef __AVX512F__
    if constexpr (std::is_same_v<T, float>)
        return _mm512_fmadd_ps(_mm512_set1_ps(a), x, y);
    else
        return _mm512_fmadd_pd(_mm512_set1_pd(a), x, y);
#elif defined(__AVX2__)
    if constexpr (std::is_same_v<T, float>)
        return _mm256_fmadd_ps(_mm256_set1_ps(a), x, y);
    else
        return _mm256_fmadd_pd(_mm256_set1_pd(a), x, y);
#else
    return std::fma(a, x, y);
#endif
}

template <class T> inline void store_partial(T* p, SimdVec<T> v, int n) {
    if (n >= lanes<T>) {
        store_vector(p, v);
        return;
    }
    if (n <= 0) return;
#ifdef __AVX512F__
    const unsigned mask = (1u << n) - 1;
    if constexpr (std::is_same_v<T, float>)
        _mm512_mask_storeu_ps(p, mask, v);
    else
        _mm512_mask_storeu_pd(p, mask, v);
#else
    std::memcpy(p, &v, n * sizeof(T));
#endif
}

// Forward/inverse streaming lifting. Only a single previous value of each
// dependency is live. Inverse Y/Z endpoints must keep their own FMA rounding.
template <class T, bool Inverse, bool FoldEndpoints = true, class Load, class Save>
__attribute__((always_inline)) inline void lifting(int n, Load in, Save out) {
    using V = SimdVec<T>;
    const int P = n / 2 + 4;
    V e{}, o{}, f{}, r{};
    if constexpr (!Inverse) {
        e = in(0);
        o = fmadd(CDF97::alpha<T>, e + in(2), in(1));
        e = in(2);
        V x = fmadd(CDF97::alpha<T>, e + in(4), in(3));
        f = fmadd(CDF97::beta<T>, o + x, e);
        e = in(4);
        o = x;
        V y = fmadd(CDF97::alpha<T>, e + in(6), in(5));
        V h = fmadd(CDF97::beta<T>, o + y, e);
        r = fmadd(CDF97::gamma<T>, f + h, o);
        e = in(6);
        o = y;
        f = h;
#pragma GCC unroll 16
        for (int j = 3; j < P - 1; j++) {
            V en = in(2 * j + 2), on = fmadd(CDF97::alpha<T>, e + en, in(2 * j + 1));
            V fn = fmadd(CDF97::beta<T>, o + on, e), rn = fmadd(CDF97::gamma<T>, f + fn, o);
            out(2 * j - 6, fmadd(CDF97::delta<T>, r + rn, f) * CDF97::scale<T>, rn * (-CDF97::inv_scale<T>));
            e = en;
            o = on;
            f = fn;
            r = rn;
        }
    } else {
        o = in(3) * (-CDF97::scale<T>);
        const V left = FoldEndpoints ? fmadd(-CDF97::scale<T>, in(1), o) : in(1) * (-CDF97::scale<T>) + o;
        e = fmadd(-CDF97::delta<T>, left, in(2) * CDF97::inv_scale<T>);
        V x = in(5) * (-CDF97::scale<T>), h = fmadd(-CDF97::delta<T>, o + x, in(4) * CDF97::inv_scale<T>);
        f = fmadd(-CDF97::gamma<T>, e + h, o);
        e = h;
        o = x;
        V y = in(7) * (-CDF97::scale<T>), t = fmadd(-CDF97::delta<T>, o + y, in(6) * CDF97::inv_scale<T>),
          u = fmadd(-CDF97::gamma<T>, e + t, o);
        r = fmadd(-CDF97::beta<T>, f + u, e);
        e = t;
        o = y;
        f = u;
#pragma GCC unroll 16
        for (int j = 4; j < P; j++) {
            V raw = in(2 * j + 1), on = raw * (-CDF97::scale<T>);
            V sum = FoldEndpoints && j == P - 1 ? fmadd(-CDF97::scale<T>, raw, o) : o + on;
            V en = fmadd(-CDF97::delta<T>, sum, in(2 * j) * CDF97::inv_scale<T>);
            V fn = fmadd(-CDF97::gamma<T>, e + en, o), rn = fmadd(-CDF97::beta<T>, f + fn, e);
            out(2 * j - 8, r, fmadd(-CDF97::alpha<T>, r + rn, f));
            e = en;
            o = on;
            f = fn;
            r = rn;
        }
    }
}

#ifdef __AVX2__
// Consecutive X cores can share interior pair calculations since X has
// no contracted endpoint. Two discarded pairs remain on either side.
#ifdef __AVX512F__
template <class V> inline V back(V a, V b) {
    return (V)_mm512_alignr_epi32((__m512i)b, (__m512i)a, 16 - sizeof(a[0]) / sizeof(uint32_t));
}

template <class V> inline V joined(V a, V b) {
    return (V)_mm512_alignr_epi32((__m512i)b, (__m512i)a, sizeof(a[0]));
}

template <int B, class V> inline V split(V x, V y) {
    if constexpr (std::is_same_v<V, SimdVec<float>>)
        return (V)_mm512_permutex2var_epi32(
            (__m512i)x,
            _mm512_setr_epi32((0 + B), (2 + B), (4 + B), (6 + B), (8 + B), (10 + B), (12 + B), (14 + B), (16 + B),
                              (18 + B), (20 + B), (22 + B), (24 + B), (26 + B), (28 + B), (30 + B)),
            (__m512i)y);
    else
        return (V)_mm512_permutex2var_epi64(
            (__m512i)x,
            _mm512_setr_epi64((0 + B), (2 + B), (4 + B), (6 + B), (8 + B), (10 + B), (12 + B), (14 + B)),
            (__m512i)y);
}

template <int B, class V> inline V merge(V x, V y) {
    if constexpr (std::is_same_v<V, SimdVec<float>>)
        return (V)_mm512_permutex2var_epi32(
            (__m512i)x,
            _mm512_setr_epi32((0 + B * 8), (16 + B * 8), (1 + B * 8), (17 + B * 8), (2 + B * 8), (18 + B * 8),
                              (3 + B * 8), (19 + B * 8), (4 + B * 8), (20 + B * 8), (5 + B * 8), (21 + B * 8),
                              (6 + B * 8), (22 + B * 8), (7 + B * 8), (23 + B * 8)),
            (__m512i)y);
    else
        return (V)_mm512_permutex2var_epi64((__m512i)x,
                                            _mm512_setr_epi64((0 + B * 4), (8 + B * 4), (1 + B * 4), (9 + B * 4),
                                                              (2 + B * 4), (10 + B * 4), (3 + B * 4),
                                                              (11 + B * 4)),
                                            (__m512i)y);
}
#else
template <class V> inline V back(V a, V b) {
    const __m256i low = _mm256_permute2x128_si256((__m256i)a, (__m256i)b, 0x21);
    return (V)_mm256_alignr_epi8((__m256i)b, low, 16 - sizeof(a[0]));
}

template <class V> inline V joined(V a, V b) {
    if constexpr (std::is_same_v<V, SimdVec<float>>)
        return _mm256_permute2f128_ps(a, b, 0x21);
    else
        return b;
}
#endif
template <class T, bool Inverse, bool OnlyLow = false>
inline void lifting_x(const T* __restrict p, T* __restrict q, int n, const T* hi = nullptr, T* detail = nullptr) {
    using V = SimdVec<T>;
    constexpr int W = lanes<T>;
    V e{}, o{}, va{}, vb{}, vg{}, vd{}, vf{};
    int m = n / 2;
    for (int i = 0; i <= m; i += W) {
        V en, on, an, bn, gn, dn, fn;
        if constexpr (Inverse) {
            en = load_vector(p + i) * CDF97::inv_scale<T>;
            on = OnlyLow ? V{} * (-CDF97::scale<T>) : load_vector((hi ? hi : p + m + 4) + i) * (-CDF97::scale<T>);
            V op = back(o, on);
            an = fmadd(-CDF97::delta<T>, op + on, en);
            V ap = back(va, an);
            bn = fmadd(-CDF97::gamma<T>, ap + an, op);
            V bp = back(vb, bn);
            gn = fmadd(-CDF97::beta<T>, bp + bn, ap);
            dn = back(vg, gn);
            fn = fmadd(-CDF97::alpha<T>, dn + gn, bp);
            if (i) {
                V a0 = joined(vd, dn), a1 = joined(vf, fn);
#ifdef __AVX512F__
                store_vector(q + 2 * (i - W), merge<0>(a0, a1));
                store_vector(q + 2 * (i - W) + W, merge<1>(a0, a1));
#else
                if constexpr (std::is_same_v<T, float>) {
                    V l = _mm256_unpacklo_ps(a0, a1), h = _mm256_unpackhi_ps(a0, a1);
                    store_vector(q + 2 * (i - W), _mm256_permute2f128_ps(l, h, 0x20));
                    store_vector(q + 2 * (i - W) + W, _mm256_permute2f128_ps(l, h, 0x31));
                } else {
                    V l = _mm256_unpacklo_pd(a0, a1), h = _mm256_unpackhi_pd(a0, a1);
                    store_vector(q + 2 * (i - W), _mm256_permute2f128_pd(l, h, 0x20));
                    store_vector(q + 2 * (i - W) + W, _mm256_permute2f128_pd(l, h, 0x31));
                }
#endif
            }
        } else {
            V x = load_vector(p + 2 * i), y = load_vector(p + 2 * i + W);
#ifdef __AVX512F__
            en = split<0>(x, y);
            on = split<1>(x, y);
#else
            if constexpr (std::is_same_v<T, float>) {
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
            an = fmadd(CDF97::alpha<T>, ep + en, back(o, on));
            V ap = back(va, an);
            bn = fmadd(CDF97::beta<T>, ap + an, ep);
            V bp = back(vb, bn);
            gn = fmadd(CDF97::gamma<T>, bp + bn, ap);
            dn = fmadd(CDF97::delta<T>, back(vg, gn) + gn, bp);
            fn = gn;
            if (i) {
                store_vector(q + i - W, joined(vd, dn) * CDF97::scale<T>);
                store_vector((detail ? detail : q + m) + i - W, joined(vf, fn) * (-CDF97::inv_scale<T>));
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

template <class T> static inline SimdVec<T> gather_edge(const T* p, const int* idx) {
#ifdef __AVX512F__
    if constexpr (std::is_same_v<T, float>)
        return _mm512_i32gather_ps(_mm512_loadu_si512(idx), p, sizeof(T));
    else
        return _mm512_i32gather_pd(_mm256_loadu_si256((const __m256i*)idx), p, sizeof(T));
#else
    if constexpr (std::is_same_v<T, float>)
        return _mm256_i32gather_ps(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(idx)), sizeof(T));
    else
        return _mm256_i32gather_pd(p, _mm_loadu_si128(reinterpret_cast<const __m128i*>(idx)), sizeof(T));
#endif
}
#else
// Scalar X reads adjacent pairs directly. Unlike Y/Z, its endpoints
// round the scaling products before the sum.
template <class T, bool Inverse, bool OnlyLow = false>
inline void lifting_x(const T* p, T* q, int n, const T* hi = nullptr, T* detail = nullptr) {
    if constexpr (Inverse) {
        if (!hi && !OnlyLow) hi = p + n / 2 + 4;
        lifting<T, true, false>(n, [&](int j) {
            if (!(j & 1)) return p[j / 2];
            return OnlyLow ? T(0) : hi[j / 2];
        }, [&](int j, T even, T odd) {
            q[j] = even;
            q[j + 1] = odd;
        });
    } else {
        if (!detail) detail = q + n / 2;
        lifting<T, false>(n, [&](int j) { return p[j]; }, [&](int j, T low, T high) {
            q[j / 2] = low;
            detail[j / 2] = high;
        });
    }
}
#endif

// Process one XY tile. Dyadic streams Y and X directly into the Z window.
template <class T, bool FuseZ>
void dwt_xy(const T* src, T* dst, T* low, T* buf, const WaltzConfig& full, int nx, int ny, int nz,
            int start_x, int start_y, int start_z, int width, int height, int slices) {
    using V = SimdVec<T>;
    constexpr int W = lanes<T>;
    const size_t stride = full.dimx, plane = stride * full.dimy;
    const auto at = [=](int x, int y, int z) { return x + stride * y + plane * z; };
    constexpr int Z = std::is_same_v<T, float> ? 8 : 4, strip = strip_rows;
    const int X = (width + 2 * W - 1) / (2 * W) * (2 * W);
    const int Y = (height + strip - 1) / strip * strip;
    const int pitch = X + x_padding<T>;
    int area = X + 64 / sizeof(T);

    constexpr int depth = Z + 8;
    if constexpr (FuseZ) area = X * strip + 64 / sizeof(T);
    T* rows = buf + (FuseZ ? depth : slices) * area;
    int ix[2 * cache_width + x_padding<T>];
    for (int x = 0; x < pitch; x += W) {
        if (W > 1 && start_x + x >= 4 && start_x + x - 4 + W <= nx) continue;
        for (int k = 0; k < W; k++)
            ix[x + k] = mirror(start_x + x - 4 + k, nx);
    }
    size_t ys[136];
    for (int j = 0; j < Y + 8; j++)
        ys[j] = stride * mirror(start_y + j - 4, ny);
    auto produce = [&](int t, int y0, int strip_height) {
        int z = FuseZ ? mirror(start_z + t - 4, nz) : start_z + t;
        auto base = src + plane * z;
        for (int h = y0; h < y0 + strip_height; h += strip) {
            for (int x = 0; x < pitch; x += W) {
                auto save = [&](int j, V a, V b) {
                    store_vector(rows + j * pitch + x, a);
                    store_vector(rows + (j + 1) * pitch + x, b);
                };
#ifdef __AVX2__
                if (start_x + x >= 4 && start_x + x - 4 + W <= nx)
                    lifting<T, false>(strip, [&](int j) { return load_vector(base + ys[h + j] + start_x + x - 4); }, save);
                else
                    lifting<T, false>(strip, [&](int j) { return gather_edge(base + ys[h + j], ix + x); }, save);
#else
                lifting<T, false>(strip, [&](int j) { return base[ys[h + j] + ix[x]]; }, save);
#endif
            }
            if constexpr (FuseZ) {
                for (int j = 0; j < strip; ++j)
                    lifting_x<T, false>(rows + j * pitch, buf + (t % depth) * area + (h - y0 + j) * X, X);
            } else {
                // Direct XY output for complete vectors. A partial final
                // vector must not overwrite its neighbor's coefficients.
                for (int j = 0; j < strip && h + j < height; ++j) {
                    int row = start_y + h + j;
                    size_t offset = at(start_x / 2, band(row, ny), start_z + t);
                    T* l = (low && !(row & 1) ? low : dst) + offset;
                    T* d = dst + offset + half(nx);
                    if (width == X) {
                        lifting_x<T, false>(rows + j * pitch, l, X, nullptr, d);
                    } else {
                        lifting_x<T, false>(rows + j * pitch, buf, X);
                        memcpy(l, buf, half(width) * sizeof(T));
                        if (width > 1) memcpy(d, buf + X / 2, (width / 2) * sizeof(T));
                    }
                }
            }
        }
    };
    auto consume = [&](int y, int y0, int t) {
        int oy = band(start_y + y, ny);
        for (int side = 0; side < 2; side++) {
            int x0 = start_x / 2 + side * half(nx), w = (width + 1 - side) / 2;
            auto base = buf + X * (y - y0) + side * (X / 2);
            auto low_dst = low && !side && !((start_y + y) & 1) ? low : dst;
            for (int x = 0; x < w; x += W) {
                auto p = base + x;
                lifting<T, false>(Z,
                    [&](int j) { return load_vector(p + ((t + j) % depth) * area); },
                    [&](int j, V a, V b) {
                        int z = start_z + t + j;
                        if (z >= nz) return;
                        store_partial(low_dst + at(x0 + x, oy, z / 2), a, w - x);
                        if (z + 1 < nz)
                            store_partial(dst + at(x0 + x, oy, z / 2 + half(nz)), b, w - x);
                    });
            }
        }
    };
    if constexpr (FuseZ) {
        // The ring retains all eight overlapping planes while Z advances
        // by one numerical tile. Each XY plane is produced only once.
        for (int y0 = 0; y0 < Y; y0 += strip) {
            int strip_height = min(Y - y0, strip);
            for (int t = 0; t < slices; t += Z) {
                for (int j = t ? 8 : 0; j < depth; ++j)
                    produce(t + j, y0, strip_height);
                for (int y = y0; y < min(y0 + strip_height, height); ++y)
                    consume(y, y0, t);
            }
        }
    } else {
        for (int t = 0; t < slices; ++t)
            produce(t, 0, Y);
    }
}

// Prune only when every brick touching the inverse halo is zero.
inline bool has_active_brick(const uint8_t* active, int brick_depth, const WaltzConfig& full,
                             int x0, int x1, int y0, int y1, int z0, int z1) {
    const int bricks_x = (full.dimx + 15) / 16, bricks_y = (full.dimy + 15) / 16;
    for (int z = z0 / brick_depth; z <= z1 / brick_depth; z++)
        for (int y = y0 / 16; y <= y1 / 16; y++) {
            const uint8_t* p = active + (size_t(z) * bricks_y + y) * bricks_x;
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

// Dyadic fuses the inverse Z step before X and Y.
template <class T, bool FuseZ, bool Sparse>
void idwt_xy(const T* src, const uint8_t* active, int brick_depth, T* dst, const T* low, T* buf,
             const WaltzConfig& full, int nx, int ny, int nz, int start_x, int start_y, int start_z,
             int width, int height, int slices) {
    using V = SimdVec<T>;
    constexpr int W = lanes<T>;
    const size_t stride = full.dimx, plane = stride * full.dimy;
    const auto at = [=](int x, int y, int z) { return x + stride * y + plane * z; };
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    const int X = (width + 2 * W - 1) / (2 * W) * (2 * W);
    const int Y = (height + 7) / 8 * 8;
    const int L = FuseZ ? (slices + Z - 1) / Z * Z : slices;
    const int pitch = X + (FuseZ ? x_padding<T> : 8);
    int area = pitch * (Y + 8) + 64 / sizeof(T);
    int col[2 * cache_width + x_padding<T>];
    for (int j = 0; j < pitch / 2; j++) {
        col[j] = band(mirror(start_x - 4 + 2 * j, nx), nx);
        col[j + pitch / 2] = band(mirror(start_x - 3 + 2 * j, nx), nx);
    }
#ifdef __AVX2__
    unsigned char regular[2 * cache_width + x_padding<T>] = {};
    for (int j = 0; j + W <= pitch; j += W) {
        bool ok = true;
        for (int i = 1; i < W; i++)
            ok &= col[j + i] == col[j] + i;
        regular[j] = ok;
    }
#endif
    size_t ys[136];
    for (int j = 0; j < Y + 8; j++)
        ys[j] = stride * band(mirror(start_y + j - 4, ny), ny);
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
        for (int t = 0; t < slices; t += FuseZ ? Z : 1) {
            unsigned bits = 1; // the overwritten low block must always be read
            for (int d = 0; d < (FuseZ ? 2 : 1); d++) {
                int zmin = start_z + t, zmax = zmin;
                if constexpr (FuseZ) {
                    zmin = nz;
                    zmax = 0;
                    for (int j = d; j < Z + 8; j += 2) {
                        const int z = band(mirror(start_z + t - 4 + j, nz), nz);
                        zmin = min(zmin, z);
                        zmax = std::max(zmax, z);
                    }
                }
                for (int b = 0; b < 2; b++)
                    for (int a = 0; a < 2; a++) {
                        int key = 4 * d + 2 * b + a;
                        if (key && has_active_brick(active, brick_depth, full, xmin[a], xmax[a], ymin[b], ymax[b], zmin, zmax))
                            bits |= 1u << key;
                    }
            }
            live[t / (FuseZ ? Z : 1)] = bits;
        }
    }
    // The last pair in each strip is n=1 mod 4 relative to its next
    // output group. At this cut only (o_1, d_1, g_0, b_0) remain live.
    // Evaluating the two edge FMAs for their own consumers is essential.
    auto retire = [&](int first, int t, T* state, const T* rows) {
        auto advance = [&](auto prime, auto finish) {
            for (int x = 0; x < width; x += W) {
                V e[4], o[4], raw[4], d[4], g[4], b[4];
                T* edge = state + size_t(t) * (4 * X + W) + x;
#pragma GCC unroll 4
                for (int i = 0; i < 4; i++) {
                    raw[i] = load_vector(rows + (2 * i + 1) * X + x);
                    o[i] = raw[i] * (-CDF97::scale<T>);
                    e[i] = i == 0 && !first ? V{} : load_vector(rows + 2 * i * X + x) * CDF97::inv_scale<T>;
                }
                const V mid = fmadd(-CDF97::delta<T>, o[1] + o[2], e[2]);
                if constexpr (!prime.value) {
                    V lasto = load_vector(edge), lastd = load_vector(edge + X), lastg = load_vector(edge + 2 * X),
                      lastb = load_vector(edge + 3 * X);
#pragma GCC unroll 4
                    for (int i = 0; i < 4; i++) {
                        const V os =
                            i == 3 ? fmadd(-CDF97::scale<T>, raw[3], o[2]) : ((i ? o[i - 1] : lasto) + o[i]);
                        d[i] = i == 2 ? mid : fmadd(-CDF97::delta<T>, os, e[i]);
                        g[i] = fmadd(-CDF97::gamma<T>, (i ? d[i - 1] : lastd) + d[i], i ? o[i - 1] : lasto);
                        b[i] = fmadd(-CDF97::beta<T>, (i ? g[i - 1] : lastg) + g[i], i ? d[i - 1] : lastd);
                        const V low = i ? b[i - 1] : lastb;
                        const V high = fmadd(-CDF97::alpha<T>, low + b[i], i ? g[i - 1] : lastg);
                        const int y = start_y + first - 8 + 2 * i;
                        if (y < ny) store_partial(dst + at(start_x + x, y, start_z + t), low, width - x);
                        if (y + 1 < ny) store_partial(dst + at(start_x + x, y + 1, start_z + t), high, width - x);
                    }
                }
                if constexpr (!finish.value) {
                    // Recreate both receiving endpoints. Reusing an already rounded
                    // scale product here can perturb b-1, b and b+1 at the seam.
                    const V left = fmadd(-CDF97::delta<T>, fmadd(-CDF97::scale<T>, raw[0], o[1]), e[1]);
                    const V right = fmadd(-CDF97::delta<T>, o[2] + o[3], e[3]);
                    const V l = fmadd(-CDF97::gamma<T>, left + mid, o[1]),
                            h = fmadd(-CDF97::gamma<T>, mid + right, o[2]);
                    store_vector(edge, o[3]);
                    store_vector(edge + X, right);
                    store_vector(edge + 2 * X, h);
                    store_vector(edge + 3 * X, fmadd(-CDF97::beta<T>, l + h, mid));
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
    if constexpr (FuseZ)
        if (L == Z) {
            area = 8 * pitch + W;
            T* state = buf + Z * area;
            T* bank = state + Z * (4 * X + W);
            for (int first = 0; first <= Y; first += 8) {
                for (int t = 0; t < slices; t += Z) {
                    size_t off[Z + 8];
                    for (int j = 0; j < Z + 8; j++)
                        off[j] = plane * band(mirror(start_z + t + j - 4, nz), nz);
                    for (int y = std::max(1, first); y < first + 8; ++y) {
                        const T* p = src + ys[y];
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
#ifdef __AVX2__
                                if (!regular[x]) return gather_edge(line + off[j], col + x);
#endif
                                return load_vector(line + off[j] + col[x]);
                            };
                            T* q = buf + (y - first) * pitch + x;
                            if constexpr (Sparse) {
                                if (!qbits) {
                                    // Each half is exactly W aligned. The X pass does not read
                                    // missing detail; only missing low paired with live high needs zero.
                                    unsigned high = 2 * (y & 1) + 1;
                                    if (x >= pitch / 2 || !((live[t / Z] >> high) & 17)) continue;
                                    for (int u = 0; u < Z; u++)
                                        store_vector(q + u * area, V{});
                                    continue;
                                }
                                if (qbits == 1) {
                                    lifting<T, true>(Z,
                                        [&](int j) { return (j & 1) ? V{} : load(j); },
                                        [&](int j, V a, V b) {
                                            store_vector(q + j * area, a);
                                            store_vector(q + (j + 1) * area, b);
                                        });
                                    continue;
                                }
                            }
                            lifting<T, true>(Z, load, [&](int j, V a, V b) {
                                store_vector(q + j * area, a);
                                store_vector(q + (j + 1) * area, b);
                            });
                        }
                    }
                }
                for (int t = 0; t < slices; t++) {
                    T* rows = bank;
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
                                    lifting_x<T, true, true>(buf + t * area + y * pitch, rows + y * X, X,
                                                             buf + t * area + y * pitch + pitch / 2);
                                    continue;
                                }
                            }
                            lifting_x<T, true>(buf + t * area + y * pitch, rows + y * X, X,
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
    if constexpr (!FuseZ)
        if (nz == 1) {
            // No preceding Z step. Keep one X frontier per active slice.
            T* state = buf + 2 * X + x_padding<T>;
            T* rows = state + 4 * X + W;
            constexpr int t = 0;
            unsigned bands = 15;
            if constexpr (Sparse) bands = live[0] & 15;
            for (int first = 0; first <= Y; first += 8) {
                int start = start_x / 2 - 2, count = X / 2 + 4, n0 = half(nx);
                int lo = std::max(0, -start), end = min(count, nx / 2 - start);
                for (int y = first ? first : 1; y < first + 8; y++) {
                    auto p = src + ys[y] + plane * (start_z + t);
                    auto pl = (low && !(y & 1)) ? low + ys[y] + plane * (start_z + t) : p;
                    if constexpr (Sparse) {
                        unsigned k = bands >> (2 * (y & 1));
                        if (!(k & 3)) {
                            memset(rows + (y - first) * X, 0, sizeof(T) * X);
                            continue;
                        }
                        if (!(k & 2) && start >= 0 && start + (X + x_padding<T>) / 2 <= nx / 2) {
                            lifting_x<T, true, true>(pl + start, rows + (y - first) * X, X);
                            continue;
                        }
                    }
                    if (start >= 0 && start + (X + x_padding<T>) / 2 <= nx / 2)
                        lifting_x<T, true>(pl + start, rows + (y - first) * X, X, p + start + n0);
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
                        lifting_x<T, true>(buf, rows + (y - first) * X, X);
                    }
                }
                retire(first, t, state, rows);
            }
            return;
        }
    T* rows = buf + L * area;
    if constexpr (FuseZ)
        for (int t = 0; t < slices; t += Z) {
            size_t off[Z + 8];
            for (int j = 0; j < Z + 8; j++)
                off[j] = plane * band(mirror(start_z + t + j - 4, nz), nz);
            for (int y = 1; y < Y + 8; y++) {
                const T* p = src + ys[y];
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
#ifdef __AVX2__
                        if (!regular[x]) return gather_edge(line + off[j], col + x);
#endif
                        return load_vector(line + off[j] + col[x]);
                    };
                    T* q = buf + t * area + y * pitch + x;
                    if constexpr (Sparse) {
                        if (!qbits) {
                            // Each half is exactly W aligned. The X pass does not read
                            // missing detail; only missing low paired with live high needs zero.
                            unsigned high = 2 * (y & 1) + 1;
                            if (x >= pitch / 2 || !((live[t / Z] >> high) & 17)) continue;
                            for (int u = 0; u < Z; u++)
                                store_vector(q + u * area, V{});
                            continue;
                        }
                        if (qbits == 1) {
                            lifting<T, true>(Z,
                                [&](int j) { return (j & 1) ? V{} : load(j); },
                                [&](int j, V a, V b) {
                                    store_vector(q + j * area, a);
                                    store_vector(q + (j + 1) * area, b);
                                });
                            continue;
                        }
                    }
                    lifting<T, true>(Z, load, [&](int j, V a, V b) {
                        store_vector(q + j * area, a);
                        store_vector(q + (j + 1) * area, b);
                    });
                }
            }
        }
    for (int t = 0; t < slices; t++) {
        unsigned bands = 15;
        if constexpr (Sparse) {
            unsigned q = live[t / (FuseZ ? Z : 1)];
            bands = (q | (q >> 4)) & 15;
        }
        if constexpr (FuseZ) {
            for (int y = 1; y < Y + 8; y++) {
                if constexpr (Sparse) {
                    unsigned k = bands >> (2 * (y & 1));
                    if (!(k & 3)) {
                        memset(rows + y * X, 0, sizeof(T) * X);
                        continue;
                    }
                    if (!(k & 2)) {
                        lifting_x<T, true, true>(buf + t * area + y * pitch, rows + y * X, X,
                                                 buf + t * area + y * pitch + pitch / 2);
                        continue;
                    }
                }
                lifting_x<T, true>(buf + t * area + y * pitch, rows + y * X, X,
                                   buf + t * area + y * pitch + pitch / 2);
            }
        } else {
            int start = start_x / 2 - 2, count = X / 2 + 4, n0 = half(nx);
            int lo = std::max(0, -start), end = min(count, nx / 2 - start);
            for (int y = 1; y < Y + 8; y++) {
                auto p = src + ys[y] + plane * (start_z + t);
                auto pl = (low && !(y & 1)) ? low + ys[y] + plane * (start_z + t) : p;
                if constexpr (Sparse) {
                    unsigned k = bands >> (2 * (y & 1));
                    if (!(k & 3)) {
                        memset(rows + y * X, 0, sizeof(T) * X);
                        continue;
                    }
                    if (!(k & 2) && start >= 0 && start + (X + x_padding<T>) / 2 <= nx / 2) {
                        lifting_x<T, true, true>(pl + start, rows + y * X, X);
                        continue;
                    }
                }
                if (start >= 0 && start + (X + x_padding<T>) / 2 <= nx / 2)
                    lifting_x<T, true>(pl + start, rows + y * X, X, p + start + n0);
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
                    lifting_x<T, true>(buf, rows + y * X, X);
                }
            }
        }
        for (int h = 0; h < height; h += 8)
            for (int x = 0; x < width; x += W) {
                lifting<T, true>(8,
                    [&](int j) { return load_vector(rows + (h + j) * X + x); },
                    [&](int j, V a, V b) {
                        int y = start_y + h + j;
                        if (y >= ny) return;
                        store_partial(dst + at(start_x + x, y, start_z + t), a, width - x);
                        if (y + 1 < ny)
                            store_partial(dst + at(start_x + x, y + 1, start_z + t), b,
                                          width - x);
                    });
            }
    }
}

// Plane transform. Keep the nested low coefficients for a short run of X
// in the worker's private cache, stream the detail bands once.
template <class T, bool Inverse>
void dwt_z(const T* src, T* dst, const WaltzConfig& cfg, int levels, T* work) {
    using V = SimdVec<T>;
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8, W = lanes<T>;
    // Flatten independent XY columns so only the final vector needs a tail.
    const size_t plane = size_t(cfg.dimx) * cfg.dimy;
    const int threads = omp_get_max_threads();
    const int bx = min<size_t>(plane, threads == 1 ? 2 * cache_width : cache_width);
    const size_t chunks = (plane + bx - 1) / bx;
    const size_t cap = size_t(half(cfg.dimz)) * bx;
    const size_t stride = WALTZ::align_bytes(2 * cap * sizeof(T), 64) / sizeof(T);
    int n[6] = {int(cfg.dimz)};
    for (int i = 0; i < levels; i++)
        n[i + 1] = half(n[i]);
#pragma omp parallel if (chunks > 1) num_threads(min(threads, int(chunks)))
    {
        T* buf = work + omp_get_thread_num() * stride;
#pragma omp for schedule(static)
        for (size_t row = 0; row < chunks; ++row) {
            const size_t base = row * bx;
            const int w = int(min(size_t(bx), plane - base));
            T* prior = buf;
            T* next = buf + cap;
            for (int k = 0; k < levels; k++) {
                int l = Inverse ? levels - 1 - k : k, lo = n[l + 1];
                for (int u = 0; u < n[l]; u += Z) {
                    const T* ip[Z + 8];
                    T* op[Z];
                    for (int j = 0; j < Z + 8; j++) {
                        int z = mirror(u + j - 4, n[l]);
                        if constexpr (Inverse) z = band(z, n[l]);
                        ip[j] = k == 0 || (Inverse && z >= lo) ? src + base + z * plane : prior + size_t(z) * bx;
                    }
                    int len = min(Z, n[l] - u);
                    for (int j = 0; j < len; j++) {
                        int z = Inverse ? u + j : band(u + j, n[l]);
                        op[j] = k == levels - 1 || (!Inverse && z >= lo) ? dst + base + z * plane
                                                                         : next + size_t(z) * bx;
                    }
                    int x = 0;
                    if (len == Z)
                        for (; x + W <= w; x += W)
                            lifting<T, Inverse>(Z,
                                [&](int j) { return load_vector(ip[j] + x); },
                                [&](int j, V a, V b) {
                                    store_vector(op[j] + x, a);
                                    store_vector(op[j + 1] + x, b);
                                });
                    for (; x + W <= w; x += W) {
                        V v[Z];
                        lifting<T, Inverse>(Z,
                            [&](int j) { return load_vector(ip[j] + x); },
                            [&](int j, V a, V b) {
                                v[j] = a;
                                v[j + 1] = b;
                            });
                        for (int j = 0; j < len; j++)
                            store_vector(op[j] + x, v[j]);
                    }
                    for (; x < w; x += W) {
                        V v[Z];
                        lifting<T, Inverse>(Z,
                            [&](int j) {
                                V a{};
                                memcpy(&a, ip[j] + x, sizeof(T) * min(W, w - x));
                                return a;
                            },
                            [&](int j, V a, V b) {
                                v[j] = a;
                                v[j + 1] = b;
                            });
                        for (int j = 0; j < len; j++)
                            store_partial(op[j] + x, v[j], w - x);
                    }
                }
                std::swap(prior, next);
            }
        }
    }
}

} // namespace

template <class T>
uint64_t transform_work_bytes(const WaltzConfig& c, bool dyadic, size_t& stride) {
    const int threads = omp_get_max_threads();
    const int bx = threads == 1 ? 2 * cache_width : cache_width;
    const int by = threads == 1 ? 64 : 32;
    uint64_t bytes = 0;
    stride = 0;

    if (WALTZ::wavelet_levels(min(c.dimx, c.dimy))) {
        // Forward and inverse share the same per-thread storage.
        constexpr int width = 2 * cache_width;
        constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
        const int bz = dyadic ? Z / 2 : 1;
        const int depth = dyadic ? (threads == 1 ? Z : 16) : 1;
        constexpr size_t rows = strip_rows * (width + x_padding<T>);
        const size_t forward = rows + (dyadic ? (width * strip_rows + 64 / sizeof(T)) * (bz + 8)
                                               : width + 64 / sizeof(T));
        size_t inverse;
        if (dyadic && depth == Z)
            inverse = size_t(12 * bx + 8 * x_padding<T> + 2 * lanes<T>) * Z + 8 * bx;
        else if (c.dimz == 1)
            inverse = 14 * bx + x_padding<T> + lanes<T>;
        else
            inverse = size_t(bx + 64) * (by + 8) * (depth + 10) + 64;

        stride = WALTZ::align_bytes(std::max(forward, inverse) * sizeof(T), 64) / sizeof(T);
        const int tiles = ((c.dimx - 1) / bx + 1) * ((c.dimy - 1) / by + 1) * ((c.dimz - 1) / bz + 1);
        bytes = uint64_t(min(threads, tiles)) * stride * sizeof(T);
    }

    // A separate Plane Z pass works on columns, with two alternating low bands.
    if (!dyadic && WALTZ::wavelet_levels(c.dimz)) {
        const uint64_t plane = uint64_t(c.dimx) * c.dimy;
        const uint64_t width = min<uint64_t>(plane, bx);
        const uint64_t workers = min<uint64_t>(threads, (plane - 1) / width + 1);
        const uint64_t z_bytes = WALTZ::align_bytes(2 * width * half(c.dimz) * sizeof(T), 64);
        bytes = std::max(bytes, workers * z_bytes);
    }
    return bytes;
}

template <class T>
void dwt2d(const T* input, T* data, T* bands, const WaltzConfig& c, int levels, T* work, size_t stride) {
    if (!levels) {
        std::memcpy(data, input, c.num * sizeof(T));
        return;
    }
    constexpr int bx = 2 * cache_width;
    const int threads = omp_get_max_threads();
    const int by = threads == 1 ? 64 : 32;
    const int tiles = ((c.dimx - 1) / bx + 1) * ((c.dimy - 1) / by + 1);
    [[maybe_unused]] const int workers = min(threads, tiles);

#pragma omp parallel if (workers > 1) num_threads(workers) firstprivate(input)
    {
        T* buf = work + omp_get_thread_num() * stride;
        for (int level = 0; level < levels; ++level) {
            const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
            T* low = nullptr;
            if (level + 1 < levels) low = bands + (level % 2) * half(c.dimx);
#pragma omp for collapse(2) schedule(static)
            for (int y = 0; y < ny; y += by)
                for (int x = 0; x < nx; x += bx)
                    dwt_xy<T, false>(input, data, low, buf, c, nx, ny, 1, x, y, 0,
                                     min(bx, nx - x), min(by, ny - y), 1);
            input = low;
        }
    }
}

template <class T>
void dwt3d(const T* input, T* data, T* scratch, T* bands, const WaltzConfig& c, int lx, int lz, bool dyadic,
           T* work, size_t stride) {
    // Plane finishes Z first. Dyadic fuses Z into each XY level.
    if (!dyadic && lz) {
        T* dst = lx ? scratch : data;
        dwt_z<T, false>(input, dst, c, lz, work);
        input = dst;
    }
    if (!lx) {
        if (!lz) std::memcpy(data, input, c.num * sizeof(T));
        return;
    }
    constexpr int bx = 2 * cache_width;
    const int threads = omp_get_max_threads();
    const int by = threads == 1 ? 64 : 32;
    const int bz = dyadic ? (std::is_same_v<T, float> ? 8 : 4) : 1;
    const int max_tiles = ((c.dimx - 1) / bx + 1) * ((c.dimy - 1) / by + 1) * ((c.dimz - 1) / bz + 1);
    const int workers = min(threads, max_tiles);

#pragma omp parallel if (workers > 1) num_threads(workers) firstprivate(input)
    {
        T* buf = work + omp_get_thread_num() * stride;
        for (int level = 0; level < lx; ++level) {
            const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
            const int nz = dyadic ? level_size(c.dimz, level) : c.dimz;
            const int sx = (nx - 1) / bx + 1, sy = (ny - 1) / by + 1, sz = (nz - 1) / bz + 1;
            const int tiles = sx * sy * sz;
            const int tasks = dyadic ? min(workers, tiles) : tiles;
            T* low = nullptr;
            if (level + 1 < lx) low = bands + (level % 2) * half(c.dimx);
#pragma omp for schedule(static)
            for (int k = 0; k < tasks; ++k) {
                if (!dyadic) {
                    const int x = k % sx * bx, y = k / sx % sy * by, z = k / (sx * sy);
                    dwt_xy<T, false>(input, data, low, buf, c, nx, ny, nz, x, y, z,
                                     min(bx, nx - x), min(by, ny - y), 1);
                    continue;
                }
                // Keep consecutive Z tiles in one column together to reuse the rolling halo.
                int first = int(int64_t(k) * tiles / tasks);
                const int end = int(int64_t(k + 1) * tiles / tasks);
                while (first < end) {
                    const int col = first / sz, stop = min(end, (col + 1) * sz);
                    const int x = col % sx * bx, y = col / sx * by, z = first % sz * bz;
                    dwt_xy<T, true>(input, data, low, buf, c, nx, ny, nz, x, y, z,
                                    min(bx, nx - x), min(by, ny - y), min((stop - first) * bz, nz - z));
                    first = stop;
                }
            }
            // The implicit barrier above completes the low band before any thread reads it.
            input = low;
        }
    }
}

template <class T>
T* idwt2d(T* data, T* scratch, T* bands, const uint8_t* active, const WaltzConfig& c, int levels,
          T* work, size_t stride, T* output) {
    if (!output) output = scratch;
    if (!levels) {
        std::memcpy(output, data, c.num * sizeof(T));
        return output;
    }
    const int threads = omp_get_max_threads();
    const int bx = threads == 1 ? 2 * cache_width : cache_width;
    const int by = threads == 1 ? 64 : 32;
    const int tiles = ((c.dimx - 1) / bx + 1) * ((c.dimy - 1) / by + 1);
    [[maybe_unused]] const int workers = min(threads, tiles);

#pragma omp parallel if (workers > 1) num_threads(workers)
    {
        T* buf = work + omp_get_thread_num() * stride;
        const T* low = nullptr;
        for (int level = levels - 1; level >= 0; --level) {
            const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
            T* dst = output;
            if (level) dst = bands + ((level - 1) % 2) * half(c.dimx);
            const auto inverse = level == 0 ? idwt_xy<T, false, true> : idwt_xy<T, false, false>;
#pragma omp for collapse(2) schedule(static)
            for (int y = 0; y < ny; y += by)
                for (int x = 0; x < nx; x += bx) {
                    const int w = min(bx, nx - x), h = min(by, ny - y);
                    inverse(data, active, 1, dst, low, buf, c, nx, ny, 1, x, y, 0, w, h, 1);
                }
            low = dst;
        }
    }
    return output;
}

template <class T>
T* idwt3d(T* data, T* scratch, T* bands, const uint8_t* active, int brick_depth,
          const WaltzConfig& c, int lx, int lz, bool dyadic, T* work, size_t stride, T* output) {
    // Plane needs a separate XY result until the final Z pass.
    const bool separate_z = !dyadic && lz;
    if (!output) output = (separate_z && lx) ? data : scratch;
    if (!lx) {
        if (lz) dwt_z<T, true>(data, output, c, lz, work);
        else std::memcpy(output, data, c.num * sizeof(T));
        return output;
    }
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    const int threads = omp_get_max_threads();
    const int bx = threads == 1 ? 2 * cache_width : cache_width;
    const int by = threads == 1 ? 64 : 32;
    const int bz = dyadic ? (threads == 1 ? Z : 16) : 1;
    const int tiles = ((c.dimx - 1) / bx + 1) * ((c.dimy - 1) / by + 1) * ((c.dimz - 1) / bz + 1);
    [[maybe_unused]] const int workers = min(threads, tiles);
    const auto sparse = dyadic ? idwt_xy<T, true, true> : idwt_xy<T, false, true>;
    const auto dense = dyadic ? idwt_xy<T, true, false> : idwt_xy<T, false, false>;

#pragma omp parallel if (workers > 1) num_threads(workers)
    {
        T* buf = work + omp_get_thread_num() * stride;
        const T* low = nullptr;
        for (int level = lx - 1; level >= 0; --level) {
            const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
            const int nz = dyadic ? level_size(c.dimz, level) : c.dimz;
            T* dst = separate_z ? scratch : output;
            if (level) dst = bands + ((level - 1) % 2) * half(c.dimx);
            // Activity flags describe only the finest level.
            const auto inverse = level == 0 ? sparse : dense;
#pragma omp for collapse(3) schedule(static)
            for (int z = 0; z < nz; z += bz)
                for (int y = 0; y < ny; y += by)
                    for (int x = 0; x < nx; x += bx) {
                        const int w = min(bx, nx - x), h = min(by, ny - y), d = min(bz, nz - z);
                        inverse(data, active, brick_depth, dst, low, buf, c, nx, ny, nz, x, y, z, w, h, d);
                    }
            low = dst;
        }
    }
    if (separate_z) dwt_z<T, true>(scratch, output, c, lz, work);
    return output;
}

template uint64_t transform_work_bytes<float>(const WaltzConfig&, bool, size_t&);
template void dwt2d(const float*, float*, float*, const WaltzConfig&, int, float*, size_t);
template void dwt3d(const float*, float*, float*, float*, const WaltzConfig&, int, int, bool, float*, size_t);
template float* idwt2d(float*, float*, float*, const uint8_t*, const WaltzConfig&, int, float*, size_t, float*);
template float* idwt3d(float*, float*, float*, const uint8_t*, int, const WaltzConfig&, int, int, bool, float*, size_t, float*);
template uint64_t transform_work_bytes<double>(const WaltzConfig&, bool, size_t&);
template void dwt2d(const double*, double*, double*, const WaltzConfig&, int, double*, size_t);
template void dwt3d(const double*, double*, double*, double*, const WaltzConfig&, int, int, bool, double*, size_t);
template double* idwt2d(double*, double*, double*, const uint8_t*, const WaltzConfig&, int, double*, size_t, double*);
template double* idwt3d(double*, double*, double*, const uint8_t*, int, const WaltzConfig&, int, int, bool, double*, size_t, double*);

} // namespace waltz_cpu_detail
