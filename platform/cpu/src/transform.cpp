#include "codec.hpp"
#include "api.hpp"
#include "format/Layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace waltz_cpu_detail {
// Each low-pass step keeps ceil(n / 2) samples. Dimensions are positive.
inline std::uint32_t level_size(std::uint32_t n, unsigned level) {
    return 1 + ((n - 1) >> level);
}

#ifdef __AVX2__
namespace {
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

// Cache blocks group 56 x 8 lifting tiles without changing their numerical boundaries.
constexpr int cache_width = 448;

template <class T> constexpr int lanes = sizeof(SimdVec<T>) / sizeof(T);
template <class T> constexpr int strip_rows = 8 * (sizeof(SimdVec<T>) / 32);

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
#else
    if constexpr (std::is_same_v<T, float>)
        return _mm256_fmadd_ps(_mm256_set1_ps(a), x, y);
    else
        return _mm256_fmadd_pd(_mm256_set1_pd(a), x, y);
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
template <class T, bool Inverse, int N, class Load, class Save>
__attribute__((always_inline)) inline void lifting_yz(Load in, Save out) {
    using V = SimdVec<T>;
    constexpr int P = N / 2 + 4;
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
        e = fmadd(-CDF97::delta<T>, fmadd(-CDF97::scale<T>, in(1), o), in(2) * CDF97::inv_scale<T>);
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
            V sum = j == P - 1 ? fmadd(-CDF97::scale<T>, raw, o) : o + on;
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

// Stream the Y and X results directly into the Z window.
template <class T, bool XYZ>
void dwt_block(const T* src, T* dst, T* low, T* buf, const WaltzConfig& full, int level, int start_x, int start_y,
               int start_z, int width, int height, int slices) {
    using V = SimdVec<T>;
    constexpr int W = lanes<T>;
    const int nx = level_size(full.dimx, level), ny = level_size(full.dimy, level);
    const int nz = XYZ ? level_size(full.dimz, level) : full.dimz;
    const size_t stride = full.dimx, plane = stride * full.dimy;
    const auto at = [=](int x, int y, int z) { return x + stride * y + plane * z; };
    constexpr int Z = std::is_same_v<T, float> ? 8 : 4, strip = strip_rows<T>;
    int X = ceildiv(width, 2 * W) * 2 * W, Y = ceildiv(height, strip) * strip;
    int pitch = X + 2 * W, area = X + 64 / sizeof(T);

    constexpr int depth = Z + 8;
    if constexpr (XYZ) area = X * strip + 64 / sizeof(T);
    T* rows = buf + (XYZ ? depth : slices) * area;
    int ix[2 * cache_width + 2 * W];
    for (int x = 0; x < X + 2 * W; x += W) {
        if (start_x + x >= 4 && start_x + x - 4 + W <= nx) continue;
        for (int k = 0; k < W; k++)
            ix[x + k] = mirror(start_x + x - 4 + k, nx);
    }
    size_t ys[136];
    for (int j = 0; j < Y + 8; j++)
        ys[j] = stride * mirror(start_y + j - 4, ny);
    auto produce = [&](int t, int y0, int strip_height) {
        int z = XYZ ? mirror(start_z + t - 4, nz) : start_z + t;
        auto base = src + plane * z;
        for (int h = y0; h < y0 + strip_height; h += strip) {
            for (int x = 0; x < X + 2 * W; x += W) {
                if (start_x + x >= 4 && start_x + x - 4 + W <= nx) {
                    lifting_yz<T, false, strip>(
                        [&](int j) { return load_vector(base + ys[h + j] + start_x + x - 4); },
                        [&](int j, V a, V b) {
                            store_vector(rows + j * pitch + x, a);
                            store_vector(rows + (j + 1) * pitch + x, b);
                        });
                } else
                    lifting_yz<T, false, strip>([&](int j) { return gather_edge(base + ys[h + j], ix + x); },
                                                [&](int j, V a, V b) {
                                                    store_vector(rows + j * pitch + x, a);
                                                    store_vector(rows + (j + 1) * pitch + x, b);
                                                });
            }
            if constexpr (XYZ) {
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
                lifting_yz<T, false, Z>([&](int j) { return load_vector(p + ((t + j) % depth) * area); },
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
    if constexpr (XYZ) {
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
template <class T>
inline bool has_active_brick(const Buffers<T>& buffers, const WaltzConfig& full, int x0, int x1, int y0, int y1,
                             int z0, int z1) {
    const int brick_depth = buffers.brick_depth;
    const int bricks_x = ceildiv(full.dimx, 16), bricks_y = ceildiv(full.dimy, 16);
    for (int z = z0 / brick_depth; z <= z1 / brick_depth; z++)
        for (int y = y0 / 16; y <= y1 / 16; y++) {
            const uint8_t* p = buffers.active_bricks + (size_t(z) * bricks_y + y) * bricks_x;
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

template <class T, bool XYZ, bool Sparse>
void idwt_block(const Buffers<T>& buffers, T* dst, const T* low, T* buf, const WaltzConfig& full, int level,
                int start_x, int start_y, int start_z, int width, int height, int slices) {
    const T* src = buffers.data;
    using V = SimdVec<T>;
    constexpr int W = lanes<T>;
    const int nx = level_size(full.dimx, level), ny = level_size(full.dimy, level);
    const int nz = XYZ ? level_size(full.dimz, level) : full.dimz;
    const size_t stride = full.dimx, plane = stride * full.dimy;
    const auto at = [=](int x, int y, int z) { return x + stride * y + plane * z; };
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    int X = ceildiv(width, 2 * W) * 2 * W, Y = ceildiv(height, 8) * 8, L = XYZ ? ceildiv(slices, Z) * Z : slices;
    int pitch = X + (XYZ ? 2 * W : 8), area = pitch * (Y + 8) + 64 / sizeof(T);
    int col[2 * cache_width + 2 * W];
    for (int j = 0; j < pitch / 2; j++) {
        col[j] = load_index<true>(start_x - 4 + 2 * j, nx);
        col[j + pitch / 2] = load_index<true>(start_x - 3 + 2 * j, nx);
    }
    unsigned char regular[2 * cache_width + 2 * W] = {};
    for (int j = 0; j + W <= pitch; j += W) {
        bool ok = true;
        for (int i = 1; i < W; i++)
            ok &= col[j + i] == col[j] + i;
        regular[j] = ok;
    }
    size_t ys[136];
    for (int j = 0; j < Y + 8; j++)
        ys[j] = stride * load_index<true>(start_y + j - 4, ny);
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
        for (int t = 0; t < slices; t += XYZ ? Z : 1) {
            unsigned bits = 1; // the overwritten low block must always be read
            for (int d = 0; d < (XYZ ? 2 : 1); d++) {
                int zmin = start_z + t, zmax = zmin;
                if constexpr (XYZ) {
                    zmin = nz;
                    zmax = 0;
                    for (int j = d; j < Z + 8; j += 2) {
                        int z = load_index<true>(start_z + t - 4 + j, nz);
                        zmin = min(zmin, z);
                        zmax = std::max(zmax, z);
                    }
                }
                for (int b = 0; b < 2; b++)
                    for (int a = 0; a < 2; a++) {
                        int key = 4 * d + 2 * b + a;
                        if (key && has_active_brick(buffers, full, xmin[a], xmax[a], ymin[b], ymax[b], zmin, zmax))
                            bits |= 1u << key;
                    }
            }
            live[t / (XYZ ? Z : 1)] = bits;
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
    if constexpr (XYZ)
        if (L == Z) {
            area = 8 * pitch + W;
            T* state = buf + Z * area;
            T* bank = state + Z * (4 * X + W);
            for (int first = 0; first <= Y; first += 8) {
                for (int t = 0; t < slices; t += Z) {
                    size_t off[Z + 8];
                    for (int j = 0; j < Z + 8; j++)
                        off[j] = plane * load_index<true>(start_z + t + j - 4, nz);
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
                                if (regular[x]) return load_vector(line + off[j] + col[x]);
                                return gather_edge(line + off[j], col + x);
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
                                    lifting_yz<T, true, Z>([&](int j) { return (j & 1) ? V{} : load(j); },
                                                           [&](int j, V a, V b) {
                                                               store_vector(q + j * area, a);
                                                               store_vector(q + (j + 1) * area, b);
                                                           });
                                    continue;
                                }
                            }
                            lifting_yz<T, true, Z>(load, [&](int j, V a, V b) {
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
    if constexpr (!XYZ)
        if (nz == 1) {
            // No preceding Z step. Keep one X frontier per active slice.
            T* state = buf + 2 * X + 2 * W;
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
                        if (!(k & 2) && start >= 0 && start + X / 2 + W <= nx / 2) {
                            lifting_x<T, true, true>(pl + start, rows + (y - first) * X, X);
                            continue;
                        }
                    }
                    if (start >= 0 && start + X / 2 + W <= nx / 2)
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
    if constexpr (XYZ)
        for (int t = 0; t < slices; t += Z) {
            size_t off[Z + 8];
            for (int j = 0; j < Z + 8; j++)
                off[j] = plane * load_index<true>(start_z + t + j - 4, nz);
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
                        if (regular[x]) return load_vector(line + off[j] + col[x]);
                        return gather_edge(line + off[j], col + x);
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
                            lifting_yz<T, true, Z>([&](int j) { return (j & 1) ? V{} : load(j); },
                                                   [&](int j, V a, V b) {
                                                       store_vector(q + j * area, a);
                                                       store_vector(q + (j + 1) * area, b);
                                                   });
                            continue;
                        }
                    }
                    lifting_yz<T, true, Z>(load, [&](int j, V a, V b) {
                        store_vector(q + j * area, a);
                        store_vector(q + (j + 1) * area, b);
                    });
                }
            }
        }
    for (int t = 0; t < slices; t++) {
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
                    if (!(k & 2) && start >= 0 && start + X / 2 + W <= nx / 2) {
                        lifting_x<T, true, true>(pl + start, rows + y * X, X);
                        continue;
                    }
                }
                if (start >= 0 && start + X / 2 + W <= nx / 2)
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
                lifting_yz<T, true, 8>([&](int j) { return load_vector(rows + (h + j) * X + x); },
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

// Each worker reuses its aligned buffer across the separate Z and XY passes.
thread_local WALTZ::AlignedBuffer lifting_scratch;

// Plane transform. Keep the nested low coefficients for a short run of X
// in the worker's private cache, stream the detail bands once.
template <class T, bool Inverse>
void transform_z(const T* src, T* dst, const WaltzConfig& cfg, int levels, int bx) {
    using V = SimdVec<T>;
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8, W = lanes<T>;
    // Flatten independent XY columns so only the final vector needs a tail.
    const size_t plane = size_t(cfg.dimx) * cfg.dimy;
    const size_t chunks = (plane + bx - 1) / bx;
    int n[6] = {int(cfg.dimz)};
    for (int i = 0; i < levels; i++)
        n[i + 1] = half(n[i]);
#pragma omp parallel
    {
        const size_t cap = size_t(n[1]) * bx;
        T* buf = lifting_scratch.get<T>(2 * cap);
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
                        int z = load_index<Inverse>(u + j - 4, n[l]);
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
                            lifting_yz<T, Inverse, Z>([&](int j) { return load_vector(ip[j] + x); },
                                                      [&](int j, V a, V b) {
                                                          store_vector(op[j] + x, a);
                                                          store_vector(op[j + 1] + x, b);
                                                      });
                    for (; x + W <= w; x += W) {
                        V v[Z];
                        lifting_yz<T, Inverse, Z>([&](int j) { return load_vector(ip[j] + x); },
                                                  [&](int j, V a, V b) {
                                                      v[j] = a;
                                                      v[j + 1] = b;
                                                  });
                        for (int j = 0; j < len; j++)
                            store_vector(op[j] + x, v[j]);
                    }
                    for (; x < w; x += W) {
                        V v[Z];
                        lifting_yz<T, Inverse, Z>(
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
#endif

template <class T>
void dwt2d(const T* input, Buffers<T> b, const WaltzConfig& c, int levels) {
#ifdef __AVX2__
    if (!levels) {
        std::memcpy(b.data, input, c.num * sizeof(T));
        return;
    }
    constexpr int bx = 2 * cache_width;
    const int by = omp_get_max_threads() == 1 ? 64 : 32;
    constexpr size_t scratch_size = bx + 64 / sizeof(T) + strip_rows<T> * (bx + 2 * lanes<T>);
    for (int level = 0; level < levels; ++level) {
        const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
        const int sx = ceildiv(nx, bx), sy = ceildiv(ny, by);
        const int tiles = sx * sy;
        T* low = level + 1 < levels ? b.errors + ((level & 1) ? half(c.dimx) : 0) : nullptr;
#pragma omp parallel if (tiles > 1)
        {
            T* buf = lifting_scratch.get<T>(scratch_size);
#pragma omp for schedule(static)
            for (int k = 0; k < tiles; ++k) {
                const int x = k % sx * bx, y = k / sx * by;
                dwt_block<T, false>(input, b.data, low, buf, c, level, x, y, 0,
                                    min(bx, nx - x), min(by, ny - y), 1);
            }
        }
        input = low;
    }
#else
    std::memcpy(b.data, input, c.num * sizeof(T));
    scalar_transform<T, false>(b.data, b.scratch, c, levels, 0, false);
#endif
}

template <class T>
void dwt3d(const T* input, Buffers<T> b, const WaltzConfig& c, int lx, int lz, bool dyadic) {
#ifdef __AVX2__
    const bool single = omp_get_max_threads() == 1;
    const int width = single ? 2 * cache_width : cache_width;
    if (!lx) {
        if (lz)
            transform_z<T, false>(input, b.data, c, lz, width);
        else
            std::memcpy(b.data, input, c.num * sizeof(T));
        return;
    }

    // Plane applies Z first. Dyadic fuses Z into each XYZ level below.
    if (!dyadic && lz) {
        transform_z<T, false>(input, b.scratch, c, lz, width);
        input = b.scratch;
    }

    constexpr int W = lanes<T>, H = strip_rows<T>;
    const int bz = dyadic ? (std::is_same_v<T, float> ? 8 : 4) : 1;
    constexpr int bx = 2 * cache_width;
    const int by = single ? 64 : 32;
    const size_t scratch_size =
        (dyadic ? size_t(bx * H + 64 / sizeof(T)) * (bz + 8) : size_t(bx) + 64 / sizeof(T)) + H * (bx + 2 * W);

    for (int level = 0; level < lx; ++level) {
        const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
        const int nz = dyadic ? level_size(c.dimz, level) : c.dimz;
        const int sx = ceildiv(nx, bx), sy = ceildiv(ny, by), sz = ceildiv(nz, bz);
        const int tiles = sx * sy * sz;
        const int tasks = dyadic ? min(omp_get_max_threads(), tiles) : tiles;

        // Alternate low bands in the unused PWE buffer. Details and the last
        // low band go directly to their final positions in b.data.
        T* low = level + 1 < lx ? b.errors + ((level & 1) ? half(c.dimx) : 0) : nullptr;
#pragma omp parallel if (tasks > 1)
        {
            T* buf = lifting_scratch.get<T>(scratch_size);
#pragma omp for schedule(static)
            for (int k = 0; k < tasks; ++k) {
                if (!dyadic) {
                    const int x = k % sx * bx, y = k / sx % sy * by, z = k / (sx * sy);
                    dwt_block<T, false>(input, b.data, low, buf, c, level, x, y, z, min(bx, nx - x),
                                        min(by, ny - y), 1);
                    continue;
                }
                // Consecutive Z steps in the same XY column share the rolling halo.
                int first = int(int64_t(k) * tiles / tasks);
                const int end = int(int64_t(k + 1) * tiles / tasks);
                while (first < end) {
                    const int col = first / sz, stop = min(end, (col + 1) * sz);
                    const int x = col % sx * bx, y = col / sx * by, z = first % sz * bz;
                    dwt_block<T, true>(input, b.data, low, buf, c, level, x, y, z, min(bx, nx - x),
                                       min(by, ny - y), min((stop - first) * bz, nz - z));
                    first = stop;
                }
            }
        }
        input = low;
    }
#else
    std::memcpy(b.data, input, c.num * sizeof(T));
    scalar_transform<T, false>(b.data, b.scratch, c, lx, lz, dyadic);
#endif
}

template <class T> T* direct_output(T* out, T q, int lx, int lz, const T* errors, uint32_t num_pwe) {
#ifdef __AVX2__
    // Each inverse axis grows the infinity norm by less than 32. Reserve
    // 31 bits for magnitude plus two bits for rounding and the final repair.
    const T largest = std::numeric_limits<T>::max();
    if (uintptr_t(out) % alignof(T) || !(q <= std::ldexp(largest, -33 - 5 * (2 * lx + lz)))) return nullptr;
    for (uint32_t i = 0; i < num_pwe; ++i)
        if (!(std::fabs(errors[i]) <= largest / 2)) return nullptr;
    return out;
#else
    return nullptr; // Scalar lifting transforms the coefficient array in place.
#endif
}

template <class T>
T* idwt2d(Buffers<T> b, const WaltzConfig& c, int levels, T* bands, T* output) {
#ifdef __AVX2__
    if (!output) output = b.scratch;
    if (!levels) {
        std::memcpy(output, b.data, c.num * sizeof(T));
        return output;
    }
    const bool single = omp_get_max_threads() == 1;
    const int bx = single ? 2 * cache_width : cache_width;
    const int by = single ? 64 : 32;
    const size_t scratch_size = 14 * bx + 3 * lanes<T>;
    const T* low = nullptr;
    for (int level = levels - 1; level >= 0; --level) {
        const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
        const int sx = ceildiv(nx, bx), sy = ceildiv(ny, by);
        const int tiles = sx * sy;
        T* dst = level ? bands + (((level - 1) & 1) ? half(c.dimx) : 0) : output;
#pragma omp parallel if (tiles > 1)
        {
            T* buf = lifting_scratch.get<T>(scratch_size);
#pragma omp for schedule(static)
            for (int k = 0; k < tiles; ++k) {
                const int x = k % sx * bx, y = k / sx * by;
                const int w = min(bx, nx - x), h = min(by, ny - y);
                if (level == 0)
                    idwt_block<T, false, true>(b, dst, low, buf, c, level, x, y, 0, w, h, 1);
                else
                    idwt_block<T, false, false>(b, dst, low, buf, c, level, x, y, 0, w, h, 1);
            }
        }
        low = dst;
    }
    return output;
#else
    scalar_transform<T, true>(b.data, b.scratch, c, levels, 0, false);
    return b.data;
#endif
}

template <class T>
T* idwt3d(Buffers<T> b, const WaltzConfig& c, int lx, int lz, bool dyadic, T* bands, T* output) {
#ifdef __AVX2__
    // Plane synthesis with both passes uses scratch for the intermediate XY result.
    if (!output) output = (!dyadic && lz && lx) ? b.data : b.scratch;
    const bool single = omp_get_max_threads() == 1;
    const int width = single ? 2 * cache_width : cache_width;
    if (!lx) {
        if (!dyadic && lz)
            transform_z<T, true>(b.data, output, c, lz, width);
        else
            std::memcpy(output, b.data, c.num * sizeof(T));
        return output;
    }
    constexpr int W = lanes<T>, Z = std::is_same_v<T, float> ? 16 : 8;
    const int by = single ? 64 : 32;
    const int bz = dyadic ? (single ? Z : 16) : 1;
    const T* low = nullptr;

    for (int level = lx - 1; level >= 0; --level) {
        const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
        const int nz = dyadic ? level_size(c.dimz, level) : c.dimz;
        const int sx = ceildiv(nx, width), sy = ceildiv(ny, by), sz = ceildiv(nz, bz);
        const int tiles = sx * sy * sz;
        T* dst = !dyadic && lz ? b.scratch : output;
        if (level) dst = bands + (((level - 1) & 1) ? half(c.dimx) : 0);

        size_t scratch_size;
        if (dyadic && bz == Z)
            scratch_size = size_t(12 * width + 18 * W) * Z + 8 * width;
        else if (!dyadic && nz == 1)
            scratch_size = 14 * width + 3 * W;
        else
            scratch_size = size_t(width + 64) * (by + 8) * (bz + 10) + 64;

#pragma omp parallel if (tiles > 1)
        {
            T* buf = lifting_scratch.get<T>(scratch_size);
#pragma omp for schedule(static)
            for (int k = 0; k < tiles; ++k) {
                const int x = k % sx * width, y = k / sx % sy * by, z = k / (sx * sy) * bz;
                const int w = min(width, nx - x), h = min(by, ny - y), depth = min(bz, nz - z);
                // Only the finest level can use the coefficient activity flags.
                if (dyadic) {
                    if (level == 0)
                        idwt_block<T, true, true>(b, dst, low, buf, c, level, x, y, z, w, h, depth);
                    else
                        idwt_block<T, true, false>(b, dst, low, buf, c, level, x, y, z, w, h, depth);
                } else {
                    if (level == 0)
                        idwt_block<T, false, true>(b, dst, low, buf, c, level, x, y, z, w, h, depth);
                    else
                        idwt_block<T, false, false>(b, dst, low, buf, c, level, x, y, z, w, h, depth);
                }
            }
        }
        low = dst;
    }
    if (!dyadic && lz) transform_z<T, true>(b.scratch, output, c, lz, width);
    return output;
#else
    scalar_transform<T, true>(b.data, b.scratch, c, lx, lz, dyadic);
    return b.data;
#endif
}

template void dwt2d(const float*, Buffers<float>, const WaltzConfig&, int);
template void dwt3d(const float*, Buffers<float>, const WaltzConfig&, int, int, bool);
template float* direct_output(float*, float, int, int, const float*, uint32_t);
template float* idwt2d(Buffers<float>, const WaltzConfig&, int, float*, float*);
template float* idwt3d(Buffers<float>, const WaltzConfig&, int, int, bool, float*, float*);
template void dwt2d(const double*, Buffers<double>, const WaltzConfig&, int);
template void dwt3d(const double*, Buffers<double>, const WaltzConfig&, int, int, bool);
template double* direct_output(double*, double, int, int, const double*, uint32_t);
template double* idwt2d(Buffers<double>, const WaltzConfig&, int, double*, double*);
template double* idwt3d(Buffers<double>, const WaltzConfig&, int, int, bool, double*, double*);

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
#pragma GCC optimize("fp-contract=off")
#endif

namespace waltz_cpu_detail {
namespace {

enum Axis { X, Y, Z };

std::uint32_t half(std::uint32_t n) {
    return n / 2 + n % 2;
}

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
template <class T, bool Inverse> void halo(T* e, T* o, int pairs, bool folded_endpoints) {
    if constexpr (Inverse) {
        const T first_odd = o[0], last_odd = o[pairs - 1];
        for (int j = 0; j < pairs; ++j) {
            e[j] *= CDF97::inv_scale<T>;
            o[j] *= -CDF97::scale<T>;
        }
        for (int j = 1; j < pairs; ++j) {
            // In the unrolled CUDA Y/Z halo, o[0] and o[pairs-1] are each
            // consumed once. Production PTX therefore uses fma(raw,-K,
            // scaled_neighbor), not add(mul(raw,-K),scaled_neighbor).
            // Warp-shuffled X has no such one-use values and must not fold.
            const T sum = folded_endpoints && j == 1           ? std::fma(first_odd, -CDF97::scale<T>, o[1])
                          : folded_endpoints && j == pairs - 1 ? std::fma(last_odd, -CDF97::scale<T>, o[pairs - 2])
                                                               : o[j - 1] + o[j];
            e[j] = std::fma(-CDF97::delta<T>, sum, e[j]);
        }
        for (int j = 1; j < pairs - 1; ++j)
            o[j] = std::fma(-CDF97::gamma<T>, e[j] + e[j + 1], o[j]);
        for (int j = 2; j < pairs - 1; ++j)
            e[j] = std::fma(-CDF97::beta<T>, o[j - 1] + o[j], e[j]);
        for (int j = 2; j < pairs - 2; ++j)
            o[j] = std::fma(-CDF97::alpha<T>, e[j] + e[j + 1], o[j]);
    } else {
        for (int j = 0; j < pairs - 1; ++j)
            o[j] = std::fma(CDF97::alpha<T>, e[j] + e[j + 1], o[j]);
        for (int j = 1; j < pairs - 1; ++j)
            e[j] = std::fma(CDF97::beta<T>, o[j - 1] + o[j], e[j]);
        for (int j = 1; j < pairs - 2; ++j)
            o[j] = std::fma(CDF97::gamma<T>, e[j] + e[j + 1], o[j]);
        for (int j = 2; j < pairs - 2; ++j)
            e[j] = std::fma(CDF97::delta<T>, o[j - 1] + o[j], e[j]);
        for (int j = 2; j < pairs - 2; ++j) {
            e[j] *= CDF97::scale<T>;
            o[j] *= -CDF97::inv_scale<T>;
        }
    }
}

template <class T, bool Inverse>
void axis_scalar(T* data, T* scratch, const WaltzConfig& full, unsigned n, unsigned row, std::size_t count,
                 Axis axis, int tile) {
    const std::size_t stride = line_stride(full, axis);
    const int pairs = tile / 2 + 4;
    for (std::size_t line = 0; line < count; ++line) {
        T* const destination = data + line_offset(full, row, axis, line);
        for (std::uint32_t p = 0; p < n; ++p)
            scratch[p] = destination[std::size_t(p) * stride];
        for (std::uint64_t start = 0; start < n; start += unsigned(tile)) {
            T e[32], o[32];
            for (int j = 0; j < pairs; ++j) {
                const std::int64_t p = std::int64_t(start) - 4 + 2 * j;
                const auto a = Inverse ? coefficient(p, n) : reflect(p, n);
                const auto b = Inverse ? coefficient(p + 1, n) : reflect(p + 1, n);
                e[j] = scratch[a];
                o[j] = scratch[b];
            }
            halo<T, Inverse>(e, o, pairs, axis != X);
            for (int j = 2; j < pairs - 2; ++j) {
                const std::uint64_t p = start + 2 * unsigned(j - 2);
                if (p < n) {
                    const std::size_t at = Inverse ? std::size_t(p) : std::size_t(p / 2);
                    destination[at * stride] = e[j];
                }
                if (p + 1 < n) {
                    const std::size_t at = Inverse ? std::size_t(p + 1) : std::size_t(half(n) + p / 2);
                    destination[at * stride] = o[j];
                }
            }
        }
    }
}

template <class T, bool Inverse>
void axis_transform(T* data, T* scratch, const WaltzConfig& full, unsigned xy_level, unsigned z_level, Axis axis,
                    int tile) {
    const unsigned nx = level_size(full.dimx, xy_level);
    const unsigned ny = level_size(full.dimy, xy_level);
    const unsigned nz = level_size(full.dimz, z_level);
    const unsigned n = axis == X ? nx : axis == Y ? ny : nz;
    // Enumerate lines over the two axes perpendicular to the transform.
    const unsigned row = axis == X ? ny : nx;
    const std::size_t count = std::size_t(row) * (axis == Z ? ny : nz);
    axis_scalar<T, Inverse>(data, scratch, full, n, row, count, axis, tile);
}

} // namespace

template <class T, bool Inverse>
void scalar_transform(T* data, T* scratch, const WaltzConfig& full, unsigned lxy, unsigned lz, bool dyadic) {
    (void)workspace_elements(full);
    if (!data || !scratch || data == scratch)
        throw std::invalid_argument("Waltz CPU: nonoverlapping data and scratch are required");
    if (lxy > 5 || lz > 5 || (dyadic && lxy != lz))
        throw std::invalid_argument("Waltz CPU: invalid transform levels");

    constexpr int ztile = std::is_same_v<T, float> ? 16 : 8;
    const auto plane_z = [&]() {
        if (dyadic || full.dimz == 1) return;
        for (unsigned step = 0; step < lz; ++step) {
            const unsigned level = Inverse ? lz - 1 - step : step;
            axis_transform<T, Inverse>(data, scratch, full, 0, level, Z, ztile);
        }
    };

    if constexpr (!Inverse) plane_z();
    for (unsigned step = 0; step < lxy; ++step) {
        const unsigned xy = Inverse ? lxy - 1 - step : step;
        const unsigned z = dyadic ? xy : 0;
        if constexpr (Inverse) {
            if (dyadic) axis_transform<T, true>(data, scratch, full, xy, z, Z, ztile);
            axis_transform<T, true>(data, scratch, full, xy, z, X, 56);
            axis_transform<T, true>(data, scratch, full, xy, z, Y, 8);
        } else {
            axis_transform<T, false>(data, scratch, full, xy, z, Y, 8);
            axis_transform<T, false>(data, scratch, full, xy, z, X, 56);
            if (dyadic) axis_transform<T, false>(data, scratch, full, xy, z, Z, ztile / 2);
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
