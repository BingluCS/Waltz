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
// Lifting steps. One thread can stream several consecutive Z tiles.
constexpr int tiley = 8;
constexpr int tilez = 8;

template <class T> inline simdvec<T> fmadd(T a, simdvec<T> x, simdvec<T> y) {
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

template <class T> inline void store_partial(T* p, simdvec<T> v, int n) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    if (n >= simd_width) {
        std::memcpy(p, &v, sizeof(v));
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
template <class T, bool Inverse, class Load, class Save>
__attribute__((always_inline)) inline void lifting(int n, Load in, Save out,
                                                  bool fold_left = true, bool fold_right = true) {
    const int P = n / 2 + 4;
    simdvec<T> e{}, o{}, f{}, r{};
    if constexpr (!Inverse) {
        e = in(0);
        o = fmadd(CDF97::alpha<T>, e + in(2), in(1));
        e = in(2);
        simdvec<T> x = fmadd(CDF97::alpha<T>, e + in(4), in(3));
        f = fmadd(CDF97::beta<T>, o + x, e);
        e = in(4);
        o = x;
        simdvec<T> y = fmadd(CDF97::alpha<T>, e + in(6), in(5));
        simdvec<T> h = fmadd(CDF97::beta<T>, o + y, e);
        r = fmadd(CDF97::gamma<T>, f + h, o);
        e = in(6);
        o = y;
        f = h;
#pragma GCC unroll 16
        for (int j = 3; j < P - 1; j++) {
            simdvec<T> en = in(2 * j + 2), on = fmadd(CDF97::alpha<T>, e + en, in(2 * j + 1));
            simdvec<T> fn = fmadd(CDF97::beta<T>, o + on, e), rn = fmadd(CDF97::gamma<T>, f + fn, o);
            out(2 * j - 6, fmadd(CDF97::delta<T>, r + rn, f) * CDF97::scale<T>, rn * (-CDF97::inv_scale<T>));
            e = en;
            o = on;
            f = fn;
            r = rn;
        }
    } else {
        o = in(3) * (-CDF97::scale<T>);
        const simdvec<T> left =
            fold_left ? fmadd(-CDF97::scale<T>, in(1), o) : in(1) * (-CDF97::scale<T>) + o;
        e = fmadd(-CDF97::delta<T>, left, in(2) * CDF97::inv_scale<T>);
        simdvec<T> x = in(5) * (-CDF97::scale<T>);
        simdvec<T> h = fmadd(-CDF97::delta<T>, o + x, in(4) * CDF97::inv_scale<T>);
        f = fmadd(-CDF97::gamma<T>, e + h, o);
        e = h;
        o = x;
        simdvec<T> y = in(7) * (-CDF97::scale<T>);
        simdvec<T> t = fmadd(-CDF97::delta<T>, o + y, in(6) * CDF97::inv_scale<T>);
        simdvec<T> u = fmadd(-CDF97::gamma<T>, e + t, o);
        r = fmadd(-CDF97::beta<T>, f + u, e);
        e = t;
        o = y;
        f = u;
#pragma GCC unroll 16
        for (int j = 4; j < P; j++) {
            simdvec<T> raw = in(2 * j + 1), on = raw * (-CDF97::scale<T>);
            simdvec<T> sum = fold_right && j == P - 1 ? fmadd(-CDF97::scale<T>, raw, o) : o + on;
            simdvec<T> en = fmadd(-CDF97::delta<T>, sum, in(2 * j) * CDF97::inv_scale<T>);
            simdvec<T> fn = fmadd(-CDF97::gamma<T>, e + en, o), rn = fmadd(-CDF97::beta<T>, f + fn, e);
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
    if constexpr (std::is_same_v<V, simdvec<float>>)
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
    if constexpr (std::is_same_v<V, simdvec<float>>)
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
    if constexpr (std::is_same_v<V, simdvec<float>>)
        return _mm256_permute2f128_ps(a, b, 0x21);
    else
        return b;
}
#endif

template <class T> static inline simdvec<T> gather_edge(const T* p, const int* idx) {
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

// Carry the previous even/odd inputs and the first three lifting results.
// The fourth step returns the unscaled low band. The third (g) holds the high band.
template <class T>
__attribute__((always_inline)) inline simdvec<T> lifting_x_step(
    simdvec<T> x, simdvec<T> y, simdvec<T>& e, simdvec<T>& o,
    simdvec<T>& a, simdvec<T>& b, simdvec<T>& g) {
    simdvec<T> en, on;
#ifdef __AVX512F__
    en = split<0>(x, y);
    on = split<1>(x, y);
#else
    if constexpr (std::is_same_v<T, float>) {
        simdvec<T> l = _mm256_permute2f128_ps(x, y, 0x20), h = _mm256_permute2f128_ps(x, y, 0x31);
        en = _mm256_shuffle_ps(l, h, 0x88);
        on = _mm256_shuffle_ps(l, h, 0xdd);
    } else {
        simdvec<T> l = _mm256_permute2f128_pd(x, y, 0x20), h = _mm256_permute2f128_pd(x, y, 0x31);
        en = _mm256_unpacklo_pd(l, h);
        on = _mm256_unpackhi_pd(l, h);
    }
#endif
    const simdvec<T> ep = back(e, en);
    const simdvec<T> an = fmadd(CDF97::alpha<T>, ep + en, back(o, on));
    const simdvec<T> ap = back(a, an);
    const simdvec<T> bn = fmadd(CDF97::beta<T>, ap + an, ep);
    const simdvec<T> bp = back(b, bn);
    const simdvec<T> gn = fmadd(CDF97::gamma<T>, bp + bn, ap);
    const simdvec<T> dn = fmadd(CDF97::delta<T>, back(g, gn) + gn, bp);
    e = en;
    o = on;
    a = an;
    b = bn;
    g = gn;
    return dn;
}
#endif

template <class T, bool Inverse, bool OnlyLow = false>
inline void lifting_x(const T* __restrict p, T* __restrict q, int nx, const T* hi = nullptr, T* detail = nullptr) {
    // Inverse X still writes full vectors into padded scratch.
    const int low_count = (nx + 1) / 2;
    const int high_count = nx / 2;
    if constexpr (Inverse) {
        if (!hi && !OnlyLow) hi = p + low_count + 4;
    } else if (!detail) {
        detail = q + low_count;
    }
#ifdef __AVX2__
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    if constexpr (Inverse) {
        simdvec<T> e{}, o{}, va{}, vb{}, vg{}, vd{}, vf{};
        for (int i = 0; i <= low_count; i += simd_width) {
            simdvec<T> en, on{}, an, bn, gn, dn, fn;
            std::memcpy(&en, p + i, sizeof(en));
            if constexpr (!OnlyLow) std::memcpy(&on, hi + i, sizeof(on));
            en *= CDF97::inv_scale<T>;
            on *= -CDF97::scale<T>;
            simdvec<T> op = back(o, on);
            an = fmadd(-CDF97::delta<T>, op + on, en);
            simdvec<T> ap = back(va, an);
            bn = fmadd(-CDF97::gamma<T>, ap + an, op);
            simdvec<T> bp = back(vb, bn);
            gn = fmadd(-CDF97::beta<T>, bp + bn, ap);
            dn = back(vg, gn);
            fn = fmadd(-CDF97::alpha<T>, dn + gn, bp);
            if (i) {
                simdvec<T> a0 = joined(vd, dn), a1 = joined(vf, fn);
                simdvec<T> first, second;
#ifdef __AVX512F__
                first = merge<0>(a0, a1);
                second = merge<1>(a0, a1);
#else
                if constexpr (std::is_same_v<T, float>) {
                    simdvec<T> l = _mm256_unpacklo_ps(a0, a1), h = _mm256_unpackhi_ps(a0, a1);
                    first = _mm256_permute2f128_ps(l, h, 0x20);
                    second = _mm256_permute2f128_ps(l, h, 0x31);
                } else {
                    simdvec<T> l = _mm256_unpacklo_pd(a0, a1), h = _mm256_unpackhi_pd(a0, a1);
                    first = _mm256_permute2f128_pd(l, h, 0x20);
                    second = _mm256_permute2f128_pd(l, h, 0x31);
                }
#endif
                T* dst = q + 2 * (i - simd_width);
                std::memcpy(dst, &first, sizeof(first));
                std::memcpy(dst + simd_width, &second, sizeof(second));
            }
            e = en;
            o = on;
            va = an;
            vb = bn;
            vg = gn;
            vd = dn;
            vf = fn;
        }
    } else {
        // Four lifting steps delay output by four pairs. Prime the last four
        // lanes so the next vector starts at output pair zero.
        constexpr int x_prefix = std::max(8, simd_width);
        simdvec<T> e{}, o{}, a{}, b{}, g{};
        simdvec<T> x{}, y;
        std::memcpy(&y, p + x_prefix - simd_width, sizeof(y));
        if constexpr (simd_width < 8) std::memcpy(&x, p, sizeof(x));
        lifting_x_step<T>(x, y, e, o, a, b, g);
        p += x_prefix;

        int i = 0;
        for (; i + simd_width <= high_count; i += simd_width) {
            std::memcpy(&x, p + 2 * i, sizeof(x));
            std::memcpy(&y, p + 2 * i + simd_width, sizeof(y));
            const simdvec<T> low = lifting_x_step<T>(x, y, e, o, a, b, g) * CDF97::scale<T>;
            const simdvec<T> high = g * (-CDF97::inv_scale<T>);
            std::memcpy(q + i, &low, sizeof(low));
            std::memcpy(detail + i, &high, sizeof(high));
        }
        if (i < low_count) {
            std::memcpy(&x, p + 2 * i, sizeof(x));
            if (2 * i + simd_width < nx)
                std::memcpy(&y, p + 2 * i + simd_width, sizeof(y));
            else
                y = simdvec<T>{};
            const simdvec<T> d = lifting_x_step<T>(x, y, e, o, a, b, g);
            store_partial(q + i, d * CDF97::scale<T>, low_count - i);
            if (i < high_count) store_partial(detail + i, g * (-CDF97::inv_scale<T>), high_count - i);
        }
    }
#else
    // Scalar X uses adjacent pairs. Its endpoints round the scale products before adding.
    lifting<T, Inverse>(2 * low_count,
        [&](int j) {
            if constexpr (!Inverse) return p[j];
            if (!(j & 1)) return p[j / 2];
            return OnlyLow ? T(0) : hi[j / 2];
        },
        [&](int j, T a, T b) {
            if constexpr (Inverse) {
                q[j] = a;
                q[j + 1] = b;
            } else {
                q[j / 2] = a;
                if (j / 2 < high_count) detail[j / 2] = b;
            }
        }, false, false);
#endif
}

// level_x/y/z bound reflection. nx/ny/nz are the extents of this output region.
template <class T, bool FuseZ>
void dwt_xy(const T* input, T* output, T* next_low, T* scratch, size_t stridey, size_t stridez,
            int level_x, int level_y, int level_z, int start_x, int start_y, int start_z,
            int nx, int ny, int nz) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    // The prefix ends with four left neighbors and the first four samples.
    // Extra leading lanes align the next load and cannot affect the output.
    constexpr int x_prefix = std::max(8, simd_width);
    constexpr int x_offset = x_prefix - 4;
    const int row_stride = (nx + simd_width - 1) / simd_width * simd_width + x_prefix;
    constexpr int z_window = tilez + 8;
    const int plane_stride = nx * tiley + 64 / sizeof(T);
    T* y_output = FuseZ ? scratch + z_window * plane_stride : scratch;
    if constexpr (FuseZ && simd_width > 1) {
        // The last Z vector may read past the final row into the reserved cache line.
        if (nx % (2 * simd_width)) {
            for (int slot = 0; slot < z_window; ++slot)
                std::memset(scratch + slot * plane_stride + ny * nx, 0, sizeof(simdvec<T>));
        }
    }
    int x_indices[2 * cache_width + std::max(8, 2 * simd_width)];
    for (int x = 0; x < row_stride; x += simd_width) {
        if (simd_width > 1 && start_x + x >= x_offset && start_x + x - x_offset + simd_width <= level_x) continue;
        for (int lane = 0; lane < simd_width; lane++)
            x_indices[x + lane] = mirror(start_x + x - x_offset + lane, level_x);
    }
    size_t y_offsets[tiley + 8];
    for (int y = 0; y < tiley + 8; y++)
        y_offsets[y] = stridey * mirror(start_y + y - 4, level_y);

    // The first Z window includes both halos. Each following window reuses eight XY planes.
    for (int z_offset = 0; z_offset < nz; z_offset += tilez) {
        for (int window_z = z_offset ? 8 : 0; window_z < (FuseZ ? z_window : 1); ++window_z) {
            const int input_z = FuseZ ? mirror(start_z + z_offset + window_z - 4, level_z) : start_z;
            const T* input_plane = input + stridez * input_z;

            // Y lifting across adjacent columns.
            for (int x = 0; x < row_stride; x += simd_width) {
                auto save_y = [&](int y, simdvec<T> low_y, simdvec<T> high_y) {
                    std::memcpy(y_output + y * row_stride + x, &low_y, sizeof(low_y));
                    std::memcpy(y_output + (y + 1) * row_stride + x, &high_y, sizeof(high_y));
                };
#ifdef __AVX2__
                if (start_x + x >= x_offset && start_x + x - x_offset + simd_width <= level_x)
                    lifting<T, false>(tiley, [&](int y) {
                        simdvec<T> values;
                        std::memcpy(&values, input_plane + y_offsets[y] + start_x + x - x_offset, sizeof(values));
                        return values;
                    }, save_y);
                else
                    lifting<T, false>(tiley, [&](int y) {
                        return gather_edge(input_plane + y_offsets[y], x_indices + x);
                    }, save_y);
#else
                lifting<T, false>(tiley, [&](int y) { return input_plane[y_offsets[y] + x_indices[x]]; }, save_y);
#endif
            }

            // Write X bands directly to the Z ring or to their final positions.
            if constexpr (FuseZ) {
                T* xy_plane = scratch + ((z_offset + window_z) % z_window) * plane_stride;
                for (int y = 0; y < ny; ++y)
                    lifting_x<T, false>(y_output + y * row_stride, xy_plane + y * nx, nx);
            } else {
                for (int y = 0; y < ny; ++y) {
                    const int global_y = start_y + y;
                    const size_t row_offset = start_z * stridez + band(global_y, level_y) * stridey + start_x / 2;
                    T* low_x_row = (next_low && !(global_y & 1) ? next_low : output) + row_offset;
                    T* high_x_row = output + row_offset + half(level_x);
                    lifting_x<T, false>(y_output + y * row_stride, low_x_row, nx, nullptr, high_x_row);
                }
            }
        }
        if constexpr (!FuseZ) return;

        // Z lifting reads the completed XY planes in window order.
        for (int y = 0; y < ny; ++y) {
            const int global_y = start_y + y;
            for (int x_band = 0; x_band < 2; ++x_band) {
                const int band_width = (nx + 1 - x_band) / 2;
                const T* band_row = scratch + nx * y + x_band * half(nx);
                T* low_z_output = next_low && !x_band && !(global_y & 1) ? next_low : output;
                const size_t band_offset = band(global_y, level_y) * stridey + start_x / 2 + x_band * half(level_x);
                for (int x = 0; x < band_width; x += simd_width) {
                    lifting<T, false>(tilez,
                        [&](int window_z) {
                            simdvec<T> values;
                            std::memcpy(&values, band_row + ((z_offset + window_z) % z_window) * plane_stride + x,
                                        sizeof(values));
                            return values;
                        },
                        [&](int local_z, simdvec<T> low_z, simdvec<T> high_z) {
                            const int global_z = start_z + z_offset + local_z;
                            const size_t low_z_offset = (global_z / 2) * stridez + band_offset + x;
                            if (global_z < level_z) store_partial(low_z_output + low_z_offset, low_z, band_width - x);
                            if (global_z + 1 < level_z)
                                store_partial(output + low_z_offset + half(level_z) * stridez, high_z, band_width - x);
                        });
                }
            }
        }
    }
}

// Prune only when every Morton block touching the inverse halo is zero.
inline bool has_active_block(const uint8_t* active_blocks, int block_depth, int blocks_x, int blocks_y,
                             int x0, int x1, int y0, int y1, int z0, int z1) {
    for (int z = z0 / block_depth; z <= z1 / block_depth; z++)
        for (int y = y0 / 16; y <= y1 / 16; y++) {
            const uint8_t* p = active_blocks + (size_t(z) * blocks_y + y) * blocks_x;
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
void idwt_xy(const T* input, const uint8_t* active_blocks, int block_depth, T* output, const T* low, T* scratch,
             size_t stridey, size_t stridez, int level_x, int level_y, int level_z,
             int start_x, int start_y, int start_z, int nx, int ny, int nz) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    constexpr size_t stridex = 1;
    const auto at = [=](int x, int y, int z) { return x * stridex + y * stridey + z * stridez; };
    const int padded_x = (nx + 2 * simd_width - 1) / (2 * simd_width) * (2 * simd_width);
    const int padded_y = (ny + tiley - 1) / tiley * tiley;
    constexpr int x_padding = std::max(8, 2 * simd_width);
    const int row_stride = padded_x + (FuseZ ? x_padding : 8);
    int x_indices[2 * cache_width + x_padding];
    for (int j = 0; j < row_stride / 2; j++) {
        x_indices[j] = band(mirror(start_x - 4 + 2 * j, level_x), level_x);
        x_indices[j + row_stride / 2] = band(mirror(start_x - 3 + 2 * j, level_x), level_x);
    }
#ifdef __AVX2__
    unsigned char contiguous_x[2 * cache_width + x_padding] = {};
    for (int j = 0; j + simd_width <= row_stride; j += simd_width) {
        bool ok = true;
        for (int i = 1; i < simd_width; i++)
            ok &= x_indices[j + i] == x_indices[j] + i;
        contiguous_x[j] = ok;
    }
#endif
    size_t y_offsets[136];
    for (int j = 0; j < padded_y + 8; j++)
        y_offsets[j] = stridey * band(mirror(start_y + j - 4, level_y), level_y);
    int xmin[2], xmax[2], ymin[2], ymax[2];
    if constexpr (Sparse) {
        for (int b = 0; b < 2; b++) {
            auto p = x_indices + b * row_stride / 2;
            auto q = std::minmax_element(p, p + padded_x / 2 + 4);
            xmin[b] = *q.first;
            xmax[b] = *q.second;
            ymin[b] = level_y;
            ymax[b] = 0;
            for (int j = b; j < padded_y + 8; j += 2) {
                int y = y_offsets[j] / stridey;
                ymin[b] = min(ymin[b], y);
                ymax[b] = std::max(ymax[b], y);
            }
        }
    }
    unsigned active_band_mask = 0;
    if constexpr (Sparse) {
        // Only the finest level uses the activity map, so level_x and level_y are the full dimensions.
        const int blocks_x = (level_x + 15) / 16, blocks_y = (level_y + 15) / 16;
        active_band_mask = 1; // the overwritten low block must always be read
        for (int d = 0; d < (FuseZ ? 2 : 1); d++) {
            int zmin = start_z, zmax = zmin;
            if constexpr (FuseZ) {
                zmin = level_z;
                zmax = 0;
                for (int j = d; j < tilez + 8; j += 2) {
                    const int z = band(mirror(start_z - 4 + j, level_z), level_z);
                    zmin = min(zmin, z);
                    zmax = std::max(zmax, z);
                }
            }
            for (int b = 0; b < 2; b++)
                for (int a = 0; a < 2; a++) {
                    int key = 4 * d + 2 * b + a;
                    if (key && has_active_block(active_blocks, block_depth, blocks_x, blocks_y,
                                                xmin[a], xmax[a], ymin[b], ymax[b], zmin, zmax))
                        active_band_mask |= 1u << key;
                }
        }
    }
    // The last pair in each strip is n=1 mod 4 relative to its next
    // output group. At this cut only (o_1, d_1, g_0, b_0) remain live.
    // Evaluating the two edge FMAs for their own consumers is essential.
    // Avoid inlining three large Y lifting loops into the Z/X kernel.
    auto retire = [&](int first, int t, T* state, const T* rows) __attribute__((noinline)) {
        auto advance = [&](auto prime, auto finish) {
            for (int x = 0; x < nx; x += simd_width) {
                simdvec<T> e[4], o[4], raw[4], d[4], g[4], b[4];
                T* edge = state + size_t(t) * (4 * padded_x + simd_width) + x;
#pragma GCC unroll 4
                for (int i = 0; i < 4; i++) {
                    std::memcpy(&raw[i], rows + (2 * i + 1) * padded_x + x, sizeof(raw[i]));
                    o[i] = raw[i] * (-CDF97::scale<T>);
                    if (i == 0 && !first) {
                        e[i] = simdvec<T>{};
                    } else {
                        std::memcpy(&e[i], rows + 2 * i * padded_x + x, sizeof(e[i]));
                        e[i] *= CDF97::inv_scale<T>;
                    }
                }
                const simdvec<T> mid = fmadd(-CDF97::delta<T>, o[1] + o[2], e[2]);
                if constexpr (!prime.value) {
                    simdvec<T> lasto, lastd, lastg, lastb;
                    std::memcpy(&lasto, edge, sizeof(lasto));
                    std::memcpy(&lastd, edge + padded_x, sizeof(lastd));
                    std::memcpy(&lastg, edge + 2 * padded_x, sizeof(lastg));
                    std::memcpy(&lastb, edge + 3 * padded_x, sizeof(lastb));
#pragma GCC unroll 4
                    for (int i = 0; i < 4; i++) {
                        const simdvec<T> os =
                            i == 3 ? fmadd(-CDF97::scale<T>, raw[3], o[2]) : ((i ? o[i - 1] : lasto) + o[i]);
                        d[i] = i == 2 ? mid : fmadd(-CDF97::delta<T>, os, e[i]);
                        g[i] = fmadd(-CDF97::gamma<T>, (i ? d[i - 1] : lastd) + d[i], i ? o[i - 1] : lasto);
                        b[i] = fmadd(-CDF97::beta<T>, (i ? g[i - 1] : lastg) + g[i], i ? d[i - 1] : lastd);
                        const simdvec<T> low = i ? b[i - 1] : lastb;
                        const simdvec<T> high = fmadd(-CDF97::alpha<T>, low + b[i], i ? g[i - 1] : lastg);
                        const int y = start_y + first - tiley + 2 * i;
                        if (y < level_y) store_partial(output + at(start_x + x, y, start_z + t), low, nx - x);
                        if (y + 1 < level_y) store_partial(output + at(start_x + x, y + 1, start_z + t), high, nx - x);
                    }
                }
                if constexpr (!finish.value) {
                    // Recreate both receiving endpoints. Reusing an already rounded
                    // scale product here can perturb b-1, b and b+1 at the seam.
                    const simdvec<T> left = fmadd(-CDF97::delta<T>, fmadd(-CDF97::scale<T>, raw[0], o[1]), e[1]);
                    const simdvec<T> right = fmadd(-CDF97::delta<T>, o[2] + o[3], e[3]);
                    const simdvec<T> l = fmadd(-CDF97::gamma<T>, left + mid, o[1]);
                    const simdvec<T> h = fmadd(-CDF97::gamma<T>, mid + right, o[2]);
                    const simdvec<T> next_b = fmadd(-CDF97::beta<T>, l + h, mid);
                    std::memcpy(edge, &o[3], sizeof(o[3]));
                    std::memcpy(edge + padded_x, &right, sizeof(right));
                    std::memcpy(edge + 2 * padded_x, &h, sizeof(h));
                    std::memcpy(edge + 3 * padded_x, &next_b, sizeof(next_b));
                }
            }
        };
        if (!first)
            advance(std::true_type{}, std::false_type{});
        else if (first == padded_y)
            advance(std::false_type{}, std::true_type{});
        else
            advance(std::false_type{}, std::false_type{});
    };
    if constexpr (FuseZ) {
        const int plane_stride = tiley * row_stride + simd_width;
        T* state = scratch + tilez * plane_stride;
        T* bank = state + tilez * (4 * padded_x + simd_width);
        // The reference folds both ends of each 8-slice FP64 interval.
        // For FP32 the midpoint of a 16-slice interval is an ordinary interior point.
        const bool fold_left = std::is_same_v<T, double> || start_z % 16 == 0;
        const bool fold_right = std::is_same_v<T, double> || !fold_left;
        size_t off[tilez + 8];
        for (int j = 0; j < tilez + 8; j++)
            off[j] = stridez * band(mirror(start_z + j - 4, level_z), level_z);
        const unsigned bands = (active_band_mask | (active_band_mask >> 4)) & 15;
        for (int first = 0; first <= padded_y; first += tiley) {
            for (int y = std::max(1, first); y < first + tiley; ++y) {
                const T* p = input + y_offsets[y];
                for (int x = 0; x < row_stride; x += simd_width) {
                    unsigned qbits = 3;
                    if constexpr (Sparse) {
                        unsigned h = 2 * (y & 1) + (x >= row_stride / 2);
                        if (x >= row_stride / 2 || x + simd_width <= row_stride / 2)
                            qbits = (active_band_mask >> h) & 17;
                        else
                            qbits = 17;
                    }
                    auto load = [&](int j) {
                        auto line = low && !(y & 1) && x < row_stride / 2 && !(j & 1) ? low + y_offsets[y] : p;
#ifdef __AVX2__
                        if (!contiguous_x[x]) return gather_edge(line + off[j], x_indices + x);
#endif
                        simdvec<T> v;
                        std::memcpy(&v, line + off[j] + x_indices[x], sizeof(v));
                        return v;
                    };
                    T* q = scratch + (y - first) * row_stride + x;
                    auto save = [&](int j, simdvec<T> a, simdvec<T> b) {
                        std::memcpy(q + j * plane_stride, &a, sizeof(a));
                        std::memcpy(q + (j + 1) * plane_stride, &b, sizeof(b));
                    };
                    if constexpr (Sparse) {
                        if (!qbits) {
                            // Each half holds a whole number of SIMD vectors. The X pass does not read
                            // missing detail; only missing low paired with live high needs zero.
                            unsigned high = 2 * (y & 1) + 1;
                            if (x >= row_stride / 2 || !((active_band_mask >> high) & 17)) continue;
                            for (int u = 0; u < tilez; u++)
                                std::memset(q + u * plane_stride, 0, sizeof(simdvec<T>));
                            continue;
                        }
                        if (qbits == 1) {
                            lifting<T, true>(tilez,
                                [&](int j) { return (j & 1) ? simdvec<T>{} : load(j); },
                                save, fold_left, fold_right);
                            continue;
                        }
                    }
                    lifting<T, true>(tilez, load, save, fold_left, fold_right);
                }
            }
            for (int t = 0; t < nz; t++) {
                T* rows = bank;
                for (int y = first ? 0 : 1; y < tiley; y++) {
                    if constexpr (Sparse) {
                        unsigned k = bands >> (2 * (y & 1));
                        if (!(k & 3)) {
                            memset(rows + y * padded_x, 0, sizeof(T) * padded_x);
                            continue;
                        }
                        if (!(k & 2)) {
                            lifting_x<T, true, true>(scratch + t * plane_stride + y * row_stride,
                                                     rows + y * padded_x, padded_x,
                                                     scratch + t * plane_stride + y * row_stride + row_stride / 2);
                            continue;
                        }
                    }
                    lifting_x<T, true>(scratch + t * plane_stride + y * row_stride,
                                       rows + y * padded_x, padded_x,
                                       scratch + t * plane_stride + y * row_stride + row_stride / 2);
                }
                // Pair index in the fresh stripe: i = 2..5 relative to the outgoing
                // 8-pixel tile; in the receiving tile it is -2..1.
                // Keep only the four values crossing the vertical lifting frontier.
                retire(first, t, state, rows);
            }
        }
        return;
    }
    if (level_z == 1) {
        // No preceding Z step. Keep one X frontier per active slice.
        T* state = scratch + 2 * padded_x + x_padding;
        T* rows = state + 4 * padded_x + simd_width;
        constexpr int t = 0;
        unsigned bands = 15;
        if constexpr (Sparse) bands = active_band_mask & 15;
        for (int first = 0; first <= padded_y; first += tiley) {
            int start = start_x / 2 - 2, count = padded_x / 2 + 4, n0 = half(level_x);
            int lo = std::max(0, -start), end = min(count, level_x / 2 - start);
            for (int y = first ? first : 1; y < first + tiley; y++) {
                auto p = input + y_offsets[y] + stridez * (start_z + t);
                auto pl = (low && !(y & 1)) ? low + y_offsets[y] + stridez * (start_z + t) : p;
                if constexpr (Sparse) {
                    unsigned k = bands >> (2 * (y & 1));
                    if (!(k & 3)) {
                        memset(rows + (y - first) * padded_x, 0, sizeof(T) * padded_x);
                        continue;
                    }
                    if (!(k & 2) && start >= 0 && start + (padded_x + x_padding) / 2 <= level_x / 2) {
                        lifting_x<T, true, true>(pl + start, rows + (y - first) * padded_x, padded_x);
                        continue;
                    }
                }
                if (start >= 0 && start + (padded_x + x_padding) / 2 <= level_x / 2)
                    lifting_x<T, true>(pl + start, rows + (y - first) * padded_x, padded_x, p + start + n0);
                else {
                    int j = 0;
                    for (; j < lo; j++) {
                        scratch[j] = pl[x_indices[j]];
                        scratch[j + count] = p[x_indices[j + count]];
                    }
                    if (end > lo) {
                        memcpy(scratch + lo, pl + (start + lo), sizeof(T) * (end - lo));
                        memcpy(scratch + count + lo, p + (start + lo + n0), sizeof(T) * (end - lo));
                        j = end;
                    }
                    for (; j < count; j++) {
                        scratch[j] = pl[x_indices[j]];
                        scratch[j + count] = p[x_indices[j + count]];
                    }
                    lifting_x<T, true>(scratch, rows + (y - first) * padded_x, padded_x);
                }
            }
            retire(first, t, state, rows);
        }
        return;
    }
    T* rows = scratch + row_stride * (padded_y + 8) + 64 / sizeof(T);
    for (int t = 0; t < nz; t++) {
        unsigned bands = 15;
        if constexpr (Sparse) bands = active_band_mask & 15;
        int start = start_x / 2 - 2, count = padded_x / 2 + 4, n0 = half(level_x);
        int lo = std::max(0, -start), end = min(count, level_x / 2 - start);
        for (int y = 1; y < padded_y + 8; y++) {
            auto p = input + y_offsets[y] + stridez * (start_z + t);
            auto pl = (low && !(y & 1)) ? low + y_offsets[y] + stridez * (start_z + t) : p;
            if constexpr (Sparse) {
                unsigned k = bands >> (2 * (y & 1));
                if (!(k & 3)) {
                    memset(rows + y * padded_x, 0, sizeof(T) * padded_x);
                    continue;
                }
                if (!(k & 2) && start >= 0 && start + (padded_x + x_padding) / 2 <= level_x / 2) {
                    lifting_x<T, true, true>(pl + start, rows + y * padded_x, padded_x);
                    continue;
                }
            }
            if (start >= 0 && start + (padded_x + x_padding) / 2 <= level_x / 2)
                lifting_x<T, true>(pl + start, rows + y * padded_x, padded_x, p + start + n0);
            else {
                int j = 0;
                for (; j < lo; j++) {
                    scratch[j] = pl[x_indices[j]];
                    scratch[j + count] = p[x_indices[j + count]];
                }
                if (end > lo) {
                    memcpy(scratch + lo, pl + (start + lo), sizeof(T) * (end - lo));
                    memcpy(scratch + count + lo, p + (start + lo + n0), sizeof(T) * (end - lo));
                    j = end;
                }
                for (; j < count; j++) {
                    scratch[j] = pl[x_indices[j]];
                    scratch[j + count] = p[x_indices[j + count]];
                }
                lifting_x<T, true>(scratch, rows + y * padded_x, padded_x);
            }
        }
        for (int h = 0; h < ny; h += tiley)
            for (int x = 0; x < nx; x += simd_width) {
                lifting<T, true>(tiley,
                    [&](int j) {
                        simdvec<T> v;
                        std::memcpy(&v, rows + (h + j) * padded_x + x, sizeof(v));
                        return v;
                    },
                    [&](int j, simdvec<T> a, simdvec<T> b) {
                        int y = start_y + h + j;
                        if (y >= level_y) return;
                        store_partial(output + at(start_x + x, y, start_z + t), a, nx - x);
                        if (y + 1 < level_y)
                            store_partial(output + at(start_x + x, y + 1, start_z + t), b,
                                          nx - x);
                    });
            }
    }
}

// Plane transform. Keep the nested low coefficients for a short run of X
// in the thread's private cache, stream the detail bands once.
template <class T, bool Inverse>
void dwt_z(const T* src, T* dst, const WaltzConfig& cfg, int levels, T* transform_scratch) {
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    // Flatten independent XY columns so only the final vector needs a tail.
    const size_t plane = size_t(cfg.dimx) * cfg.dimy;
    const int max_threads = omp_get_max_threads();
    const int columns_per_chunk = min<size_t>(plane, max_threads == 1 ? 2 * cache_width : cache_width);
    const size_t chunks = (plane + columns_per_chunk - 1) / columns_per_chunk;
    const size_t cap = size_t(half(cfg.dimz)) * columns_per_chunk;
    const size_t thread_stride = WALTZ::align_bytes(2 * cap * sizeof(T), 64) / sizeof(T);
    int n[6] = {int(cfg.dimz)};
    for (int i = 0; i < levels; i++)
        n[i + 1] = half(n[i]);
#pragma omp parallel if (chunks > 1) num_threads(min(max_threads, int(chunks)))
    {
        T* buf = transform_scratch + omp_get_thread_num() * thread_stride;
#pragma omp for schedule(static)
        for (size_t row = 0; row < chunks; ++row) {
            const size_t base = row * columns_per_chunk;
            const int w = int(min(size_t(columns_per_chunk), plane - base));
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
                        ip[j] = k == 0 || (Inverse && z >= lo)
                                    ? src + base + z * plane
                                    : prior + size_t(z) * columns_per_chunk;
                    }
                    int len = min(Z, n[l] - u);
                    for (int j = 0; j < len; j++) {
                        int z = Inverse ? u + j : band(u + j, n[l]);
                        op[j] = k == levels - 1 || (!Inverse && z >= lo)
                                    ? dst + base + z * plane
                                    : next + size_t(z) * columns_per_chunk;
                    }
                    int x = 0;
                    auto load = [&](int j) {
                        simdvec<T> v;
                        std::memcpy(&v, ip[j] + x, sizeof(v));
                        return v;
                    };
                    if (len == Z)
                        for (; x + simd_width <= w; x += simd_width)
                            lifting<T, Inverse>(Z, load, [&](int j, simdvec<T> a, simdvec<T> b) {
                                std::memcpy(op[j] + x, &a, sizeof(a));
                                std::memcpy(op[j + 1] + x, &b, sizeof(b));
                            });
                    for (; x + simd_width <= w; x += simd_width) {
                        simdvec<T> v[Z];
                        lifting<T, Inverse>(Z, load, [&](int j, simdvec<T> a, simdvec<T> b) {
                            v[j] = a;
                            v[j + 1] = b;
                        });
                        for (int j = 0; j < len; j++)
                            std::memcpy(op[j] + x, &v[j], sizeof(v[j]));
                    }
                    for (; x < w; x += simd_width) {
                        simdvec<T> v[Z];
                        lifting<T, Inverse>(Z,
                            [&](int j) {
                                simdvec<T> a{};
                                memcpy(&a, ip[j] + x, sizeof(T) * min(simd_width, w - x));
                                return a;
                            },
                            [&](int j, simdvec<T> a, simdvec<T> b) {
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
uint64_t transform_work_bytes(const WaltzConfig& c, bool dyadic, size_t& thread_stride) {
    const int max_threads = omp_get_max_threads();
    const int inverse_tilex = max_threads == 1 ? 2 * cache_width : cache_width;
    const int batch_rows = max_threads == 1 ? 64 : 32;
    uint64_t bytes = 0;
    thread_stride = 0;

    if (WALTZ::wavelet_levels(min(c.dimx, c.dimy))) {
        // Forward and inverse share the same per-thread storage.
        constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
        constexpr int x_padding = std::max(8, 2 * simd_width);
        constexpr int tilex = 2 * cache_width;
        const int tile_depth = dyadic ? tilez : 1;
        constexpr size_t rows = tiley * (tilex + std::max(8, simd_width));
        const size_t forward = rows + (dyadic ? (tilex * tiley + 64 / sizeof(T)) * (tile_depth + 8) : 0);
        size_t inverse;
        if (dyadic)
            inverse = size_t((tiley + 4) * inverse_tilex + tiley * x_padding + 2 * simd_width)
                      * tilez + tiley * inverse_tilex;
        else if (c.dimz == 1)
            inverse = (tiley + 6) * inverse_tilex + x_padding + simd_width;
        else
            inverse = size_t(inverse_tilex + 64) * (batch_rows + 8) * (tile_depth + 10) + 64;

        thread_stride = WALTZ::align_bytes(std::max(forward, inverse) * sizeof(T), 64) / sizeof(T);
        const int gridx = (c.dimx - 1) / inverse_tilex + 1;
        const int gridy = (c.dimy - 1) / tiley + 1;
        const int gridz = (c.dimz - 1) / tile_depth + 1;
        const int thread_count = min(max_threads, gridx * gridy * gridz);
        bytes = uint64_t(thread_count) * thread_stride * sizeof(T);
    }

    // A separate Plane Z pass works on columns, with two alternating low bands.
    if (!dyadic && WALTZ::wavelet_levels(c.dimz)) {
        const uint64_t plane = uint64_t(c.dimx) * c.dimy;
        const uint64_t width = min<uint64_t>(plane, inverse_tilex);
        const uint64_t thread_count = min<uint64_t>(max_threads, (plane - 1) / width + 1);
        const uint64_t z_bytes = WALTZ::align_bytes(2 * width * half(c.dimz) * sizeof(T), 64);
        bytes = std::max(bytes, thread_count * z_bytes);
    }
    return bytes;
}

template <class T>
void dwt2d(const T* input, T* data, T* bands, const WaltzConfig& c, int levels,
           T* transform_scratch, size_t thread_stride) {
    if (!levels) {
        std::memcpy(data, input, c.num * sizeof(T));
        return;
    }
    const size_t stridey = c.dimx;
    const size_t stridez = stridey * c.dimy;
    constexpr int tilex = 2 * cache_width;
    const int max_threads = omp_get_max_threads();
    const int gridx = (c.dimx - 1) / tilex + 1;
    const int gridy = (c.dimy - 1) / tiley + 1;
    [[maybe_unused]] const int thread_count = min(max_threads, gridx * gridy);

#pragma omp parallel if (thread_count > 1) num_threads(thread_count) firstprivate(input)
    {
        T* buf = transform_scratch + omp_get_thread_num() * thread_stride;
        for (int level = 0; level < levels; ++level) {
            const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
            T* low = nullptr;
            if (level + 1 < levels) low = bands + (level % 2) * half(c.dimx);
#pragma omp for collapse(2) schedule(static)
            for (int y = 0; y < ny; y += tiley)
                for (int x = 0; x < nx; x += tilex)
                    dwt_xy<T, false>(input, data, low, buf, stridey, stridez, nx, ny, 1, x, y, 0,
                                     min(tilex, nx - x), min(tiley, ny - y), 1);
            input = low;
        }
    }
}

template <class T>
void dwt3d(const T* input, T* data, T* scratch, T* bands, const WaltzConfig& c, int lxy, int lz, bool dyadic,
           T* transform_scratch, size_t thread_stride) {
    // Plane finishes Z first. Dyadic fuses Z into each XY level.
    if (!dyadic && lz) {
        T* dst = lxy ? scratch : data;
        dwt_z<T, false>(input, dst, c, lz, transform_scratch);
        input = dst;
    }
    if (!lxy) {
        if (!lz) std::memcpy(data, input, c.num * sizeof(T));
        return;
    }
    const size_t stridey = c.dimx;
    const size_t stridez = stridey * c.dimy;
    constexpr int tilex = 2 * cache_width;
    const int max_threads = omp_get_max_threads();
    const int max_gridx = (c.dimx - 1) / tilex + 1;
    const int max_gridy = (c.dimy - 1) / tiley + 1;
    const int max_gridz = dyadic ? (c.dimz - 1) / tilez + 1 : c.dimz;
    const int max_tiles = max_gridx * max_gridy * max_gridz;
    const int thread_count = min(max_threads, max_tiles);

#pragma omp parallel if (thread_count > 1) num_threads(thread_count) firstprivate(input)
    {
        T* buf = transform_scratch + omp_get_thread_num() * thread_stride;
        for (int level = 0; level < lxy; ++level) {
            const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
            const int nz = dyadic ? level_size(c.dimz, level) : c.dimz;
            const int gridx = (nx - 1) / tilex + 1;
            const int gridy = (ny - 1) / tiley + 1;
            const int gridz = dyadic ? (nz - 1) / tilez + 1 : nz;
            const int tiles = gridx * gridy * gridz;
            // Plane assigns one tile per group. Dyadic groups consecutive tiles for halo reuse.
            const int tile_groups = dyadic ? min(thread_count, tiles) : tiles;
            T* low = nullptr;
            if (level + 1 < lxy) low = bands + (level % 2) * half(c.dimx);
#pragma omp for schedule(static)
            for (int group = 0; group < tile_groups; ++group) {
                if (!dyadic) {
                    const int x = group % gridx * tilex;
                    const int y = group / gridx % gridy * tiley;
                    const int z = group / (gridx * gridy);
                    dwt_xy<T, false>(input, data, low, buf, stridey, stridez, nx, ny, nz, x, y, z,
                                     min(tilex, nx - x), min(tiley, ny - y), 1);
                    continue;
                }
                // Keep consecutive Z tiles in one column together to reuse the rolling halo.
                int first = int(int64_t(group) * tiles / tile_groups);
                const int end = int(int64_t(group + 1) * tiles / tile_groups);
                while (first < end) {
                    const int col = first / gridz, stop = min(end, (col + 1) * gridz);
                    const int x = col % gridx * tilex;
                    const int y = col / gridx * tiley;
                    const int z = first % gridz * tilez;
                    dwt_xy<T, true>(input, data, low, buf, stridey, stridez, nx, ny, nz, x, y, z,
                                    min(tilex, nx - x), min(tiley, ny - y), min((stop - first) * tilez, nz - z));
                    first = stop;
                }
            }
            // The implicit barrier above completes the low band before any thread reads it.
            input = low;
        }
    }
}

template <class T>
T* idwt2d(T* data, T* scratch, T* bands, const uint8_t* active_blocks, const WaltzConfig& c, int levels,
          T* transform_scratch, size_t thread_stride, T* output) {
    if (!output) output = scratch;
    if (!levels) {
        std::memcpy(output, data, c.num * sizeof(T));
        return output;
    }
    const size_t stridey = c.dimx;
    const size_t stridez = stridey * c.dimy;
    const int max_threads = omp_get_max_threads();
    const int tilex = max_threads == 1 ? 2 * cache_width : cache_width;
    const int batch_rows = max_threads == 1 ? 64 : 32;
    const int gridx = (c.dimx - 1) / tilex + 1;
    const int gridy = (c.dimy - 1) / batch_rows + 1;
    [[maybe_unused]] const int thread_count = min(max_threads, gridx * gridy);

#pragma omp parallel if (thread_count > 1) num_threads(thread_count)
    {
        T* buf = transform_scratch + omp_get_thread_num() * thread_stride;
        const T* low = nullptr;
        for (int level = levels - 1; level >= 0; --level) {
            const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
            T* dst = output;
            if (level) dst = bands + ((level - 1) % 2) * half(c.dimx);
            const auto inverse = level == 0 ? idwt_xy<T, false, true> : idwt_xy<T, false, false>;
#pragma omp for collapse(2) schedule(static)
            for (int y = 0; y < ny; y += batch_rows)
                for (int x = 0; x < nx; x += tilex) {
                    const int w = min(tilex, nx - x), h = min(batch_rows, ny - y);
                    inverse(data, active_blocks, 1, dst, low, buf, stridey, stridez, nx, ny, 1, x, y, 0, w, h, 1);
                }
            low = dst;
        }
    }
    return output;
}

template <class T>
T* idwt3d(T* data, T* scratch, T* bands, const uint8_t* active_blocks, int block_depth,
          const WaltzConfig& c, int lxy, int lz, bool dyadic,
          T* transform_scratch, size_t thread_stride, T* output) {
    // Plane needs a separate XY result until the final Z pass.
    const bool separate_z = !dyadic && lz;
    if (!output) output = (separate_z && lxy) ? data : scratch;
    if (!lxy) {
        if (lz) dwt_z<T, true>(data, output, c, lz, transform_scratch);
        else std::memcpy(output, data, c.num * sizeof(T));
        return output;
    }
    const size_t stridey = c.dimx;
    const size_t stridez = stridey * c.dimy;
    const int max_threads = omp_get_max_threads();
    const int tilex = max_threads == 1 ? 2 * cache_width : cache_width;
    const int batch_rows = max_threads == 1 ? 64 : 32;
    const int tile_depth = dyadic ? tilez : 1;
    const int gridx = (c.dimx - 1) / tilex + 1;
    const int gridy = (c.dimy - 1) / batch_rows + 1;
    const int gridz = (c.dimz - 1) / tile_depth + 1;
    [[maybe_unused]] const int thread_count = min(max_threads, gridx * gridy * gridz);
    const auto sparse = dyadic ? idwt_xy<T, true, true> : idwt_xy<T, false, true>;
    const auto dense = dyadic ? idwt_xy<T, true, false> : idwt_xy<T, false, false>;

#pragma omp parallel if (thread_count > 1) num_threads(thread_count)
    {
        T* buf = transform_scratch + omp_get_thread_num() * thread_stride;
        const T* low = nullptr;
        for (int level = lxy - 1; level >= 0; --level) {
            const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
            const int nz = dyadic ? level_size(c.dimz, level) : c.dimz;
            T* dst = separate_z ? scratch : output;
            if (level) dst = bands + ((level - 1) % 2) * half(c.dimx);
            // Activity flags describe only the finest level.
            const auto inverse = level == 0 ? sparse : dense;
#pragma omp for collapse(3) schedule(static)
            for (int z = 0; z < nz; z += tile_depth)
                for (int y = 0; y < ny; y += batch_rows)
                    for (int x = 0; x < nx; x += tilex) {
                        const int w = min(tilex, nx - x);
                        const int h = min(batch_rows, ny - y);
                        const int d = min(tile_depth, nz - z);
                        inverse(data, active_blocks, block_depth, dst, low, buf, stridey, stridez,
                                nx, ny, nz, x, y, z, w, h, d);
                    }
            low = dst;
        }
    }
    if (separate_z) dwt_z<T, true>(scratch, output, c, lz, transform_scratch);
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
