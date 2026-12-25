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

inline int mirror(int i, int n) {
    if (unsigned(i) < unsigned(n)) return i;
    if (n <= 1) return 0;
    long long j = std::abs((long long)i);
    if (j >= 2LL * n - 2) j %= 2LL * n - 2;
    return j < n ? j : 2LL * n - 2 - j;
}

inline int band(int p, int n) {
    return (p >> 1) + (p & 1 ? (n + 1) / 2 : 0);
}

// Lifting steps. One thread can stream several consecutive Z tiles.
constexpr int tiley = 8;
constexpr int tilez = 8;
constexpr int z_window = tilez + 8;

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

// Rows and subbands can start at unaligned addresses.
template <class T> inline void load_simd(const T* p, simdvec<T>& v) {
    std::memcpy(&v, p, sizeof(v));
}

template <class T> inline void store_simd(T* p, const simdvec<T>& v) {
    std::memcpy(p, &v, sizeof(v));
}

template <class T> inline void store_partial(T* p, simdvec<T> v, int n) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    if (n >= simd_width) {
        store_simd(p, v);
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
                                                  bool fma_left = true, bool fma_right = true,
                                                  T* y_state = nullptr, bool reuse_y = false) {
    const int pair_count = n / 2 + 4;
    if constexpr (!Inverse) {
        constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
        simdvec<T> even, alpha_state, beta_state, gamma_state;
        // State positions relative to the first output: even +2, alpha +1, beta 0, gamma -1.
        if (reuse_y) {
            load_simd(y_state, even);
            load_simd(y_state + simd_width, alpha_state);
            load_simd(y_state + 2 * simd_width, beta_state);
            load_simd(y_state + 3 * simd_width, gamma_state);
        } else {
            // Subscripts refer to input positions, including the left halo.
            even = in(0);
            alpha_state = fmadd(CDF97::alpha<T>, even + in(2), in(1));
            even = in(2);
            const simdvec<T> alpha_3 = fmadd(CDF97::alpha<T>, even + in(4), in(3));
            beta_state = fmadd(CDF97::beta<T>, alpha_state + alpha_3, even);
            even = in(4);
            alpha_state = alpha_3;
            const simdvec<T> alpha_5 = fmadd(CDF97::alpha<T>, even + in(6), in(5));
            const simdvec<T> beta_4 = fmadd(CDF97::beta<T>, alpha_state + alpha_5, even);
            gamma_state = fmadd(CDF97::gamma<T>, beta_state + beta_4, alpha_state);
            even = in(6);
            alpha_state = alpha_5;
            beta_state = beta_4;
        }
#pragma GCC unroll 16
        for (int j = 3; j < pair_count - 1; j++) {
            const simdvec<T> next_even = in(2 * j + 2);
            const simdvec<T> next_alpha = fmadd(CDF97::alpha<T>, even + next_even, in(2 * j + 1));
            const simdvec<T> next_beta = fmadd(CDF97::beta<T>, alpha_state + next_alpha, even);
            const simdvec<T> next_gamma = fmadd(CDF97::gamma<T>, beta_state + next_beta, alpha_state);
            out(2 * j - 6, fmadd(CDF97::delta<T>, gamma_state + next_gamma, beta_state) * CDF97::scale<T>,
                next_gamma * (-CDF97::inv_scale<T>));
            even = next_even;
            alpha_state = next_alpha;
            beta_state = next_beta;
            gamma_state = next_gamma;
        }
        if (y_state) {
            store_simd(y_state, even);
            store_simd(y_state + simd_width, alpha_state);
            store_simd(y_state + 2 * simd_width, beta_state);
            store_simd(y_state + 3 * simd_width, gamma_state);
        }
    } else {
        simdvec<T> delta_state, scaled_high, gamma_state, beta_state;
        scaled_high = in(3) * (-CDF97::scale<T>);
        const simdvec<T> left_sum =
            fma_left ? fmadd(-CDF97::scale<T>, in(1), scaled_high) : in(1) * (-CDF97::scale<T>) + scaled_high;
        delta_state = fmadd(-CDF97::delta<T>, left_sum, in(2) * CDF97::inv_scale<T>);
        const simdvec<T> high_5 = in(5) * (-CDF97::scale<T>);
        const simdvec<T> delta_4 = fmadd(-CDF97::delta<T>, scaled_high + high_5, in(4) * CDF97::inv_scale<T>);
        gamma_state = fmadd(-CDF97::gamma<T>, delta_state + delta_4, scaled_high);
        delta_state = delta_4;
        scaled_high = high_5;
        const simdvec<T> high_7 = in(7) * (-CDF97::scale<T>);
        const simdvec<T> delta_6 = fmadd(-CDF97::delta<T>, scaled_high + high_7, in(6) * CDF97::inv_scale<T>);
        const simdvec<T> gamma_5 = fmadd(-CDF97::gamma<T>, delta_state + delta_6, scaled_high);
        beta_state = fmadd(-CDF97::beta<T>, gamma_state + gamma_5, delta_state);
        delta_state = delta_6;
        scaled_high = high_7;
        gamma_state = gamma_5;
#pragma GCC unroll 16
        for (int j = 4; j < pair_count; j++) {
            const simdvec<T> raw_high = in(2 * j + 1);
            const simdvec<T> next_high = raw_high * (-CDF97::scale<T>);
            const simdvec<T> high_sum = fma_right && j == pair_count - 1
                ? fmadd(-CDF97::scale<T>, raw_high, scaled_high) : scaled_high + next_high;
            const simdvec<T> next_delta = fmadd(-CDF97::delta<T>, high_sum, in(2 * j) * CDF97::inv_scale<T>);
            const simdvec<T> next_gamma = fmadd(-CDF97::gamma<T>, delta_state + next_delta, scaled_high);
            const simdvec<T> next_beta = fmadd(-CDF97::beta<T>, gamma_state + next_gamma, delta_state);
            out(2 * j - 8, beta_state, fmadd(-CDF97::alpha<T>, beta_state + next_beta, gamma_state));
            delta_state = next_delta;
            scaled_high = next_high;
            gamma_state = next_gamma;
            beta_state = next_beta;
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
// The fourth step returns the unscaled low band. The third holds the high band.
template <class T>
__attribute__((always_inline)) inline simdvec<T> lifting_x_step(
    simdvec<T> x, simdvec<T> y, simdvec<T>& even, simdvec<T>& odd,
    simdvec<T>& alpha_state, simdvec<T>& beta_state, simdvec<T>& gamma_state) {
    simdvec<T> next_even, next_odd;
#ifdef __AVX512F__
    next_even = split<0>(x, y);
    next_odd = split<1>(x, y);
#else
    if constexpr (std::is_same_v<T, float>) {
        simdvec<T> l = _mm256_permute2f128_ps(x, y, 0x20), h = _mm256_permute2f128_ps(x, y, 0x31);
        next_even = _mm256_shuffle_ps(l, h, 0x88);
        next_odd = _mm256_shuffle_ps(l, h, 0xdd);
    } else {
        simdvec<T> l = _mm256_permute2f128_pd(x, y, 0x20), h = _mm256_permute2f128_pd(x, y, 0x31);
        next_even = _mm256_unpacklo_pd(l, h);
        next_odd = _mm256_unpackhi_pd(l, h);
    }
#endif
    const simdvec<T> prev_even = back(even, next_even);
    const simdvec<T> next_alpha = fmadd(CDF97::alpha<T>, prev_even + next_even, back(odd, next_odd));
    const simdvec<T> prev_alpha = back(alpha_state, next_alpha);
    const simdvec<T> next_beta = fmadd(CDF97::beta<T>, prev_alpha + next_alpha, prev_even);
    const simdvec<T> prev_beta = back(beta_state, next_beta);
    const simdvec<T> next_gamma = fmadd(CDF97::gamma<T>, prev_beta + next_beta, prev_alpha);
    const simdvec<T> next_delta = fmadd(CDF97::delta<T>, back(gamma_state, next_gamma) + next_gamma, prev_beta);
    even = next_even;
    odd = next_odd;
    alpha_state = next_alpha;
    beta_state = next_beta;
    gamma_state = next_gamma;
    return next_delta;
}
#endif

// Only the first and last two vectors can include reflected X samples.
// The indices are relative to the start of each band and shared by every row of a level.
template <int Width>
inline void inverse_x_edges(int nx, int* edges) {
    if constexpr (Width > 1) {
        const int last = (nx + 2 * Width - 1) / (2 * Width) * Width;
        for (int i = 0; i < 3 * Width; ++i) {
            const int pair = i < Width ? i : last - 2 * Width + i;
            edges[i] = mirror(2 * pair - 4, nx) / 2;
            edges[3 * Width + i] = mirror(2 * pair - 3, nx) / 2;
        }
    }
}

template <class T, bool Inverse, bool OnlyLow = false>
inline void lifting_x(const T* __restrict p, T* __restrict q, int nx,
                      std::conditional_t<Inverse, const T*, T*> high_band = nullptr,
                      const int* edges = nullptr) {
    // Inverse X still writes full vectors into padded scratch.
    const int low_count = (nx + 1) / 2;
    const int high_count = nx / 2;
    if constexpr (!Inverse) {
        if (!high_band) high_band = q + low_count;
    }
#ifdef __AVX2__
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    if constexpr (Inverse) {
        simdvec<T> high_state{}, delta_state{}, gamma_state{}, beta_state{};
        simdvec<T> even_state{}, odd_state{};
        const int last = (low_count + simd_width - 1) / simd_width * simd_width;
        for (int i = 0; i <= last; i += simd_width) {
            // Z synthesis already produced both halos. Direct band reads start two pairs earlier.
            simdvec<T> next_low, next_high{}, next_delta, next_gamma, next_beta, next_even, next_odd;
            if (edges && (i == 0 || i - 2 + simd_width > high_count)) {
                const int* indices = edges + (i == 0 ? 0 : 2 * simd_width + i - last);
                next_low = gather_edge(p, indices);
                if constexpr (!OnlyLow) next_high = gather_edge(high_band, indices + 3 * simd_width);
            } else {
                const int offset = edges ? i - 2 : i;
                load_simd(p + offset, next_low);
                if constexpr (!OnlyLow) load_simd(high_band + offset, next_high);
            }
            next_low *= CDF97::inv_scale<T>;
            next_high *= -CDF97::scale<T>;
            simdvec<T> prev_high = back(high_state, next_high);
            next_delta = fmadd(-CDF97::delta<T>, prev_high + next_high, next_low);
            simdvec<T> prev_delta = back(delta_state, next_delta);
            next_gamma = fmadd(-CDF97::gamma<T>, prev_delta + next_delta, prev_high);
            simdvec<T> prev_gamma = back(gamma_state, next_gamma);
            next_beta = fmadd(-CDF97::beta<T>, prev_gamma + next_gamma, prev_delta);
            next_even = back(beta_state, next_beta);
            next_odd = fmadd(-CDF97::alpha<T>, next_even + next_beta, prev_gamma);
            if (i) {
                simdvec<T> even = joined(even_state, next_even);
                simdvec<T> odd = joined(odd_state, next_odd);
                simdvec<T> first, second;
#ifdef __AVX512F__
                first = merge<0>(even, odd);
                second = merge<1>(even, odd);
#else
                if constexpr (std::is_same_v<T, float>) {
                    simdvec<T> l = _mm256_unpacklo_ps(even, odd), h = _mm256_unpackhi_ps(even, odd);
                    first = _mm256_permute2f128_ps(l, h, 0x20);
                    second = _mm256_permute2f128_ps(l, h, 0x31);
                } else {
                    simdvec<T> l = _mm256_unpacklo_pd(even, odd), h = _mm256_unpackhi_pd(even, odd);
                    first = _mm256_permute2f128_pd(l, h, 0x20);
                    second = _mm256_permute2f128_pd(l, h, 0x31);
                }
#endif
                T* dst = q + 2 * (i - simd_width);
                store_simd(dst, first);
                store_simd(dst + simd_width, second);
            }
            high_state = next_high;
            delta_state = next_delta;
            gamma_state = next_gamma;
            beta_state = next_beta;
            even_state = next_even;
            odd_state = next_odd;
        }
    } else {
        // Prime the last four pairs with p[-4..3]. The first output starts at p[0].
        simdvec<T> even{}, odd{}, alpha_state{}, beta_state{}, gamma_state{};
        simdvec<T> x{}, y;
        if constexpr (simd_width < 8) load_simd(p - 4, x);
        load_simd(p + 4 - simd_width, y);
        lifting_x_step<T>(x, y, even, odd, alpha_state, beta_state, gamma_state);
        p += 4;

        int i = 0;
        for (; i + simd_width <= high_count; i += simd_width) {
            load_simd(p + 2 * i, x);
            load_simd(p + 2 * i + simd_width, y);
            const simdvec<T> low =
                lifting_x_step<T>(x, y, even, odd, alpha_state, beta_state, gamma_state) * CDF97::scale<T>;
            const simdvec<T> high = gamma_state * (-CDF97::inv_scale<T>);
            store_simd(q + i, low);
            store_simd(high_band + i, high);
        }
        if (i < low_count) {
            load_simd(p + 2 * i, x);
            if (2 * i + simd_width < nx)
                load_simd(p + 2 * i + simd_width, y);
            else
                y = simdvec<T>{};
            const simdvec<T> next_delta = lifting_x_step<T>(x, y, even, odd, alpha_state, beta_state, gamma_state);
            store_partial(q + i, next_delta * CDF97::scale<T>, low_count - i);
            if (i < high_count) store_partial(high_band + i, gamma_state * (-CDF97::inv_scale<T>), high_count - i);
        }
    }
#else
    // Scalar X uses adjacent pairs. Its endpoints round the scale products before adding.
    auto load_x = [&](int j) {
        if constexpr (!Inverse) return p[j - 4];
        // Reflection preserves parity. At most one reflection is needed for nx >= 9.
        const int x = edges ? std::abs(min(j - 4, 2 * (nx - 1) - (j - 4))) : j;
        if (!(j & 1)) return p[x >> 1];
        return OnlyLow ? T(0) : high_band[x >> 1];
    };
    auto save_x = [&](int j, T a, T b) {
        if constexpr (Inverse) {
            q[j] = a;
            q[j + 1] = b;
        } else {
            q[j / 2] = a;
            if (j / 2 < high_count) high_band[j / 2] = b;
        }
    };
    lifting<T, Inverse>(2 * low_count, load_x, save_x, false, false);
#endif
}

// Transform one strip in a single plane. Dyadic keeps Y bands interleaved for Z lifting.
template <class T, bool SplitY>
inline void dwt_xy(const T* input_plane, T* output, T* y_output, const size_t* y_offsets,
                   const int& buffery_stride, const int& nx, const int& ny, T* next_low = nullptr,
                   const size_t& stridey = 0, const int& start_y = 0, const int& level_y = 0,
                   T* y_state = nullptr, bool reuse_y = false) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    // Y reads only real columns. Mask the final load when the row is short.
    int x = 0;
    auto load_y = [&](int y) {
        simdvec<T> values;
        load_simd(input_plane + y_offsets[y] + x, values);
        return values;
    };
    auto save_y = [&](int y, simdvec<T> low_y, simdvec<T> high_y) {
        store_simd(y_output + y * buffery_stride + x, low_y);
        store_simd(y_output + (y + 1) * buffery_stride + x, high_y);
    };
    for (; x + simd_width <= nx; x += simd_width)
        lifting<T, false>(tiley, load_y, save_y, true, true,
                          SplitY ? y_state + 4 * x : nullptr, reuse_y);
#ifdef __AVX2__
    if (x < nx) {
        const int valid = nx - x;
        auto load_y_tail = [&](int y) {
            const T* p = input_plane + y_offsets[y] + x;
#ifdef __AVX512F__
            if constexpr (std::is_same_v<T, float>)
                return _mm512_maskz_loadu_ps((1u << valid) - 1, p);
            else
                return _mm512_maskz_loadu_pd((1u << valid) - 1, p);
#else
            if constexpr (std::is_same_v<T, float>)
                return _mm256_maskload_ps(p, _mm256_cmpgt_epi32(
                    _mm256_set1_epi32(valid), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)));
            else
                return _mm256_maskload_pd(p, _mm256_cmpgt_epi64(
                    _mm256_set1_epi64x(valid), _mm256_setr_epi64x(0, 1, 2, 3)));
#endif
        };
        lifting<T, false>(tiley, load_y_tail, save_y, true, true,
                          SplitY ? y_state + 4 * x : nullptr, reuse_y);
    }
#endif

    // Mirror the completed Y rows before lifting along X.
    for (int y = 0; y < ny; ++y) {
        T* row = y_output + y * buffery_stride;
        std::reverse_copy(row + 1, row + 5, row - 4);
        std::reverse_copy(row + nx - 5, row + nx - 1, row + nx);
    }

    for (int y = 0; y < ny; ++y) {
        const T* row = y_output + y * buffery_stride;
        if constexpr (SplitY) {
            const int global_y = start_y + y;
            const size_t offset = band(global_y, level_y) * stridey;
            T* low_x = (next_low && !(global_y & 1) ? next_low : output) + offset;
            T* high_x = output + offset + (nx + 1) / 2;
            lifting_x<T, false>(row, low_x, nx, high_x);
        } else {
            lifting_x<T, false>(row, output + y * nx, nx);
        }
    }
}

// Lift each X band across the completed XY planes in this Dyadic window.
template <class T>
inline void dwt_z_window(const T* xy_planes, T* data, T* low, const size_t& bufferz_stride, const size_t& stridey, const size_t& stridez,
                         const int& nx, const int& ny, const int& nz, const int& start_y, const int& start_z) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    const T* planes[z_window];
    for (int z = 0; z < z_window; ++z)
        planes[z] = xy_planes + ((start_z + z) % z_window) * bufferz_stride;

    for (int y = start_y; y < min(start_y + tiley, ny); ++y) {
        for (int x_band = 0; x_band < 2; ++x_band) {
            const int band_width = (nx + 1 - x_band) / 2;
            const int start_x = x_band * ((nx + 1) / 2);
            const int band_offset = (y - start_y) * nx + start_x;
            const size_t offset = band(y, ny) * stridey + start_x;
            T* low_z = (low && !x_band && !(y & 1) ? low : data) + offset;
            T* high_z = data + offset + ((nz + 1) / 2) * stridez;
            for (int x = 0; x < band_width; x += simd_width) {
                auto load_z = [&](int z) {
                    simdvec<T> values;
                    load_simd(planes[z] + band_offset + x, values);
                    return values;
                };
                auto save_z = [&](int z, simdvec<T> low_value, simdvec<T> high_value) {
                    const int global_z = start_z + z;
                    const size_t pos = (global_z / 2) * stridez + x;
                    if (global_z < nz) store_partial(low_z + pos, low_value, band_width - x);
                    if (global_z + 1 < nz) store_partial(high_z + pos, high_value, band_width - x);
                };
                lifting<T, false>(tilez, load_z, save_z);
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
// Keep the Y loop out of the fused Z/X kernel. The initial strip only seeds the next eight outputs.
template <class T>
__attribute__((noinline)) void lifting_y(const T* rows, T* state, T* output, const size_t& stridey, const size_t& stridez,
                                         const int& nx, const int& padded_x, const int& level_y,
                                         const int& start_y, const int& start_z, int first, int z) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    auto advance = [&](auto prime, auto finish) {
        for (int x = 0; x < nx; x += simd_width) {
            simdvec<T> scaled_low[4], scaled_high[4], raw_high[4], delta[4], gamma[4], beta[4];
            T* edge = state + size_t(z) * (4 * padded_x + simd_width) + x;
#pragma GCC unroll 4
            for (int i = 0; i < 4; i++) {
                load_simd(rows + (2 * i + 1) * padded_x + x, raw_high[i]);
                scaled_high[i] = raw_high[i] * (-CDF97::scale<T>);
                if (i == 0 && !first) {
                    scaled_low[i] = simdvec<T>{};
                } else {
                    load_simd(rows + 2 * i * padded_x + x, scaled_low[i]);
                    scaled_low[i] *= CDF97::inv_scale<T>;
                }
            }
            const simdvec<T> mid_delta =
                fmadd(-CDF97::delta<T>, scaled_high[1] + scaled_high[2], scaled_low[2]);
            if constexpr (!prime.value) {
                simdvec<T> high_state, delta_state, gamma_state, beta_state;
                load_simd(edge, high_state);
                load_simd(edge + padded_x, delta_state);
                load_simd(edge + 2 * padded_x, gamma_state);
                load_simd(edge + 3 * padded_x, beta_state);
#pragma GCC unroll 4
                for (int i = 0; i < 4; i++) {
                    const simdvec<T> high_sum = i == 3
                        ? fmadd(-CDF97::scale<T>, raw_high[3], scaled_high[2])
                        : (i ? scaled_high[i - 1] : high_state) + scaled_high[i];
                    delta[i] = i == 2 ? mid_delta : fmadd(-CDF97::delta<T>, high_sum, scaled_low[i]);
                    gamma[i] =
                        fmadd(-CDF97::gamma<T>, (i ? delta[i - 1] : delta_state) + delta[i], i ? scaled_high[i - 1] : high_state);
                    beta[i] =
                        fmadd(-CDF97::beta<T>, (i ? gamma[i - 1] : gamma_state) + gamma[i], i ? delta[i - 1] : delta_state);
                    const simdvec<T> even = i ? beta[i - 1] : beta_state;
                    const simdvec<T> odd =
                        fmadd(-CDF97::alpha<T>, even + beta[i], i ? gamma[i - 1] : gamma_state);
                    const int y = start_y + first - tiley + 2 * i;
                    const size_t offset = (start_z + z) * stridez + y * stridey + x;
                    if (y < level_y) store_partial(output + offset, even, nx - x);
                    if (y + 1 < level_y) store_partial(output + offset + stridey, odd, nx - x);
                }
            }
            if constexpr (!finish.value) {
                // Recreate both receiving endpoints. Reusing an already rounded
                // scale product here can perturb b-1, b and b+1 at the seam.
                const simdvec<T> left_delta =
                    fmadd(-CDF97::delta<T>, fmadd(-CDF97::scale<T>, raw_high[0], scaled_high[1]),
                          scaled_low[1]);
                const simdvec<T> right_delta =
                    fmadd(-CDF97::delta<T>, scaled_high[2] + scaled_high[3], scaled_low[3]);
                const simdvec<T> left_gamma =
                    fmadd(-CDF97::gamma<T>, left_delta + mid_delta, scaled_high[1]);
                const simdvec<T> right_gamma =
                    fmadd(-CDF97::gamma<T>, mid_delta + right_delta, scaled_high[2]);
                const simdvec<T> next_beta =
                    fmadd(-CDF97::beta<T>, left_gamma + right_gamma, mid_delta);
                store_simd(edge, scaled_high[3]);
                store_simd(edge + padded_x, right_delta);
                store_simd(edge + 2 * padded_x, right_gamma);
                store_simd(edge + 3 * padded_x, next_beta);
            }
        }
    };
    if (!first)
        advance(std::true_type{}, std::false_type{});
    else if (start_y + tiley >= level_y)
        advance(std::false_type{}, std::true_type{});
    else
        advance(std::false_type{}, std::false_type{});
}

// Synthesize Z into separate X bands, including the X halo needed by lifting_x.
template <class T, bool Sparse>
inline void idwt_z_window(const T* input, const T* low, T* scratch, const size_t* y_offsets,
                          const size_t* z_offsets, const int* edges, int nx, int start_z,
                          int band_stride, int bufferz_stride, bool prime, unsigned active_band_mask) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    const int low_count = (nx + 1) / 2;
    const int buffery_stride = 2 * band_stride;
    // The reference uses FMA at both ends of each 8-slice FP64 interval.
    // For FP32 the midpoint of a 16-slice interval is an ordinary interior point.
    const bool fma_left = std::is_same_v<T, double> || start_z % 16 == 0;
    const bool fma_right = std::is_same_v<T, double> || !fma_left;
    for (int y = prime ? 1 : 0; y < tiley; ++y) {
        const T* p = input + y_offsets[y];
        for (int x = 0; x < buffery_stride; x += simd_width) {
            const bool high_x = x >= band_stride;
            const int index = high_x ? x - band_stride : x;
            const unsigned key = 2 * (y & 1) + high_x;
            // Bits 0 and 4 select the low and high Z bands for this XY pair.
            const unsigned z_bands = (active_band_mask >> key) & 0x11u;
            T* q = scratch + y * buffery_stride + x;
            auto load_z = [&](int j) {
                const T* line = low && !(y & 1) && !high_x && !(j & 1) ? low + y_offsets[y] : p;
#ifdef __AVX2__
                const T* band_row = line + z_offsets[j] + (high_x ? low_count : 0);
                const int* indices = edges + (high_x ? 3 * simd_width : 0);
                if (!index) return gather_edge(band_row, indices);
                if (index - 2 + simd_width > (high_x ? nx / 2 : low_count))
                    return gather_edge(band_row, indices + (3 * simd_width - band_stride + index));
                simdvec<T> values;
                load_simd(band_row + index - 2, values);
                return values;
#else
                return line[z_offsets[j] + band(mirror(2 * index - 4 + high_x, nx), nx)];
#endif
            };
            auto save_z = [&](int j, simdvec<T> even, simdvec<T> odd) {
                store_simd(q + j * bufferz_stride, even);
                store_simd(q + (j + 1) * bufferz_stride, odd);
            };
            if (Sparse && !z_bands) {
                // Only an absent low band paired with a live high band needs zeros.
                const unsigned high = 2 * (y & 1) + 1;
                if (!high_x && ((active_band_mask >> high) & 0x11u)) {
                    for (int u = 0; u < tilez; u++)
                        std::memset(q + u * bufferz_stride, 0, sizeof(simdvec<T>));
                }
            } else if (Sparse && z_bands == 1) {
                auto load_low_z = [&](int j) { return (j & 1) ? simdvec<T>{} : load_z(j); };
                lifting<T, true>(tilez, load_low_z, save_z, fma_left, fma_right);
            } else {
                lifting<T, true>(tilez, load_z, save_z, fma_left, fma_right);
            }
        }
    }
}

// X reads the Z window in Dyadic mode, or the original subbands in 2D and Plane mode.
template <class T, bool FromZ, bool Sparse>
inline void idwt_x(const T* input, T* rows, int nx, int padded_x, int band_stride, bool prime,
                   unsigned bands, const T* low = nullptr, const size_t* y_offsets = nullptr,
                   const int* edges = nullptr) {
    const int width = FromZ ? padded_x : nx;
    for (int y = prime ? 1 : 0; y < tiley; ++y) {
        const size_t offset = FromZ ? 2 * y * band_stride : y_offsets[y];
        const T* low_x = (low && !(y & 1) ? low : input) + offset;
        const T* high_x = input + offset + band_stride;
        T* row = rows + y * padded_x;
        const unsigned x_bands = bands >> (2 * (y & 1));
        if (Sparse && !(x_bands & 3))
            std::fill_n(row, padded_x, T{});
        else if (Sparse && !(x_bands & 2))
            lifting_x<T, true, true>(low_x, row, width, nullptr, edges);
        else
            lifting_x<T, true>(low_x, row, width, high_x, edges);
    }
}

template <class T, bool FuseZ, bool Sparse>
void idwt_xy(const T* input, const uint8_t* active_blocks, int block_depth, T* output, const T* low, T* scratch,
             size_t stridey, size_t stridez, int nx, int level_y, int level_z,
             int start_y, int start_z, bool reuse_y, const int* edges) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    const int padded_x = (nx + 2 * simd_width - 1) / (2 * simd_width) * (2 * simd_width);
    size_t y_offsets[tiley + 8];
    int ymin[2] = {level_y, level_y}, ymax[2] = {};
    for (int j = 0; j < tiley + 8; ++j) {
        const int y = band(mirror(start_y + j - 4, level_y), level_y);
        y_offsets[j] = stridey * y;
        if constexpr (Sparse) {
            ymin[j & 1] = min(ymin[j & 1], y);
            ymax[j & 1] = std::max(ymax[j & 1], y);
        }
    }
    size_t z_offsets[tilez + 8];
    int zmin[2] = {start_z, start_z}, zmax[2] = {start_z, start_z};
    if constexpr (FuseZ) {
        zmin[0] = zmin[1] = level_z;
        zmax[0] = zmax[1] = 0;
        for (int j = 0; j < tilez + 8; ++j) {
            const int z = band(mirror(start_z + j - 4, level_z), level_z);
            z_offsets[j] = stridez * z;
            if constexpr (Sparse) {
                zmin[j & 1] = min(zmin[j & 1], z);
                zmax[j & 1] = std::max(zmax[j & 1], z);
            }
        }
    }

    // The lowest band may have been rewritten by a coarser level.
    unsigned active_band_mask = 1;
    const int low_count = (nx + 1) / 2;
    if constexpr (Sparse) {
        const int blocks_x = (nx + 15) / 16, blocks_y = (level_y + 15) / 16;
        for (int band_id = 1; band_id < (FuseZ ? 8 : 4); ++band_id) {
            const int high_x = band_id & 1, high_y = (band_id >> 1) & 1, high_z = band_id >> 2;
            if (has_active_block(active_blocks, block_depth, blocks_x, blocks_y,
                                 high_x ? low_count : 0, high_x ? nx - 1 : low_count - 1,
                                 ymin[high_y], ymax[high_y], zmin[high_z], zmax[high_z]))
                active_band_mask |= 1u << band_id;
        }
    }

    const int state_stride = 4 * padded_x + simd_width;
    if constexpr (FuseZ) {
        const int band_stride = padded_x / 2 + std::max(4, simd_width);
        const int nz = min(tilez, level_z - start_z);
        const int bufferz_stride = tiley * 2 * band_stride + simd_width;
        T* state = scratch + tilez * bufferz_stride;
        T* rows = state + tilez * state_stride;
        const unsigned bands = (active_band_mask | (active_band_mask >> 4)) & 15;
        for (int first = reuse_y ? tiley : 0; first <= tiley; first += tiley) {
            idwt_z_window<T, Sparse>(input, low, scratch, y_offsets + first, z_offsets, edges, nx, start_z,
                                     band_stride, bufferz_stride, first == 0, active_band_mask);
            for (int z = 0; z < nz; ++z) {
                idwt_x<T, true, Sparse>(scratch + z * bufferz_stride, rows, nx, padded_x,
                                        band_stride, first == 0, bands);
                lifting_y(rows, state, output, stridey, stridez, nx, padded_x, level_y, start_y, start_z, first, z);
            }
        }
    } else {
        const size_t z_offset = start_z * stridez;
        T* rows = scratch + state_stride;
        for (int first = reuse_y ? tiley : 0; first <= tiley; first += tiley) {
            idwt_x<T, false, Sparse>(input + z_offset, rows, nx, padded_x, low_count, first == 0,
                                     active_band_mask, low ? low + z_offset : nullptr, y_offsets + first, edges);
            lifting_y(rows, scratch, output, stridey, stridez, nx, padded_x, level_y, start_y, start_z, first, 0);
        }
    }
}

// Plane Z batches independent columns in both directions.
template <class T, bool Inverse>
void dwt_z(const T* src, T* dst, const WaltzConfig& cfg, int levels, T* transform_scratch) {
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    const size_t plane = size_t(cfg.dimx) * cfg.dimy;
    // Z columns are independent. Round the batch once so only the very last vector has a tail.
    const size_t columns = min(plane, (size_t(cfg.dimx) + simd_width - 1) / simd_width * simd_width);
    const int batches = (plane - 1) / columns + 1;
    [[maybe_unused]] const int thread_count = min(omp_get_max_threads(), batches);
    const size_t cap = ((size_t(cfg.dimz) + 1) / 2) * columns;
    const size_t thread_stride = WALTZ::align_bytes(2 * cap * sizeof(T), 64) / sizeof(T);
    int n[6] = {int(cfg.dimz)};
    for (int i = 0; i < levels; i++)
        n[i + 1] = (n[i] + 1) / 2;
#pragma omp parallel if (thread_count > 1) num_threads(thread_count)
    {
        T* buf = transform_scratch + omp_get_thread_num() * thread_stride;
#pragma omp for schedule(static)
        for (int batch = 0; batch < batches; ++batch) {
            const size_t base = batch * columns;
            const int nx = min(columns, plane - base);
            T* prior = buf;
            T* next = buf + cap;
            for (int k = 0; k < levels; k++) {
                int l = Inverse ? levels - 1 - k : k, lo = n[l + 1];
                for (int start_z = 0; start_z < n[l]; start_z += Z) {
                    const T* ip[Z + 8];
                    T* op[Z];
                    for (int j = 0; j < Z + 8; j++) {
                        int z = mirror(start_z + j - 4, n[l]);
                        if constexpr (Inverse) z = band(z, n[l]);
                        ip[j] = k == 0 || (Inverse && z >= lo)
                                    ? src + base + z * plane
                                    : prior + size_t(z) * columns;
                    }
                    int len = min(Z, n[l] - start_z);
                    for (int j = 0; j < len; j++) {
                        int z = Inverse ? start_z + j : band(start_z + j, n[l]);
                        op[j] = k == levels - 1 || (!Inverse && z >= lo)
                                    ? dst + base + z * plane
                                    : next + size_t(z) * columns;
                    }
                    int x = 0;
                    auto load_z = [&](int j) {
                        simdvec<T> values;
                        load_simd(ip[j] + x, values);
                        return values;
                    };
                    auto save_z = [&](int j, simdvec<T> a, simdvec<T> b) {
                        store_simd(op[j] + x, a);
                        store_simd(op[j + 1] + x, b);
                    };
                    if (len == Z)
                        for (; x + simd_width <= nx; x += simd_width)
                            lifting<T, Inverse>(Z, load_z, save_z);

                    // Only the last Z block or the last SIMD vector needs partial stores.
                    simdvec<T> v[Z];
                    auto save_z_tail = [&](int j, simdvec<T> a, simdvec<T> b) {
                        v[j] = a;
                        v[j + 1] = b;
                    };
                    for (; x + simd_width <= nx; x += simd_width) {
                        lifting<T, Inverse>(Z, load_z, save_z_tail);
                        for (int j = 0; j < len; j++)
                            store_simd(op[j] + x, v[j]);
                    }
                    if (x < nx) {
                        auto load_z_tail = [&](int j) {
                            simdvec<T> a{};
                            std::memcpy(&a, ip[j] + x, (nx - x) * sizeof(T));
                            return a;
                        };
                        lifting<T, Inverse>(Z, load_z_tail, save_z_tail);
                        for (int j = 0; j < len; j++)
                            store_partial(op[j] + x, v[j], nx - x);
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
    uint64_t bytes = 0;
    thread_stride = 0;

    if (WALTZ::wavelet_levels(min(c.dimx, c.dimy))) {
        // Forward and inverse share the same per-thread storage.
        constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
        constexpr int x_padding = std::max(8, 2 * simd_width);
        const int tile_depth = dyadic ? tilez : 1;
        const size_t padded_x = (c.dimx + simd_width - 1) / simd_width * simd_width;
        const size_t rows = tiley * (padded_x + 2 * std::max(4, simd_width));
        const size_t forward = rows + (dyadic ? (size_t(c.dimx) * tiley + 64 / sizeof(T)) * z_window
                                              : 4 * padded_x);
        const size_t inverse_x = (size_t(c.dimx) + 2 * simd_width - 1) / (2 * simd_width) * (2 * simd_width);
        const size_t inverse = dyadic
            ? ((tiley + 4) * inverse_x + tiley * x_padding + 2 * simd_width) * tilez + tiley * inverse_x
            : (tiley + 4) * inverse_x + simd_width;

        thread_stride = WALTZ::align_bytes(std::max(forward, inverse) * sizeof(T), 64) / sizeof(T);
        const int gridy = (c.dimy - 1) / tiley + 1;
        const int gridz = (c.dimz - 1) / tile_depth + 1;
        const int thread_count = min(max_threads, gridy * gridz);
        bytes = uint64_t(thread_count) * thread_stride * sizeof(T);
    }

    // A separate Plane Z pass works on columns, with two alternating low bands.
    if (!dyadic && WALTZ::wavelet_levels(c.dimz)) {
        constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
        const uint64_t plane = uint64_t(c.dimx) * c.dimy;
        const uint64_t width = min(plane, (uint64_t(c.dimx) + simd_width - 1) / simd_width * simd_width);
        const uint64_t thread_count = min<uint64_t>(max_threads, (plane - 1) / width + 1);
        const uint64_t z_bytes = WALTZ::align_bytes(2 * width * ((uint64_t(c.dimz) + 1) / 2) * sizeof(T), 64);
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
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    constexpr int margin = std::max(4, simd_width);
    const size_t stridey = c.dimx;
    const int max_threads = omp_get_max_threads();
    const int gridy = (c.dimy - 1) / tiley + 1;
    [[maybe_unused]] const int thread_count = min(max_threads, gridy);

#pragma omp parallel if (thread_count > 1) num_threads(thread_count) firstprivate(input)
    {
        T* buf = transform_scratch + omp_get_thread_num() * thread_stride;
        for (int level = 0; level < levels; ++level) {
            const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
            const int padded_x = (nx + simd_width - 1) / simd_width * simd_width;
            const int buffery_stride = padded_x + 2 * margin;
            T* y_output = buf + 4 * padded_x + margin;
            // Initialize the unused SIMD lanes once per level, outside the tile loop.
            for (int y = 0; y < tiley; ++y) {
                T* row = y_output + y * buffery_stride;
                std::fill_n(row - margin, margin, T{});
                std::fill_n(row + padded_x, margin, T{});
            }
            T* low = nullptr;
            if (level + 1 < levels) low = bands + (level % 2) * ((c.dimx + 1) / 2);
            // A fresh strip reads [-4, tiley+2]. The next strip needs only [3, tiley+2].
            bool reuse_y = false;
#pragma omp for schedule(static)
            for (int start_y = 0; start_y < ny; start_y += tiley) {
                size_t y_offsets[tiley + 7];
                for (int y = reuse_y ? 7 : 0; y < tiley + 7; ++y)
                    y_offsets[y] = stridey * mirror(start_y + y - 4, ny);
                dwt_xy<T, true>(input, data, y_output, y_offsets, buffery_stride, nx,
                                min(tiley, ny - start_y), low, stridey, start_y, ny, buf, reuse_y);
                reuse_y = true;
            }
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
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    constexpr int margin = std::max(4, simd_width);
    const size_t stridey = c.dimx;
    const size_t stridez = stridey * c.dimy;
    const int max_threads = omp_get_max_threads();
    const int max_gridy = (c.dimy - 1) / tiley + 1;
    const int max_gridz = dyadic ? (c.dimz - 1) / tilez + 1 : c.dimz;
    const int thread_count = min(max_threads, max_gridy * max_gridz);

#pragma omp parallel if (thread_count > 1) num_threads(thread_count) firstprivate(input)
    {
        T* buf = transform_scratch + omp_get_thread_num() * thread_stride;
        for (int level = 0; level < lxy; ++level) {
            const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
            const int nz = dyadic ? level_size(c.dimz, level) : c.dimz;
            const int padded_x = (nx + simd_width - 1) / simd_width * simd_width;
            const int buffery_stride = padded_x + 2 * margin;
            const size_t bufferz_stride = size_t(nx) * tiley + 64 / sizeof(T);
            T* y_output = buf + (dyadic ? z_window * bufferz_stride : 4 * padded_x) + margin;
            // Initialize the unused SIMD lanes once per level, outside the tile loop.
            for (int y = 0; y < tiley; ++y) {
                T* row = y_output + y * buffery_stride;
                std::fill_n(row - margin, margin, T{});
                std::fill_n(row + padded_x, margin, T{});
            }
            T* low = nullptr;
            if (level + 1 < lxy) low = bands + (level % 2) * ((c.dimx + 1) / 2);

            if (!dyadic) {
                // Static scheduling keeps each thread's Y tiles contiguous within a Z slice.
                int previous_z = -1;
#pragma omp for collapse(2) schedule(static)
                for (int start_z = 0; start_z < nz; ++start_z) {
                    for (int start_y = 0; start_y < ny; start_y += tiley) {
                        const bool reuse_y = start_z == previous_z;
                        size_t y_offsets[tiley + 7];
                        for (int y = reuse_y ? 7 : 0; y < tiley + 7; ++y)
                            y_offsets[y] = stridey * mirror(start_y + y - 4, ny);
                        const size_t z_offset = start_z * stridez;
                        dwt_xy<T, true>(input + z_offset, data + z_offset, y_output, y_offsets,
                                        buffery_stride, nx, min(tiley, ny - start_y),
                                        low ? low + z_offset : nullptr, stridey, start_y, ny, buf, reuse_y);
                        previous_z = start_z;
                    }
                }
            } else {
                const int gridy = (ny - 1) / tiley + 1;
                const int gridz = (nz - 1) / tilez + 1;
                // Static scheduling gives each thread consecutive tiles in Z order.
                int previous_y = -1;
                size_t y_offsets[tiley + 8];
#pragma omp for schedule(static)
                for (int tile = 0; tile < gridy * gridz; ++tile) {
                    const int start_y = tile / gridz * tiley;
                    const int start_z = tile % gridz * tilez;
                    const int rows = min(tiley, ny - start_y);
                    const bool new_window = start_y != previous_y;
                    if (new_window) {
                        previous_y = start_y;
                        for (int y = 0; y < tiley + 8; ++y)
                            y_offsets[y] = stridey * mirror(start_y + y - 4, ny);
                        // The final Z vector can extend beyond the last XY row.
                        if (simd_width > 1 && nx % (2 * simd_width))
                            for (int slot = 0; slot < z_window; ++slot)
                                std::memset(buf + slot * bufferz_stride + rows * nx, 0, sizeof(simdvec<T>));
                    }

                    for (int window_z = new_window ? 0 : z_window - tilez; window_z < z_window; ++window_z) {
                        const int input_z = mirror(start_z + window_z - 4, nz);
                        T* xy_plane = buf + ((start_z + window_z) % z_window) * bufferz_stride;
                        dwt_xy<T, false>(input + stridez * input_z, xy_plane, y_output, y_offsets,
                                         buffery_stride, nx, rows);
                    }

                    dwt_z_window(buf, data, low, bufferz_stride, stridey, stridez, nx, ny, nz, start_y, start_z);
                }
            }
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
    const int gridy = (c.dimy - 1) / tiley + 1;
    [[maybe_unused]] const int thread_count = min(max_threads, gridy);

#pragma omp parallel if (thread_count > 1) num_threads(thread_count)
    {
        T* buf = transform_scratch + omp_get_thread_num() * thread_stride;
        constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
        int edges[6 * simd_width];
        const T* low = nullptr;
        for (int level = levels - 1; level >= 0; --level) {
            const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
            inverse_x_edges<simd_width>(nx, edges);
            T* dst = output;
            if (level) dst = bands + ((level - 1) % 2) * ((c.dimx + 1) / 2);
            const auto inverse = level == 0 ? idwt_xy<T, false, true> : idwt_xy<T, false, false>;
            bool reuse_y = false;
#pragma omp for schedule(static)
            for (int start_y = 0; start_y < ny; start_y += tiley) {
                inverse(data, active_blocks, 1, dst, low, buf, stridey, stridez,
                        nx, ny, 1, start_y, 0, reuse_y, edges);
                reuse_y = true;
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
    const int tile_depth = dyadic ? tilez : 1;
    const int gridy = (c.dimy - 1) / tiley + 1;
    const int gridz = (c.dimz - 1) / tile_depth + 1;
    [[maybe_unused]] const int thread_count = min(max_threads, gridy * gridz);
    const auto sparse = dyadic ? idwt_xy<T, true, true> : idwt_xy<T, false, true>;
    const auto dense = dyadic ? idwt_xy<T, true, false> : idwt_xy<T, false, false>;

#pragma omp parallel if (thread_count > 1) num_threads(thread_count)
    {
        T* buf = transform_scratch + omp_get_thread_num() * thread_stride;
        constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
        int edges[6 * simd_width];
        const T* low = nullptr;
        for (int level = lxy - 1; level >= 0; --level) {
            const int nx = level_size(c.dimx, level), ny = level_size(c.dimy, level);
            inverse_x_edges<simd_width>(nx, edges);
            const int nz = dyadic ? level_size(c.dimz, level) : c.dimz;
            T* dst = separate_z ? scratch : output;
            if (level) dst = bands + ((level - 1) % 2) * ((c.dimx + 1) / 2);
            // Activity flags describe only the finest level.
            const auto inverse = level == 0 ? sparse : dense;
            // Static scheduling assigns consecutive Y strips to the same thread.
            int previous_z = -1;
#pragma omp for collapse(2) schedule(static)
            for (int start_z = 0; start_z < nz; start_z += tile_depth)
                for (int start_y = 0; start_y < ny; start_y += tiley) {
                    inverse(data, active_blocks, block_depth, dst, low, buf, stridey, stridez,
                            nx, ny, nz, start_y, start_z, start_z == previous_z, edges);
                    previous_z = start_z;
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
