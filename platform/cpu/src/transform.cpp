#include "codec.hpp"
#include "format/Layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace waltz_cpu_detail {

inline uint32_t level_size(uint32_t n, unsigned level) {
    return 1 + ((n - 1) >> level);
}

namespace {
using std::min;

constexpr int tiley = 8;
constexpr int tilez = 8;
constexpr int block_columns = 64;

inline int mirror(int i, int n) {
    if (unsigned(i) < unsigned(n)) return i;
    if (n <= 1) return 0;
    long long j = std::abs(static_cast<long long>(i));
    if (j >= 2LL * n - 2) j %= 2LL * n - 2;
    return int(j < n ? j : 2LL * n - 2 - j);
}

inline int band(int p, int n) {
    return (p >> 1) + ((p & 1) ? (n + 1) / 2 : 0);
}

template <class T>
inline simdvec<T> fmadd(T a, simdvec<T> x, simdvec<T> y) {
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

template <class T>
inline void load_simd(const T* p, simdvec<T>& v) {
    std::memcpy(&v, p, sizeof(v));
}

template <class T>
inline void store_simd(T* p, const simdvec<T>& v) {
    std::memcpy(p, &v, sizeof(v));
}

template <class T>
inline void store_partial(T* p, simdvec<T> v, int count) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    if (count >= simd_width) {
        store_simd(p, v);
        return;
    }
    if (count <= 0) return;
#ifdef __AVX512F__
    const unsigned mask = (1u << count) - 1;
    if constexpr (std::is_same_v<T, float>)
        _mm512_mask_storeu_ps(p, mask, v);
    else
        _mm512_mask_storeu_pd(p, mask, v);
#elif defined(__AVX2__)
    if constexpr (std::is_same_v<T, float>)
        _mm256_maskstore_ps(p, _mm256_cmpgt_epi32(
            _mm256_set1_epi32(count), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)), v);
    else
        _mm256_maskstore_pd(p, _mm256_cmpgt_epi64(
            _mm256_set1_epi64x(count), _mm256_setr_epi64x(0, 1, 2, 3)), v);
#else
    std::memcpy(p, &v, size_t(count) * sizeof(T));
#endif
}

// Streaming CDF 9/7 lifting for Y, Z and scalar X.
template <class T, bool Inverse, class Load, class Save>
__attribute__((always_inline)) inline void lifting(int n, Load in, Save out,
                                                   T* y_state = nullptr, bool reuse_y = false,
                                                   int state_stride = sizeof(simdvec<T>) / sizeof(T),
                                                   bool save_state = true) {
    if constexpr (!Inverse) {
        const int pair_count = n / 2 + 4;
        simdvec<T> even, alpha_state, beta_state, gamma_state;
        if (reuse_y) {
            load_simd(y_state, even);
            load_simd(y_state + state_stride, alpha_state);
            load_simd(y_state + 2 * state_stride, beta_state);
            load_simd(y_state + 3 * state_stride, gamma_state);
        } else {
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
        for (int j = 3; j < pair_count - 1; ++j) {
            const simdvec<T> next_even = in(2 * j + 2);
            const simdvec<T> next_alpha = fmadd(CDF97::alpha<T>, even + next_even, in(2 * j + 1));
            const simdvec<T> next_beta = fmadd(CDF97::beta<T>, alpha_state + next_alpha, even);
            const simdvec<T> next_gamma = fmadd(CDF97::gamma<T>, beta_state + next_beta, alpha_state);
            out(2 * j - 6,
                fmadd(CDF97::delta<T>, gamma_state + next_gamma, beta_state) * CDF97::scale<T>,
                next_gamma * (-CDF97::inv_scale<T>));
            even = next_even;
            alpha_state = next_alpha;
            beta_state = next_beta;
            gamma_state = next_gamma;
        }
        if (y_state && save_state) {
            store_simd(y_state, even);
            store_simd(y_state + state_stride, alpha_state);
            store_simd(y_state + 2 * state_stride, beta_state);
            store_simd(y_state + 3 * state_stride, gamma_state);
        }
    } else {
        simdvec<T> delta_state, scaled_high, gamma_state, beta_state;
        if (reuse_y) {
            load_simd(y_state, scaled_high);
            load_simd(y_state + state_stride, delta_state);
            load_simd(y_state + 2 * state_stride, gamma_state);
            load_simd(y_state + 3 * state_stride, beta_state);
        } else {
            scaled_high = in(3) * (-CDF97::scale<T>);
            const simdvec<T> left_sum = in(1) * (-CDF97::scale<T>) + scaled_high;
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
        }
#pragma GCC unroll 16
        for (int i = 0; i < n; i += 2) {
            const int j = reuse_y ? i : i + 8;
            const simdvec<T> next_high = in(j + 1) * (-CDF97::scale<T>);
            const simdvec<T> next_delta = fmadd(-CDF97::delta<T>, scaled_high + next_high, in(j) * CDF97::inv_scale<T>);
            const simdvec<T> next_gamma = fmadd(-CDF97::gamma<T>, delta_state + next_delta, scaled_high);
            const simdvec<T> next_beta = fmadd(-CDF97::beta<T>, gamma_state + next_gamma, delta_state);
            out(i, beta_state, fmadd(-CDF97::alpha<T>, beta_state + next_beta, gamma_state));
            delta_state = next_delta;
            scaled_high = next_high;
            gamma_state = next_gamma;
            beta_state = next_beta;
        }
        if (y_state && save_state) {
            store_simd(y_state, scaled_high);
            store_simd(y_state + state_stride, delta_state);
            store_simd(y_state + 2 * state_stride, gamma_state);
            store_simd(y_state + 3 * state_stride, beta_state);
        }
    }
}

#ifdef __AVX2__
#ifdef __AVX512F__
template <class V>
inline V shift_prev_lane(V prev_vec, V curr_vec) {
    return (V)_mm512_alignr_epi32((__m512i)curr_vec, (__m512i)prev_vec, 16 - sizeof(prev_vec[0]) / sizeof(uint32_t));
}

template <class V>
inline V concat_shifted(V prev_vec, V curr_vec) {
    return (V)_mm512_alignr_epi32((__m512i)curr_vec, (__m512i)prev_vec, sizeof(prev_vec[0]));
}
#else
template <class V>
inline V shift_prev_lane(V prev_vec, V curr_vec) {
    const __m256i low = _mm256_permute2x128_si256((__m256i)prev_vec, (__m256i)curr_vec, 0x21);
    return (V)_mm256_alignr_epi8((__m256i)curr_vec, low, 16 - sizeof(prev_vec[0]));
}

template <class V>
inline V concat_shifted(V prev_vec, V curr_vec) {
    if constexpr (std::is_same_v<V, simdvec<float>>)
        return _mm256_permute2f128_ps(prev_vec, curr_vec, 0x21);
    else
        return curr_vec;
}
#endif

template <class T>
inline void interleave_x(const simdvec<T>& even, const simdvec<T>& odd,
                         simdvec<T>& first, simdvec<T>& second) {
#ifdef __AVX512F__
    if constexpr (std::is_same_v<T, float>) {
        const __m512i first_indices = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        const __m512i second_indices = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
        first = (simdvec<T>)_mm512_permutex2var_epi32((__m512i)even, first_indices, (__m512i)odd);
        second = (simdvec<T>)_mm512_permutex2var_epi32((__m512i)even, second_indices, (__m512i)odd);
    } else {
        const __m512i first_indices = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
        const __m512i second_indices = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
        first = (simdvec<T>)_mm512_permutex2var_epi64((__m512i)even, first_indices, (__m512i)odd);
        second = (simdvec<T>)_mm512_permutex2var_epi64((__m512i)even, second_indices, (__m512i)odd);
    }
#else
    if constexpr (std::is_same_v<T, float>) {
        const simdvec<T> lo = _mm256_unpacklo_ps(even, odd);
        const simdvec<T> hi = _mm256_unpackhi_ps(even, odd);
        first = _mm256_permute2f128_ps(lo, hi, 0x20);
        second = _mm256_permute2f128_ps(lo, hi, 0x31);
    } else {
        const simdvec<T> lo = _mm256_unpacklo_pd(even, odd);
        const simdvec<T> hi = _mm256_unpackhi_pd(even, odd);
        first = _mm256_permute2f128_pd(lo, hi, 0x20);
        second = _mm256_permute2f128_pd(lo, hi, 0x31);
    }
#endif
}

template <class T>
inline simdvec<T> gather_edge(const T* base, const int* indices) {
#ifdef __AVX512F__
    if constexpr (std::is_same_v<T, float>)
        return _mm512_i32gather_ps(_mm512_loadu_si512(indices), base, sizeof(T));
    else
        return _mm512_i32gather_pd(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(indices)), base, sizeof(T));
#else
    if constexpr (std::is_same_v<T, float>)
        return _mm256_i32gather_ps(base, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(indices)), sizeof(T));
    else
        return _mm256_i32gather_pd(base, _mm_loadu_si128(reinterpret_cast<const __m128i*>(indices)), sizeof(T));
#endif
}

template <class T>
__attribute__((always_inline)) inline simdvec<T> transform_x_step(
    simdvec<T> first, simdvec<T> second, simdvec<T>& even, simdvec<T>& odd,
    simdvec<T>& alpha_state, simdvec<T>& beta_state, simdvec<T>& gamma_state) {
    simdvec<T> next_even, next_odd;
#ifdef __AVX512F__
    if constexpr (std::is_same_v<T, float>) {
        const __m512i even_indices = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i odd_indices = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        next_even = (simdvec<T>)_mm512_permutex2var_epi32((__m512i)first, even_indices, (__m512i)second);
        next_odd = (simdvec<T>)_mm512_permutex2var_epi32((__m512i)first, odd_indices, (__m512i)second);
    } else {
        const __m512i even_indices = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        const __m512i odd_indices = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        next_even = (simdvec<T>)_mm512_permutex2var_epi64((__m512i)first, even_indices, (__m512i)second);
        next_odd = (simdvec<T>)_mm512_permutex2var_epi64((__m512i)first, odd_indices, (__m512i)second);
    }
#else
    if constexpr (std::is_same_v<T, float>) {
        const simdvec<T> lo = _mm256_permute2f128_ps(first, second, 0x20);
        const simdvec<T> hi = _mm256_permute2f128_ps(first, second, 0x31);
        next_even = _mm256_shuffle_ps(lo, hi, 0x88);
        next_odd = _mm256_shuffle_ps(lo, hi, 0xdd);
    } else {
        const simdvec<T> lo = _mm256_permute2f128_pd(first, second, 0x20);
        const simdvec<T> hi = _mm256_permute2f128_pd(first, second, 0x31);
        next_even = _mm256_unpacklo_pd(lo, hi);
        next_odd = _mm256_unpackhi_pd(lo, hi);
    }
#endif

    const simdvec<T> prev_even = shift_prev_lane(even, next_even);
    const simdvec<T> next_alpha = fmadd(CDF97::alpha<T>, prev_even + next_even, shift_prev_lane(odd, next_odd));
    const simdvec<T> prev_alpha = shift_prev_lane(alpha_state, next_alpha);
    const simdvec<T> next_beta = fmadd(CDF97::beta<T>, prev_alpha + next_alpha, prev_even);
    const simdvec<T> prev_beta = shift_prev_lane(beta_state, next_beta);
    const simdvec<T> next_gamma = fmadd(CDF97::gamma<T>, prev_beta + next_beta, prev_alpha);
    const simdvec<T> next_delta = fmadd(CDF97::delta<T>, shift_prev_lane(gamma_state, next_gamma) + next_gamma, prev_beta);
    even = next_even;
    odd = next_odd;
    alpha_state = next_alpha;
    beta_state = next_beta;
    gamma_state = next_gamma;
    return next_delta;
}
#endif

template <int Width>
inline void itransform_x_edges(int nx, int* edges) {
    if constexpr (Width > 1) {
        const int last = (nx + 2 * Width - 1) / (2 * Width) * Width;
        for (int i = 0; i < 3 * Width; ++i) {
            const int pair = i < Width ? i : last - 2 * Width + i;
            edges[i] = mirror(2 * pair - 4, nx) / 2;
            edges[3 * Width + i] = mirror(2 * pair - 3, nx) / 2;
        }
    }
}

template <class T, bool Stream = false>
inline void transform_x(const T* __restrict line, T* __restrict low_x, int nx, T* high_x) {
    const int low_count = (nx + 1) / 2;
    const int high_count = nx / 2;
#ifdef __AVX2__
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    simdvec<T> even{}, odd{}, alpha_state{}, beta_state{}, gamma_state{};
    simdvec<T> first{}, second;
    if constexpr (simd_width < 8) load_simd(line - 4, first);
    load_simd(line + 4 - simd_width, second);
    transform_x_step<T>(first, second, even, odd, alpha_state, beta_state, gamma_state);
    line += 4;

    int i = 0;
    for (; i + simd_width <= high_count; i += simd_width) {
        load_simd(line + 2 * i, first);
        load_simd(line + 2 * i + simd_width, second);
        const simdvec<T> low =
            transform_x_step<T>(first, second, even, odd, alpha_state, beta_state, gamma_state) * CDF97::scale<T>;
        const simdvec<T> high = gamma_state * (-CDF97::inv_scale<T>);
        if constexpr (Stream) {
#ifdef __AVX512F__
            if constexpr (std::is_same_v<T, float>) {
                _mm512_stream_ps(low_x + i, low);
                _mm512_stream_ps(high_x + i, high);
            } else {
                _mm512_stream_pd(low_x + i, low);
                _mm512_stream_pd(high_x + i, high);
            }
#else
            if constexpr (std::is_same_v<T, float>) {
                _mm256_stream_ps(low_x + i, low);
                _mm256_stream_ps(high_x + i, high);
            } else {
                _mm256_stream_pd(low_x + i, low);
                _mm256_stream_pd(high_x + i, high);
            }
#endif
        } else {
            store_simd(low_x + i, low);
            store_simd(high_x + i, high);
        }
    }
    if (i < low_count) {
        load_simd(line + 2 * i, first);
        if (2 * i + simd_width < nx)
            load_simd(line + 2 * i + simd_width, second);
        else
            second = simdvec<T>{};
        const simdvec<T> next_delta =
            transform_x_step<T>(first, second, even, odd, alpha_state, beta_state, gamma_state);
        store_partial(low_x + i, next_delta * CDF97::scale<T>, low_count - i);
        if (i < high_count)
            store_partial(high_x + i, gamma_state * (-CDF97::inv_scale<T>), high_count - i);
    }
#else
    auto load_x = [&](int j) { return line[j - 4]; };
    auto save_x = [&](int j, T low, T high) {
        low_x[j / 2] = low;
        if (j / 2 < high_count) high_x[j / 2] = high;
    };
    lifting<T, false>(2 * low_count, load_x, save_x);
#endif
}

// Dyadic bands already include the reflected samples. Plane and 2D gather
// the edges here. All three layouts write only the real output width.
template <class T, bool OnlyLow = false>
inline void itransform_x(const T* __restrict low_x, T* __restrict dst_line, int nx,
                         const T* high_x, const int* edges) {
    const int low_count = (nx + 1) / 2;
#ifdef __AVX2__
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    const int high_count = nx / 2;
    simdvec<T> high_state{}, delta_state{}, gamma_state{}, beta_state{};
    simdvec<T> even_state{}, odd_state{};
    const int last = (low_count + simd_width - 1) / simd_width * simd_width;
    for (int i = 0; i <= last; i += simd_width) {
        simdvec<T> next_low, next_high{};
        if (edges && (i == 0 || i - 2 + simd_width > high_count)) {
            const int* indices = edges + (i == 0 ? 0 : 2 * simd_width + i - last);
            next_low = gather_edge(low_x, indices);
            if constexpr (!OnlyLow) next_high = gather_edge(high_x, indices + 3 * simd_width);
        } else {
            const int offset = edges ? i - 2 : i;
            load_simd(low_x + offset, next_low);
            if constexpr (!OnlyLow) load_simd(high_x + offset, next_high);
        }
        next_low *= CDF97::inv_scale<T>;
        next_high *= -CDF97::scale<T>;
        const simdvec<T> prev_high = shift_prev_lane(high_state, next_high);
        const simdvec<T> next_delta = fmadd(-CDF97::delta<T>, prev_high + next_high, next_low);
        const simdvec<T> prev_delta = shift_prev_lane(delta_state, next_delta);
        const simdvec<T> next_gamma = fmadd(-CDF97::gamma<T>, prev_delta + next_delta, prev_high);
        const simdvec<T> prev_gamma = shift_prev_lane(gamma_state, next_gamma);
        const simdvec<T> next_beta = fmadd(-CDF97::beta<T>, prev_gamma + next_gamma, prev_delta);
        const simdvec<T> next_even = shift_prev_lane(beta_state, next_beta);
        const simdvec<T> next_odd = fmadd(-CDF97::alpha<T>, next_even + next_beta, prev_gamma);
        if (i) {
            const simdvec<T> even = concat_shifted(even_state, next_even);
            const simdvec<T> odd = concat_shifted(odd_state, next_odd);
            simdvec<T> first, second;
            interleave_x<T>(even, odd, first, second);
            T* out_ptr = dst_line + 2 * (i - simd_width);
            if (2 * i <= nx) {
                store_simd(out_ptr, first);
                store_simd(out_ptr + simd_width, second);
            } else {
                const int remaining = nx - 2 * (i - simd_width);
                store_partial(out_ptr, first, remaining);
                if (remaining > simd_width) {
                    store_partial(out_ptr + simd_width, second, remaining - simd_width);
                }
            }
        }
        high_state = next_high;
        delta_state = next_delta;
        gamma_state = next_gamma;
        beta_state = next_beta;
        even_state = next_even;
        odd_state = next_odd;
    }
#else
    auto load_x = [&](int j) {
        const int x = edges ? std::abs(min(j - 4, 2 * (nx - 1) - (j - 4))) : j;
        if (!(j & 1)) return low_x[x >> 1];
        return OnlyLow ? T(0) : high_x[x >> 1];
    };
    auto save_x = [&](int j, T even, T odd) {
        dst_line[j] = even;
        if (j + 1 < nx) dst_line[j + 1] = odd;
    };
    lifting<T, true>(2 * low_count, load_x, save_x);
#endif
}

// Forward Y lifting across a tiley strip.
template <class T>
inline void transform_y(const T* input, const size_t* y_offsets, T* y_buffer,
                        int buffery_stride, int nx, T* y_state, bool reuse_y) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    int x = 0;
    auto load_y = [&](int y) {
        simdvec<T> values;
        load_simd(input + y_offsets[y] + x, values);
        return values;
    };
    auto save_y = [&](int y, simdvec<T> low_y, simdvec<T> high_y) {
        store_simd(y_buffer + y * buffery_stride + x, low_y);
        store_simd(y_buffer + (y + 1) * buffery_stride + x, high_y);
    };
    for (; x + simd_width <= nx; x += simd_width)
        lifting<T, false>(tiley, load_y, save_y, y_state + 4 * x, reuse_y);
#ifdef __AVX2__
    if (x < nx) {
        const int valid = nx - x;
        auto load_y_tail = [&](int y) {
            const T* ptr = input + y_offsets[y] + x;
#ifdef __AVX512F__
            if constexpr (std::is_same_v<T, float>)
                return _mm512_maskz_loadu_ps((1u << valid) - 1, ptr);
            else
                return _mm512_maskz_loadu_pd((1u << valid) - 1, ptr);
#else
            if constexpr (std::is_same_v<T, float>)
                return _mm256_maskload_ps(ptr, _mm256_cmpgt_epi32(
                    _mm256_set1_epi32(valid), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)));
            else
                return _mm256_maskload_pd(ptr, _mm256_cmpgt_epi64(
                    _mm256_set1_epi64x(valid), _mm256_setr_epi64x(0, 1, 2, 3)));
#endif
        };
        lifting<T, false>(tiley, load_y_tail, save_y, y_state + 4 * x, reuse_y);
    }
#endif
}

// Inverse Y lifting across a tiley strip. Kept out-of-line with const-ref invariants so
// GCC keeps loop invariants on idwt_xyz's stack frame instead of spilling GPRs across 8 rows.
template <class T>
__attribute__((noinline)) void itransform_y(const T* input, T* y_state, T* output,
                                            const size_t& stridey, const size_t& stridez,
                                            const int& nx, const int& padded_x, const int& ny,
                                            const int& start_y, const int& start_z, bool init_y_state, int z) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    for (int x = 0; x < nx; x += simd_width) {
        T* y_state_x = y_state + size_t(z) * (4 * padded_x + simd_width) + x;
        auto load_y = [&](int y) {
            simdvec<T> values;
            load_simd(input + y * padded_x + x, values);
            return values;
        };
        auto save_y = [&](int y, simdvec<T> even, simdvec<T> odd) {
            const int global_y = start_y + y;
            const size_t offset = size_t(start_z + z) * stridez + size_t(global_y) * stridey + x;
            if (global_y < ny) store_partial(output + offset, even, nx - x);
            if (global_y + 1 < ny) store_partial(output + offset + stridey, odd, nx - x);
        };
        if (init_y_state)
            lifting<T, true>(0, load_y, save_y, y_state_x, false, padded_x);
        else
            lifting<T, true>(tiley, load_y, save_y, y_state_x, true, padded_x, start_y + tiley < ny);
    }
}

template <class T>
inline void dwt_xy(const T* input, T* output, T* y_buffer, const size_t* y_offsets,
                   int buffery_stride, int nx, int count_y, T* low,
                   size_t stridey, int start_y, int ny, T* y_state, bool reuse_y) {
    transform_y(input, y_offsets, y_buffer, buffery_stride, nx, y_state, reuse_y);

    for (int y = 0; y < count_y; ++y) {
        T* line = y_buffer + y * buffery_stride;
        std::reverse_copy(line + 1, line + 5, line - 4);
        std::reverse_copy(line + nx - 5, line + nx - 1, line + nx);
    }

    for (int y = 0; y < count_y; ++y) {
        const T* line = y_buffer + y * buffery_stride;
        const int global_y = start_y + y;
        const size_t offset = band(global_y, ny) * stridey;
        T* low_x = (low && !(global_y & 1) ? low : output) + offset;
        T* high_x = output + offset + (nx + 1) / 2;
        transform_x(line, low_x, nx, high_x);
    }
}

// Seven Z-transformed rows prime the Y lifting state. Subsequent strips
// consume eight new rows per block and write directly into the X input.
template <class T, bool Init, bool Full>
__attribute__((noinline)) void transform_zy(
    const T* input, T* z_buffer, T* y_buffer, T* y_state,
    const size_t* input_offsets, const size_t* z_offsets, size_t bufferz_stride,
    size_t state_stride, int buffery_stride, int count_z, int count_x) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    constexpr int first_y = Init ? 0 : 7;
    const int columns = Full ? block_columns : count_x;

    for (int y = 0; y < (Init ? 7 : tiley); ++y) {
        const T* input_y = input + input_offsets[y + first_y];
        T* output_y = z_buffer + y * block_columns;
        for (int x = 0; x < columns; x += simd_width) {
            auto save_z = [&](int z, simdvec<T> low_z, simdvec<T> high_z) {
                store_simd(output_y + z * bufferz_stride + x, low_z);
                store_simd(output_y + (z + 1) * bufferz_stride + x, high_z);
            };
            auto load_z = [&](int z) {
#ifdef __AVX2__
                if (!Full && x + simd_width > columns) {
                    const int valid = columns - x;
                    const T* ptr = input_y + z_offsets[z] + x;
#ifdef __AVX512F__
                    if constexpr (std::is_same_v<T, float>)
                        return _mm512_maskz_loadu_ps((1u << valid) - 1, ptr);
                    else
                        return _mm512_maskz_loadu_pd((1u << valid) - 1, ptr);
#else
                    if constexpr (std::is_same_v<T, float>)
                        return _mm256_maskload_ps(ptr, _mm256_cmpgt_epi32(
                            _mm256_set1_epi32(valid), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)));
                    else
                        return _mm256_maskload_pd(ptr, _mm256_cmpgt_epi64(
                            _mm256_set1_epi64x(valid), _mm256_setr_epi64x(0, 1, 2, 3)));
#endif
                }
#endif
                simdvec<T> values;
                load_simd(input_y + z_offsets[z] + x, values);
                return values;
            };
            lifting<T, false>(tilez, load_z, save_z);
        }
    }

    // The masked Z load already zeroes unused lanes in the last vector.
    for (int z = 0; z < count_z; ++z) {
        const T* input_z = z_buffer + z * bufferz_stride;
        T* output_z = y_buffer + z * tiley * buffery_stride;
        for (int x = 0; x < columns; x += simd_width) {
            auto load_y = [&](int y) {
                simdvec<T> values;
                load_simd(input_z + (y - first_y) * block_columns + x, values);
                return values;
            };
            auto save_y = [&](int y, simdvec<T> low_y, simdvec<T> high_y) {
                store_simd(output_z + y * buffery_stride + x, low_y);
                store_simd(output_z + (y + 1) * buffery_stride + x, high_y);
            };
            lifting<T, false>(Init ? 0 : tiley, load_y, save_y,
                              y_state + z * state_stride + 4 * x, !Init);
        }
    }
}

inline bool has_active_block(const uint8_t* active_blocks, int block_depth, int blocks_x, int blocks_y,
                             int x0, int x1, int y0, int y1, int z0, int z1) {
    for (int z = z0 / block_depth; z <= z1 / block_depth; ++z) {
        for (int y = y0 / 16; y <= y1 / 16; ++y) {
            const uint8_t* ptr = active_blocks + (size_t(z) * blocks_y + y) * blocks_x;
#ifdef __AVX512F__
            const int first_x = x0 / 16;
            const int last_x = x1 / 16;
            const unsigned span = last_x - first_x + 1;
            if (span <= 64) {
                const __mmask64 mask = span == 64 ? ~0ull : (1ull << span) - 1;
                const auto bytes = _mm512_maskz_loadu_epi8(mask, ptr + first_x);
                if (_mm512_test_epi64_mask(bytes, bytes)) return true;
            } else {
                for (int x = first_x; x <= last_x; ++x)
                    if (ptr[x]) return true;
            }
#else
            for (int x = x0 / 16; x <= x1 / 16; ++x)
                if (ptr[x]) return true;
#endif
        }
    }
    return false;
}

template <class T, bool Sparse>
inline void itransform_z(const T* input, const T* low, T* z_buffer, const size_t* y_offsets,
                         const size_t* z_offsets, const int* edges, int nx,
                         int band_stride, int bufferz_stride, bool init_y_state,
                         unsigned active_band_mask, int active_width) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    const int low_count = (nx + 1) / 2;
    const int buffery_stride = 2 * band_stride;
    for (int y = init_y_state ? 1 : 0; y < tiley; ++y) {
        const T* y_src = input + y_offsets[y];
        for (int x = 0; x < active_width; x += simd_width) {
            const bool high_x = x >= band_stride;
            const int index = high_x ? x - band_stride : x;
            const unsigned key = 2 * (y & 1) + high_x;
            const unsigned z_bands = (active_band_mask >> key) & 0x11u;
            T* z_dst = z_buffer + y * buffery_stride + x;
            auto load_z = [&](int j) {
                const T* slice_src = (low && !(y & 1) && !high_x && !(j & 1)) ? low + y_offsets[y] : y_src;
#ifdef __AVX2__
                const T* band_src = slice_src + z_offsets[j] + (high_x ? low_count : 0);
                const int* indices = edges + (high_x ? 3 * simd_width : 0);
                if (!index) return gather_edge(band_src, indices);
                if (index - 2 + simd_width > (high_x ? nx / 2 : low_count))
                    return gather_edge(band_src, indices + (3 * simd_width - band_stride + index));
                simdvec<T> values;
                load_simd(band_src + index - 2, values);
                return values;
#else
                return slice_src[z_offsets[j] + band(mirror(2 * index - 4 + high_x, nx), nx)];
#endif
            };
            auto save_z = [&](int j, simdvec<T> even, simdvec<T> odd) {
                store_simd(z_dst + j * bufferz_stride, even);
                store_simd(z_dst + (j + 1) * bufferz_stride, odd);
            };
            if (Sparse && !z_bands) {
                for (int z = 0; z < tilez; ++z)
                    std::memset(z_dst + z * bufferz_stride, 0, sizeof(simdvec<T>));
            } else if (Sparse && z_bands == 1) {
                auto load_low_z = [&](int j) { return (j & 1) ? simdvec<T>{} : load_z(j); };
                lifting<T, true>(tilez, load_low_z, save_z);
            } else {
                lifting<T, true>(tilez, load_z, save_z);
            }
        }
    }
}

// Invert Y for one X band. The state is valid only for consecutive active
// strips in the same Z slice. Missing high-Y inputs need no memory reads.
template <class T>
__attribute__((noinline)) void itransform_y_band(const T* low_y, const T* high_y, const size_t* y_offsets,
                                                 T* y_state, T* x_buffer, int width, int padded_x,
                                                 bool reuse_y, bool save_state) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    const size_t* offsets = y_offsets + (reuse_y ? tiley : 0);
    int x = 0;
    auto load_y = [&](int y) {
        const T* input = y & 1 ? high_y : low_y;
        simdvec<T> values{};
        if (input) load_simd(input + offsets[y] + x, values);
        return values;
    };
    auto save_y = [&](int y, simdvec<T> even, simdvec<T> odd) {
        store_simd(x_buffer + y * padded_x + x, even);
        store_simd(x_buffer + (y + 1) * padded_x + x, odd);
    };
    for (; x + simd_width <= width; x += simd_width) {
        lifting<T, true>(tiley, load_y, save_y, y_state + x, reuse_y, padded_x, save_state);
    }
#ifdef __AVX2__
    if (x < width) {
        const int valid = width - x;
        auto load_y_tail = [&](int y) {
            const T* input = y & 1 ? high_y : low_y;
            if (!input) return simdvec<T>{};
            const T* src = input + offsets[y] + x;
#ifdef __AVX512F__
            if constexpr (std::is_same_v<T, float>)
                return _mm512_maskz_loadu_ps((1u << valid) - 1, src);
            else
                return _mm512_maskz_loadu_pd((1u << valid) - 1, src);
#else
            if constexpr (std::is_same_v<T, float>)
                return _mm256_maskload_ps(src, _mm256_cmpgt_epi32(
                    _mm256_set1_epi32(valid), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)));
            else
                return _mm256_maskload_pd(src, _mm256_cmpgt_epi64(
                    _mm256_set1_epi64x(valid), _mm256_setr_epi64x(0, 1, 2, 3)));
#endif
        };
        lifting<T, true>(tiley, load_y_tail, save_y, y_state + x, reuse_y, padded_x, save_state);
    }
#endif
}

template <class T, bool Sparse>
void idwt_xy(const T* data, const uint8_t* active_blocks, int block_depth, T* output, const T* low, T* thread_scratch,
             size_t stridey, size_t stridez, int nx, int ny, int nz,
             int start_y, int start_z, bool reuse_y, const int* edges, bool* reuse_high_x,
             T* local, const T* reference, double bound, uint32_t* indices, uint32_t* counts) {
    (void)nz;
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    const int padded_x = (nx + 2 * simd_width - 1) / (2 * simd_width) * (2 * simd_width);
    size_t y_offsets[tiley + 8];
    int ymin[2] = {ny, ny};
    int ymax[2] = {};
    for (int j = 0; j < tiley + 8; ++j) {
        const int y = band(mirror(start_y + j - 4, ny), ny);
        y_offsets[j] = stridey * y;
        if constexpr (Sparse) {
            ymin[j & 1] = min(ymin[j & 1], y);
            ymax[j & 1] = std::max(ymax[j & 1], y);
        }
    }

    unsigned active_band_mask = 1;
    const int low_count = (nx + 1) / 2;
    if constexpr (Sparse) {
        const int blocks_x = (nx + 15) / 16;
        const int blocks_y = (ny + 15) / 16;
        for (int band_id = 1; band_id < 4; ++band_id) {
            const int high_x = band_id & 1;
            const int high_y = (band_id >> 1) & 1;
            if (has_active_block(active_blocks, block_depth, blocks_x, blocks_y,
                                 high_x ? low_count : 0, high_x ? nx - 1 : low_count - 1,
                                 ymin[high_y], ymax[high_y], start_z, start_z))
                active_band_mask |= 1u << band_id;
        }
    }

    const size_t z_offset = size_t(start_z) * stridez;
    const T* input = data + z_offset;
    const int band_stride = padded_x / 2;
    T* y_state = thread_scratch;
    T* x_buffer = y_state + 4 * padded_x + simd_width;
    const bool save_state = start_y + tiley < ny;
    const bool only_low_x = Sparse && !(active_band_mask & 10u);

    itransform_y_band(low ? low + z_offset : input, !Sparse || (active_band_mask & 4u) ? input : nullptr,
                      y_offsets, y_state, x_buffer, low_count, padded_x, reuse_y, save_state);
    if (!only_low_x) {
        const T* high_x = input + low_count;
        itransform_y_band(!Sparse || (active_band_mask & 2u) ? high_x : nullptr,
                          !Sparse || (active_band_mask & 8u) ? high_x : nullptr, y_offsets,
                          y_state + band_stride, x_buffer + band_stride, nx / 2, padded_x,
                          reuse_y && (!Sparse || *reuse_high_x), save_state);
    }
    if constexpr (Sparse) *reuse_high_x = !only_low_x;

    for (int y = 0; y < tiley && start_y + y < ny; ++y) {
        const T* low_x = x_buffer + y * padded_x;
        T* dst_line = reference ? local + y * stridey : output + z_offset + (start_y + y) * stridey;
        if (only_low_x) {
            itransform_x<T, true>(low_x, dst_line, nx, nullptr, edges);
        } else {
            itransform_x<T, false>(low_x, dst_line, nx, low_x + band_stride, edges);
        }
    }
    if (reference) {
        const size_t offset = z_offset + start_y * stridey;
        const uint32_t length = min(tiley, ny - start_y) * nx;
        counts[1 + size_t(start_z) * ((ny + tiley - 1) / tiley) + start_y / tiley] =
            collect_segment(reference + offset, local, length, bound, indices + offset, output + offset);
    }
}

template <class T, bool Sparse>
void idwt_xyz(const T* data, const uint8_t* active_blocks, int block_depth, T* output, const T* low, T* thread_scratch,
              size_t stridey, size_t stridez, int nx, int ny, int nz,
              int start_y, int start_z, bool reuse_y, const int* edges, bool* reuse_high_x,
             T* local, const T* reference, double bound, uint32_t* indices, uint32_t* counts) {
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    const int padded_x = (nx + 2 * simd_width - 1) / (2 * simd_width) * (2 * simd_width);
    size_t y_offsets[tiley + 8];
    int ymin[2] = {ny, ny};
    int ymax[2] = {};
    for (int j = 0; j < tiley + 8; ++j) {
        const int y = band(mirror(start_y + j - 4, ny), ny);
        y_offsets[j] = stridey * y;
        if constexpr (Sparse) {
            ymin[j & 1] = min(ymin[j & 1], y);
            ymax[j & 1] = std::max(ymax[j & 1], y);
        }
    }

    size_t z_offsets[tilez + 8];
    int zmin[2] = {nz, nz};
    int zmax[2] = {};
    for (int j = 0; j < tilez + 8; ++j) {
        const int z = band(mirror(start_z + j - 4, nz), nz);
        z_offsets[j] = stridez * z;
        if constexpr (Sparse) {
            zmin[j & 1] = min(zmin[j & 1], z);
            zmax[j & 1] = std::max(zmax[j & 1], z);
        }
    }

    unsigned active_band_mask = 1;
    const int low_count = (nx + 1) / 2;
    if constexpr (Sparse) {
        const int blocks_x = (nx + 15) / 16;
        const int blocks_y = (ny + 15) / 16;
        for (int band_id = 1; band_id < 8; ++band_id) {
            const int high_x = band_id & 1;
            const int high_y = (band_id >> 1) & 1;
            const int high_z = band_id >> 2;
            if (has_active_block(active_blocks, block_depth, blocks_x, blocks_y,
                                 high_x ? low_count : 0, high_x ? nx - 1 : low_count - 1,
                                 ymin[high_y], ymax[high_y], zmin[high_z], zmax[high_z]))
                active_band_mask |= 1u << band_id;
        }
    }

    // Keep both padded X bands through Z and Y. Only the active columns
    // need lifting, but the state and scratch strides stay fixed.
    const int band_stride = padded_x / 2 + std::max(4, simd_width);
    const int count_z = min(tilez, nz - start_z);
    const int buffery_stride = 2 * band_stride;
    const int bufferz_stride = tiley * buffery_stride + simd_width;
    T* y_state = thread_scratch + tilez * bufferz_stride;
    T* x_buffer = y_state + tilez * (4 * buffery_stride + simd_width);
    const unsigned active_xy_bands = (active_band_mask | (active_band_mask >> 4)) & 15u;
    const bool only_low_x = Sparse && !(active_xy_bands & 10u);
    const int active_width = only_low_x ? band_stride : buffery_stride;

    // Bits 1 and 3 cover high X for both Y bands. Restart Y on reactivation.
    if constexpr (Sparse) {
        reuse_y = reuse_y && (only_low_x || *reuse_high_x);
        *reuse_high_x = !only_low_x;
    }

    for (int first = reuse_y ? tiley : 0; first <= tiley; first += tiley) {
        const bool init_y_state = first == 0;
        itransform_z<T, Sparse>(data, low, thread_scratch, y_offsets + first, z_offsets, edges, nx,
                                band_stride, bufferz_stride, init_y_state, active_band_mask, active_width);
        for (int z = 0; z < count_z; ++z) {
            // Each slice reuses x_buffer. Only the Y state persists across tiles.
            itransform_y(thread_scratch + z * bufferz_stride, y_state, x_buffer, size_t(buffery_stride),
                         size_t(0), active_width, buffery_stride, ny - start_y, 0, 0, init_y_state, z);
            if (!init_y_state) {
                for (int y = 0; y < tiley && start_y + y < ny; ++y) {
                    const T* low_x = x_buffer + y * buffery_stride;
                    T* dst_line = reference ? local + y * stridey : output + (start_z + z) * stridez + (start_y + y) * stridey;
                    if (only_low_x) {
                        itransform_x<T, true>(low_x, dst_line, nx, nullptr, nullptr);
                    } else {
                        itransform_x<T, false>(low_x, dst_line, nx, low_x + band_stride, nullptr);
                    }
                }
                if (reference) {
                    const size_t offset = (start_z + z) * stridez + start_y * stridey;
                    const uint32_t length = min(tiley, ny - start_y) * nx;
                    counts[1 + size_t(start_z + z) * ((ny + tiley - 1) / tiley) + start_y / tiley] =
                        collect_segment(reference + offset, local, length, bound, indices + offset, output + offset);
                }
            }
        }
    }
}

template <class T, bool Inverse>
void multilevel_z(const T* input, T* output, const WaltzConfig& config, int lz, T* transform_scratch,
                  const T* reference = nullptr, double bound = 0, uint32_t* indices = nullptr, uint32_t* counts = nullptr) {
    constexpr int step_z = std::is_same_v<T, float> ? 16 : 8;
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    const size_t stridez = size_t(config.dimx) * config.dimy;
    const size_t batch_width = min(stridez, (size_t(config.dimx) + simd_width - 1) / simd_width * simd_width);
    const int num_batches = int((stridez - 1) / batch_width + 1);
    [[maybe_unused]] const int thread_count = min(omp_get_max_threads(), num_batches);
    const size_t low_cap = ((size_t(config.dimz) + 1) / 2) * batch_width;
    const size_t thread_stride = WALTZ::align_bytes((2 * low_cap + step_z * batch_width) * sizeof(T), 64) / sizeof(T);

    if (reference) counts[0] = batch_width;
    int axis_sizes[6] = {int(config.dimz)};
    for (int i = 0; i < lz; ++i)
        axis_sizes[i + 1] = (axis_sizes[i] + 1) / 2;

#pragma omp parallel if (thread_count > 1) num_threads(thread_count)
    {
        T* thread_scratch = transform_scratch + omp_get_thread_num() * thread_stride;
#pragma omp for schedule(static)
        for (int batch = 0; batch < num_batches; ++batch) {
            const size_t base = size_t(batch) * batch_width;
            const int width = int(min(batch_width, stridez - base));
            T* prior = thread_scratch;
            T* next = thread_scratch + low_cap;

            for (int step = 0; step < lz; ++step) {
                const int level = Inverse ? lz - 1 - step : step;
                const int nz = axis_sizes[level];
                const int low_z = axis_sizes[level + 1];

                for (int start_z = 0; start_z < nz; start_z += step_z) {
                    const T* in_slices[step_z + 8];
                    T* out_slices[step_z];
                    for (int j = 0; j < step_z + 8; ++j) {
                        int z = mirror(start_z + j - 4, nz);
                        if constexpr (Inverse) z = band(z, nz);
                        in_slices[j] = (step == 0 || (Inverse && z >= low_z))
                                           ? input + base + size_t(z) * stridez
                                           : prior + size_t(z) * batch_width;
                    }
                    const int count_z = min(step_z, nz - start_z);
                    for (int j = 0; j < count_z; ++j) {
                        const int z = Inverse ? start_z + j : band(start_z + j, nz);
                        out_slices[j] = (step == lz - 1 || (!Inverse && z >= low_z))
                                            ? output + base + size_t(z) * stridez
                                            : next + size_t(z) * batch_width;
                    }

                    const bool emit = reference && step + 1 == lz;
                    if (emit) {
                        for (int j = 0; j < count_z; ++j)
                            out_slices[j] = thread_scratch + 2 * low_cap + j * batch_width;
                    }
                    int x = 0;
                    auto load_z = [&](int j) {
                        simdvec<T> values;
                        load_simd(in_slices[j] + x, values);
                        return values;
                    };
                    auto save_z = [&](int j, simdvec<T> first, simdvec<T> second) {
                        store_simd(out_slices[j] + x, first);
                        store_simd(out_slices[j + 1] + x, second);
                    };
                    if (count_z == step_z) {
                        for (; x + simd_width <= width; x += simd_width)
                            lifting<T, Inverse>(step_z, load_z, save_z);
                    }

                    simdvec<T> tail_values[step_z];
                    auto save_z_tail = [&](int j, simdvec<T> first, simdvec<T> second) {
                        tail_values[j] = first;
                        tail_values[j + 1] = second;
                    };
                    for (; x + simd_width <= width; x += simd_width) {
                        lifting<T, Inverse>(step_z, load_z, save_z_tail);
                        for (int j = 0; j < count_z; ++j)
                            store_simd(out_slices[j] + x, tail_values[j]);
                    }
                    if (x < width) {
                        auto load_z_tail = [&](int j) {
                            simdvec<T> partial{};
                            std::memcpy(&partial, in_slices[j] + x, size_t(width - x) * sizeof(T));
                            return partial;
                        };
                        lifting<T, Inverse>(step_z, load_z_tail, save_z_tail);
                        for (int j = 0; j < count_z; ++j)
                            store_partial(out_slices[j] + x, tail_values[j], width - x);
                    }
                    if (emit) {
                        for (int j = 0; j < count_z; ++j) {
                            const size_t offset = base + size_t(start_z + j) * stridez;
                            counts[1 + size_t(start_z + j) * num_batches + batch] =
                                collect_segment(reference + offset, out_slices[j], width, bound,
                                                indices + offset, output + offset);
                        }
                    }
                }
                std::swap(prior, next);
            }
        }
    }
}

template <class T>
inline void dwt_z(const T* input, T* output, const WaltzConfig& config, int lz, T* transform_scratch) {
    multilevel_z<T, false>(input, output, config, lz, transform_scratch);
}

template <class T>
inline void idwt_z(const T* input, T* output, const WaltzConfig& config, int lz, T* transform_scratch) {
    multilevel_z<T, true>(input, output, config, lz, transform_scratch);
}

} // namespace

template <class T>
uint64_t transform_work_bytes(const WaltzConfig& config, bool dyadic, size_t& thread_stride) {
    const int max_threads = omp_get_max_threads();
    uint64_t bytes = 0;
    thread_stride = 0;

    if (WALTZ::wavelet_levels(min(config.dimx, config.dimy))) {
        constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
        constexpr int x_padding = std::max(8, 2 * simd_width);
        const int tile_depth = dyadic ? tilez : 1;
        const size_t padded_x = (config.dimx + simd_width - 1) / simd_width * simd_width;
        const size_t y_strip = tiley * (padded_x + 2 * std::max(4, simd_width));
        const size_t z_strip = tiley * block_columns + 64 / sizeof(T);
        const size_t y_state_size = 4 * padded_x + 64 / sizeof(T);
        const size_t forward = dyadic ? tilez * (z_strip + y_state_size + y_strip) : y_strip + 4 * padded_x;
        const size_t inverse_x = (size_t(config.dimx) + 2 * simd_width - 1) / (2 * simd_width) * (2 * simd_width)
                               + (dyadic ? x_padding : 0);
        const size_t inverse = dyadic
            ? ((tiley + 4) * inverse_x + 2 * simd_width) * tilez + tiley * inverse_x
            : (tiley + 4) * inverse_x + simd_width;

        thread_stride = WALTZ::align_bytes((std::max(forward, inverse) + tiley * padded_x) * sizeof(T), 64) / sizeof(T);
        const int gridy = (config.dimy - 1) / tiley + 1;
        const int gridz = (config.dimz - 1) / tile_depth + 1;
        const int thread_count = min(max_threads, gridy * gridz);
        bytes = uint64_t(thread_count) * thread_stride * sizeof(T);
    }

    if (!dyadic && WALTZ::wavelet_levels(config.dimz)) {
        constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
        const uint64_t stridez = uint64_t(config.dimx) * config.dimy;
        const uint64_t batch_width = min(stridez, (uint64_t(config.dimx) + simd_width - 1) / simd_width * simd_width);
        const uint64_t thread_count = min<uint64_t>(max_threads, (stridez - 1) / batch_width + 1);
        const uint64_t z_bytes = WALTZ::align_bytes(batch_width * (2 * ((uint64_t(config.dimz) + 1) / 2) + (std::is_same_v<T, float> ? 16 : 8)) * sizeof(T), 64);
        bytes = std::max(bytes, thread_count * z_bytes);
    }
    return bytes;
}

template <class T>
void dwt2d(const T* input, T* data, T* bands, const WaltzConfig& config, int lxy,
           T* transform_scratch, size_t thread_stride) {
    if (!lxy) {
        std::memcpy(data, input, config.num * sizeof(T));
        return;
    }
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    constexpr int margin = std::max(4, simd_width);
    const size_t stridey = config.dimx;
    const int gridy = (config.dimy - 1) / tiley + 1;
    [[maybe_unused]] const int thread_count = min(omp_get_max_threads(), gridy);

#pragma omp parallel if (thread_count > 1) num_threads(thread_count) firstprivate(input)
    {
        T* y_state = transform_scratch + omp_get_thread_num() * thread_stride;
        for (int level = 0; level < lxy; ++level) {
            const int nx = level_size(config.dimx, level);
            const int ny = level_size(config.dimy, level);
            const int padded_x = (nx + simd_width - 1) / simd_width * simd_width;
            const int buffery_stride = padded_x + 2 * margin;
            T* y_buffer = y_state + 4 * padded_x + margin;
            for (int y = 0; y < tiley; ++y) {
                T* line = y_buffer + y * buffery_stride;
                std::fill_n(line - margin, margin, T{});
                std::fill_n(line + padded_x, margin, T{});
            }
            T* low = level + 1 < lxy ? bands + (level % 2) * ((config.dimx + 1) / 2) : nullptr;
            bool reuse_y = false;
#pragma omp for schedule(static)
            for (int start_y = 0; start_y < ny; start_y += tiley) {
                size_t y_offsets[tiley + 7];
                for (int y = reuse_y ? 7 : 0; y < tiley + 7; ++y)
                    y_offsets[y] = stridey * mirror(start_y + y - 4, ny);
                dwt_xy(input, data, y_buffer, y_offsets, buffery_stride, nx,
                       min(tiley, ny - start_y), low, stridey, start_y, ny, y_state, reuse_y);
                reuse_y = true;
            }
            input = low;
        }
    }
}

template <class T>
void dwt3d(const T* input, T* data, T* scratch, T* bands, const WaltzConfig& config,
           int lxy, int lz, bool dyadic, T* transform_scratch, size_t thread_stride) {
    if (!dyadic && lz) {
        T* z_output = lxy ? scratch : data;
        dwt_z(input, z_output, config, lz, transform_scratch);
        input = z_output;
    }
    if (!lxy) {
        if (!lz) std::memcpy(data, input, config.num * sizeof(T));
        return;
    }
    constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
    constexpr int margin = std::max(4, simd_width);
    const size_t stridey = config.dimx;
    const size_t stridez = stridey * config.dimy;
    const int max_gridy = (config.dimy - 1) / tiley + 1;
    const int max_gridz = dyadic ? (config.dimz - 1) / tilez + 1 : int(config.dimz);
    [[maybe_unused]] const int thread_count = min(omp_get_max_threads(), max_gridy * max_gridz);

#pragma omp parallel if (thread_count > 1) num_threads(thread_count) firstprivate(input)
    {
        T* thread_scratch = transform_scratch + omp_get_thread_num() * thread_stride;
        for (int level = 0; level < lxy; ++level) {
            const int nx = level_size(config.dimx, level);
            const int ny = level_size(config.dimy, level);
            const int nz = dyadic ? level_size(config.dimz, level) : int(config.dimz);
            const int padded_x = (nx + simd_width - 1) / simd_width * simd_width;
            const int buffery_stride = padded_x + 2 * margin;
            const size_t bufferz_stride = tiley * block_columns + 64 / sizeof(T);
            const size_t state_stride = 4 * padded_x + 64 / sizeof(T);
            T* y_buffer = thread_scratch + (dyadic ? tilez * (bufferz_stride + state_stride) : 4 * padded_x) + margin;
            for (int y = 0; y < (dyadic ? tilez * tiley : tiley); ++y) {
                T* line = y_buffer + y * buffery_stride;
                std::fill_n(line - margin, margin, T{});
                std::fill_n(line + padded_x, margin, T{});
            }
            T* low = level + 1 < lxy ? bands + (level % 2) * ((config.dimx + 1) / 2) : nullptr;

            if (!dyadic) {
                T* y_state = thread_scratch;
                int previous_z = -1;
#pragma omp for collapse(2) schedule(static)
                for (int start_z = 0; start_z < nz; ++start_z) {
                    for (int start_y = 0; start_y < ny; start_y += tiley) {
                        const bool reuse_y = start_z == previous_z;
                        size_t y_offsets[tiley + 7];
                        for (int y = reuse_y ? 7 : 0; y < tiley + 7; ++y)
                            y_offsets[y] = stridey * mirror(start_y + y - 4, ny);
                        const size_t z_offset = size_t(start_z) * stridez;
                        dwt_xy(input + z_offset, data + z_offset, y_buffer, y_offsets,
                               buffery_stride, nx, min(tiley, ny - start_y),
                               low ? low + z_offset : nullptr, stridey, start_y, ny, y_state, reuse_y);
                        previous_z = start_z;
                    }
                }
            } else {
                size_t z_offsets[tilez + 7];
                T* y_state = thread_scratch + tilez * bufferz_stride;
                int previous_z = -1;
#pragma omp for collapse(2) schedule(static) nowait
                for (int start_z = 0; start_z < nz; start_z += tilez) {
                    for (int start_y = 0; start_y < ny; start_y += tiley) {
                        const bool reuse_y = start_z == previous_z;
                        if (!reuse_y) {
                            for (int z = 0; z < tilez + 7; ++z)
                                z_offsets[z] = stridez * mirror(start_z + z - 4, nz);
                        }
                        const int count_z = min(tilez, nz - start_z);
                        const int count_y = min(tiley, ny - start_y);
                        size_t input_offsets[tiley + 7];
                        for (int y = reuse_y ? 7 : 0; y < tiley + 7; ++y)
                            input_offsets[y] = stridey * mirror(start_y + y - 4, ny);

                        if (!reuse_y) {
                            for (int start_x = 0; start_x < nx; start_x += block_columns) {
                                const int count_x = min(block_columns, nx - start_x);
                                transform_zy<T, true, false>(
                                    input + start_x, thread_scratch, y_buffer, y_state + 4 * start_x,
                                    input_offsets, z_offsets, bufferz_stride, state_stride,
                                    buffery_stride, count_z, count_x);
                            }
                        }
                        int start_x = 0;
                        for (; start_x + block_columns <= nx; start_x += block_columns) {
                            transform_zy<T, false, true>(
                                input + start_x, thread_scratch, y_buffer + start_x, y_state + 4 * start_x,
                                input_offsets, z_offsets, bufferz_stride, state_stride,
                                buffery_stride, count_z, block_columns);
                        }
                        if (start_x < nx) {
                            transform_zy<T, false, false>(
                                input + start_x, thread_scratch, y_buffer + start_x, y_state + 4 * start_x,
                                input_offsets, z_offsets, bufferz_stride, state_stride,
                                buffery_stride, count_z, nx - start_x);
                        }

                        // Only X needs the complete line, including reflected endpoints.
                        for (int z = 0; z < count_z; ++z) {
                            const int global_z = start_z + z;
                            const size_t z_offset = band(global_z, nz) * stridez;
                            T* next_low = low && !(global_z & 1) ? low + z_offset : nullptr;
                            for (int y = 0; y < count_y; ++y) {
                                T* line = y_buffer + (z * tiley + y) * buffery_stride;
                                std::reverse_copy(line + 1, line + 5, line - 4);
                                std::reverse_copy(line + nx - 5, line + nx - 1, line + nx);
                                const int global_y = start_y + y;
                                const size_t offset = band(global_y, ny) * stridey;
                                T* low_x = (next_low && !(global_y & 1) ? next_low : data + z_offset) + offset;
                                T* high_x = data + z_offset + offset + (nx + 1) / 2;
#ifdef __AVX2__
                                if (nx % (2 * simd_width) == 0 &&
                                    ((uintptr_t(low_x) | uintptr_t(high_x)) % sizeof(simdvec<T>) == 0))
                                    transform_x<T, true>(line, low_x, nx, high_x);
                                else
#endif
                                    transform_x(line, low_x, nx, high_x);
                            }
                        }
                        previous_z = start_z;
                    }
                }
#ifdef __AVX2__
                // Finish non-temporal stores before the next level can consume the low band.
                _mm_sfence();
#endif
#pragma omp barrier
            }
            input = low;
        }
    }
}

template <class T>
T* idwt2d(T* data, T* scratch, T* bands, const uint8_t* active_blocks, const WaltzConfig& config, int lxy,
          T* transform_scratch, size_t thread_stride, T* output,
          const T* reference, double bound, uint32_t* indices, uint32_t* counts) {
    if (!output) output = scratch;
    if (!lxy) {
        std::memcpy(output, data, config.num * sizeof(T));
        return output;
    }
    const size_t stridey = config.dimx;
    if (reference) counts[0] = tiley * stridey;
    const size_t stridez = stridey * config.dimy;
    const int gridy = (config.dimy - 1) / tiley + 1;
    [[maybe_unused]] const int thread_count = min(omp_get_max_threads(), gridy);

#pragma omp parallel if (thread_count > 1) num_threads(thread_count)
    {
        T* thread_scratch = transform_scratch + omp_get_thread_num() * thread_stride;
        constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
        int edges[6 * simd_width];
        const T* low = nullptr;
        for (int level = lxy - 1; level >= 0; --level) {
            const int nx = level_size(config.dimx, level);
            const int ny = level_size(config.dimy, level);
            itransform_x_edges<simd_width>(nx, edges);
            T* level_output = level ? bands + ((level - 1) % 2) * ((config.dimx + 1) / 2) : output;
            const auto inverse = level == 0 ? idwt_xy<T, true> : idwt_xy<T, false>;
            bool reuse_y = false;
            bool reuse_high_x = false;
#pragma omp for schedule(static)
            for (int start_y = 0; start_y < ny; start_y += tiley) {
                inverse(data, active_blocks, 1, level_output, low, thread_scratch, stridey, stridez,
                        nx, ny, 1, start_y, 0, reuse_y, edges, &reuse_high_x,
                        thread_scratch + thread_stride - tiley * stridey, level ? nullptr : reference, bound, indices, counts);
                reuse_y = true;
            }
            low = level_output;
        }
    }
    return output;
}

template <class T>
T* idwt3d(T* data, T* scratch, T* bands, const uint8_t* active_blocks, int block_depth,
          const WaltzConfig& config, int lxy, int lz, bool dyadic,
          T* transform_scratch, size_t thread_stride, T* output,
          const T* reference, double bound, uint32_t* indices, uint32_t* counts) {
    const bool separate_z = !dyadic && lz;
    if (!output) output = (separate_z && lxy) ? data : scratch;
    if (!lxy) {
        if (lz) idwt_z(data, output, config, lz, transform_scratch);
        else std::memcpy(output, data, config.num * sizeof(T));
        return output;
    }
    const size_t stridey = config.dimx;
    if (reference) counts[0] = tiley * stridey;
    const size_t stridez = stridey * config.dimy;
    const int tile_depth = dyadic ? tilez : 1;
    const int gridy = (config.dimy - 1) / tiley + 1;
    const int gridz = (config.dimz - 1) / tile_depth + 1;
    [[maybe_unused]] const int thread_count = min(omp_get_max_threads(), gridy * gridz);
    const auto sparse = dyadic ? idwt_xyz<T, true> : idwt_xy<T, true>;
    const auto dense = dyadic ? idwt_xyz<T, false> : idwt_xy<T, false>;

#pragma omp parallel if (thread_count > 1) num_threads(thread_count)
    {
        T* thread_scratch = transform_scratch + omp_get_thread_num() * thread_stride;
        constexpr int simd_width = sizeof(simdvec<T>) / sizeof(T);
        int edges[6 * simd_width];
        const T* low = nullptr;
        for (int level = lxy - 1; level >= 0; --level) {
            const int nx = level_size(config.dimx, level);
            const int ny = level_size(config.dimy, level);
            const int nz = dyadic ? level_size(config.dimz, level) : int(config.dimz);
            itransform_x_edges<simd_width>(nx, edges);
            T* level_output = level ? bands + ((level - 1) % 2) * ((config.dimx + 1) / 2)
                           : (separate_z ? scratch : output);
            const auto inverse = level == 0 ? sparse : dense;
            bool reuse_high_x = false;
            int previous_z = -1;
#pragma omp for collapse(2) schedule(static)
            for (int start_z = 0; start_z < nz; start_z += tile_depth) {
                for (int start_y = 0; start_y < ny; start_y += tiley) {
                    inverse(data, active_blocks, block_depth, level_output, low, thread_scratch, stridey, stridez,
                            nx, ny, nz, start_y, start_z, start_z == previous_z, edges, &reuse_high_x,
                            thread_scratch + thread_stride - tiley * stridey,
                            (level || separate_z) ? nullptr : reference, bound, indices, counts);
                    previous_z = start_z;
                }
            }
            low = level_output;
        }
    }
    if (separate_z)
        multilevel_z<T, true>(scratch, output, config, lz, transform_scratch, reference, bound, indices, counts);
    return output;
}

template uint64_t transform_work_bytes<float>(const WaltzConfig&, bool, size_t&);
template void dwt2d(const float*, float*, float*, const WaltzConfig&, int, float*, size_t);
template void dwt3d(const float*, float*, float*, float*, const WaltzConfig&, int, int, bool, float*, size_t);
template float* idwt2d(float*, float*, float*, const uint8_t*, const WaltzConfig&, int, float*, size_t, float*, const float*, double, uint32_t*, uint32_t*);
template float* idwt3d(float*, float*, float*, const uint8_t*, int, const WaltzConfig&, int, int, bool, float*, size_t, float*, const float*, double, uint32_t*, uint32_t*);

template uint64_t transform_work_bytes<double>(const WaltzConfig&, bool, size_t&);
template void dwt2d(const double*, double*, double*, const WaltzConfig&, int, double*, size_t);
template void dwt3d(const double*, double*, double*, double*, const WaltzConfig&, int, int, bool, double*, size_t);
template double* idwt2d(double*, double*, double*, const uint8_t*, const WaltzConfig&, int, double*, size_t, double*, const double*, double, uint32_t*, uint32_t*);
template double* idwt3d(double*, double*, double*, const uint8_t*, int, const WaltzConfig&, int, int, bool, double*, size_t, double*, const double*, double, uint32_t*, uint32_t*);

} // namespace waltz_cpu_detail
