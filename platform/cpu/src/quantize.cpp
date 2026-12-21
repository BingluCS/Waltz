#include "backend.hpp"

#include <cmath>
#include <cstdint>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace waltz_cpu_detail {
namespace {

template <class T>
bool scalar(T* data, std::uint32_t begin, std::uint32_t n, T q, T inv_q,
              std::int32_t* codes) noexcept {
    for (uint32_t i = begin; i < n; ++i)
        if (!quantize_one(data[i], q, inv_q, codes[i])) return false;
    return true;
}

#ifdef __AVX512F__
bool vector_quantize(float *data, std::uint32_t n, float q, float inv_q, std::int32_t *codes) noexcept {
    uint32_t i = 0;
    const __m512 quantum = _mm512_set1_ps(q), reciprocal = _mm512_set1_ps(inv_q);
    for (; i < (n & ~15u); i += 16) {
        const __m512 val = _mm512_loadu_ps(data + i);
        // For reciprocal step sizes these tiny inputs always round to zero.
        const __mmask16 keep = _mm512_cmpgt_epi32_mask(_mm512_castps_si512(_mm512_abs_ps(val)),
                                                 _mm512_castps_si512(_mm512_set1_ps(q * 0.125f)));
        const __m512 scaled = _mm512_maskz_mul_ps(keep, val, reciprocal);
        const __m512 mag = _mm512_abs_ps(scaled);
        if (_mm512_cmp_ps_mask(mag, _mm512_set1_ps(0x1p63f), _CMP_LT_OQ) != 65535) return false;
        const __mmask16 ok = _mm512_cmp_ps_mask(mag, _mm512_set1_ps(0x1.fffffep30f), _CMP_LE_OQ);
        __m512i sat = _mm512_set1_epi32(INT32_MAX);
        sat = _mm512_mask_mov_epi32(sat, _mm512_movepi32_mask(_mm512_castps_si512(scaled)),
                                    _mm512_set1_epi32(-INT32_MAX));
        const __m512i c = _mm512_mask_cvtps_epi32(sat, ok, scaled);
        _mm512_storeu_si512(codes + i, c);
        _mm512_storeu_ps(data + i, _mm512_mul_ps(_mm512_cvtepi32_ps(c), quantum));
    }
    return scalar(data, i, n, q, inv_q, codes);
}

bool vector_quantize(double *data, std::uint32_t n, double q, double inv_q, std::int32_t *codes) noexcept {
    uint32_t i = 0;
    for (; i < (n & ~7u); i += 8) {
        const __m512d u = _mm512_mul_pd(_mm512_loadu_pd(data + i), _mm512_set1_pd(inv_q));
        if (_mm512_cmp_pd_mask(_mm512_abs_pd(u), _mm512_set1_pd(0x1p63), _CMP_LT_OQ) != 255) return false;
        const __m256i c = _mm512_cvtpd_epi32(_mm512_min_pd(_mm512_max_pd(u, _mm512_set1_pd(-double(INT32_MAX))),
                                                  _mm512_set1_pd(double(INT32_MAX))));
        _mm256_storeu_si256((__m256i *)(codes + i), c);
        _mm512_storeu_pd(data + i, _mm512_mul_pd(_mm512_cvtepi32_pd(c), _mm512_set1_pd(q)));
    }
    return scalar(data, i, n, q, inv_q, codes);
}

#elif defined(__AVX2__)
bool vector_quantize(float* data, std::uint32_t n, float q, float inv_q, std::int32_t* codes) noexcept {
    const __m256 reciprocal = _mm256_set1_ps(inv_q), quantum = _mm256_set1_ps(q);
    const __m256 sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(INT32_MAX));
    const __m256 int64_limit = _mm256_set1_ps(0x1p63f);
    // INT32_MAX rounds to 2^31 in FP32, which cvtps_epi32 cannot represent.
    // Clip to the largest *safe representable float* before conversion, then
    // replace larger magnitudes with exact int32 saturation in integer lanes.
    const __m256 safe_int32 = _mm256_set1_ps(0x1.fffffep30f); // 2147483520
    const __m256i saturation = _mm256_set1_epi32(INT32_MAX);
    const std::uint32_t end = n & ~std::uint32_t(7);
    std::uint32_t i = 0;
    for (; i < end; i += 8) {
        const __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(data + i), reciprocal);
        const __m256 magnitude = _mm256_and_ps(scaled, sign_clear);
        if (_mm256_movemask_ps(_mm256_cmp_ps(magnitude, int64_limit, _CMP_LT_OQ)) != 255) return false;
        const __m256 large = _mm256_cmp_ps(magnitude, safe_int32, _CMP_GT_OQ);
        const __m256 clipped = _mm256_min_ps(magnitude, safe_int32);
        // MXCSR nearest-even matches llrint of the already native-rounded
        // product. All converted lanes are <=2147483520, so none overflow.
        __m256i mag = _mm256_cvtps_epi32(clipped);
        mag = _mm256_blendv_epi8(mag, saturation, _mm256_castps_si256(large));
        const __m256i negative = _mm256_srai_epi32(_mm256_castps_si256(scaled), 31);
        const __m256i code = _mm256_sub_epi32(_mm256_xor_si256(mag, negative), negative);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(codes + i), code);
        // Integer zero converts to +0 even when the source was -0 or rounded
        // from a negative half tie. q is positive, so the multiply retains +0.
        _mm256_storeu_ps(data + i, _mm256_mul_ps(_mm256_cvtepi32_ps(code), quantum));
    }
    return scalar(data, i, n, q, inv_q, codes);
}

bool vector_quantize(double* data, std::uint32_t n, double q, double inv_q, std::int32_t* codes) noexcept {
    const __m256d reciprocal = _mm256_set1_pd(inv_q), quantum = _mm256_set1_pd(q);
    const __m256d sign_clear = _mm256_castsi256_pd(_mm256_set1_epi64x(INT64_MAX));
    const __m256d int64_limit = _mm256_set1_pd(0x1p63);
    const __m256d low = _mm256_set1_pd(-double(INT32_MAX));
    const __m256d high = _mm256_set1_pd(double(INT32_MAX));
    const std::uint32_t end = n & ~std::uint32_t(3);
    std::uint32_t i = 0;
    for (; i < end; i += 4) {
        const __m256d scaled = _mm256_mul_pd(_mm256_loadu_pd(data + i), reciprocal);
        const __m256d magnitude = _mm256_and_pd(scaled, sign_clear);
        if (_mm256_movemask_pd(_mm256_cmp_pd(magnitude, int64_limit, _CMP_LT_OQ)) != 15) return false;
        // +/-INT32_MAX are exactly representable as doubles. Clipping before
        // nearest-even conversion is equivalent to rounding then saturating,
        // and excludes both positive int32 overflow and the unwanted INT_MIN.
        const __m256d clipped = _mm256_max_pd(low, _mm256_min_pd(scaled, high));
        const __m128i code = _mm256_cvtpd_epi32(clipped);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(codes + i), code);
        _mm256_storeu_pd(data + i, _mm256_mul_pd(_mm256_cvtepi32_pd(code), quantum));
    }
    return scalar(data, i, n, q, inv_q, codes);
}
#endif
} // namespace

template<class T>
bool quantize(T* data, uint32_t n, T q, T inv_q, int32_t* codes) noexcept {
    if (!n) return true;
    if (!data || !codes || !(q > 0) || !std::isfinite(q) ||
        inv_q < 0 || !std::isfinite(inv_q) || !environment_ok())
        return false;
#ifdef __AVX2__
    return vector_quantize(data, n, q, inv_q, codes);
#else
    return scalar(data, 0, n, q, inv_q, codes);
#endif
}

template bool quantize(float*, uint32_t, float, float, int32_t*) noexcept;
template bool quantize(double*, uint32_t, double, double, int32_t*) noexcept;

} // namespace waltz_cpu_detail
