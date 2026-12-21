#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cfenv>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif
#include "types.h"
#include "transform.hpp"

#ifdef _OPENMP
#include <omp.h>
#else
constexpr int omp_get_max_threads() {
    return 1;
}
constexpr int omp_get_thread_num() {
    return 0;
}
#endif

namespace waltz_cpu_detail {

// SIMD kernels reject incompatible settings without changing them.
inline bool environment_ok() noexcept {
    if (std::fegetround() != FE_TONEAREST) return false;
#if defined(__SSE__)
    if (_mm_getcsr() & ((3U << 13) | (1U << 15) | (1U << 6))) return false;
#endif
    return true;
}

template <class T> struct Buffers {
    T *data, *scratch, *errors;
    uint16_t *mag;
    uint32_t *sign, *qidx, *qval, *pidx;
    uint8_t *seen;
    const uint16_t *rank;
};
inline bool within_bound(double a, double b, double bound) {
    // Compare the exact native difference to the double bound, independently
    // of whether the host long double has 64, 80, or 128 bits. TwoDiff's tail
    // matters only when the rounded high part equals the bound.
    double high = a - b, magnitude = std::fabs(high);
    if (!std::isfinite(high) || magnitude > bound) return false;
    if (magnitude < bound) return true;
    double bv = a - high, av = high + bv, br = bv - b, ar = a - av, low = ar + br;
    return !((high > 0 && low > 0) || (high < 0 && low < 0));
}

// Scalar Morton traversal and incomplete SIMD vectors use identical rounding.
template<class T>
inline bool quantize_one(T& value, T q, T inv, int32_t& code) noexcept {
    const T scaled = value * inv;
    // Exclude NaN, infinity and LLONG_MIN before the signed conversion.
    if (!(std::fabs(scaled) < T(0x1p63))) return false;
    constexpr long long limit = INT32_MAX;
    code = int32_t(std::clamp(std::llrint(scaled), -limit, limit));
    value = T(code) * q;
    return true;
}

template<class T>
bool quantize(T* data, uint32_t n, T q, T inv, int32_t* codes) noexcept;

// Decode one brick. A false return leaves the output untouched for the scalar fallback.
// sign_base is a coefficient index. Row and plane strides count output elements.
bool morton_decode(const uint16_t* rank, const uint16_t* mag, const uint32_t* sign,
                   size_t sign_base, float* output, size_t row_stride, size_t plane_stride,
                   uint32_t nx, uint32_t ny, uint32_t nz, float q);
bool morton_decode(const uint16_t* rank, const uint16_t* mag, const uint32_t* sign,
                   size_t sign_base, double* output, size_t row_stride, size_t plane_stride,
                   uint32_t nx, uint32_t ny, uint32_t nz, double q);

// Reserve n entries for each repair array. Discard partial results on failure.
template<class T>
bool collect_repairs(const T* original, const T* reconstructed, uint32_t n, double bound,
                     uint32_t* indices, T* errors, uint32_t* count) noexcept;
template<class T> bool all_finite(const T* values, uint32_t n) noexcept;

#ifdef __AVX2__
namespace simd {
template <class T>
void forward(Buffers<T>, const WaltzConfig&, uint32_t, int, int, bool, const T *, T, T,
             double, uint32_t &, uint32_t &);
template <class T> void restore(Buffers<T>, const WaltzConfig&, uint32_t, T);
template <class T> void inverse(Buffers<T>, const WaltzConfig&, int, int, bool, T *);
template <class T> size_t extrema(const T *, size_t, T &, T &);
template <class T> bool all_equal(const T *input, size_t n, T value);
}
#endif

} // namespace waltz_cpu_detail
