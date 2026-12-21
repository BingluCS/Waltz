#pragma once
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

enum class Isa { Scalar, Avx2, Avx512 };
Isa best_isa() noexcept;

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

// Quantize in place and retain the signed, int32-saturated codes for Morton packing.
bool quantize_f32(float* data, uint32_t n, float q, float inv, int32_t* codes) noexcept;
bool quantize_f64(double* data, uint32_t n, double q, double inv, int32_t* codes) noexcept;

// Decode one brick. A false return leaves the output untouched for the scalar fallback.
// sign_base is a coefficient index. Row and plane strides count output elements.
bool morton_decode_f32(const uint16_t* rank, const uint16_t* mag, const uint32_t* sign,
                       size_t sign_base, float* output, size_t row_stride, size_t plane_stride,
                       uint32_t nx, uint32_t ny, uint32_t nz, float q, bool avx2 = true);
bool morton_decode_f64(const uint16_t* rank, const uint16_t* mag, const uint32_t* sign,
                       size_t sign_base, double* output, size_t row_stride, size_t plane_stride,
                       uint32_t nx, uint32_t ny, uint32_t nz, double q, bool avx2 = true);

// Reserve n entries for each repair array. Discard partial results on failure.
bool repairs_f32(const float* original, const float* reconstructed, uint32_t n,
                 double bound, uint32_t* indices, float* errors, uint32_t* count) noexcept;
bool repairs_f64(const double* original, const double* reconstructed, uint32_t n,
                 double bound, uint32_t* indices, double* errors, uint32_t* count) noexcept;
bool finite_f32(const float* values, uint32_t n) noexcept;
bool finite_f64(const double* values, uint32_t n) noexcept;

template <class T> struct Backend {
    using Shape = waltz_cpu::Shape;
    void (*forward)(Buffers<T>, Shape, uint32_t, int, int, bool, const T *, T, T,
                    double, uint32_t &, uint32_t &);
    void (*restore)(Buffers<T>, Shape, uint32_t, T);
    void (*inverse)(Buffers<T>, Shape, int, int, bool, T *);
    size_t (*extrema)(const T *, size_t, T &, T &);
};
namespace avx2 {
template <class T> Backend<T> kernels();
}
namespace avx512 {
template <class T> Backend<T> kernels();
}
template <class T> static Backend<T> select_backend(waltz_cpu_backend request) {
    if (request == WALTZ_CPU_SCALAR) return {};
    if (request != WALTZ_CPU_AUTO && request != WALTZ_CPU_AVX2)
        throw std::invalid_argument("Invalid CPU backend");
#if WALTZ_X86
    const Isa isa = best_isa();
#if WALTZ_HAS_WIDE
    if (request == WALTZ_CPU_AUTO && isa == Isa::Avx512) return avx512::kernels<T>();
#endif
    if (isa != Isa::Scalar) return avx2::kernels<T>();
#endif
    if (request == WALTZ_CPU_AVX2) throw std::runtime_error("AVX2/FMA and BMI2 unavailable");
    return {};
}
}
