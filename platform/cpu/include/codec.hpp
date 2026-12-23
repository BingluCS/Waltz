#pragma once
#include "Config.h"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#ifdef __AVX2__
#include <immintrin.h>
#elif defined(__SSE__)
#include <xmmintrin.h>
#endif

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

#if defined(__AVX512F__)
template<class T>
using SimdVec = std::enable_if_t<std::is_same_v<T, float> || std::is_same_v<T, double>,
                                std::conditional_t<std::is_same_v<T, float>, __m512, __m512d>>;
#elif defined(__AVX2__)
template<class T>
using SimdVec = std::enable_if_t<std::is_same_v<T, float> || std::is_same_v<T, double>,
                                std::conditional_t<std::is_same_v<T, float>, __m256, __m256d>>;
#else
template<class T> using SimdVec = T;
#endif

// SIMD kernels reject incompatible settings without changing them.
inline bool environment_ok() noexcept {
    if (std::fegetround() != FE_TONEAREST) return false;
#if defined(__SSE__)
    if (_mm_getcsr() & ((3U << 13) | (1U << 15) | (1U << 6))) return false;
#endif
    return true;
}

template<class T>
bool quantize(T* data, uint32_t n, T q, T inv_q, int32_t* codes) noexcept;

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

// All CPU builds expose the same operations to the codec.
template<class T> double value_range(const T *input, size_t n);
template<class T> bool all_equal(const T *input, size_t n, T value);

// The allocation is in bytes, the distance between worker slices is in T elements.
template<class T>
uint64_t transform_work_bytes(const WaltzConfig& c, bool dyadic, size_t& stride);
template<class T>
void dwt2d(const T* input, T* data, T* bands, const WaltzConfig& c, int levels, T* work, size_t stride);
template<class T>
void dwt3d(const T* input, T* data, T* scratch, T* bands, const WaltzConfig& c, int lx, int lz, bool dyadic,
           T* work, size_t stride);
template<class T>
uint32_t quantize_morton(T* data, T* scratch, const WaltzConfig& c, uint32_t bz, T q, T inv_q,
                         const uint16_t* rank, uint16_t* mag, uint32_t* signs, uint32_t* qidx,
                         uint32_t* qval, uint32_t* counts, uint8_t* live);
template<class T>
void dequantize_morton(T* data, const WaltzConfig& c, uint32_t bz, T q, const uint16_t* rank,
                       const uint16_t* mag, const uint32_t* signs, uint8_t* live);

// A null destination keeps synthesis in the workspace.
template<class T>
T* idwt2d(T* data, T* scratch, T* bands, const uint8_t* active, const WaltzConfig& c, int levels,
          T* work, size_t stride, T* output = nullptr);
template<class T>
T* idwt3d(T* data, T* scratch, T* bands, const uint8_t* active, int brick_depth,
          const WaltzConfig& c, int lx, int lz, bool dyadic, T* work, size_t stride, T* output = nullptr);
template<class T>
uint32_t collect_pwe(const T* input, const T* reconstructed, uint32_t n, double bound,
                     uint32_t* pidx, T* errors, uint8_t* seen);

// WZP uses one sign bit per nonzero magnitude. The input sign bitmap
// contains ceil(n / 32) words, including a possible partial last word.
size_t wzp_max_bytes(uint32_t n);
uint64_t wzp_work_bytes(uint32_t n);
size_t wzp_encode(const uint16_t* mag, const uint32_t* sign, uint32_t n, uint8_t* out, size_t capacity,
                  uint8_t* work);
void wzp_decode(const uint8_t* in, size_t bytes, uint32_t n, uint16_t* mag, uint32_t* sign);

} // namespace waltz_cpu_detail
