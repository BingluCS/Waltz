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
template <class T>
using simdvec = std::enable_if_t<std::is_same_v<T, float> || std::is_same_v<T, double>,
                                 std::conditional_t<std::is_same_v<T, float>, __m512, __m512d>>;
#elif defined(__AVX2__)
template <class T>
using simdvec = std::enable_if_t<std::is_same_v<T, float> || std::is_same_v<T, double>,
                                 std::conditional_t<std::is_same_v<T, float>, __m256, __m256d>>;
#else
template <class T>
using simdvec = T;
#endif

inline bool environment_ok() noexcept {
    if (std::fegetround() != FE_TONEAREST) return false;
#if defined(__SSE__)
    if (_mm_getcsr() & ((3U << 13) | (1U << 15) | (1U << 6))) return false;
#endif
    return true;
}

template <class T>
bool quantize(T* data, uint32_t n, T q, T inv_q, int32_t* codes) noexcept;

bool morton_decode(const uint16_t* rank, const uint16_t* mag, const uint32_t* signs,
                   size_t sign_base, float* output, size_t stridey, size_t stridez,
                   uint32_t nx, uint32_t ny, uint32_t nz, float q);
bool morton_decode(const uint16_t* rank, const uint16_t* mag, const uint32_t* signs,
                   size_t sign_base, double* output, size_t stridey, size_t stridez,
                   uint32_t nx, uint32_t ny, uint32_t nz, double q);

template <class T>
bool collect_repairs(const T* input, const T* reconstructed, uint32_t n, double bound,
                     uint32_t* pwe_index, T* pwe_error, uint32_t* count) noexcept;
template <class T>
bool all_finite(const T* values, uint32_t n) noexcept;

template <class T>
uint64_t transform_work_bytes(const WaltzConfig& config, bool dyadic, size_t& thread_stride);

template <class T>
void dwt2d(const T* input, T* data, T* bands, const WaltzConfig& config, int lxy,
           T* transform_scratch, size_t thread_stride);
template <class T>
void dwt3d(const T* input, T* data, T* scratch, T* bands, const WaltzConfig& config,
           int lxy, int lz, bool dyadic, T* transform_scratch, size_t thread_stride);

template <class T>
uint32_t quantize_morton(T* data, T* scratch, const WaltzConfig& config, uint32_t block_depth, T q, T inv_q,
                         const uint16_t* rank, uint16_t* mag, uint32_t* signs, uint32_t* quant_index,
                         uint32_t* quant_value, uint32_t* strip_counts, uint8_t* active_blocks,
                         uint8_t* wire = nullptr, size_t* wire_bytes = nullptr);
template <class T>
void dequantize_morton(T* data, const WaltzConfig& config, uint32_t block_depth, T q, const uint16_t* rank,
                       const uint16_t* mag, const uint32_t* signs, uint8_t* active_blocks);

uint32_t encode_morton_group(const uint16_t*, const uint32_t*, uint32_t, uint8_t*);
size_t decode_morton_groups(const uint8_t*, size_t, uint32_t, uint16_t*, uint32_t*, uint32_t, uint32_t, uint32_t);
template <class T>
void decode_morton_stream(T*, const WaltzConfig&, uint32_t, T, const uint16_t*, uint16_t*, uint32_t*,
                          uint8_t*, const uint8_t*, size_t);

template <class T>
T* idwt2d(T* data, T* scratch, T* bands, const uint8_t* active_blocks, const WaltzConfig& config, int lxy,
          T* transform_scratch, size_t thread_stride, T* output = nullptr,
          const T* reference = nullptr, double bound = 0, uint32_t* indices = nullptr, uint32_t* counts = nullptr);
template <class T>
T* idwt3d(T* data, T* scratch, T* bands, const uint8_t* active_blocks, int block_depth,
          const WaltzConfig& config, int lxy, int lz, bool dyadic,
          T* transform_scratch, size_t thread_stride, T* output = nullptr,
          const T* reference = nullptr, double bound = 0, uint32_t* indices = nullptr, uint32_t* counts = nullptr);

template <class T>
uint32_t collect_segment(const T* input, const T* values, uint32_t n, double bound,
                         uint32_t* indices, T* errors) noexcept;

template <class T>
uint32_t collect_pwe(const T* input, const T* reconstructed, uint32_t n, double bound,
                     uint32_t* pwe_index, T* pwe_error, uint8_t* outlier_flags);

size_t wzp_max_bytes(uint32_t n);
uint64_t wzp_work_bytes(uint32_t n);
size_t wzp_encode(const uint16_t* mag, const uint32_t* signs, uint32_t n,
                  uint8_t* wzp_data, size_t capacity, uint8_t* wzp_work);
void wzp_decode(const uint8_t* wzp_data, size_t wzp_bytes, uint32_t n, uint16_t* mag, uint32_t* signs);

} // namespace waltz_cpu_detail
