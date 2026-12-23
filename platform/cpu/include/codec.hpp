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
#endif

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
    uint32_t brick_depth;
    uint8_t *active_bricks;  // One flag per Morton brick for the finest IDWT.
};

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

template<class T>
void dwt2d(const T* input, Buffers<T> b, const WaltzConfig& c, int levels);
template<class T>
void dwt3d(const T* input, Buffers<T> b, const WaltzConfig& c, int lx, int lz, bool dyadic);
template<class T>
uint32_t quantize_morton(Buffers<T> b, const WaltzConfig& c, T q, T inv_q);
template<class T>
void dequantize_morton(Buffers<T> b, const WaltzConfig& c, T q);

// A null destination keeps synthesis in the workspace. The caller always
// consumes the returned pointer, including for in-place scalar lifting.
template<class T>
T* direct_output(T* out, T q, int lx, int lz, const T* errors, uint32_t num_pwe);
template<class T>
T* idwt2d(Buffers<T> b, const WaltzConfig& c, int levels, T* bands, T* output = nullptr);
template<class T>
T* idwt3d(Buffers<T> b, const WaltzConfig& c, int lx, int lz, bool dyadic, T* bands, T* output = nullptr);
template<class T>
uint32_t collect_pwe(const T *input, const T *reconstructed, uint32_t n, double bound, Buffers<T> b);

// Scratch covers the whole volume or the longest scalar lifting line.
inline std::size_t workspace_elements(const WaltzConfig& cfg) {
    if (!cfg.dimx || !cfg.dimy || !cfg.dimz)
        throw std::invalid_argument("Waltz CPU: dimensions must be positive");
    const std::size_t maximum = std::numeric_limits<std::size_t>::max();
    if (std::size_t(cfg.dimx) > maximum / cfg.dimy || std::size_t(cfg.dimx) * cfg.dimy > maximum / cfg.dimz)
        throw std::overflow_error("Waltz CPU: transform shape overflow");
    const std::size_t volume = std::size_t(cfg.dimx) * cfg.dimy * cfg.dimz;
    const std::size_t longest = std::max({cfg.dimx, cfg.dimy, cfg.dimz});
    if (longest > maximum / 32) throw std::overflow_error("Waltz CPU: line scratch overflow");
    return std::max(volume, longest * 32);
}

// In-place split-band/octant layout, x fastest. Both directions use all-level lifting.
// Compile transform.cpp with -ffp-contract=off -fno-fast-math. The caller must
// use round-to-nearest and preserve subnormals for GPU bitwise compatibility.
// Inverse endpoint expressions preserve the GPU arithmetic profile.
template<class T, bool Inverse>
void scalar_transform(T* data, T* scratch, const WaltzConfig& cfg, unsigned levels_xy, unsigned levels_z,
               bool dyadic);

// WZP uses one sign bit per nonzero magnitude. The input sign bitmap
// contains ceil(n / 32) words, including a possible partial last word.
size_t wzp_max_bytes(uint32_t n);
size_t wzp_encode(const uint16_t* mag, const uint32_t* sign, uint32_t n, uint8_t* out, size_t capacity);
void wzp_decode(const uint8_t* in, size_t bytes, uint32_t n, uint16_t* mag, uint32_t* sign);

} // namespace waltz_cpu_detail
