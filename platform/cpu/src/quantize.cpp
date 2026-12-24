#include "codec.hpp"
#include <type_traits>

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace waltz_cpu_detail {

// Input range for REL and the constant-field shortcut.
template<class T>
bool all_equal(const T *input, size_t n, T value) {
    size_t i = 0;
#ifdef __AVX2__
    constexpr size_t lanes = sizeof(simdvec<T>) / sizeof(T);
    for (; i + lanes <= n; i += lanes) {
        simdvec<T> x;
        std::memcpy(&x, input + i, sizeof(x));
#ifdef __AVX512F__
        if constexpr (std::is_same_v<T, float>) {
            if (_mm512_cmp_ps_mask(x, _mm512_set1_ps(value), _CMP_NEQ_UQ)) return false;
        } else {
            if (_mm512_cmp_pd_mask(x, _mm512_set1_pd(value), _CMP_NEQ_UQ)) return false;
        }
#else
        if (_mm256_movemask_epi8(reinterpret_cast<__m256i>(x != value))) return false;
#endif
    }
#endif
    for (; i < n; ++i)
        if (input[i] != value) return false;
    return true;
}

template<class T>
double value_range(const T* input, size_t n) {
    if (!input || uintptr_t(input) % alignof(T) || !n || n > SIZE_MAX / sizeof(T))
        throw std::invalid_argument("Expected a nonempty CPU array");
    T lo = input[0], hi = input[0];
    size_t i = 0;
#ifdef __AVX2__
    constexpr size_t lanes = sizeof(simdvec<T>) / sizeof(T);
    if (n >= lanes) {
        simdvec<T> low;
        std::memcpy(&low, input, sizeof(low));
        simdvec<T> high = low;
        auto nan = low != low;
        for (i = lanes; i + lanes <= n; i += lanes) {
            simdvec<T> x;
            std::memcpy(&x, input + i, sizeof(x));
            nan |= x != x; // A later minimum or maximum can hide a NaN.
            low = low < x ? low : x;
            high = high > x ? high : x;
        }
        for (size_t lane = 0; lane < lanes; ++lane) {
            if (nan[lane]) throw std::invalid_argument("Non-finite input");
            lo = std::min(lo, low[lane]);
            hi = std::max(hi, high[lane]);
        }
    }
#endif
    for (; i < n; ++i) {
        const T x = input[i];
        if (!std::isfinite(x)) throw std::invalid_argument("Non-finite input");
        lo = std::min(lo, x);
        hi = std::max(hi, x);
    }
    if (!std::isfinite(lo) || !std::isfinite(hi)) throw std::invalid_argument("Non-finite input");
    const double range = double(hi) - double(lo);
    if (!std::isfinite(range)) throw std::range_error("Field range exceeds double");
    return range == 0 ? 0.0 : range;
}

namespace {

// Scalar Morton traversal and incomplete SIMD vectors use identical rounding.
template<class T>
inline bool quantize_one(T& value, T q, T inv_q, int32_t& code) noexcept {
    const T scaled = value * inv_q;
    // Exclude NaN, infinity and LLONG_MIN before the signed conversion.
    if (!(std::fabs(scaled) < T(0x1p63))) return false;
    constexpr long long limit = INT32_MAX;
    code = int32_t(std::clamp(std::llrint(scaled), -limit, limit));
    value = T(code) * q;
    return true;
}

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

// Decode complete AVX2 lanes and finish clipped rows without overreading.
#if defined(__AVX2__) || defined(WALTZ_CPU_BUILD_TESTS)
namespace {

bool valid(const std::uint16_t* rank, const std::uint16_t* mag,
           const std::uint32_t* sign, std::size_t sign_base, const void* output,
           std::size_t row_stride, std::size_t plane_stride,
           std::uint32_t nx, std::uint32_t ny, std::uint32_t nz,
           std::uint32_t width) {
    if (rank == nullptr || mag == nullptr || sign == nullptr || output == nullptr ||
        nx < width || nx > 16 || ny == 0 || ny > 16 || nz == 0 || nz > 32 || row_stride < nx)
        return false;
    const std::size_t maximum = std::numeric_limits<std::size_t>::max();
    if (row_stride > maximum / ny || plane_stride < row_stride * ny ||
        plane_stride > maximum / nz || sign_base > maximum - std::size_t(nx) * ny * nz)
        return false;
    return true;
}

template<class T>
void tail(const std::uint16_t* rank, const std::uint16_t* mag,
          const std::uint32_t* sign, std::size_t sign_base, T* output,
          std::uint32_t first, std::uint32_t nx, T q) {
    for (std::uint32_t x = first; x != nx; ++x) {
        const std::size_t index = sign_base + rank[x];
        const T value = T(mag[rank[x]]) * q;
        output[x] = ((sign[index >> 5u] >> (index & 31u)) & 1u) ? -value : value;
    }
}

#ifdef __AVX2__
void decode_f32(const std::uint16_t* rank, const std::uint16_t* mag,
                const std::uint32_t* sign, std::size_t sign_base,
                float* output, std::size_t row_stride, std::size_t plane_stride,
                std::uint32_t nx, std::uint32_t ny, std::uint32_t nz, float q) {
    const __m256 scale = _mm256_set1_ps(q);
    const __m256i last = _mm256_set1_epi32(static_cast<int>(nx * ny * nz - 1u));
    const __m256i safe_last = _mm256_sub_epi32(last, _mm256_set1_epi32(1));
    const __m256i low16 = _mm256_set1_epi32(0xffff);
    const __m256i bit_base = _mm256_set1_epi32(static_cast<int>(sign_base & 31u));
    const __m256i low5 = _mm256_set1_epi32(31);
    const __m256i high16 = _mm256_set1_epi32(16);
    const std::uint32_t* const signs = sign + (sign_base >> 5u);
    for (std::uint32_t z = 0; z != nz; ++z) {
        for (std::uint32_t y = 0; y != ny; ++y) {
            const std::uint16_t* const row = rank + (z * ny + y) * nx;
            float* const destination = output + std::size_t(z) * plane_stride + std::size_t(y) * row_stride;
            std::uint32_t x = 0;
            for (; x + 8u <= nx; x += 8u) {
                const __m256i indices = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + x)));
                // AVX2 has no u16 gather. Clamp the final element to the
                // preceding u16, load that safe pair, then select its high
                // half. Every 32-bit load stays inside the exact mag span.
                const __m256i safe = _mm256_min_epu32(indices, safe_last);
                __m256i values = _mm256_i32gather_epi32(reinterpret_cast<const int*>(mag), safe, 2);
                const __m256i shift = _mm256_and_si256(_mm256_cmpeq_epi32(indices, last), high16);
                values = _mm256_and_si256(_mm256_srlv_epi32(values, shift), low16);
                const __m256i positions = _mm256_add_epi32(indices, bit_base);
                const __m256i words = _mm256_i32gather_epi32(reinterpret_cast<const int*>(signs),
                                                            _mm256_srli_epi32(positions, 5), 4);
                const __m256i bits = _mm256_srlv_epi32(words, _mm256_and_si256(positions, low5));
                const __m256i negative = _mm256_slli_epi32(bits, 31);
                const __m256 value = _mm256_mul_ps(_mm256_cvtepi32_ps(values), scale);
                _mm256_storeu_ps(destination + x, _mm256_xor_ps(value, _mm256_castsi256_ps(negative)));
            }
            tail(row, mag, sign, sign_base, destination, x, nx, q);
        }
    }
}

void decode_f64(const std::uint16_t* rank, const std::uint16_t* mag,
                const std::uint32_t* sign, std::size_t sign_base,
                double* output, std::size_t row_stride, std::size_t plane_stride,
                std::uint32_t nx, std::uint32_t ny, std::uint32_t nz, double q) {
    const __m256d scale = _mm256_set1_pd(q);
    const __m128i last = _mm_set1_epi32(static_cast<int>(nx * ny * nz - 1u));
    const __m128i safe_last = _mm_sub_epi32(last, _mm_set1_epi32(1));
    const __m128i low16 = _mm_set1_epi32(0xffff);
    const __m128i bit_base = _mm_set1_epi32(static_cast<int>(sign_base & 31u));
    const __m128i low5 = _mm_set1_epi32(31);
    const __m128i high16 = _mm_set1_epi32(16);
    const __m128i one = _mm_set1_epi32(1);
    const std::uint32_t* const signs = sign + (sign_base >> 5u);
    for (std::uint32_t z = 0; z != nz; ++z) {
        for (std::uint32_t y = 0; y != ny; ++y) {
            const std::uint16_t* const row = rank + (z * ny + y) * nx;
            double* const destination = output + std::size_t(z) * plane_stride + std::size_t(y) * row_stride;
            std::uint32_t x = 0;
            for (; x + 4u <= nx; x += 4u) {
                const __m128i indices = _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + x)));
                const __m128i safe = _mm_min_epu32(indices, safe_last);
                __m128i values = _mm_i32gather_epi32(reinterpret_cast<const int*>(mag), safe, 2);
                const __m128i shift = _mm_and_si128(_mm_cmpeq_epi32(indices, last), high16);
                values = _mm_and_si128(_mm_srlv_epi32(values, shift), low16);
                const __m128i positions = _mm_add_epi32(indices, bit_base);
                const __m128i words = _mm_i32gather_epi32(reinterpret_cast<const int*>(signs),
                                                        _mm_srli_epi32(positions, 5), 4);
                const __m128i bits = _mm_and_si128(_mm_srlv_epi32(words, _mm_and_si128(positions, low5)), one);
                const __m256i negative = _mm256_slli_epi64(_mm256_cvtepi32_epi64(bits), 63);
                const __m256d value = _mm256_mul_pd(_mm256_cvtepi32_pd(values), scale);
                _mm256_storeu_pd(destination + x, _mm256_xor_pd(value, _mm256_castsi256_pd(negative)));
            }
            tail(row, mag, sign, sign_base, destination, x, nx, q);
        }
    }
}
#endif

} // namespace

bool morton_decode(const std::uint16_t* rank, const std::uint16_t* mag,
                   const std::uint32_t* sign, std::size_t sign_base, float* output,
                   std::size_t row_stride, std::size_t plane_stride,
                   std::uint32_t nx, std::uint32_t ny, std::uint32_t nz, float q) {
    if (!valid(rank, mag, sign, sign_base, output, row_stride, plane_stride, nx, ny, nz, 8))
        return false;
#ifdef __AVX2__
    decode_f32(rank, mag, sign, sign_base, output, row_stride, plane_stride, nx, ny, nz, q);
    return true;
#else
    (void)q;
    return false;
#endif
}

bool morton_decode(const std::uint16_t* rank, const std::uint16_t* mag,
                   const std::uint32_t* sign, std::size_t sign_base, double* output,
                   std::size_t row_stride, std::size_t plane_stride,
                   std::uint32_t nx, std::uint32_t ny, std::uint32_t nz, double q) {
    if (!valid(rank, mag, sign, sign_base, output, row_stride, plane_stride, nx, ny, nz, 4))
        return false;
#ifdef __AVX2__
    decode_f64(rank, mag, sign, sign_base, output, row_stride, plane_stride, nx, ny, nz, q);
    return true;
#else
    (void)q;
    return false;
#endif
}
#endif

#ifdef __AVX2__
using U = uint32_t;
using H = uint16_t;

// Workers own whole rows of Morton blocks. A clipped block can share its
// first or last sign word with a neighbor. Only those words need an OR.
template<class T>
uint32_t quantize_morton(T* data, T* scratch, const WaltzConfig& cfg, uint32_t block_depth, T q, T inv_q,
                         const uint16_t* rank, uint16_t* mag, uint32_t* signs, uint32_t* qidx,
                         uint32_t* qval, uint32_t* counts, uint8_t* active_blocks) {
    const U n = U(cfg.num);
    size_t plane = size_t(cfg.dimx) * cfg.dimy;
    const U blocks_x = (cfg.dimx + 15) / 16;
    const U blocks_y = (cfg.dimy + 15) / 16;
    const U blocks_z = (cfg.dimz + block_depth - 1) / block_depth;

    int bad = 0;
    auto codes = reinterpret_cast<int32_t *>(scratch);
    // Each block row owns a disjoint range of qidx and qval. PWE starts later.
    const U rows = blocks_y * blocks_z;
#pragma omp parallel reduction(| : bad)
    {
#pragma omp for schedule(static)
        for (size_t i = 0; i < (size_t(n) + 31) / 32; i += 8192)
            memset(signs + i, 0, 4 * std::min<size_t>(8192, (size_t(n) + 31) / 32 - i));
#pragma omp for schedule(static)
        for (U row = 0; row < rows; row++) {
            U y0 = row % blocks_y * 16, z0 = row / blocks_y * block_depth;
            U h = std::min(16U, cfg.dimy - y0), dep = std::min(block_depth, cfg.dimz - z0);
            const size_t start = plane * z0 + size_t(y0) * cfg.dimx * dep;
            U count = 0;
            // Quantize and write back code * q for IDWT, then pack this row in Morton order.
            for (U z = 0; z < dep; z++) {
                size_t a = plane * (z0 + z) + size_t(cfg.dimx) * y0;
                U len = cfg.dimx * h;
                bad |= !quantize(data + a, len, q, inv_q, codes + a);
            }
            if (bad) continue; // The quantizer may have stopped before filling codes.
            for (U x0 = 0; x0 < cfg.dimx; x0 += 16) {
                U dx = std::min(16U, cfg.dimx - x0), dy = std::min(16U, cfg.dimy - y0);
                U dz = std::min(block_depth, cfg.dimz - z0);
                size_t base = plane * z0 + size_t(y0) * cfg.dimx * dz + size_t(x0) * dy * dz;
                U slot = (dx != 16) + 2 * (dy != 16) + 4 * (dz != block_depth);
                U len = dx * dy * dz, shift = base & 31;
                const H *ranks = rank + 8192 * slot;
                H *dst = mag + base;
                memset(dst, 0, len * 2);
                U any = 0;
                U sign[129];
                memset(sign, 0, 4 * ((len + shift + 31) / 32));
                for (U z = 0; z < dz; z++)
                    for (U y = 0; y < dy; y++) {
                        size_t at = plane * (z + z0) + size_t(y + y0) * cfg.dimx + x0;
                        auto r = ranks + (z * dy + y) * dx;
                        int32_t *v = codes + at;
#ifdef __AVX512F__
                        if (dx == 16 && !(y & 1) && y + 1 < dy) {
                            auto a0 = _mm512_loadu_si512(v), a1 = _mm512_loadu_si512(v + cfg.dimx);
                            auto mask =
                                _mm512_test_epi32_mask(_mm512_or_si512(a0, a1), _mm512_or_si512(a0, a1));
                            if (!mask) {
                                y++;
                                continue;
                            }
                            auto m0 = _mm512_abs_epi32(a0), m1 = _mm512_abs_epi32(a1);
                            auto over =
                                _mm512_cmpgt_epi32_mask(_mm512_max_epi32(m0, m1), _mm512_set1_epi32(65535));
                            // Morton ranks of even and odd X are consecutive. Each lane
                            // writes two u16 magnitudes in one 32-bit scatter.
                            if (!over) {
                                any |= mask;
                                auto indices =
                                    _mm512_and_si512(_mm512_loadu_si512(r), _mm512_set1_epi32(65535));
                                auto values =
                                    _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(m0)),
                                                       _mm512_cvtepi32_epi16(m1), 1);
                                _mm512_mask_i32scatter_epi32(dst, _mm512_test_epi32_mask(values, values),
                                                             indices, values, 2);
                                U neg = U(_mm512_movepi32_mask(a0)) | (U(_mm512_movepi32_mask(a1)) << 16);
                                while (neg) {
                                    U b = r[__builtin_ctz(neg)] + shift;
                                    neg &= neg - 1;
                                    sign[b >> 5] |= 1u << (b & 31);
                                }
                                ++y;
                                continue;
                            }
                        }
#endif
                        U nz;
                        if (dx == 16) {
#ifdef __AVX512F__
                            nz = _mm512_test_epi32_mask(_mm512_loadu_si512(v), _mm512_loadu_si512(v));
#else
                            auto z0 = _mm256_setzero_si256();
                            auto m0 = _mm256_cmpeq_epi32(z0, _mm256_loadu_si256((__m256i *)v));
                            auto m1 = _mm256_cmpeq_epi32(z0, _mm256_loadu_si256((__m256i *)(v + 8)));
                            nz = 65535 ^ (_mm256_movemask_ps(_mm256_castsi256_ps(m0)) |
                                          (_mm256_movemask_ps(_mm256_castsi256_ps(m1)) << 8));
#endif
                        } else
                            nz = (1u << dx) - 1;
                        any |= nz;
                        while (nz) {
                            U j = __builtin_ctz(nz);
                            nz &= nz - 1;
                            int t = v[j];
                            U m = std::abs(t), a = r[j];
                            dst[a] = std::min(65535U, m);
                            sign[(a + shift) >> 5] |= U(t < 0) << ((a + shift) & 31);
                            if (m > 65535) {
                                qidx[start + count] = U(at + j);
                                qval[start + count++] = m;
                            }
                        }
                    }
                active_blocks[row * blocks_x + x0 / 16] = any != 0;
                U *sg = signs + (base >> 5);
                for (U j = 0; j < (len + shift + 31) / 32; j++) {
                    if ((shift && j == 0) || 32 * (j + 1) > len + shift)
                        __atomic_fetch_or(sg + j, sign[j], __ATOMIC_RELAXED);
                    else
                        sg[j] = sign[j];
                }
            }
            counts[row] = count;
        }
    }
    if (bad) throw std::runtime_error("coefficient out of domain");
    U num_quant_outliers = 0;
    for (U row = 0; row < rows; ++row) {
        const U count = counts[row];
        if (!count) continue;
        const U y0 = row % blocks_y * 16, z0 = row / blocks_y * block_depth;
        const size_t start = plane * z0 + size_t(y0) * cfg.dimx * std::min(block_depth, cfg.dimz - z0);
        std::memmove(qidx + num_quant_outliers, qidx + start, count * sizeof(U));
        std::memmove(qval + num_quant_outliers, qval + start, count * sizeof(U));
        num_quant_outliers += count;
    }
    return num_quant_outliers;
}

template<class T>
void dequantize_morton(T* output, const WaltzConfig& cfg, uint32_t block_depth, T q, const uint16_t* ranks,
                       const uint16_t* mag, const uint32_t* sign, uint8_t* active_blocks) {
    size_t plane = size_t(cfg.dimx) * cfg.dimy;
    const uint32_t blocks_x = (cfg.dimx + 15) / 16;
    const uint32_t blocks_y = (cfg.dimy + 15) / 16;
    const uint32_t blocks_z = (cfg.dimz + block_depth - 1) / block_depth;
    const uint32_t block_count = blocks_x * blocks_y * blocks_z;
#pragma omp parallel for schedule(static)
    for (uint32_t k = 0; k < block_count; k++) {
        uint32_t x0 = k % blocks_x * 16;
        uint32_t y0 = k / blocks_x % blocks_y * 16;
        uint32_t z0 = k / (blocks_x * blocks_y) * block_depth;
        uint32_t dy = std::min(16U, cfg.dimy - y0), dz = std::min(block_depth, cfg.dimz - z0);
        size_t base = plane * z0 + size_t(y0) * cfg.dimx * dz + size_t(x0) * dy * dz;
        const uint32_t nx = std::min(16U, cfg.dimx - x0), ny = std::min(16U, cfg.dimy - y0),
                       nz = std::min(block_depth, cfg.dimz - z0);
        const unsigned s = unsigned(nx != 16) | (unsigned(ny != 16) << 1) | (unsigned(nz != block_depth) << 2);
        const uint16_t *r = ranks + s * 8192;
        T *tile = output + size_t(z0) * plane + size_t(y0) * cfg.dimx + x0;
        active_blocks[k] = 1;
        bool done = false;
        {
#ifdef __AVX512F__
            if (nx == 16 && ny % 2 == 0) {
                __m512i acc = _mm512_setzero_si512();
                for (uint32_t j = 0; j < nx * ny * nz; j += 32)
                    acc = _mm512_or_si512(acc, _mm512_loadu_si512(mag + base + j));
                if (!_mm512_test_epi64_mask(acc, acc)) {
                    active_blocks[k] = 0;
                    for (uint32_t z = 0; z < nz; z++)
                        for (uint32_t y = 0; y < ny; y++)
                            memset(tile + plane * z + cfg.dimx * y, 0, 16 * sizeof(T));
                    continue;
                }
                // For a power-of-two X extent inside a block, every even/odd
                // X pair is adjacent in Morton order. Gather *pairs*, never
                // read past the last u16. Read bit pairs only on aligned bases.
                if (!(base & 31)) {
                    for (uint32_t z = 0; z < nz; z++)
                        for (uint32_t y = 0; y < ny; y += 2) {
                            auto rank = _mm512_and_si512(_mm512_loadu_si512(r + (z * ny + y) * 16),
                                                         _mm512_set1_epi32(65535));
                            auto val = _mm512_i32gather_epi32(rank, mag + base, 2);
                            auto word =
                                _mm512_i32gather_epi32(_mm512_srli_epi32(rank, 5), sign + base / 32, 4);
                            auto pair =
                                _mm512_srlv_epi32(word, _mm512_and_si512(rank, _mm512_set1_epi32(31)));
                            auto neg = _mm512_movepi16_mask(_mm512_or_si512(
                                _mm512_slli_epi32(_mm512_and_si512(pair, _mm512_set1_epi32(1)), 15),
                                _mm512_slli_epi32(pair, 30)));
                            for (int h = 0; h < 2; h++) {
                                auto u = _mm512_cvtepu16_epi32(h ? _mm512_extracti64x4_epi64(val, 1)
                                                                 : _mm512_castsi512_si256(val));
                                auto c = _mm512_mask_sub_epi32(u, neg >> (16 * h), _mm512_setzero_si512(), u);
                                T *p = tile + plane * z + cfg.dimx * (y + h);
                                if constexpr (std::is_same_v<T, float>)
                                    _mm512_storeu_ps(p,
                                                     _mm512_mul_ps(_mm512_cvtepi32_ps(c), _mm512_set1_ps(q)));
                                else {
                                    _mm512_storeu_pd(
                                        p, _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_castsi512_si256(c)),
                                                         _mm512_set1_pd(q)));
                                    _mm512_storeu_pd(
                                        p + 8,
                                        _mm512_mul_pd(_mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(c, 1)),
                                                      _mm512_set1_pd(q)));
                                }
                            }
                        }
                    continue;
                }
#else
            __m256i acc = _mm256_setzero_si256();
            if (nx == 16) {
                for (uint32_t j = 0; j < nx * ny * nz; j += 16)
                    acc = _mm256_or_si256(acc, _mm256_loadu_si256((__m256i *)(mag + base + j)));
                if (_mm256_testz_si256(acc, acc)) {
                    active_blocks[k] = 0;
                    for (uint32_t z = 0; z < nz; z++)
                        for (uint32_t y = 0; y < ny; y++)
                            memset(tile + plane * z + cfg.dimx * y, 0, 16 * sizeof(T));
                    continue;
                }
#endif
            }
            done = morton_decode(r, mag + base, sign, base, tile, cfg.dimx, plane, nx, ny, nz, q);
        }
        if (!done)
            for (uint32_t z = 0; z < nz; ++z)
                for (uint32_t y = 0; y < ny; ++y)
                    for (uint32_t x = 0; x < nx; ++x) {
                        const size_t packed = base + r[(z * ny + y) * nx + x];
                        T v = T(mag[packed]) * q;
                        tile[size_t(z) * plane + size_t(y) * cfg.dimx + x] =
                            (sign[packed / 32] >> (packed % 32) & 1U) ? -v : v;
                    }
    }
}
#else
template <class F>
void traverse(const uint16_t *rank, const WaltzConfig& c, uint32_t block_depth, uint8_t* active_blocks, F fn) {
    size_t base = 0, plane = size_t(c.dimx) * c.dimy;
    size_t block_index = 0;
    for (uint32_t z0 = 0; z0 < c.dimz; z0 += block_depth)
        for (uint32_t y0 = 0; y0 < c.dimy; y0 += 16)
            for (uint32_t x0 = 0; x0 < c.dimx; x0 += 16) {
                uint32_t nx = std::min(16U, c.dimx - x0), ny = std::min(16U, c.dimy - y0),
                         nz = std::min(block_depth, c.dimz - z0);
                unsigned s = unsigned(nx != 16) | (unsigned(ny != 16) << 1) | (unsigned(nz != block_depth) << 2);
                const uint16_t *r = rank + s * 8192;
                bool any = false;
                for (uint32_t z = 0; z < nz; ++z)
                    for (uint32_t y = 0; y < ny; ++y)
                        for (uint32_t x = 0; x < nx; ++x)
                            any |= fn((z0 + z) * plane + size_t(y0 + y) * c.dimx + x0 + x,
                                      base + r[(z * ny + y) * nx + x]);
                active_blocks[block_index++] = any;
                base += size_t(nx) * ny * nz;
            }
}

template<class T>
uint32_t quantize_morton(T* data, T*, const WaltzConfig& c, uint32_t block_depth, T q, T inv_q,
                         const uint16_t* rank, uint16_t* mag, uint32_t* signs, uint32_t* qidx,
                         uint32_t* qval, uint32_t*, uint8_t* active_blocks) {
    const uint32_t n = uint32_t(c.num);
    uint32_t num_quant_outliers = 0;
    std::memset(signs, 0, ((size_t(n) + 31) / 32) * 4);
    traverse(rank, c, block_depth, active_blocks, [&](size_t at, size_t packed) {
        int32_t code;
        if (!quantize_one(data[at], q, inv_q, code))
            throw std::runtime_error("coefficient exceeds quantization range");
        const uint32_t magnitude = uint32_t(std::abs(code));
        mag[packed] = uint16_t(std::min(magnitude, 65535u));
        if (code < 0) signs[packed / 32] |= 1U << (packed % 32);
        if (magnitude > 65535) {
            qidx[num_quant_outliers] = uint32_t(at);
            qval[num_quant_outliers++] = magnitude;
        }
        return magnitude != 0;
    });
    return num_quant_outliers;
}

template<class T>
void dequantize_morton(T* output, const WaltzConfig& c, uint32_t block_depth, T q, const uint16_t* ranks,
                       const uint16_t* mag, const uint32_t* sign, uint8_t* active_blocks) {
    traverse(ranks, c, block_depth, active_blocks, [&](size_t at, size_t packed) {
        const T value = T(mag[packed]) * q;
        output[at] = (sign[packed / 32] >> (packed % 32) & 1U) ? -value : value;
        return mag[packed] != 0;
    });
}
#endif

template uint32_t quantize_morton(float*, float*, const WaltzConfig&, uint32_t, float, float,
                                  const uint16_t*, uint16_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint8_t*);
template void dequantize_morton(float*, const WaltzConfig&, uint32_t, float, const uint16_t*,
                                const uint16_t*, const uint32_t*, uint8_t*);
template bool all_equal(const float*, size_t, float);
template double value_range(const float*, size_t);
template uint32_t quantize_morton(double*, double*, const WaltzConfig&, uint32_t, double, double,
                                  const uint16_t*, uint16_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint8_t*);
template void dequantize_morton(double*, const WaltzConfig&, uint32_t, double, const uint16_t*,
                                const uint16_t*, const uint32_t*, uint8_t*);
template bool all_equal(const double*, size_t, double);
template double value_range(const double*, size_t);

} // namespace waltz_cpu_detail
