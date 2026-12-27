#include "codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace waltz_cpu_detail {

template <class T>
bool all_equal(const T* input, size_t n, T value) {
    size_t i = 0;
#ifdef __AVX2__
    constexpr size_t simd_width = sizeof(simdvec<T>) / sizeof(T);
    for (; i + simd_width <= n; i += simd_width) {
        simdvec<T> vec;
        std::memcpy(&vec, input + i, sizeof(vec));
#ifdef __AVX512F__
        if constexpr (std::is_same_v<T, float>) {
            if (_mm512_cmp_ps_mask(vec, _mm512_set1_ps(value), _CMP_NEQ_UQ)) return false;
        } else {
            if (_mm512_cmp_pd_mask(vec, _mm512_set1_pd(value), _CMP_NEQ_UQ)) return false;
        }
#else
        if (_mm256_movemask_epi8(reinterpret_cast<__m256i>(vec != value))) return false;
#endif
    }
#endif
    for (; i < n; ++i)
        if (input[i] != value) return false;
    return true;
}

template <class T>
double value_range(const T* input, size_t n) {
    if (!input || uintptr_t(input) % alignof(T) || !n || n > SIZE_MAX / sizeof(T))
        throw std::invalid_argument("Expected a nonempty CPU array");
    T lo = input[0];
    T hi = input[0];
    size_t i = 0;
#ifdef __AVX2__
    constexpr size_t simd_width = sizeof(simdvec<T>) / sizeof(T);
    if (n >= simd_width) {
        simdvec<T> min_vec;
        std::memcpy(&min_vec, input, sizeof(min_vec));
        simdvec<T> max_vec = min_vec;
        auto has_nan = min_vec != min_vec;
        for (i = simd_width; i + simd_width <= n; i += simd_width) {
            simdvec<T> vec;
            std::memcpy(&vec, input + i, sizeof(vec));
            has_nan |= vec != vec;
            min_vec = min_vec < vec ? min_vec : vec;
            max_vec = max_vec > vec ? max_vec : vec;
        }
        for (size_t lane = 0; lane < simd_width; ++lane) {
            if (has_nan[lane]) throw std::invalid_argument("Non-finite input");
            lo = std::min(lo, min_vec[lane]);
            hi = std::max(hi, max_vec[lane]);
        }
    }
#endif
    for (; i < n; ++i) {
        const T sample = input[i];
        if (!std::isfinite(sample)) throw std::invalid_argument("Non-finite input");
        lo = std::min(lo, sample);
        hi = std::max(hi, sample);
    }
    if (!std::isfinite(lo) || !std::isfinite(hi))
        throw std::invalid_argument("Non-finite input");
    const double range = double(hi) - double(lo);
    if (!std::isfinite(range))
        throw std::range_error("Field range exceeds double");
    return range == 0 ? 0.0 : range;
}

namespace {

template <class T>
inline bool quantize_one(T& value, T q, T inv_q, int32_t& code) noexcept {
    const T scaled = value * inv_q;
    if (!(std::fabs(scaled) < T(0x1p63))) return false;
    constexpr long long limit = INT32_MAX;
    code = int32_t(std::clamp(std::llrint(scaled), -limit, limit));
    value = T(code) * q;
    return true;
}

template <class T>
bool scalar_quantize(T* data, uint32_t begin, uint32_t n, T q, T inv_q, int32_t* codes) noexcept {
    for (uint32_t i = begin; i < n; ++i)
        if (!quantize_one(data[i], q, inv_q, codes[i])) return false;
    return true;
}

#ifdef __AVX512F__
bool vector_quantize(float* data, uint32_t n, float q, float inv_q, int32_t* codes) noexcept {
    uint32_t i = 0;
    const __m512 quantum = _mm512_set1_ps(q);
    const __m512 reciprocal = _mm512_set1_ps(inv_q);
    for (; i < (n & ~15u); i += 16) {
        const __m512 val = _mm512_loadu_ps(data + i);
        const __mmask16 keep = _mm512_cmpgt_epi32_mask(
            _mm512_castps_si512(_mm512_abs_ps(val)),
            _mm512_castps_si512(_mm512_set1_ps(q * 0.125f)));
        const __m512 scaled = _mm512_maskz_mul_ps(keep, val, reciprocal);
        const __m512 mag = _mm512_abs_ps(scaled);
        if (_mm512_cmp_ps_mask(mag, _mm512_set1_ps(0x1p63f), _CMP_LT_OQ) != 65535) return false;
        const __mmask16 in_range = _mm512_cmp_ps_mask(mag, _mm512_set1_ps(0x1.fffffep30f), _CMP_LE_OQ);
        __m512i sat = _mm512_set1_epi32(INT32_MAX);
        sat = _mm512_mask_mov_epi32(sat, _mm512_movepi32_mask(_mm512_castps_si512(scaled)),
                                    _mm512_set1_epi32(-INT32_MAX));
        const __m512i code = _mm512_mask_cvtps_epi32(sat, in_range, scaled);
        _mm512_storeu_si512(codes + i, code);
        _mm512_storeu_ps(data + i, _mm512_mul_ps(_mm512_cvtepi32_ps(code), quantum));
    }
    return scalar_quantize(data, i, n, q, inv_q, codes);
}

bool vector_quantize(double* data, uint32_t n, double q, double inv_q, int32_t* codes) noexcept {
    uint32_t i = 0;
    const __m512d quantum = _mm512_set1_pd(q);
    const __m512d reciprocal = _mm512_set1_pd(inv_q);
    const __m512d min_code = _mm512_set1_pd(-double(INT32_MAX));
    const __m512d max_code = _mm512_set1_pd(double(INT32_MAX));
    for (; i < (n & ~7u); i += 8) {
        const __m512d scaled = _mm512_mul_pd(_mm512_loadu_pd(data + i), reciprocal);
        if (_mm512_cmp_pd_mask(_mm512_abs_pd(scaled), _mm512_set1_pd(0x1p63), _CMP_LT_OQ) != 255)
            return false;
        const __m256i code = _mm512_cvtpd_epi32(_mm512_min_pd(_mm512_max_pd(scaled, min_code), max_code));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(codes + i), code);
        _mm512_storeu_pd(data + i, _mm512_mul_pd(_mm512_cvtepi32_pd(code), quantum));
    }
    return scalar_quantize(data, i, n, q, inv_q, codes);
}

#elif defined(__AVX2__)
bool vector_quantize(float* data, uint32_t n, float q, float inv_q, int32_t* codes) noexcept {
    const __m256 reciprocal = _mm256_set1_ps(inv_q);
    const __m256 quantum = _mm256_set1_ps(q);
    const __m256 sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(INT32_MAX));
    const __m256 int64_limit = _mm256_set1_ps(0x1p63f);
    const __m256 safe_int32 = _mm256_set1_ps(0x1.fffffep30f);
    const __m256i saturation = _mm256_set1_epi32(INT32_MAX);
    const uint32_t end = n & ~7u;
    uint32_t i = 0;
    for (; i < end; i += 8) {
        const __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(data + i), reciprocal);
        const __m256 magnitude = _mm256_and_ps(scaled, sign_clear);
        if (_mm256_movemask_ps(_mm256_cmp_ps(magnitude, int64_limit, _CMP_LT_OQ)) != 255) return false;
        const __m256 large = _mm256_cmp_ps(magnitude, safe_int32, _CMP_GT_OQ);
        const __m256 clipped = _mm256_min_ps(magnitude, safe_int32);
        __m256i mag = _mm256_cvtps_epi32(clipped);
        mag = _mm256_blendv_epi8(mag, saturation, _mm256_castps_si256(large));
        const __m256i negative = _mm256_srai_epi32(_mm256_castps_si256(scaled), 31);
        const __m256i code = _mm256_sub_epi32(_mm256_xor_si256(mag, negative), negative);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(codes + i), code);
        _mm256_storeu_ps(data + i, _mm256_mul_ps(_mm256_cvtepi32_ps(code), quantum));
    }
    return scalar_quantize(data, i, n, q, inv_q, codes);
}

bool vector_quantize(double* data, uint32_t n, double q, double inv_q, int32_t* codes) noexcept {
    const __m256d reciprocal = _mm256_set1_pd(inv_q);
    const __m256d quantum = _mm256_set1_pd(q);
    const __m256d sign_clear = _mm256_castsi256_pd(_mm256_set1_epi64x(INT64_MAX));
    const __m256d int64_limit = _mm256_set1_pd(0x1p63);
    const __m256d min_code = _mm256_set1_pd(-double(INT32_MAX));
    const __m256d max_code = _mm256_set1_pd(double(INT32_MAX));
    const uint32_t end = n & ~3u;
    uint32_t i = 0;
    for (; i < end; i += 4) {
        const __m256d scaled = _mm256_mul_pd(_mm256_loadu_pd(data + i), reciprocal);
        const __m256d magnitude = _mm256_and_pd(scaled, sign_clear);
        if (_mm256_movemask_pd(_mm256_cmp_pd(magnitude, int64_limit, _CMP_LT_OQ)) != 15) return false;
        const __m256d clipped = _mm256_max_pd(min_code, _mm256_min_pd(scaled, max_code));
        const __m128i code = _mm256_cvtpd_epi32(clipped);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(codes + i), code);
        _mm256_storeu_pd(data + i, _mm256_mul_pd(_mm256_cvtepi32_pd(code), quantum));
    }
    return scalar_quantize(data, i, n, q, inv_q, codes);
}
#endif

} // namespace

template <class T>
bool quantize(T* data, uint32_t n, T q, T inv_q, int32_t* codes) noexcept {
    if (!n) return true;
    if (!data || !codes || !(q > 0) || !std::isfinite(q) ||
        inv_q < 0 || !std::isfinite(inv_q) || !environment_ok())
        return false;
#ifdef __AVX2__
    return vector_quantize(data, n, q, inv_q, codes);
#else
    return scalar_quantize(data, 0, n, q, inv_q, codes);
#endif
}

template bool quantize(float*, uint32_t, float, float, int32_t*) noexcept;
template bool quantize(double*, uint32_t, double, double, int32_t*) noexcept;

#if defined(__AVX2__) || defined(WALTZ_CPU_BUILD_TESTS)
namespace {

bool valid_morton_block(const uint16_t* rank, const uint16_t* mag,
                        const uint32_t* signs, size_t sign_base, const void* output,
                        size_t stridey, size_t stridez,
                        uint32_t nx, uint32_t ny, uint32_t nz, uint32_t min_width) {
    if (!rank || !mag || !signs || !output ||
        nx < min_width || nx > 16 || ny == 0 || ny > 16 || nz == 0 || nz > 32 || stridey < nx)
        return false;
    const size_t max_size = std::numeric_limits<size_t>::max();
    if (stridey > max_size / ny || stridez < stridey * ny ||
        stridez > max_size / nz || sign_base > max_size - size_t(nx) * ny * nz)
        return false;
    return true;
}

template <class T>
void decode_morton_tail(const uint16_t* rank, const uint16_t* mag,
                        const uint32_t* signs, size_t sign_base, T* output,
                        uint32_t first_x, uint32_t nx, T q) {
    for (uint32_t x = first_x; x != nx; ++x) {
        const size_t index = sign_base + rank[x];
        const T value = T(mag[rank[x]]) * q;
        output[x] = ((signs[index >> 5u] >> (index & 31u)) & 1u) ? -value : value;
    }
}

#ifdef __AVX2__
void decode_morton_f32(const uint16_t* rank, const uint16_t* mag,
                       const uint32_t* signs, size_t sign_base,
                       float* output, size_t stridey, size_t stridez,
                       uint32_t nx, uint32_t ny, uint32_t nz, float q) {
    const __m256 scale = _mm256_set1_ps(q);
    const __m256i last = _mm256_set1_epi32(static_cast<int>(nx * ny * nz - 1u));
    const __m256i safe_last = _mm256_sub_epi32(last, _mm256_set1_epi32(1));
    const __m256i low16 = _mm256_set1_epi32(0xffff);
    const __m256i bit_base = _mm256_set1_epi32(static_cast<int>(sign_base & 31u));
    const __m256i low5 = _mm256_set1_epi32(31);
    const __m256i high16 = _mm256_set1_epi32(16);
    const uint32_t* const block_signs = signs + (sign_base >> 5u);

    for (uint32_t z = 0; z != nz; ++z) {
        for (uint32_t y = 0; y != ny; ++y) {
            const uint16_t* const rank_line = rank + (z * ny + y) * nx;
            float* const dst = output + size_t(z) * stridez + size_t(y) * stridey;
            uint32_t x = 0;
            for (; x + 8u <= nx; x += 8u) {
                const __m256i indices = _mm256_cvtepu16_epi32(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(rank_line + x)));
                const __m256i safe = _mm256_min_epu32(indices, safe_last);
                __m256i values = _mm256_i32gather_epi32(reinterpret_cast<const int*>(mag), safe, 2);
                const __m256i shift = _mm256_and_si256(_mm256_cmpeq_epi32(indices, last), high16);
                values = _mm256_and_si256(_mm256_srlv_epi32(values, shift), low16);
                const __m256i positions = _mm256_add_epi32(indices, bit_base);
                const __m256i words = _mm256_i32gather_epi32(
                    reinterpret_cast<const int*>(block_signs), _mm256_srli_epi32(positions, 5), 4);
                const __m256i bits = _mm256_srlv_epi32(words, _mm256_and_si256(positions, low5));
                const __m256i negative = _mm256_slli_epi32(bits, 31);
                const __m256 value = _mm256_mul_ps(_mm256_cvtepi32_ps(values), scale);
                _mm256_storeu_ps(dst + x, _mm256_xor_ps(value, _mm256_castsi256_ps(negative)));
            }
            decode_morton_tail(rank_line, mag, signs, sign_base, dst, x, nx, q);
        }
    }
}

void decode_morton_f64(const uint16_t* rank, const uint16_t* mag,
                       const uint32_t* signs, size_t sign_base,
                       double* output, size_t stridey, size_t stridez,
                       uint32_t nx, uint32_t ny, uint32_t nz, double q) {
    const __m256d scale = _mm256_set1_pd(q);
    const __m128i last = _mm_set1_epi32(static_cast<int>(nx * ny * nz - 1u));
    const __m128i safe_last = _mm_sub_epi32(last, _mm_set1_epi32(1));
    const __m128i low16 = _mm_set1_epi32(0xffff);
    const __m128i bit_base = _mm_set1_epi32(static_cast<int>(sign_base & 31u));
    const __m128i low5 = _mm_set1_epi32(31);
    const __m128i high16 = _mm_set1_epi32(16);
    const __m128i one = _mm_set1_epi32(1);
    const uint32_t* const block_signs = signs + (sign_base >> 5u);

    for (uint32_t z = 0; z != nz; ++z) {
        for (uint32_t y = 0; y != ny; ++y) {
            const uint16_t* const rank_line = rank + (z * ny + y) * nx;
            double* const dst = output + size_t(z) * stridez + size_t(y) * stridey;
            uint32_t x = 0;
            for (; x + 4u <= nx; x += 4u) {
                const __m128i indices = _mm_cvtepu16_epi32(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(rank_line + x)));
                const __m128i safe = _mm_min_epu32(indices, safe_last);
                __m128i values = _mm_i32gather_epi32(reinterpret_cast<const int*>(mag), safe, 2);
                const __m128i shift = _mm_and_si128(_mm_cmpeq_epi32(indices, last), high16);
                values = _mm_and_si128(_mm_srlv_epi32(values, shift), low16);
                const __m128i positions = _mm_add_epi32(indices, bit_base);
                const __m128i words = _mm_i32gather_epi32(
                    reinterpret_cast<const int*>(block_signs), _mm_srli_epi32(positions, 5), 4);
                const __m128i bits = _mm_and_si128(_mm_srlv_epi32(words, _mm_and_si128(positions, low5)), one);
                const __m256i negative = _mm256_slli_epi64(_mm256_cvtepi32_epi64(bits), 63);
                const __m256d value = _mm256_mul_pd(_mm256_cvtepi32_pd(values), scale);
                _mm256_storeu_pd(dst + x, _mm256_xor_pd(value, _mm256_castsi256_pd(negative)));
            }
            decode_morton_tail(rank_line, mag, signs, sign_base, dst, x, nx, q);
        }
    }
}
#endif

} // namespace

bool morton_decode(const uint16_t* rank, const uint16_t* mag,
                   const uint32_t* signs, size_t sign_base, float* output,
                   size_t stridey, size_t stridez,
                   uint32_t nx, uint32_t ny, uint32_t nz, float q) {
    if (!valid_morton_block(rank, mag, signs, sign_base, output, stridey, stridez, nx, ny, nz, 8))
        return false;
#ifdef __AVX2__
    decode_morton_f32(rank, mag, signs, sign_base, output, stridey, stridez, nx, ny, nz, q);
    return true;
#else
    (void)q;
    return false;
#endif
}

bool morton_decode(const uint16_t* rank, const uint16_t* mag,
                   const uint32_t* signs, size_t sign_base, double* output,
                   size_t stridey, size_t stridez,
                   uint32_t nx, uint32_t ny, uint32_t nz, double q) {
    if (!valid_morton_block(rank, mag, signs, sign_base, output, stridey, stridez, nx, ny, nz, 4))
        return false;
#ifdef __AVX2__
    decode_morton_f64(rank, mag, signs, sign_base, output, stridey, stridez, nx, ny, nz, q);
    return true;
#else
    (void)q;
    return false;
#endif
}
#endif

#ifdef __AVX2__

template <class T>
uint32_t quantize_morton(T* data, T* scratch, const WaltzConfig& config, uint32_t block_depth, T q, T inv_q,
                         const uint16_t* rank, uint16_t* mag, uint32_t* signs, uint32_t* quant_index,
                         uint32_t* quant_value, uint32_t* strip_counts, uint8_t* active_blocks) {
    const uint32_t n = uint32_t(config.num);
    const size_t stridez = size_t(config.dimx) * config.dimy;
    const uint32_t blocks_x = (config.dimx + 15) / 16;
    const uint32_t blocks_y = (config.dimy + 15) / 16;
    const uint32_t blocks_z = (config.dimz + block_depth - 1) / block_depth;
    const uint32_t num_strips = blocks_y * blocks_z;

    int bad = 0;
    auto* codes = reinterpret_cast<int32_t*>(scratch);

#pragma omp parallel reduction(| : bad)
    {
#pragma omp for schedule(static)
        for (size_t i = 0; i < (size_t(n) + 31) / 32; i += 8192)
            std::memset(signs + i, 0, 4 * std::min<size_t>(8192, (size_t(n) + 31) / 32 - i));

#pragma omp for schedule(static)
        for (uint32_t strip = 0; strip < num_strips; ++strip) {
            const uint32_t start_y = strip % blocks_y * 16;
            const uint32_t start_z = strip / blocks_y * block_depth;
            const uint32_t extent_y = std::min(16u, config.dimy - start_y);
            const uint32_t extent_z = std::min(block_depth, config.dimz - start_z);
            const size_t out_start = stridez * start_z + size_t(start_y) * config.dimx * extent_z;
            uint32_t outlier_count = 0;

            for (uint32_t z = 0; z < extent_z; ++z) {
                const size_t offset = stridez * (start_z + z) + size_t(config.dimx) * start_y;
                bad |= !quantize(data + offset, config.dimx * extent_y, q, inv_q, codes + offset);
            }

            if (!bad) {
                for (uint32_t start_x = 0; start_x < config.dimx; start_x += 16) {
                    const uint32_t dx = std::min(16u, config.dimx - start_x);
                    const uint32_t dy = extent_y;
                    const uint32_t dz = extent_z;
                    const size_t base = stridez * start_z + size_t(start_y) * config.dimx * dz + size_t(start_x) * dy * dz;
                    const uint32_t shape_id = (dx != 16) + 2 * (dy != 16) + 4 * (dz != block_depth);
                    const uint32_t block_len = dx * dy * dz;
                    const uint32_t bit_shift = base & 31u;
                    const uint16_t* block_ranks = rank + 8192 * shape_id;
                    uint16_t* dst_mag = mag + base;
                    std::memset(dst_mag, 0, block_len * sizeof(uint16_t));

                    uint32_t any_nonzero = 0;
                    uint32_t local_signs[129];
                    std::memset(local_signs, 0, 4 * ((block_len + bit_shift + 31) / 32));

                    for (uint32_t z = 0; z < dz; ++z) {
                        for (uint32_t y = 0; y < dy; ++y) {
                            const size_t at = stridez * (start_z + z) + size_t(start_y + y) * config.dimx + start_x;
                            const uint16_t* line_ranks = block_ranks + (z * dy + y) * dx;
                            const int32_t* line_codes = codes + at;
                            bool paired_done = false;
#ifdef __AVX512F__
                            if (dx == 16 && !(y & 1) && y + 1 < dy) {
                                const auto codes0 = _mm512_loadu_si512(line_codes);
                                const auto codes1 = _mm512_loadu_si512(line_codes + config.dimx);
                                const auto combined = _mm512_or_si512(codes0, codes1);
                                const auto mask = _mm512_test_epi32_mask(combined, combined);
                                if (!mask) {
                                    ++y;
                                    paired_done = true;
                                } else {
                                    const auto abs0 = _mm512_abs_epi32(codes0);
                                    const auto abs1 = _mm512_abs_epi32(codes1);
                                    const auto over = _mm512_cmpgt_epi32_mask(
                                        _mm512_max_epi32(abs0, abs1), _mm512_set1_epi32(65535));
                                    if (!over) {
                                        any_nonzero |= mask;
                                        const auto indices = _mm512_and_si512(
                                            _mm512_loadu_si512(line_ranks), _mm512_set1_epi32(65535));
                                        const auto packed_mags = _mm512_inserti64x4(
                                            _mm512_castsi256_si512(_mm512_cvtepi32_epi16(abs0)),
                                            _mm512_cvtepi32_epi16(abs1), 1);
                                        _mm512_mask_i32scatter_epi32(
                                            dst_mag, _mm512_test_epi32_mask(packed_mags, packed_mags),
                                            indices, packed_mags, 2);
                                        uint32_t neg_mask = uint32_t(_mm512_movepi32_mask(codes0)) |
                                                            (uint32_t(_mm512_movepi32_mask(codes1)) << 16);
                                        while (neg_mask) {
                                            const uint32_t bit_pos = line_ranks[__builtin_ctz(neg_mask)] + bit_shift;
                                            neg_mask &= neg_mask - 1;
                                            local_signs[bit_pos >> 5] |= 1u << (bit_pos & 31);
                                        }
                                        ++y;
                                        paired_done = true;
                                    }
                                }
                            }
#endif
                            if (!paired_done) {
                                uint32_t nz_mask;
                                if (dx == 16) {
#ifdef __AVX512F__
                                    const auto vec = _mm512_loadu_si512(line_codes);
                                    nz_mask = _mm512_test_epi32_mask(vec, vec);
#else
                                    const auto zero = _mm256_setzero_si256();
                                    const auto eq0 = _mm256_cmpeq_epi32(
                                        zero, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(line_codes)));
                                    const auto eq1 = _mm256_cmpeq_epi32(
                                        zero, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(line_codes + 8)));
                                    nz_mask = 65535u ^ (uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(eq0))) |
                                                        (uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(eq1))) << 8));
#endif
                                } else {
                                    nz_mask = (1u << dx) - 1;
                                }
                                any_nonzero |= nz_mask;
                                while (nz_mask) {
                                    const uint32_t j = __builtin_ctz(nz_mask);
                                    nz_mask &= nz_mask - 1;
                                    const int32_t code = line_codes[j];
                                    const uint32_t abs_mag = uint32_t(std::abs(code));
                                    const uint32_t morton_idx = line_ranks[j];
                                    dst_mag[morton_idx] = uint16_t(std::min(65535u, abs_mag));
                                    local_signs[(morton_idx + bit_shift) >> 5] |=
                                        uint32_t(code < 0) << ((morton_idx + bit_shift) & 31);
                                    if (abs_mag > 65535u) {
                                        quant_index[out_start + outlier_count] = uint32_t(at + j);
                                        quant_value[out_start + outlier_count++] = abs_mag;
                                    }
                                }
                            }
                        }
                    }

                    active_blocks[strip * blocks_x + start_x / 16] = any_nonzero != 0;
                    uint32_t* dst_signs = signs + (base >> 5);
                    const uint32_t num_words = (block_len + bit_shift + 31) / 32;
                    for (uint32_t j = 0; j < num_words; ++j) {
                        if ((bit_shift && j == 0) || 32 * (j + 1) > block_len + bit_shift)
                            __atomic_fetch_or(dst_signs + j, local_signs[j], __ATOMIC_RELAXED);
                        else
                            dst_signs[j] = local_signs[j];
                    }
                }
            }
            strip_counts[strip] = outlier_count;
        }
    }
    if (bad) throw std::runtime_error("coefficient out of domain");

    uint32_t num_quant_outliers = 0;
    for (uint32_t strip = 0; strip < num_strips; ++strip) {
        const uint32_t count = strip_counts[strip];
        if (count) {
            const uint32_t start_y = strip % blocks_y * 16;
            const uint32_t start_z = strip / blocks_y * block_depth;
            const size_t out_start = stridez * start_z +
                                     size_t(start_y) * config.dimx * std::min(block_depth, config.dimz - start_z);
            std::memmove(quant_index + num_quant_outliers, quant_index + out_start, count * sizeof(uint32_t));
            std::memmove(quant_value + num_quant_outliers, quant_value + out_start, count * sizeof(uint32_t));
            num_quant_outliers += count;
        }
    }
    return num_quant_outliers;
}

template <class T>
void dequantize_morton(T* data, const WaltzConfig& config, uint32_t block_depth, T q, const uint16_t* rank,
                       const uint16_t* mag, const uint32_t* signs, uint8_t* active_blocks) {
    const size_t stridez = size_t(config.dimx) * config.dimy;
    const uint32_t blocks_x = (config.dimx + 15) / 16;
    const uint32_t blocks_y = (config.dimy + 15) / 16;
    const uint32_t blocks_z = (config.dimz + block_depth - 1) / block_depth;
    const uint32_t block_count = blocks_x * blocks_y * blocks_z;

#pragma omp parallel for schedule(static)
    for (uint32_t block_idx = 0; block_idx < block_count; ++block_idx) {
        const uint32_t start_x = block_idx % blocks_x * 16;
        const uint32_t start_y = block_idx / blocks_x % blocks_y * 16;
        const uint32_t start_z = block_idx / (blocks_x * blocks_y) * block_depth;
        const uint32_t nx = std::min(16u, config.dimx - start_x);
        const uint32_t ny = std::min(16u, config.dimy - start_y);
        const uint32_t nz = std::min(block_depth, config.dimz - start_z);
        const size_t base = stridez * start_z + size_t(start_y) * config.dimx * nz + size_t(start_x) * ny * nz;
        const unsigned shape_id = unsigned(nx != 16) | (unsigned(ny != 16) << 1) | (unsigned(nz != block_depth) << 2);
        const uint16_t* block_ranks = rank + shape_id * 8192;
        T* tile = data + size_t(start_z) * stridez + size_t(start_y) * config.dimx + start_x;
        active_blocks[block_idx] = 1;
        bool decoded = false;

#ifdef __AVX512F__
        if (nx == 16 && ny % 2 == 0) {
            __m512i acc = _mm512_setzero_si512();
            for (uint32_t j = 0; j < nx * ny * nz; j += 32)
                acc = _mm512_or_si512(acc, _mm512_loadu_si512(mag + base + j));
            if (!_mm512_test_epi64_mask(acc, acc)) {
                active_blocks[block_idx] = 0;
                for (uint32_t z = 0; z < nz; ++z)
                    for (uint32_t y = 0; y < ny; ++y)
                        std::memset(tile + stridez * z + config.dimx * y, 0, 16 * sizeof(T));
                decoded = true;
            } else if (!(base & 31)) {
                for (uint32_t z = 0; z < nz; ++z) {
                    for (uint32_t y = 0; y < ny; y += 2) {
                        const auto rank_vec = _mm512_and_si512(
                            _mm512_loadu_si512(block_ranks + (z * ny + y) * 16), _mm512_set1_epi32(65535));
                        const auto mag_pair = _mm512_i32gather_epi32(rank_vec, mag + base, 2);
                        const auto sign_word = _mm512_i32gather_epi32(
                            _mm512_srli_epi32(rank_vec, 5), signs + base / 32, 4);
                        const auto bit_pair = _mm512_srlv_epi32(
                            sign_word, _mm512_and_si512(rank_vec, _mm512_set1_epi32(31)));
                        const auto neg_mask = _mm512_movepi16_mask(_mm512_or_si512(
                            _mm512_slli_epi32(_mm512_and_si512(bit_pair, _mm512_set1_epi32(1)), 15),
                            _mm512_slli_epi32(bit_pair, 30)));
                        for (int h = 0; h < 2; ++h) {
                            const auto u = _mm512_cvtepu16_epi32(
                                h ? _mm512_extracti64x4_epi64(mag_pair, 1) : _mm512_castsi512_si256(mag_pair));
                            const auto signed_code = _mm512_mask_sub_epi32(
                                u, neg_mask >> (16 * h), _mm512_setzero_si512(), u);
                            T* dst = tile + stridez * z + config.dimx * (y + h);
                            if constexpr (std::is_same_v<T, float>) {
                                _mm512_storeu_ps(dst, _mm512_mul_ps(_mm512_cvtepi32_ps(signed_code), _mm512_set1_ps(q)));
                            } else {
                                _mm512_storeu_pd(dst, _mm512_mul_pd(
                                    _mm512_cvtepi32_pd(_mm512_castsi512_si256(signed_code)), _mm512_set1_pd(q)));
                                _mm512_storeu_pd(dst + 8, _mm512_mul_pd(
                                    _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(signed_code, 1)), _mm512_set1_pd(q)));
                            }
                        }
                    }
                }
                decoded = true;
            }
        }
#else
        if (nx == 16) {
            __m256i acc = _mm256_setzero_si256();
            for (uint32_t j = 0; j < nx * ny * nz; j += 16)
                acc = _mm256_or_si256(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mag + base + j)));
            if (_mm256_testz_si256(acc, acc)) {
                active_blocks[block_idx] = 0;
                for (uint32_t z = 0; z < nz; ++z)
                    for (uint32_t y = 0; y < ny; ++y)
                        std::memset(tile + stridez * z + config.dimx * y, 0, 16 * sizeof(T));
                decoded = true;
            }
        }
#endif
        if (!decoded)
            decoded = morton_decode(block_ranks, mag + base, signs, base, tile, config.dimx, stridez, nx, ny, nz, q);
        if (!decoded) {
            for (uint32_t z = 0; z < nz; ++z) {
                for (uint32_t y = 0; y < ny; ++y) {
                    for (uint32_t x = 0; x < nx; ++x) {
                        const size_t packed = base + block_ranks[(z * ny + y) * nx + x];
                        const T value = T(mag[packed]) * q;
                        tile[size_t(z) * stridez + size_t(y) * config.dimx + x] =
                            ((signs[packed / 32] >> (packed % 32)) & 1u) ? -value : value;
                    }
                }
            }
        }
    }
}

#else

template <class F>
void traverse_morton_blocks(const uint16_t* rank, const WaltzConfig& config, uint32_t block_depth,
                            uint8_t* active_blocks, F fn) {
    size_t base = 0;
    const size_t stridez = size_t(config.dimx) * config.dimy;
    size_t block_index = 0;
    for (uint32_t start_z = 0; start_z < config.dimz; start_z += block_depth) {
        for (uint32_t start_y = 0; start_y < config.dimy; start_y += 16) {
            for (uint32_t start_x = 0; start_x < config.dimx; start_x += 16) {
                const uint32_t nx = std::min(16u, config.dimx - start_x);
                const uint32_t ny = std::min(16u, config.dimy - start_y);
                const uint32_t nz = std::min(block_depth, config.dimz - start_z);
                const unsigned shape_id =
                    unsigned(nx != 16) | (unsigned(ny != 16) << 1) | (unsigned(nz != block_depth) << 2);
                const uint16_t* block_ranks = rank + shape_id * 8192;
                bool any_nonzero = false;
                for (uint32_t z = 0; z < nz; ++z)
                    for (uint32_t y = 0; y < ny; ++y)
                        for (uint32_t x = 0; x < nx; ++x)
                            any_nonzero |= fn((start_z + z) * stridez + size_t(start_y + y) * config.dimx + start_x + x,
                                              base + block_ranks[(z * ny + y) * nx + x]);
                active_blocks[block_index++] = any_nonzero;
                base += size_t(nx) * ny * nz;
            }
        }
    }
}

template <class T>
uint32_t quantize_morton(T* data, T*, const WaltzConfig& config, uint32_t block_depth, T q, T inv_q,
                         const uint16_t* rank, uint16_t* mag, uint32_t* signs, uint32_t* quant_index,
                         uint32_t* quant_value, uint32_t*, uint8_t* active_blocks) {
    const uint32_t n = uint32_t(config.num);
    uint32_t num_quant_outliers = 0;
    std::memset(signs, 0, ((size_t(n) + 31) / 32) * sizeof(uint32_t));
    traverse_morton_blocks(rank, config, block_depth, active_blocks, [&](size_t at, size_t packed) {
        int32_t code;
        if (!quantize_one(data[at], q, inv_q, code))
            throw std::runtime_error("coefficient exceeds quantization range");
        const uint32_t magnitude = uint32_t(std::abs(code));
        mag[packed] = uint16_t(std::min(magnitude, 65535u));
        if (code < 0) signs[packed / 32] |= 1u << (packed % 32);
        if (magnitude > 65535u) {
            quant_index[num_quant_outliers] = uint32_t(at);
            quant_value[num_quant_outliers++] = magnitude;
        }
        return magnitude != 0;
    });
    return num_quant_outliers;
}

template <class T>
void dequantize_morton(T* data, const WaltzConfig& config, uint32_t block_depth, T q, const uint16_t* rank,
                       const uint16_t* mag, const uint32_t* signs, uint8_t* active_blocks) {
    traverse_morton_blocks(rank, config, block_depth, active_blocks, [&](size_t at, size_t packed) {
        const T value = T(mag[packed]) * q;
        data[at] = ((signs[packed / 32] >> (packed % 32)) & 1u) ? -value : value;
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
