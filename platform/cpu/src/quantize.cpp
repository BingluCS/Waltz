#include "codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace waltz_cpu_detail {

namespace {

template <class T>
inline bool quantize_one(T& value, T q, T inv_q, int32_t& code) noexcept {
    const T scaled = value * inv_q;
    // Keep llrint in range and reserve INT32_MIN so abs(code) is representable.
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

#ifdef __AVX2__
// Largest float below 2^31. Converting INT32_MAX to float rounds up to 2^31.
constexpr float max_int32_float = 0x1.fffffep30f;
#endif

#ifdef __AVX512F__
bool vector_quantize(float* data, uint32_t n, float q, float inv_q, int32_t* codes) noexcept {
    uint32_t i = 0;
    const __m512 quantum = _mm512_set1_ps(q);
    const __m512 reciprocal = _mm512_set1_ps(inv_q);
    for (; i < (n & ~15u); i += 16) {
        const __m512 val = _mm512_loadu_ps(data + i);
        // Skip tiny coefficients that round to zero, including subnormals.
        const __mmask16 keep = _mm512_cmpgt_epi32_mask(
            _mm512_castps_si512(_mm512_abs_ps(val)),
            _mm512_castps_si512(_mm512_set1_ps(q * 0.125f)));
        const __m512 scaled = _mm512_maskz_mul_ps(keep, val, reciprocal);
        const __m512 mag = _mm512_abs_ps(scaled);
        if (_mm512_cmp_ps_mask(mag, _mm512_set1_ps(0x1p63f), _CMP_LT_OQ) != 65535) return false;
        const __mmask16 in_range = _mm512_cmp_ps_mask(mag, _mm512_set1_ps(max_int32_float), _CMP_LE_OQ);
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
    const __m256 safe_int32 = _mm256_set1_ps(max_int32_float);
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

#ifdef __AVX2__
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
#endif

template <class T>
bool decode_morton_avx2(const uint16_t* rank, const uint16_t* mag, const uint32_t* signs,
                        size_t sign_base, T* output, size_t stridey, size_t stridez,
                        uint32_t nx, uint32_t ny, uint32_t nz, T q) {
#ifdef __AVX2__
    constexpr uint32_t width = sizeof(__m256i) / sizeof(T);
    if (!rank || !mag || !signs || !output || nx < width || nx > 16 ||
        !ny || ny > 16 || !nz || nz > 32 || stridey < nx || stridey > SIZE_MAX / ny ||
        stridez < stridey * ny || stridez > SIZE_MAX / nz || sign_base > SIZE_MAX - nx * ny * nz)
        return false;

    // Gather up to eight ranks, then write one float vector or up to two double vectors.
    const uint32_t end = nx / width * width;
    const __m256i last = _mm256_set1_epi32(nx * ny * nz - 1);
    const __m256i safe_last = _mm256_sub_epi32(last, _mm256_set1_epi32(1));
    const __m256i bit_base = _mm256_set1_epi32(sign_base & 31u);
    const int* block_signs = reinterpret_cast<const int*>(signs + (sign_base >> 5));
    for (uint32_t z = 0; z < nz; ++z) {
        for (uint32_t y = 0; y < ny; ++y) {
            T* dst = output + z * stridez + y * stridey;
            for (uint32_t x = 0; x < end; x += 8) {
                const __m128i* src = reinterpret_cast<const __m128i*>(rank + x);
                const __m256i indices = _mm256_cvtepu16_epi32(
                    x + 8 <= end ? _mm_loadu_si128(src) : _mm_loadl_epi64(src));
                // A 32-bit gather of the last 16-bit magnitude must start one entry earlier.
                const __m256i safe = _mm256_min_epu32(indices, safe_last);
                const __m256i pairs = _mm256_i32gather_epi32(reinterpret_cast<const int*>(mag), safe, 2);
                const __m256i shift = _mm256_and_si256(_mm256_cmpeq_epi32(indices, last), _mm256_set1_epi32(16));
                const __m256i values = _mm256_and_si256(_mm256_srlv_epi32(pairs, shift), _mm256_set1_epi32(65535));
                const __m256i positions = _mm256_add_epi32(indices, bit_base);
                const __m256i words = _mm256_i32gather_epi32(block_signs, _mm256_srli_epi32(positions, 5), 4);
                const __m256i bits = _mm256_srlv_epi32(words, _mm256_and_si256(positions, _mm256_set1_epi32(31)));
                if constexpr (std::is_same_v<T, float>) {
                    const __m256 negative = _mm256_castsi256_ps(_mm256_slli_epi32(bits, 31));
                    const __m256 value = _mm256_mul_ps(_mm256_cvtepi32_ps(values), _mm256_set1_ps(q));
                    _mm256_storeu_ps(dst + x, _mm256_xor_ps(value, negative));
                } else {
                    for (uint32_t half = 0; half < 2 && x + 4 * half < end; ++half) {
                        const __m128i codes = half ? _mm256_extracti128_si256(values, 1)
                                                   : _mm256_castsi256_si128(values);
                        const __m128i sign = half ? _mm256_extracti128_si256(bits, 1) : _mm256_castsi256_si128(bits);
                        const __m256i negative = _mm256_slli_epi64(_mm256_cvtepu32_epi64(sign), 63);
                        const __m256d value = _mm256_mul_pd(_mm256_cvtepi32_pd(codes), _mm256_set1_pd(q));
                        _mm256_storeu_pd(dst + x + 4 * half, _mm256_xor_pd(value, _mm256_castsi256_pd(negative)));
                    }
                }
            }
            decode_morton_tail(rank, mag, signs, sign_base, dst, end, nx, q);
            rank += nx;
        }
    }
    return true;
#else
    return false;
#endif
}

} // namespace

bool morton_decode(const uint16_t* rank, const uint16_t* mag,
                   const uint32_t* signs, size_t sign_base, float* output,
                   size_t stridey, size_t stridez,
                   uint32_t nx, uint32_t ny, uint32_t nz, float q) {
    return decode_morton_avx2(rank, mag, signs, sign_base, output, stridey, stridez, nx, ny, nz, q);
}

bool morton_decode(const uint16_t* rank, const uint16_t* mag,
                   const uint32_t* signs, size_t sign_base, double* output,
                   size_t stridey, size_t stridez,
                   uint32_t nx, uint32_t ny, uint32_t nz, double q) {
    return decode_morton_avx2(rank, mag, signs, sign_base, output, stridey, stridez, nx, ny, nz, q);
}
#endif

#ifdef __AVX2__
namespace {

// Only the two partial words can be shared with other Morton blocks.
void store_block_signs(uint32_t* signs, const uint32_t* local_signs, uint32_t bit_shift, uint32_t length) {
    const uint32_t end = bit_shift + length;
    const uint32_t first_full = bit_shift ? 1 : 0;
    const uint32_t last = end / 32;
    if (bit_shift) __atomic_fetch_or(signs, local_signs[0], __ATOMIC_RELAXED);
    if (last > first_full)
        std::memcpy(signs + first_full, local_signs + first_full, (last - first_full) * sizeof(uint32_t));
    if (end % 32 && last >= first_full)
        __atomic_fetch_or(signs + last, local_signs[last], __ATOMIC_RELAXED);
}

#ifdef __AVX512F__
// Adjacent X ranks form one 32-bit scatter. A large magnitude needs the outlier path.
bool pack_morton_pair(const int32_t* codes, size_t stridey, const uint16_t* rank, uint16_t* mag,
                      uint32_t* local_signs, uint32_t bit_shift, uint32_t& active) {
    const __m512i first = _mm512_loadu_si512(codes);
    const __m512i second = _mm512_loadu_si512(codes + stridey);
    const __m512i combined = _mm512_or_si512(first, second);
    const __mmask16 nonzero = _mm512_test_epi32_mask(combined, combined);
    if (!nonzero) return true;

    const __m512i abs_first = _mm512_abs_epi32(first);
    const __m512i abs_second = _mm512_abs_epi32(second);
    if (_mm512_cmpgt_epi32_mask(_mm512_max_epi32(abs_first, abs_second), _mm512_set1_epi32(65535)))
        return false;

    active |= nonzero;
    const __m512i indices = _mm512_and_si512(_mm512_loadu_si512(rank), _mm512_set1_epi32(65535));
    const __m512i pairs = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(abs_first)),
                                             _mm512_cvtepi32_epi16(abs_second), 1);
    _mm512_mask_i32scatter_epi32(mag, _mm512_test_epi32_mask(pairs, pairs), indices, pairs, 2);
    uint32_t negative = uint32_t(_mm512_movepi32_mask(first)) | (uint32_t(_mm512_movepi32_mask(second)) << 16);
    while (negative) {
        const uint32_t bit = rank[__builtin_ctz(negative)] + bit_shift;
        local_signs[bit >> 5] |= 1u << (bit & 31);
        negative &= negative - 1;
    }
    return true;
}
#endif

uint32_t nonzero_mask(const int32_t* codes, uint32_t nx) {
    // Clipped rows visit every valid column, including zero codes.
    if (nx < 16) return (1u << nx) - 1;
#ifdef __AVX512F__
    const __m512i values = _mm512_loadu_si512(codes);
    return _mm512_test_epi32_mask(values, values);
#else
    const __m256i* values = reinterpret_cast<const __m256i*>(codes);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i first = _mm256_cmpeq_epi32(zero, _mm256_loadu_si256(values));
    const __m256i second = _mm256_cmpeq_epi32(zero, _mm256_loadu_si256(values + 1));
    return 65535u ^ (_mm256_movemask_ps(_mm256_castsi256_ps(first)) |
                     (_mm256_movemask_ps(_mm256_castsi256_ps(second)) << 8));
#endif
}

bool pack_morton_block(const int32_t* codes, size_t offset, size_t stridey, size_t stridez,
                       uint32_t nx, uint32_t ny, uint32_t nz, const uint16_t* rank, uint16_t* mag,
                       uint32_t* signs, size_t base, uint32_t* quant_index, uint32_t* quant_value,
                       uint32_t& outlier_count) {
    const uint32_t length = nx * ny * nz;
    const uint32_t bit_shift = base & 31;
    // The block can start partway through a sign word.
    uint32_t local_signs[16 * 16 * 16 / 32 + 1];
    std::memset(local_signs, 0, (length + bit_shift + 31) / 32 * sizeof(uint32_t));
    std::memset(mag, 0, length * sizeof(uint16_t));
    uint32_t active = 0;
    for (uint32_t z = 0; z < nz; ++z) {
        for (uint32_t y = 0; y < ny; ++y) {
            const size_t at = offset + z * stridez + y * stridey;
            const uint16_t* line_ranks = rank + (z * ny + y) * nx;
#ifdef __AVX512F__
            if (nx == 16 && !(y & 1) && y + 1 < ny &&
                pack_morton_pair(codes + at, stridey, line_ranks, mag, local_signs, bit_shift, active)) {
                ++y;
            } else
#endif
            {
                uint32_t mask = nonzero_mask(codes + at, nx);
                active |= mask;
                while (mask) {
                    const uint32_t x = __builtin_ctz(mask);
                    mask &= mask - 1;
                    const int32_t code = codes[at + x];
                    const uint32_t magnitude = uint32_t(std::abs(code));
                    const uint32_t index = line_ranks[x];
                    const uint32_t bit = index + bit_shift;
                    mag[index] = uint16_t(std::min(65535u, magnitude));
                    local_signs[bit >> 5] |= uint32_t(code < 0) << (bit & 31);
                    if (magnitude > 65535u) {
                        quant_index[outlier_count] = uint32_t(at + x);
                        quant_value[outlier_count++] = magnitude;
                    }
                }
            }
        }
    }
    store_block_signs(signs + (base >> 5), local_signs, bit_shift, length);
    return active != 0;
}

bool block_all_zero(const uint16_t* mag, uint32_t length) {
#ifdef __AVX512F__
    __m512i combined = _mm512_setzero_si512();
    for (uint32_t i = 0; i < length; i += 32)
        combined = _mm512_or_si512(combined, _mm512_loadu_si512(mag + i));
    return !_mm512_test_epi64_mask(combined, combined);
#else
    __m256i combined = _mm256_setzero_si256();
    for (uint32_t i = 0; i < length; i += 16)
        combined = _mm256_or_si256(combined, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mag + i)));
    return _mm256_testz_si256(combined, combined);
#endif
}

template <class T>
void zero_tile(T* tile, uint32_t stridey, size_t stridez, uint32_t nx, uint32_t ny, uint32_t nz) {
    // Prefetch the next Z slice for whole-cache-line Y strides.
    for (uint32_t z = 0; z < nz; ++z) {
        for (uint32_t y = 0; y < ny; ++y) {
            T* dst = tile + stridez * z + stridey * y;
            if (stridey * sizeof(T) % 64 == 0 && z + 1 < nz) __builtin_prefetch(dst + stridez, 1);
            std::memset(dst, 0, nx * sizeof(T));
        }
    }
}

#ifdef __AVX512F__
template <class T>
void decode_morton_avx512(const uint16_t* rank, const uint16_t* mag, const uint32_t* signs,
                          T* tile, uint32_t stridey, size_t stridez, uint32_t ny, uint32_t nz, T q) {
    for (uint32_t z = 0; z < nz; ++z) {
        for (uint32_t y = 0; y < ny; y += 2) {
            if (stridey * sizeof(T) % 64 == 0 && z + 1 < nz) {
                __builtin_prefetch(tile + stridez * (z + 1) + stridey * y, 1);
                __builtin_prefetch(tile + stridez * (z + 1) + stridey * (y + 1), 1);
            }
            const __m512i indices = _mm512_and_si512(
                _mm512_loadu_si512(rank + (z * ny + y) * 16), _mm512_set1_epi32(65535));
            const __m512i pairs = _mm512_i32gather_epi32(indices, mag, 2);
            const __m512i words = _mm512_i32gather_epi32(_mm512_srli_epi32(indices, 5), signs, 4);
            const __m512i bits = _mm512_srlv_epi32(words, _mm512_and_si512(indices, _mm512_set1_epi32(31)));
            // The low two bits select the signs of the even and odd X coefficients.
            const __mmask32 negative = _mm512_movepi16_mask(_mm512_mask_blend_epi16(
                0xaaaaaaaau, _mm512_slli_epi32(bits, 15), _mm512_slli_epi32(bits, 30)));
            for (int line = 0; line < 2; ++line) {
                const __m256i packed = line ? _mm512_extracti64x4_epi64(pairs, 1) : _mm512_castsi512_si256(pairs);
                const __m512i values = _mm512_cvtepu16_epi32(packed);
                const __m512i codes = _mm512_mask_sub_epi32(values, negative >> (16 * line),
                                                            _mm512_setzero_si512(), values);
                T* dst = tile + stridez * z + stridey * (y + line);
                if constexpr (std::is_same_v<T, float>) {
                    _mm512_storeu_ps(dst, _mm512_mul_ps(_mm512_cvtepi32_ps(codes), _mm512_set1_ps(q)));
                } else {
                    const __m512d first = _mm512_cvtepi32_pd(_mm512_castsi512_si256(codes));
                    const __m512d second = _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64(codes, 1));
                    _mm512_storeu_pd(dst, _mm512_mul_pd(first, _mm512_set1_pd(q)));
                    _mm512_storeu_pd(dst + 8, _mm512_mul_pd(second, _mm512_set1_pd(q)));
                }
            }
        }
    }
}
#endif

} // namespace

template <class T>
uint32_t quantize_morton(T* data, T* scratch, const WaltzConfig& config, uint32_t block_depth, T q, T inv_q,
                         const uint16_t* rank, uint16_t* mag, uint32_t* signs, uint32_t* quant_index,
                         uint32_t* quant_value, uint32_t* strip_counts, uint8_t* active_blocks,
                         uint8_t* wire, size_t* wire_bytes) {
    const size_t sign_words = (size_t(config.num) + 31) / 32;
    const size_t stridez = size_t(config.dimx) * config.dimy;
    const uint32_t blocks_x = (config.dimx + 15) / 16;
    const uint32_t blocks_y = (config.dimy + 15) / 16;
    const uint32_t blocks_z = (config.dimz + block_depth - 1) / block_depth;
    const uint32_t num_strips = blocks_y * blocks_z;

    int bad = 0;
    int32_t* codes = reinterpret_cast<int32_t*>(scratch);
    constexpr uint32_t group_points = 32 * 4096;
    const uint32_t n = config.num;
    const uint32_t groups = (n + group_points - 1) / group_points;
    size_t written = groups * sizeof(uint32_t);
    uint32_t next = 0, origin = 0;

#pragma omp parallel reduction(| : bad)
    {
#pragma omp for schedule(static)
        for (size_t i = 0; i < (wire ? 0 : sign_words); i += 8192)
            std::memset(signs + i, 0, sizeof(uint32_t) * std::min<size_t>(8192, sign_words - i));

#pragma omp for schedule(static)
        for (uint32_t strip = 0; strip < num_strips; ++strip) {
            const uint32_t start_y = strip % blocks_y * 16;
            const uint32_t start_z = strip / blocks_y * block_depth;
            const uint32_t extent_y = std::min(16u, config.dimy - start_y);
            const uint32_t extent_z = std::min(block_depth, config.dimz - start_z);
            const size_t out_start = stridez * start_z + size_t(start_y) * config.dimx * extent_z;
            const size_t offset = stridez * start_z + size_t(start_y) * config.dimx;
            uint32_t outlier_count = 0;
            for (uint32_t z = 0; z < extent_z; ++z) {
                const size_t at = offset + z * stridez;
                bad |= !quantize(data + at, config.dimx * extent_y, q, inv_q, codes + at);
            }

            const uint32_t end = out_start + size_t(config.dimx) * extent_y * extent_z;
            if (wire) {
                uint32_t first_word = (out_start - origin + 31) / 32;
                uint32_t last_word = (end - origin + 31) / 32;
                std::memset(signs + first_word, 0, (last_word - first_word) * sizeof(uint32_t));
            }
            if (!bad) {
                for (uint32_t start_x = 0; start_x < config.dimx; start_x += 16) {
                    const uint32_t extent_x = std::min(16u, config.dimx - start_x);
                    const size_t base = out_start - origin + size_t(start_x) * extent_y * extent_z;
                    const unsigned shape = (extent_x != 16) + 2 * (extent_y != 16) + 4 * (extent_z != block_depth);
                    active_blocks[strip * blocks_x + start_x / 16] = pack_morton_block(
                        codes, offset + start_x, config.dimx, stridez, extent_x, extent_y, extent_z,
                        rank + shape * 8192, mag + base, signs, base, quant_index + out_start,
                        quant_value + out_start, outlier_count);
                }
            }
            strip_counts[strip] = outlier_count;
            if (wire && !bad) {
                // Retire complete groups while the packed coefficients are hot.
                while (next < end && (end == n || end - next >= group_points)) {
                    const uint32_t local = next - origin;
                    const uint32_t points = std::min(group_points, n - next);
                    const uint32_t bytes = encode_morton_group(mag + local, signs + local / 32, points, wire + written);
                    const uint32_t offset = bytes ? uint32_t(written) : UINT32_MAX;
                    std::memcpy(wire + sizeof(offset) * (next / group_points), &offset, sizeof(offset));
                    written += bytes;
                    next += points;
                }
                if (next == end) origin = next;
            }
        }
    }
    if (wire) *wire_bytes = written;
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
static inline void dequantize_strip(T* data, const WaltzConfig& config, uint32_t block_depth, T q, const uint16_t* rank,
                       const uint16_t* mag, const uint32_t* signs, uint8_t* active_blocks, uint32_t strip, uint32_t origin) {
    const size_t stridez = size_t(config.dimx) * config.dimy;
    const uint32_t blocks_x = (config.dimx + 15) / 16;
    const uint32_t blocks_y = (config.dimy + 15) / 16;
    const uint32_t start_y = strip % blocks_y * 16;
    const uint32_t start_z = strip / blocks_y * block_depth;
    const uint32_t ny = std::min(16u, config.dimy - start_y);
    const uint32_t nz = std::min(block_depth, config.dimz - start_z);
    const size_t offset = stridez * start_z + size_t(start_y) * config.dimx * nz;
    T* strip_data = data + stridez * start_z + size_t(start_y) * config.dimx;
    uint32_t zero_width = 0;

    for (uint32_t start_x = 0; start_x < config.dimx; start_x += 16) {
        const uint32_t nx = std::min(16u, config.dimx - start_x);
        const size_t base = offset - origin + size_t(start_x) * ny * nz;
        const unsigned shape = (nx != 16) + 2 * (ny != 16) + 4 * (nz != block_depth);
        const uint16_t* block_ranks = rank + shape * 8192;
        T* tile = strip_data + start_x;
        const uint16_t* block_mag = mag + base;
#ifdef __AVX512F__
        const bool paired = nx == 16 && ny % 2 == 0;
        const bool empty = paired && block_all_zero(block_mag, nx * ny * nz);
#else
        const bool empty = nx == 16 && block_all_zero(block_mag, nx * ny * nz);
#endif
        active_blocks[strip * blocks_x + start_x / 16] = !empty;

        // Coalesce adjacent all-zero X blocks into a single clear per Y line.
        if (zero_width && !empty) {
            zero_tile(tile - zero_width, config.dimx, stridez, zero_width, ny, nz);
            zero_width = 0;
        }
        if (empty) {
            zero_width += 16;
#ifdef __AVX512F__
        } else if (paired && !(base & 31)) {
            decode_morton_avx512(block_ranks, block_mag, signs + base / 32, tile, config.dimx, stridez, ny, nz, q);
#endif
        } else if (!morton_decode(block_ranks, block_mag, signs, base, tile, config.dimx, stridez, nx, ny, nz, q)) {
            for (uint32_t z = 0; z < nz; ++z) {
                for (uint32_t y = 0; y < ny; ++y) {
                    T* dst = tile + z * stridez + y * config.dimx;
                    decode_morton_tail(block_ranks, block_mag, signs, base, dst, 0, nx, q);
                    block_ranks += nx;
                }
            }
        }
    }
    if (zero_width)
        zero_tile(strip_data + config.dimx - zero_width, config.dimx, stridez, zero_width, ny, nz);
}

template <class T>
void dequantize_morton(T* data, const WaltzConfig& config, uint32_t block_depth, T q, const uint16_t* rank,
                       const uint16_t* mag, const uint32_t* signs, uint8_t* active_blocks) {
    const uint32_t blocks_y = (config.dimy + 15) / 16;
    const uint32_t blocks_z = (config.dimz + block_depth - 1) / block_depth;
    const uint32_t num_strips = blocks_y * blocks_z;

#pragma omp parallel for schedule(static)
    for (uint32_t strip = 0; strip < num_strips; ++strip)
        dequantize_strip(data, config, block_depth, q, rank, mag, signs, active_blocks, strip, 0);
}

// Decode complete groups ahead of the current strip. A partially consumed group
// stays in the buffer until the strip and group boundaries coincide.
template <class T>
void decode_morton_stream(T* data, const WaltzConfig& config, uint32_t block_depth, T q, const uint16_t* rank,
                          uint16_t* mag, uint32_t* signs, uint8_t* active_blocks, const uint8_t* wire, size_t bytes) {
    constexpr uint32_t group_points = 32 * 4096;
    const uint32_t n = config.num;
    const uint32_t blocks_y = (config.dimy + 15) / 16;
    const uint32_t blocks_z = (config.dimz + block_depth - 1) / block_depth;
    uint32_t next_group = 0, origin = 0, end = 0;
    size_t consumed = sizeof(uint32_t) * ((n + group_points - 1) / group_points);
    for (uint32_t strip = 0; strip < blocks_y * blocks_z; ++strip) {
        const uint32_t ny = std::min(16u, config.dimy - (strip % blocks_y) * 16);
        const uint32_t nz = std::min(block_depth, config.dimz - (strip / blocks_y) * block_depth);
        end += config.dimx * ny * nz;
        const uint32_t limit = (end + group_points - 1) / group_points;
        if (limit > next_group) {
            consumed += decode_morton_groups(wire, bytes, n, mag, signs, next_group, limit, origin);
            next_group = limit;
        }
        dequantize_strip(data, config, block_depth, q, rank, mag, signs, active_blocks, strip, origin);
        if (end == next_group * group_points) origin = end;
    }
    if (consumed != bytes) throw std::runtime_error("invalid Clip1 group extent");
}

template void decode_morton_stream(float*, const WaltzConfig&, uint32_t, float, const uint16_t*,
                                   uint16_t*, uint32_t*, uint8_t*, const uint8_t*, size_t);
template void decode_morton_stream(double*, const WaltzConfig&, uint32_t, double, const uint16_t*,
                                   uint16_t*, uint32_t*, uint8_t*, const uint8_t*, size_t);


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
                const unsigned shape = (nx != 16) + 2 * (ny != 16) + 4 * (nz != block_depth);
                const uint16_t* block_ranks = rank + shape * 8192;
                bool any_nonzero = false;
                for (uint32_t z = 0; z < nz; ++z) {
                    size_t at = (start_z + z) * stridez + size_t(start_y) * config.dimx + start_x;
                    for (uint32_t y = 0; y < ny; ++y, at += config.dimx) {
                        for (uint32_t x = 0; x < nx; ++x)
                            any_nonzero |= fn(at + x, base + block_ranks[x]);
                        block_ranks += nx;
                    }
                }
                active_blocks[block_index++] = any_nonzero;
                base += size_t(nx) * ny * nz;
            }
        }
    }
}

template <class T>
uint32_t quantize_morton(T* data, T*, const WaltzConfig& config, uint32_t block_depth, T q, T inv_q,
                         const uint16_t* rank, uint16_t* mag, uint32_t* signs, uint32_t* quant_index,
                         uint32_t* quant_value, uint32_t*, uint8_t* active_blocks, uint8_t*, size_t*) {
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
                                  const uint16_t*, uint16_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint8_t*, uint8_t*, size_t*);
template void dequantize_morton(float*, const WaltzConfig&, uint32_t, float, const uint16_t*,
                                const uint16_t*, const uint32_t*, uint8_t*);

template uint32_t quantize_morton(double*, double*, const WaltzConfig&, uint32_t, double, double,
                                  const uint16_t*, uint16_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint8_t*, uint8_t*, size_t*);
template void dequantize_morton(double*, const WaltzConfig&, uint32_t, double, const uint16_t*,
                                const uint16_t*, const uint32_t*, uint8_t*);

} // namespace waltz_cpu_detail
