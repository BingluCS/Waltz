#include "backend.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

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
bool finite_one(T value) noexcept {
    if constexpr (sizeof(T) == 4) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000);
    } else {
        std::uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
    }
}

template <class T>
bool scalar_repairs(const T* original, const T* reconstructed, std::uint32_t begin,
                      std::uint32_t n, double bound, std::uint32_t* indices,
                      T* errors, std::uint32_t& count) noexcept {
    const T native_bound = T(bound);
    for (std::uint32_t i = begin; i < n; ++i) {
        T value = reconstructed[i];
        const T error = value - original[i];
        if (!finite_one(value) || !finite_one(error)) return false;
        if (std::fabs(error) > native_bound) {
            indices[count] = i;
            errors[count++] = error;
            value = value - error;
        }
        if (!finite_one(value) || !within_bound(double(value), double(original[i]), bound)) return false;
    }
    return true;
}

template <class T>
bool scalar_finite(const T* values, std::uint32_t begin, std::uint32_t n) noexcept {
    for (std::uint32_t i = begin; i < n; ++i) if (!finite_one(values[i])) return false;
    return true;
}

#ifdef __AVX2__
struct alignas(32) Mask8 {
    std::int32_t lanes[256][8]{};
    std::uint8_t count[256]{};
};
constexpr Mask8 make_mask8() {
    Mask8 table{};
    for (unsigned mask = 0; mask < 256; ++mask) {
        unsigned count = 0;
        for (unsigned lane = 0; lane < 8; ++lane)
            if (mask & (1U << lane)) table.lanes[mask][count++] = std::int32_t(lane);
        table.count[mask] = std::uint8_t(count);
    }
    return table;
}
struct alignas(32) Mask4 {
    std::int32_t lanes[16][4]{};
    std::int32_t words[16][8]{};
    std::uint8_t count[16]{};
};
constexpr Mask4 make_mask4() {
    Mask4 table{};
    for (unsigned mask = 0; mask < 16; ++mask) {
        unsigned count = 0;
        for (unsigned lane = 0; lane < 4; ++lane) if (mask & (1U << lane)) {
            table.lanes[mask][count] = std::int32_t(lane);
            table.words[mask][2 * count] = std::int32_t(2 * lane);
            table.words[mask][2 * count + 1] = std::int32_t(2 * lane + 1);
            ++count;
        }
        table.count[mask] = std::uint8_t(count);
    }
    return table;
}
constexpr Mask8 masks8 = make_mask8();
constexpr Mask4 masks4 = make_mask4();

inline bool finite8(__m256 values) noexcept {
    const __m256i exponent = _mm256_set1_epi32(0x7f800000);
    const __m256i bad = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(values), exponent), exponent);
    return !_mm256_movemask_ps(_mm256_castsi256_ps(bad));
}
inline bool finite4(__m256d values) noexcept {
    const __m256i exponent = _mm256_set1_epi64x(INT64_C(0x7ff0000000000000));
    const __m256i bad = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(values), exponent), exponent);
    return !_mm256_movemask_pd(_mm256_castsi256_pd(bad));
}

bool vector_repairs(const float* original, const float* reconstructed, std::uint32_t n,
                          double bound, std::uint32_t* indices, float* errors,
                          std::uint32_t& count) noexcept {
    const float native_bound = float(bound);
    const __m256 patch_bound = _mm256_set1_ps(native_bound);
    const __m256 safe_bound = _mm256_set1_ps(native_bound > 0 ? native_bound : std::numeric_limits<float>::denorm_min());
    const __m256 sign_clear = _mm256_castsi256_ps(_mm256_set1_epi32(INT32_MAX));
    const __m256i lane_indices = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const std::uint32_t end = n & ~std::uint32_t(7);
    std::uint32_t i = 0;
    for (; i < end; i += 8) {
        const __m256 source = _mm256_loadu_ps(original + i);
        const __m256 reconstructed_value = _mm256_loadu_ps(reconstructed + i);
        const __m256 error = _mm256_sub_ps(reconstructed_value, source);
        if (!finite8(reconstructed_value) || !finite8(error)) return false;
        const __m256 magnitude = _mm256_and_ps(error, sign_clear);
        const __m256 patch = _mm256_cmp_ps(magnitude, patch_bound, _CMP_GT_OQ);
        const unsigned patch_mask = unsigned(_mm256_movemask_ps(patch));
        __m256 value = reconstructed_value, check_error = error;
        if (patch_mask) {
            // Unpatched lanes subtract +0, which preserves even -0 under the
            // required nearest-even mode; patched lanes perform native rec-e.
            value = _mm256_sub_ps(value, _mm256_and_ps(error, patch));
            if (!finite8(value)) return false;
            check_error = _mm256_sub_ps(value, source);
        }
        const __m256 check_magnitude = _mm256_and_ps(check_error, sign_clear);
        unsigned uncertain = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(check_magnitude, safe_bound, _CMP_NLT_UQ)));
        if (uncertain) {
            // Under nearest-even, native |difference| < float(bound) implies
            // exact |difference| <= bound: the previous float's rounding cell
            // ends no later than the lower cell edge of float(bound). For an
            // underflowed native bound only exact native zero is accepted.
            // All other lanes use the scalar TwoDiff test, not an epsilon.
            float values[8];
            _mm256_storeu_ps(values, value);
            do {
                const unsigned lane = unsigned(__builtin_ctz(uncertain));
                if (!within_bound(double(values[lane]), double(original[i + lane]), bound)) return false;
                uncertain &= uncertain - 1;
            } while (uncertain);
        }
        if (patch_mask) {
            const __m256i at = _mm256_add_epi32(_mm256_set1_epi32(std::int32_t(i)), lane_indices);
            const __m256i permutation = _mm256_load_si256(reinterpret_cast<const __m256i*>(masks8.lanes[patch_mask]));
            const __m256i packed_at = _mm256_permutevar8x32_epi32(at, permutation);
            const __m256 packed_error = _mm256_permutevar8x32_ps(error, permutation);
            // count<=i and i+8<=n: complete stores remain within n-entry
            // capacity, including spare lanes after the logical count.
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(indices + count), packed_at);
            _mm256_storeu_ps(errors + count, packed_error);
            count += masks8.count[patch_mask];
        }
    }
    return scalar_repairs(original, reconstructed, i, n, bound, indices, errors, count);
}

bool vector_repairs(const double* original, const double* reconstructed, std::uint32_t n,
                          double bound, std::uint32_t* indices, double* errors,
                          std::uint32_t& count) noexcept {
    const __m256d patch_bound = _mm256_set1_pd(bound);
    const __m256d sign_clear = _mm256_castsi256_pd(_mm256_set1_epi64x(INT64_MAX));
    const __m128i lane_indices = _mm_setr_epi32(0, 1, 2, 3);
    const std::uint32_t end = n & ~std::uint32_t(3);
    std::uint32_t i = 0;
    for (; i < end; i += 4) {
        const __m256d source = _mm256_loadu_pd(original + i);
        const __m256d reconstructed_value = _mm256_loadu_pd(reconstructed + i);
        const __m256d error = _mm256_sub_pd(reconstructed_value, source);
        if (!finite4(reconstructed_value) || !finite4(error)) return false;
        const __m256d magnitude = _mm256_and_pd(error, sign_clear);
        const __m256d patch = _mm256_cmp_pd(magnitude, patch_bound, _CMP_GT_OQ);
        const unsigned patch_mask = unsigned(_mm256_movemask_pd(patch));
        __m256d value = reconstructed_value, check_error = error;
        if (patch_mask) {
            value = _mm256_sub_pd(value, _mm256_and_pd(error, patch));
            if (!finite4(value)) return false;
            check_error = _mm256_sub_pd(value, source);
        }
        const __m256d check_magnitude = _mm256_and_pd(check_error, sign_clear);
        unsigned uncertain = unsigned(_mm256_movemask_pd(_mm256_cmp_pd(check_magnitude, patch_bound, _CMP_NLT_UQ)));
        if (uncertain) {
            double values[4];
            _mm256_storeu_pd(values, value);
            do {
                const unsigned lane = unsigned(__builtin_ctz(uncertain));
                if (!within_bound(values[lane], original[i + lane], bound)) return false;
                uncertain &= uncertain - 1;
            } while (uncertain);
        }
        if (patch_mask) {
            const __m128i at = _mm_add_epi32(_mm_set1_epi32(std::int32_t(i)), lane_indices);
            const __m128i permutation = _mm_load_si128(reinterpret_cast<const __m128i*>(masks4.lanes[patch_mask]));
            const __m256i words = _mm256_load_si256(reinterpret_cast<const __m256i*>(masks4.words[patch_mask]));
            const __m128i packed_at = _mm_castps_si128(_mm_permutevar_ps(_mm_castsi128_ps(at), permutation));
            const __m256i packed_error = _mm256_permutevar8x32_epi32(_mm256_castpd_si256(error), words);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(indices + count), packed_at);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(errors + count), packed_error);
            count += masks4.count[patch_mask];
        }
    }
    return scalar_repairs(original, reconstructed, i, n, bound, indices, errors, count);
}

bool vector_finite(const float* values, std::uint32_t n) noexcept {
    const std::uint32_t end = n & ~std::uint32_t(7);
    std::uint32_t i = 0;
    for (; i < end; i += 8) if (!finite8(_mm256_loadu_ps(values + i))) return false;
    return scalar_finite(values, i, n);
}
bool vector_finite(const double* values, std::uint32_t n) noexcept {
    const std::uint32_t end = n & ~std::uint32_t(3);
    std::uint32_t i = 0;
    for (; i < end; i += 4) if (!finite4(_mm256_loadu_pd(values + i))) return false;
    return scalar_finite(values, i, n);
}
#endif

} // namespace

template<class T>
bool collect_repairs(const T* original, const T* reconstructed, uint32_t n, double bound,
                     uint32_t* indices, T* errors, uint32_t* count) noexcept {
    if (!count) return false;
    *count = 0;
    if (!n) return true;
    if (!original || !reconstructed || !indices || !errors || !(bound > 0) ||
        !finite_one(bound) || !environment_ok()) return false;
#ifdef __AVX2__
    return vector_repairs(original, reconstructed, n, bound, indices, errors, *count);
#else
    return scalar_repairs(original, reconstructed, 0, n, bound, indices, errors, *count);
#endif
}

// Also used for SIMD chunks with a difference on the rounded error bound.
template<class T>
static bool scalar_pwe(const T *input, const T *reconstructed, uint32_t begin, uint32_t end,
                double bound, uint32_t *indices, T *errors, uint32_t& count) {
    count = 0;
    const T threshold = T(bound);
    for (uint32_t i = begin; i < end; ++i) {
        const T value = reconstructed[i], error = value - input[i], magnitude = std::fabs(error);
        if (!std::isfinite(error)) return false;
        if (magnitude < threshold ||
            (magnitude == threshold && within_bound(double(value), double(input[i]), bound)))
            continue;
        if (!within_bound(double(T(value - error)), double(input[i]), bound))
            return false;
        indices[count] = i;
        errors[count++] = error;
    }
    return true;
}

template<class T>
uint32_t collect_pwe(const T *input, const T *reconstructed, uint32_t n, double bound, Buffers<T> b) {
    uint32_t num_pwe = 0;
#ifdef __AVX2__
    // Each chunk writes to its own slice, then the slices are compacted in input order.
    constexpr uint32_t chunk = 65536;
    std::vector<uint32_t> counts((size_t(n) + chunk - 1) / chunk);
    int bad = 0;
#pragma omp parallel for schedule(static) reduction(| : bad)
    for (size_t j = 0; j < counts.size(); ++j) {
        const uint32_t off = j * chunk;
        const uint32_t len = std::min(chunk, n - off);
        uint32_t *indices = b.pidx + off;
        T *errors = b.errors + off;
        uint32_t count = 0;
        if (collect_repairs(input + off, reconstructed + off, len, bound, indices, errors, &count)) {
            for (uint32_t i = 0; i < count; ++i) indices[i] += off;
        } else {
            bad |= !scalar_pwe(input, reconstructed, off, off + len, bound, indices, errors, count);
        }
        counts[j] = count;
    }
    if (bad) throw std::runtime_error("nonfinite or unrecoverable repair");
    for (size_t j = 0; j < counts.size(); ++j) {
        const uint32_t count = counts[j];
        if (!count) continue;
        std::memmove(b.pidx + num_pwe, b.pidx + j * chunk, count * sizeof(uint32_t));
        std::memmove(b.errors + num_pwe, b.errors + j * chunk, count * sizeof(T));
        num_pwe += count;
    }
#else
    if (!scalar_pwe(input, reconstructed, 0, n, bound, b.pidx, b.errors, num_pwe))
        throw std::runtime_error("nonfinite or unrecoverable repair");
#endif
    return num_pwe;
}

template<class T>
bool all_finite(const T* values, uint32_t n) noexcept {
    if (!n) return true;
    if (!values) return false;
#ifdef __AVX2__
    return vector_finite(values, n);
#else
    return scalar_finite(values, 0, n);
#endif
}

template bool collect_repairs(const float*, const float*, uint32_t, double, uint32_t*, float*, uint32_t*) noexcept;
template bool collect_repairs(const double*, const double*, uint32_t, double, uint32_t*, double*, uint32_t*) noexcept;
template uint32_t collect_pwe(const float*, const float*, uint32_t, double, Buffers<float>);
template uint32_t collect_pwe(const double*, const double*, uint32_t, double, Buffers<double>);
template bool all_finite(const float*, uint32_t) noexcept;
template bool all_finite(const double*, uint32_t) noexcept;

} // namespace waltz_cpu_detail
