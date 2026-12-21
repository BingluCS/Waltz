#pragma once

#include "waltz.hpp"
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif

template<class T, class Range>
void check_value_range(Range range) {
    std::vector<T> storage(32770, T(1));
    T* x = storage.data() + 1; // No vector alignment required.
    for (size_t n : {1, 3, 4, 7, 8, 9, 15, 16, 17, 64, 65, 32769}) {
        x[0] = T(-3);
        x[n - 1] = T(9);
        if (range(x, n) != (n == 1 ? 0.0 : 12.0))
            throw std::runtime_error("Incorrect value range");
        x[n - 1] = T(1);
    }
    x[0] = T(-0.0);
    x[1] = T(0);
    const double zero = range(x, 2);
    if (zero != 0 || std::signbit(zero)) throw std::runtime_error("Expected positive zero");
    for (size_t i : {0, 7, 16, 63, 64}) {
        x[i] = T(-7);
        if (range(x, 65) != 8.0) throw std::runtime_error("Missed interior minimum");
        x[i] = T(9);
        if (range(x, 65) != 9.0) throw std::runtime_error("Missed interior maximum");
        x[i] = std::numeric_limits<T>::quiet_NaN();
        bool rejected = false;
        try { range(x, 65); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Accepted NaN in value_range");
        x[i] = T(1);
    }
}

// Compare the public result by bits, including signed zero and subnormals.
template<class T, class Resolve>
void check_relative_bounds(Resolve resolve) {
    WALTZ::Config c(2, 1);
    c.type = WALTZ::sample_type<T>();
    c.errorBoundMode = WALTZ_REL;
    const auto check = [&](T lo, T hi, double rel, double expected) {
        c.relErrorBound = rel;
        const T data[] = {lo, hi};
        const auto result = resolve(c, data);
        if (result.errorBoundMode != WALTZ_ABS ||
            std::memcmp(&expected, &result.absErrorBound, sizeof(double)))
            throw std::runtime_error("REL resolution depends on the caller's FP environment");
    };

    std::fenv_t saved;
    if (std::fegetenv(&saved) || std::fesetround(FE_UPWARD))
        throw std::runtime_error("Cannot set test rounding mode");
#if defined(__SSE__)
    constexpr unsigned flush = (1u << 15) | (1u << 6); // FTZ and DAZ
    _mm_setcsr(_mm_getcsr() | flush);
#endif
    check(T(1), T(8), 1e-4, 0.0007);
    check(T(0), T(-0.0), 1.0, 0.0);
    constexpr double smallest = std::numeric_limits<T>::denorm_min();
    constexpr double half_min = double(std::numeric_limits<T>::min()) * 0.5;
    check(T(0), std::numeric_limits<T>::denorm_min(), 1.0, smallest);
    check(T(0), std::numeric_limits<T>::min(), 0.5, half_min);
    bool rejected = false;
    try {
        check(T(0), std::numeric_limits<T>::infinity(), 1.0, 0.0);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    bool restored = std::fegetround() == FE_UPWARD;
#if defined(__SSE__)
    restored = restored && (_mm_getcsr() & flush) == flush;
#endif
    std::fesetenv(&saved);
    if (!rejected || !restored)
        throw std::runtime_error("Invalid extrema or caller FP environment mishandled");
}
