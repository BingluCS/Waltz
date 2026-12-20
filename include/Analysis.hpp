#pragma once

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace WALTZ {

struct Analysis {
    double min, max, range;
    double max_error;
    double max_relative_error;  // Maximum absolute error divided by input range.
    double mse, psnr, nrmse;
    double cr;
    std::size_t max_error_index; // First occurrence in the flat array.
};

// Compare two finite host arrays. Pass the complete archive size in bytes for CR.
// A constant input has no range-normalized metrics. An omitted size has no CR.
// Both cases return NaN for the unavailable values.
template <class T>
Analysis analyze(const T* original, const T* decoded, std::size_t n, std::size_t archive_bytes = 0) {
    if (!n || !original || !decoded)
        throw std::invalid_argument("analyze requires two nonempty arrays");

    // Widen both samples before subtraction, including for opposite FP32 extrema.
    long double lo = original[0], hi = original[0], maximum = 0, squared = 0;
    std::size_t index = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const long double x = original[i], y = decoded[i];
        if (!std::isfinite(x) || !std::isfinite(y))
            throw std::invalid_argument("analyze requires finite samples");
        if (x < lo) lo = x;
        if (x > hi) hi = x;
        const long double error = std::fabs(x - y);
        if (error > maximum) {
            maximum = error;
            index = i;
        }
        squared += error * error;
    }

    constexpr double na = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    const long double range = hi - lo, mse = squared / n;
    if (!std::isfinite(range) || !std::isfinite(mse) || (maximum > 0 && mse == 0))
        throw std::overflow_error("Analysis exceeds the host floating-point range");
    // Normalize before narrowing. For example, a finite FP64 residual can have
    // a square greater than DBL_MAX while PSNR is still well defined.
    const auto metric = [](long double value) {
        return value > std::numeric_limits<double>::max()
            ? std::numeric_limits<double>::infinity() : static_cast<double>(value);
    };
    const double cr = archive_bytes ? static_cast<double>(n) * sizeof(T) / archive_bytes : na;
    Analysis result{double(lo), double(hi), metric(range), metric(maximum), na, metric(mse), na, na, cr, index};
    if (range > 0) {
        result.max_relative_error = metric(maximum / range);
        result.nrmse = metric(std::sqrt(mse) / range);
        result.psnr = mse == 0 ? inf : double(20 * std::log10(range) - 10 * std::log10(mse));
    }
    return result;
}

} // namespace WALTZ

// Keep the command-line report format for existing callers.
template <class T>
void statistic(const T* original, const T* decoded, std::size_t n) {
    const auto a = WALTZ::analyze(original, decoded, n);
    std::printf("  Max_E  = %.15lf, idx = %zu\n", a.max_error, a.max_error_index);
    if (a.range == 0) {
        std::printf("  Max_RE, PSNR, NRMSE = N/A (constant input)\n");
        return;
    }
    std::printf("  Max_RE = %G\n", a.max_relative_error);
    std::printf("  PSNR = %.7lf, NRMSE = %.10G\n", a.psnr, a.nrmse);
}
