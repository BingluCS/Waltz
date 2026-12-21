#pragma once

#include <cfenv>
#include <cmath>
#include <stdexcept>

namespace WALTZ::detail {

// Host-side calculations use round-to-nearest and gradual underflow. Restore
// the calling thread's rounding, exception flags and denormal controls on exit.
class FPGuard {
    std::fenv_t saved;
public:
    FPGuard() {
        if (std::fegetenv(&saved))
            throw std::runtime_error("Cannot save floating-point environment");
        if (std::fesetenv(FE_DFL_ENV)) {
            std::fesetenv(&saved);
            throw std::runtime_error("Cannot set default floating-point environment");
        }
    }
    ~FPGuard() { std::fesetenv(&saved); }
    FPGuard(const FPGuard&) = delete;
    FPGuard& operator=(const FPGuard&) = delete;
};

// Extrema must be converted to double within the guard, including FP32
// subnormals. Equal extrema can have opposite zero signs after reduction.
inline double checked_range(double minimum, double maximum) {
    if (!std::isfinite(minimum) || !std::isfinite(maximum) || maximum < minimum)
        throw std::invalid_argument("Invalid field extrema");
    const double range = minimum == maximum ? 0.0 : maximum - minimum;
    if (!std::isfinite(range)) throw std::range_error("Field range exceeds double");
    return range;
}

inline double absolute_bound(double rel, double range) {
    const double bound = rel * range;
    if (!std::isfinite(bound) || (range != 0 && bound == 0))
        throw std::range_error("REL bound is outside the absolute error range");
    return bound;
}

} // namespace WALTZ::detail
