#pragma once

#include "types.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace WALTZ {

template<class T> constexpr waltz_type sample_type() {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "Waltz supports float and double samples");
    return std::is_same_v<T, float> ? FP32 : FP64;
}

struct Config {
    // X is contiguous. Explicit rank preserves singleton axes, even (x,y,1).
    uint32_t dimx = 1, dimy = 1, dimz = 1;
    uint8_t ndims = 0;
    uint64_t num = 0;
    waltz_type type = FP32;
    waltz_error_mode errorBoundMode = WALTZ_ABS;
    double absErrorBound = 0;
    double relErrorBound = 0;

    Config() = default;
    template<class... Dims, std::enable_if_t<(std::is_integral_v<Dims> && ...), int> = 0>
    explicit Config(Dims... dims) {
        const uint64_t extents[] = {static_cast<uint64_t>(dims)...};
        setDims(extents, extents + sizeof...(dims));
    }

    template<class Iter> uint64_t setDims(Iter first, Iter last) {
        uint32_t d[3] = {1, 1, 1};
        uint8_t rank = 0;
        uint64_t count = 1;
        for (; first != last; ++first) {
            const uint64_t n = static_cast<uint64_t>(*first);
            if (rank == 3 || !n || n > UINT32_MAX)
                throw std::invalid_argument("Expected two or three positive uint32 dimensions");
            if (count > UINT64_MAX / n)
                throw std::overflow_error("Waltz element count overflow");
            d[rank++] = static_cast<uint32_t>(n);
            count *= n;
        }
        if (rank < 2) throw std::invalid_argument("Waltz requires a 2D or 3D shape");
        ndims = rank;
        dimx = d[0];
        dimy = d[1];
        dimz = d[2];
        return num = count;
    }

    // Decode only uses the shape and sample type. The error bound is stored
    // in the archive and need not be supplied by a reader.
    void validateShape() const {
        if (type != FP32 && type != FP64)
            throw std::invalid_argument("Waltz requires FP32 or FP64");
        if ((ndims != 2 && ndims != 3) || (ndims == 2 && dimz != 1) ||
            !dimx || !dimy || !dimz || uint64_t(dimx) * dimy > (UINT32_MAX / 2u) / dimz ||
            num != uint64_t(dimx) * dimy * dimz)
            throw std::invalid_argument("Invalid Waltz shape or element count");
        if (num > SIZE_MAX / unsigned(type))
            throw std::overflow_error("Waltz field exceeds address space");
    }

    template<class T> void checkType() const {
        if (type != sample_type<T>())
            throw std::invalid_argument("Buffer type disagrees with Config::type");
    }

    // For a validated shape. validateShape() checks the product fits size_t.
    size_t bytes() const noexcept { return size_t(num) * unsigned(type); }

    void validate() const {
        validateShape();
        if (errorBoundMode == WALTZ_ABS) {
            if (!std::isfinite(absErrorBound) || absErrorBound < 0)
                throw std::invalid_argument("ABS must be finite and nonnegative");
        } else if (errorBoundMode != WALTZ_REL || !std::isfinite(relErrorBound) || relErrorBound <= 0) {
            throw std::invalid_argument("Expected ABS or a finite, positive REL bound");
        }
    }

    Config resolved(double minimum, double maximum) const;
};

namespace detail {
// Backends validate the REL configuration before scanning the input.
inline Config resolve_relative(Config c, double minimum, double maximum) {
    if (!std::isfinite(minimum) || !std::isfinite(maximum) || maximum < minimum)
        throw std::invalid_argument("Invalid field extrema");
    c.errorBoundMode = WALTZ_ABS;
    c.absErrorBound = c.relErrorBound * (maximum - minimum);
    if (!std::isfinite(c.absErrorBound) || (minimum != maximum && c.absErrorBound == 0))
        throw std::range_error("REL bound is outside the absolute error range");
    return c;
}
} // namespace detail

inline Config Config::resolved(double minimum, double maximum) const {
    validate();
    return errorBoundMode == WALTZ_ABS ? *this : detail::resolve_relative(*this, minimum, maximum);
}

} // namespace WALTZ
