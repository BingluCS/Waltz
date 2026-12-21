#pragma once

#include "types.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace WALTZ {

template<class T> constexpr waltz_type sample_type() {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "Waltz supports float and double samples");
    return std::is_same_v<T, float> ? FP32 : FP64;
}

} // namespace WALTZ
#endif

/* X varies fastest. For 2D set dimz=1 and ndims=2. num is dimx*dimy*dimz. */
typedef struct WaltzConfig {
    uint32_t dimx, dimy, dimz;
    uint8_t ndims;
    uint64_t num;
    waltz_type type;
    waltz_error_mode errorBoundMode;
    double absErrorBound, relErrorBound;
    waltz_cpu_backend backend;  /* CPU only. Zero selects automatic dispatch. */

#ifdef __cplusplus
    WaltzConfig() : dimx(1), dimy(1), dimz(1), ndims(0), num(0), type(FP32),
                    errorBoundMode(WALTZ_ABS), absErrorBound(0), relErrorBound(0),
                    backend(WALTZ_CPU_AUTO) {}

    WaltzConfig(uint64_t x, uint64_t y) : WaltzConfig(x, y, 1) {
        ndims = 2;
    }

    WaltzConfig(uint64_t x, uint64_t y, uint64_t z) : WaltzConfig() {
        if (!x || !y || !z || x > (UINT32_MAX / 2u) / y / z)
            throw std::invalid_argument("Invalid Waltz dimensions");
        dimx = uint32_t(x);
        dimy = uint32_t(y);
        dimz = uint32_t(z);
        ndims = 3;
        num = x * y * z;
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
#endif
} WaltzConfig;

#ifdef __cplusplus
static_assert(std::is_standard_layout_v<WaltzConfig> && std::is_trivially_copyable_v<WaltzConfig>);
#endif
