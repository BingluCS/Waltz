#pragma once
#include <cmath>
#include "runtime.hpp"
struct waltz_cpu_workspace {
    void *memory;
    size_t capacity;
    uint16_t rank[8 * 8192];
    uint32_t nx, ny, nz, bz;
    char error[256];
};

namespace waltz_cpu_detail {
template <class T> struct Buffers {
    T *data, *scratch, *errors;
    uint16_t *mag;
    uint32_t *sign, *qidx, *qval, *pidx;
    uint8_t *seen;
};
inline bool within_bound(double a, double b, double bound) {
    // Compare the exact native difference to the double bound, independently
    // of whether the host long double has 64, 80, or 128 bits. TwoDiff's tail
    // matters only when the rounded high part equals the bound.
    double high = a - b, magnitude = std::fabs(high);
    if (!std::isfinite(high) || magnitude > bound) return false;
    if (magnitude < bound) return true;
    double bv = a - high, av = high + bv, br = bv - b, ar = a - av, low = ar + br;
    return !((high > 0 && low > 0) || (high < 0 && low < 0));
}

template <class T> struct Backend {
    using Shape = waltz_cpu::Shape;
    void (*forward)(waltz_cpu_workspace &, Buffers<T>, Shape, uint32_t, int, int, bool, const T *, T, T,
                    double, uint32_t &, uint32_t &);
    void (*restore)(waltz_cpu_workspace &, Buffers<T>, Shape, uint32_t, T);
    void (*inverse)(Buffers<T>, Shape, int, int, bool, T *);
    size_t (*extrema)(const T *, size_t, T &, T &);
};
namespace avx2 {
template <class T> Backend<T> kernels();
}
namespace avx512 {
template <class T> Backend<T> kernels();
}
template <class T> static Backend<T> select_backend(waltz_cpu_backend request) {
#if WALTZ_X86
    if (request != WALTZ_CPU_SCALAR) {
        const Isa isa = best_isa();
#if WALTZ_HAS_WIDE
        if (request == WALTZ_CPU_AUTO && isa == Isa::Avx512) return avx512::kernels<T>();
#endif
        if (isa != Isa::Scalar) return avx2::kernels<T>();
    }
#endif
    return {};
}
}
