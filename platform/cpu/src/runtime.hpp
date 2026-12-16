#pragma once
#include "waltz_cpu.h"
#include "transform.hpp"
namespace waltz_cpu_detail {
enum class Isa { Scalar, Avx2, Avx512 };
Isa best_isa() noexcept;
}

#ifdef _OPENMP
#include <omp.h>
#else
constexpr int omp_get_max_threads() {
    return 1;
}
constexpr int omp_get_thread_num() {
    return 0;
}
#endif
