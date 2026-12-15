#pragma once
#include "waltz_cpu.h"
#include "transform.hpp"
namespace waltz_cpu_detail {
enum class Isa { Scalar, Avx2, Avx512 };
Isa best_isa() noexcept;
}
