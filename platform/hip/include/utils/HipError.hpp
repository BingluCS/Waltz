#pragma once

#include <hip/hip_runtime.h>
#include <stdexcept>

namespace WALTZ {
inline void check_hip(hipError_t status) {
    if (status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
}
} // namespace WALTZ
