#pragma once
#include <algorithm>
#include "../include/utils/Constant.hpp"

namespace WALTZ::constant {

// The public API receives an absolute bound, so zero alone is insufficient
// evidence of a constant. Validate the entire field only on this path.
template<class T>
__global__ void encode(const T* input, unsigned char* dst, unsigned n, dim3 dims, unsigned* invalid) {
    const T first = input[0];
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) pack(dst, first, dims.x, dims.y, dims.z);
    bool bad = !isfinite(first);
    for (unsigned i = tid; i < n; i += blockDim.x * gridDim.x)
        bad |= input[i] != first;
    if (bad) atomicExch(invalid, 1U);
}

template<class T>
__global__ void fill(T* output, unsigned n, T value) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        output[i] = value;
}

inline unsigned blocks(unsigned n) {
    return std::min(4096U, (n - 1) / 256 + 1);
}
} // namespace WALTZ::constant
