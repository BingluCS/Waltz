#pragma once

#include <cuda_runtime.h>
#include "format/PackedPwe.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

// The shared CLI and tests use the selected backend.
#define WALTZ_GPU(name) cuda##name
#define WALTZ_GPU_API(name) Waltz_cuda_##name

struct WaltzConfig;

namespace WALTZ::gpu {
using Stream = cudaStream_t;
using Event = cudaEvent_t;
using Error = cudaError_t;

// The CLI already has the header in host memory.
template <class T>
size_t decompress(const WaltzConfig& config, const char* archive, size_t bytes,
                  T* output, Stream stream, const void* host_archive = nullptr);

inline void check(Error status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct Timer {
    Event beg, end;
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
    Timer() {
        check(cudaEventCreate(&beg));
        const auto status = cudaEventCreate(&end);
        if (status != cudaSuccess) {
            (void)cudaEventDestroy(beg);
            check(status);
        }
    }
    ~Timer() {
        (void)cudaEventDestroy(beg);
        (void)cudaEventDestroy(end);
    }
    void start(Stream stream) {
        check(cudaEventRecord(beg, stream));
    }
    void record_stop(Stream stream) {
        check(cudaEventRecord(end, stream));
    }
    double elapsed_ready() {
        float ms;
        check(cudaEventElapsedTime(&ms, beg, end));
        return ms;
    }
};
} // namespace WALTZ::gpu

namespace CDF97 {
template <typename T>
WALTZ::gpu::Error set_quant_params(uint16_t* mag, uint32_t* signs, T* coefficients,
                                   const uint16_t* rank, const dim3& dims, uint32_t block_depth,
                                   double quantum, uint32_t* quant_index, int32_t* quant_value,
                                   unsigned int* num_quant_outliers, uint32_t quant_capacity,
                                   WALTZ::gpu::Stream stream);
} // namespace CDF97

namespace WALTZ::allhalo {

enum class CoefficientLayout { Compression, Decode };

template <class T, bool Regular>
void dwt2d(const T* input, T* data, T* scratch, const dim3& dims, int lxy, gpu::Stream stream);

template <class T, bool Regular>
void dwt3d(const T* input, T* data, T* scratch, T* coefficients, const dim3& dims,
           int lxy, int lz, bool dyadic, gpu::Stream stream);

template <CoefficientLayout Layout, class T, class Final>
void idwt2d(T* coefficients, T* data, T* scratch, const dim3& dims, int lxy,
            const Final& final, const uint32_t* active_blocks, uint32_t block_depth, gpu::Stream stream);

template <CoefficientLayout Layout, class T, class Final>
void idwt3d(T* coefficients, T* data, T* scratch, const dim3& dims, int lxy, int lz, bool dyadic,
            const Final& final, const uint32_t* active_blocks, uint32_t block_depth, gpu::Stream stream);

template <class T>
struct Store {
    T* output;
    __device__ __forceinline__ void operator()(T v, size_t i) const { output[i] = v; }
    __device__ __forceinline__ void operator()(T v, size_t i, int, int, int) const { output[i] = v; }
};

inline dim3 shrink(dim3 active, int axes) {
    if (axes != 1) {
        active.x = (active.x + 1) / 2;
        active.y = (active.y + 1) / 2;
    }
    if (axes != 2) active.z = (active.z + 1) / 2;
    return active;
}

} // namespace WALTZ::allhalo

namespace WALTZ::native_repairs {

template <class T>
struct Emit {
    const T* input;
    double bound;
    T native_bound;
    unsigned* num_pwe;
    uint32_t* pwe_index;
    T* pwe_error;
    unsigned pwe_capacity;
    unsigned* invalid;

    __device__ void operator()(T value, size_t i) const;
    __device__ void check(T value, T ref, size_t i) const;
};

} // namespace WALTZ::native_repairs

namespace WALTZ::lossless {

void wzp_encode(const uint16_t* mag, const uint32_t* signs, uint32_t n, uint8_t* wzp_data,
                uint8_t* wzp_work, uint32_t* wzp_bytes, gpu::Stream stream);

template <class T>
void wzp_decode(const void* wzp_data, uint32_t n, uint32_t payload_bytes, T* coefficients, const uint32_t* offsets, T q,
                const dim3& dims, uint32_t block_depth, T* coarse, gpu::Stream stream,
                uint32_t* active_blocks = nullptr);

// Route low-octant coefficients to the coarse workspace for out-of-place Dyadic synthesis.
template <class T>
__device__ __forceinline__ T* dyadic_coefficient(T* coefficients, T* coarse, const dim3& dims, uint32_t pos) {
    const uint32_t yz = pos / dims.x;
    const uint32_t z = yz / dims.y;
    const bool in_low = (pos - yz * dims.x) < dims.x - dims.x / 2 &&
                        (yz - z * dims.y) < dims.y - dims.y / 2 &&
                        z < dims.z - dims.z / 2;
    return (in_low ? coarse : coefficients) + pos;
}

size_t wzp_work_bytes(uint32_t n);

template <bool Inverse>
void build_morton_table(std::conditional_t<Inverse, uint32_t, uint16_t>* table,
                        uint32_t block_depth, unsigned shapes, dim3 dims, gpu::Stream stream);

} // namespace WALTZ::lossless

namespace WALTZ::packed_pwe {

template <class T>
constexpr unsigned slot_bytes = 8 + sizeof(T) + (block - 1) * 4 + block * sizeof(T);

} // namespace WALTZ::packed_pwe
