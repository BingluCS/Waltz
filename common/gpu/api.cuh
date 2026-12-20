#pragma once

#include "gpu_compat.cuh"
#include "waltz.hpp"
#include <limits>
#include <vector>

namespace WALTZ {

// Output capacity for the current fixed-cap side channels plus one input-volume
// worth of magnitude/header storage.  The extra MiB covers small-volume codec
// metadata and section alignment. Compact PWE is selected only when smaller
// than native PWE (including its header/directory), so it needs no extra capacity.
template <typename T> size_t compressed_buffer_capacity(uint64_t num) {
    constexpr uint64_t pwe_cap = uint64_t{1} << 22U;
    constexpr uint64_t qout_cap = uint64_t{1} << 20U;
    constexpr uint64_t safety_bytes = uint64_t{1} << 20U;
    const uint64_t pwe_count = num < pwe_cap ? num : pwe_cap;
    const uint64_t qout_count = num < qout_cap ? num : qout_cap;
    const uint64_t side_bytes = pwe_count * (sizeof(uint32_t) + sizeof(T)) +
                                qout_count * (sizeof(uint32_t) + sizeof(int32_t)) + safety_bytes;
    const uint64_t max_bytes = std::numeric_limits<size_t>::max();
    if (side_bytes > max_bytes || num > (max_bytes - side_bytes) / sizeof(T))
        throw std::overflow_error("Waltz compressed buffer capacity exceeds size_t");
    return static_cast<size_t>(num * sizeof(T) + side_bytes);
}

template<class T>
size_t d_compress(const Config& config, T* input, char* archive, const char* path, void* stream) {
    config.validateShape();
    if (config.ndims == 2)
        return d_WALTZ_compress<T, 2>(input, archive, config, path, stream);
    return d_WALTZ_compress<T, 3>(input, archive, config, path, stream);
}

template<class T>
size_t d_decompress(const Config& config, char* archive, T* output, const char* path, void* stream) {
    config.validateShape();
    if (config.ndims == 2)
        return d_WALTZ_decompress<T, 2>(archive, output, config, path, stream);
    return d_WALTZ_decompress<T, 3>(archive, output, config, path, stream);
}

template size_t compressed_buffer_capacity<float>(uint64_t);
template size_t compressed_buffer_capacity<double>(uint64_t);
template size_t d_compress<float>(const Config&, float*, char*, const char*, void*);
template size_t d_compress<double>(const Config&, double*, char*, const char*, void*);
template size_t d_decompress<float>(const Config&, char*, float*, const char*, void*);
template size_t d_decompress<double>(const Config&, char*, double*, const char*, void*);

template<class T>
size_t d_decompress_checked(const Config& config, char* archive, size_t bytes,
                            T* output, const char* path, void* stream) {
    config.validateShape();
    if (!archive || !output || bytes < BlobSize || bytes > compressed_buffer_capacity<T>(config.num))
        throw std::runtime_error("Invalid Waltz input buffer");
    std::vector<unsigned char> host(bytes);
    auto queue = static_cast<WALTZ::gpu::Stream>(stream);
    if (WALTZ_GPU(MemcpyAsync)(host.data(), archive, bytes, WALTZ_GPU(MemcpyDeviceToHost), queue) != WALTZ_GPU(Success) ||
        WALTZ_GPU(StreamSynchronize)(queue) != WALTZ_GPU(Success))
        throw std::runtime_error("Cannot read Waltz input");
    validate_archive<T>(host.data(), bytes, config.dimx, config.dimy, config.dimz);
    return d_decompress<T>(config, archive, output, path, stream);
}

template size_t d_decompress_checked<float>(const Config&, char*, size_t, float*, const char*, void*);
template size_t d_decompress_checked<double>(const Config&, char*, size_t, double*, const char*, void*);

} // namespace WALTZ

#if WALTZ_HIP
namespace WALTZ::hip {
#else
namespace WALTZ::cuda {
#endif

static void validate_input(const Config& c) {
    c.validate();
    if (c.ndims == 2 && c.num > UINT32_MAX / unsigned(c.type))
        throw std::invalid_argument("Waltz 2D field exceeds section capacity");
}

template<class T>
Config resolve(const Config& c, T* input, void* stream) {
    c.checkType<T>();
    validate_input(c);
    if (!input) throw std::invalid_argument("Missing device input");
    if (c.errorBoundMode == WALTZ_ABS) return c;
    double lo, hi;
    d_extrema(input, c.num, lo, hi, stream);
    return c.resolved(lo, hi);
}

size_t compressed_buffer_capacity(const Config& c) {
    validate_input(c);
    if (c.errorBoundMode == WALTZ_ABS && c.absErrorBound == 0) return BlobSize;
    return c.type == WALTZ_F32 ? WALTZ::compressed_buffer_capacity<float>(c.num)
                               : WALTZ::compressed_buffer_capacity<double>(c.num);
}

template<class T>
size_t compress(const Config& c, T* input, char* archive, void* stream) {
    if (!archive) throw std::invalid_argument("Missing device output");
    return d_compress<T>(resolve(c, input, stream), input, archive, nullptr, stream);
}

template<class T>
size_t decompress(const Config& c, char* archive, size_t bytes, T* output, void* stream) {
    c.checkType<T>();
    return d_decompress_checked<T>(c, archive, bytes, output, nullptr, stream);
}

template Config resolve<float>(const Config&, float*, void*);
template Config resolve<double>(const Config&, double*, void*);
template size_t compress<float>(const Config&, float*, char*, void*);
template size_t compress<double>(const Config&, double*, char*, void*);
template size_t decompress<float>(const Config&, char*, size_t, float*, void*);
template size_t decompress<double>(const Config&, char*, size_t, double*, void*);
} // namespace WALTZ::cuda or WALTZ::hip
