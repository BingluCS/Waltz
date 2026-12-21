#pragma once

#include "codec.cuh"
#include "extrema.cuh"
#include "waltz.hpp"
#include "Precision.hpp"
#include <limits>
#include <vector>

namespace WALTZ {

// Output capacity for the current fixed-cap side channels plus one input-volume
// worth of magnitude/header storage.  The extra MiB covers small-volume codec
// metadata and section alignment. Compact PWE is selected only when smaller
// than native PWE (including its header/directory), so it needs no extra capacity.
template <typename T> size_t compressed_buffer_capacity(uint64_t num) {
    constexpr uint64_t safety_bytes = uint64_t{1} << 20U;
    const uint64_t pwe_count = num < max_pwe_count ? num : max_pwe_count;
    const uint64_t qout_count = num < max_quant_outliers ? num : max_quant_outliers;
    const uint64_t side_bytes = pwe_count * (sizeof(uint32_t) + sizeof(T)) +
                                qout_count * (sizeof(uint32_t) + sizeof(int32_t)) + safety_bytes;
    const uint64_t max_bytes = std::numeric_limits<size_t>::max();
    if (side_bytes > max_bytes || num > (max_bytes - side_bytes) / sizeof(T))
        throw std::overflow_error("Waltz compressed buffer capacity exceeds size_t");
    return static_cast<size_t>(num * sizeof(T) + side_bytes);
}

template <typename T>
static void device_extrema(const T* d_data, uint64_t n, double& out_min, double& out_max, void* stream) {
    T ext[2] = {T(0), T(0)};
    waltz::extrema_scan<T>(d_data, n, ext, reinterpret_cast<gpu::Stream>(stream));
    out_min = static_cast<double>(ext[0]);
    out_max = static_cast<double>(ext[1]);
}

template <typename T>
void d_extrema(T* d_data, uint64_t n, double& out_min, double& out_max, void* stream) {
    detail::FPGuard guard;
    device_extrema(d_data, n, out_min, out_max, stream);
}
template void d_extrema<float>(float*, uint64_t, double&, double&, void*);
template void d_extrema<double>(double*, uint64_t, double&, double&, void*);

static void check_section_capacity(const Config& c, size_t width) {
    if (c.ndims == 2 && c.num > UINT32_MAX / width)
        throw std::invalid_argument("Waltz 2D field exceeds section capacity");
}

// The low-level API takes its sample width from T, including for FP64.
template<class T>
static void check_device_shape(const Config& config) {
    config.validateShape();
    check_section_capacity(config, sizeof(T));
}

template <typename T, int NDIMS>
size_t d_WALTZ_compress(T* input, char* archive, const Config& config, const char* path, void* stream) {
    static_assert(NDIMS == 2 || NDIMS == 3);
    if (config.ndims != NDIMS) throw std::invalid_argument("Waltz: rank mismatch");
    return d_compress<T>(config, input, archive, path, stream);
}

template <typename T, int NDIMS>
size_t d_WALTZ_decompress(char* archive, T* output, const Config& config, const char* path, void* stream) {
    static_assert(NDIMS == 2 || NDIMS == 3);
    if (config.ndims != NDIMS) throw std::invalid_argument("Waltz: rank mismatch");
    return d_decompress<T>(config, archive, output, path, stream);
}

template<class T>
static size_t decode_device(const Config& config, char* archive, T* output, const char* path, void* stream) {
    const size_t bytes = decompress_impl(archive, output, config, stream);
    if (path) { // Optional dump applies to constant and transformed fields alike.
        T* host = new T[config.num];
        try {
            gpu::check(WALTZ_GPU(Memcpy)(host, output, bytes, WALTZ_GPU(MemcpyDeviceToHost)));
            WALTZ::writefile(path, host, config.num);
        } catch (...) {
            delete[] host;
            throw;
        }
        delete[] host;
    }
    return bytes;
}

template size_t d_WALTZ_compress<float, 2>(float*, char*, const Config&, const char*, void*);
template size_t d_WALTZ_compress<double, 2>(double*, char*, const Config&, const char*, void*);
template size_t d_WALTZ_decompress<float, 2>(char*, float*, const Config&, const char*, void*);
template size_t d_WALTZ_decompress<double, 2>(char*, double*, const Config&, const char*, void*);

template size_t d_WALTZ_compress<float, 3>(float*, char*, const Config&, const char*, void*);
template size_t d_WALTZ_compress<double, 3>(double*, char*, const Config&, const char*, void*);
template size_t d_WALTZ_decompress<float, 3>(char*, float*, const Config&, const char*, void*);
template size_t d_WALTZ_decompress<double, 3>(char*, double*, const Config&, const char*, void*);

template<class T>
size_t d_compress(const Config& config, T* input, char* archive, const char*, void* stream) {
    detail::FPGuard guard;
    check_device_shape<T>(config);
    if (!input || !archive) throw std::invalid_argument("Waltz: null encode buffer");
    return compress_impl(input, archive, config, stream);
}

template<class T>
size_t d_decompress(const Config& config, char* archive, T* output, const char* path, void* stream) {
    // The host converts the stored double quantum to T before launching decode.
    detail::FPGuard guard;
    check_device_shape<T>(config);
    if (!archive || !output) throw std::invalid_argument("Waltz: null decode buffer");
    return decode_device(config, archive, output, path, stream);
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
    detail::FPGuard guard;
    check_device_shape<T>(config);
    if (!archive || !output || bytes < BlobSize || bytes > compressed_buffer_capacity<T>(config.num))
        throw std::runtime_error("Invalid Waltz input buffer");
    std::vector<unsigned char> host(bytes);
    auto queue = static_cast<WALTZ::gpu::Stream>(stream);
    if (WALTZ_GPU(MemcpyAsync)(host.data(), archive, bytes, WALTZ_GPU(MemcpyDeviceToHost), queue) != WALTZ_GPU(Success) ||
        WALTZ_GPU(StreamSynchronize)(queue) != WALTZ_GPU(Success))
        throw std::runtime_error("Cannot read Waltz input");
    validate_archive<T>(host.data(), bytes, config.dimx, config.dimy, config.dimz);
    return decode_device(config, archive, output, path, stream);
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
    check_section_capacity(c, unsigned(c.type));
}

template<class T>
static double range_impl(const T* input, size_t n, void* stream) {
    double lo, hi;
    device_extrema(input, n, lo, hi, stream);
    return detail::checked_range(lo, hi);
}

template<class T>
double value_range(const T* input, size_t n, void* stream) {
    if (!input || uintptr_t(input) % alignof(T) || !n || n > SIZE_MAX / sizeof(T))
        throw std::invalid_argument("Expected a nonempty device array");
    detail::FPGuard guard;
    return range_impl(input, n, stream);
}

template<class T>
static Config resolve_input(Config c, T* input, void* stream) {
    c.checkType<T>();
    validate_input(c);
    if (!input) throw std::invalid_argument("Missing device input");
    if (c.errorBoundMode == WALTZ_REL) {
        c.absErrorBound = detail::absolute_bound(c.relErrorBound, range_impl(input, c.num, stream));
        c.errorBoundMode = WALTZ_ABS;
    }
    return c;
}

template<class T>
Config resolve(const Config& c, T* input, void* stream) {
    WALTZ::detail::FPGuard guard;
    return resolve_input(c, input, stream);
}

size_t compressed_buffer_capacity(const Config& c) {
    WALTZ::detail::FPGuard guard;
    validate_input(c);
    if (c.errorBoundMode == WALTZ_ABS && c.absErrorBound == 0) return BlobSize;
    return c.type == FP32 ? WALTZ::compressed_buffer_capacity<float>(c.num)
                          : WALTZ::compressed_buffer_capacity<double>(c.num);
}

template<class T>
size_t compress(const Config& c, T* input, char* archive, void* stream) {
    if (!archive) throw std::invalid_argument("Missing device output");
    WALTZ::detail::FPGuard guard;
    return compress_impl(input, archive, resolve_input(c, input, stream), stream);
}

template<class T>
size_t decompress(const Config& c, char* archive, size_t bytes, T* output, void* stream) {
    c.checkType<T>();
    return d_decompress_checked<T>(c, archive, bytes, output, nullptr, stream);
}

template double value_range<float>(const float*, size_t, void*);
template double value_range<double>(const double*, size_t, void*);
template Config resolve<float>(const Config&, float*, void*);
template Config resolve<double>(const Config&, double*, void*);
template size_t compress<float>(const Config&, float*, char*, void*);
template size_t compress<double>(const Config&, double*, char*, void*);
template size_t decompress<float>(const Config&, char*, size_t, float*, void*);
template size_t decompress<double>(const Config&, char*, size_t, double*, void*);
} // namespace WALTZ::cuda or WALTZ::hip
