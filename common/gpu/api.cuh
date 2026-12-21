#pragma once

#include "codec.cuh"
#include "extrema.cuh"
#include "waltz.hpp"
#include <vector>

#if WALTZ_HIP
namespace WALTZ::hip {
#else
namespace WALTZ::cuda {
#endif

static void check_section_capacity(const Config& c) {
    if (c.ndims == 2 && c.num > UINT32_MAX / unsigned(c.type))
        throw std::invalid_argument("Waltz 2D field exceeds section capacity");
}

template<class T>
double value_range(const T* input, size_t n, void* stream) {
    if (!input || uintptr_t(input) % alignof(T) || !n || n > SIZE_MAX / sizeof(T))
        throw std::invalid_argument("Expected a nonempty device array");
    T extrema[2];
    waltz::extrema_scan(input, n, extrema, static_cast<gpu::Stream>(stream));
    const double lo = extrema[0], hi = extrema[1];
    if (!std::isfinite(lo) || !std::isfinite(hi) || hi < lo)
        throw std::invalid_argument("Invalid field extrema");
    const double range = hi - lo;
    if (!std::isfinite(range)) throw std::range_error("Field range exceeds double");
    return range == 0 ? 0.0 : range;
}

template<class T>
Config resolve(const Config& config, T* input, void* stream) {
    Config c = config;
    c.checkType<T>();
    c.validate();
    check_section_capacity(c);
    if (!input) throw std::invalid_argument("Missing device input");
    if (c.errorBoundMode == WALTZ_REL) {
        const double range = value_range(input, c.num, stream);
        c.absErrorBound = c.relErrorBound * range;
        if (!std::isfinite(c.absErrorBound) || (range != 0 && c.absErrorBound == 0))
            throw std::range_error("REL bound is outside the absolute error range");
        c.errorBoundMode = WALTZ_ABS;
    }
    return c;
}

size_t archive_size_limit(const Config& c) {
    c.validateShape();
    check_section_capacity(c);
    return archive_capacity(c);
}

size_t compressed_buffer_capacity(const Config& c) {
    c.validate();
    check_section_capacity(c);
    if (c.errorBoundMode == WALTZ_ABS && c.absErrorBound == 0) return BlobSize;
    return archive_capacity(c);
}

template<class T>
size_t compress(const Config& c, T* input, char* archive, void* stream) {
    if (!archive) throw std::invalid_argument("Missing device output");
    return compress_impl(input, archive, resolve(c, input, stream), stream);
}

template<class T>
size_t decompress(const Config& c, char* archive, size_t bytes, T* output, void* stream) {
    c.checkType<T>();
    const size_t limit = archive_size_limit(c);
    if (!archive || !output || bytes < BlobSize || bytes > limit)
        throw std::runtime_error("Invalid Waltz input buffer");
    std::vector<unsigned char> host(bytes);
    const gpu::Stream queue = static_cast<gpu::Stream>(stream);
    gpu::check(WALTZ_GPU(MemcpyAsync)(host.data(), archive, bytes, WALTZ_GPU(MemcpyDeviceToHost), queue));
    gpu::check(WALTZ_GPU(StreamSynchronize)(queue));
    validate_archive<T>(host.data(), bytes, c.dimx, c.dimy, c.dimz);
    return gpu::decompress_impl(archive, output, c, queue);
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
