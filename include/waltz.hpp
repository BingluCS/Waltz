#pragma once

#include "utils/Config.hpp"
#include "utils/Archive.hpp"
#include <vector>
#if WALTZ_HIP
#include "utils/wave.hpp"
#endif
#include "utils/io.hpp"
#include "utils/Statistics.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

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

template <typename T, int NDIMS>
size_t d_WALTZ_compress(
    T* d_oridata, char* d_cmpData, const WALTZ::Config& config, const char* cmpPath, void* stream);

template <typename T>
void d_extrema(T* d_data, uint64_t n, double& out_min, double& out_max, void* stream);

template <typename T, int NDIMS>
size_t d_WALTZ_decompress(
    char* d_cmpData, T* d_decData, const WALTZ::Config& config, const char* decPath, void* stream);

// The caller resolves REL to conf.absErrorBound before entering this API.
// Zero accepts only a finite constant field. The archive then needs 32 bytes.
// Transform mode follows SPERR's dimension-only rule; no data sampling is performed.
// CUDA and CPU emit the compact WZP directory and ordered, lossless-precision repairs.
template <typename T>
size_t d_compress(
    const WALTZ::Config& config, T* d_oridata, char* d_cmpData, const char* cmpPath, void* stream) {

    if (config.ndims == 2)
        return d_WALTZ_compress<T, 2>(d_oridata, d_cmpData, config, cmpPath, stream);
    if (config.ndims == 3)
        return d_WALTZ_compress<T, 3>(d_oridata, d_cmpData, config, cmpPath, stream);
    throw std::invalid_argument("Waltz requires a 2D or 3D shape");
}

// Trusted input only. For external files use validate_archive before upload or
// d_decompress_checked below. Decompress a blob produced by d_compress (device->device).  d_decData must hold
// config.dimx*config.dimy*config.dimz elements of T. Config must contain the exact
// original dimensions. A constant record checks them against its header.
// T must match the archived element size. Nonconstant archives use
// either native or compact PWE after the 32-byte header.
// Returns the decompressed byte count.
template <typename T>
size_t d_decompress(
    const WALTZ::Config& config, char* d_cmpData, T* d_decData, const char* decPath, void* stream) {
    if (config.ndims == 2)
        return d_WALTZ_decompress<T, 2>(d_cmpData, d_decData, config, decPath, stream);
    if (config.ndims == 3)
        return d_WALTZ_decompress<T, 3>(d_cmpData, d_decData, config, decPath, stream);
    throw std::invalid_argument("Waltz requires a 2D or 3D shape");
}

// Length-aware device entry point. The extra host pass is intentionally out
// of the hot path for archives freshly produced by d_compress.
template<class T>
size_t d_decompress_checked(const Config& config, char* archive, size_t bytes,
                            T* output, const char* path, void* stream) {
    if(!archive || !output || bytes < BlobSize || bytes > compressed_buffer_capacity<T>(config.num))
        throw std::runtime_error("Invalid Waltz input buffer");
    std::vector<unsigned char> host(bytes);
    auto queue = static_cast<WALTZ::gpu::Stream>(stream);
    if (WALTZ_GPU(MemcpyAsync)(host.data(), archive, bytes, WALTZ_GPU(MemcpyDeviceToHost), queue) != WALTZ_GPU(Success) ||
        WALTZ_GPU(StreamSynchronize)(queue) != WALTZ_GPU(Success))
        throw std::runtime_error("Cannot read Waltz input");
    validate_archive<T>(host.data(),bytes,config.dimx,config.dimy,config.dimz);
    return d_decompress<T>(config,archive,output,path,stream);
}

} // namespace WALTZ
