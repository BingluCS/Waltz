#pragma once

#include "gpu_compat.cuh"
#include "waltz.hpp"
#include <vector>

namespace WALTZ {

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

template size_t d_decompress_checked<float>(const Config&, char*, size_t, float*, const char*, void*);
template size_t d_decompress_checked<double>(const Config&, char*, size_t, double*, const char*, void*);

} // namespace WALTZ
