#pragma once

#include "Config.hpp"
#include "Analysis.hpp"
#include "IO.hpp"
#include "Statistics.hpp"

namespace WALTZ {

// Structural validation on host memory. The implementation is shared by
// the libraries, so callers do not need the internal bitstream headers.
template<class T>
void validate_archive(const void* data, size_t bytes, uint32_t nx, uint32_t ny, uint32_t nz);

// The common C++ API returns bytes and throws on error. Allocate the archive
// with the selected backend's capacity function. Decompression takes the
// actual number of bytes returned by compress, never the allocation size.
namespace cpu {
// Maximum minus minimum of n finite samples, computed in double.
template<class T> double value_range(const T* input, size_t n);
// Resolve REL once for repeated compression of the same host buffer.
template<class T> Config resolve(const Config& config, const T* input);
// Bound the size of an archive before reading it, without an encoder tolerance.
size_t archive_size_limit(const Config& config);
size_t compressed_buffer_capacity(const Config& config);
template<class T>
size_t compress(const Config& config, const T* input, char* archive, size_t capacity);
template<class T>
size_t compress(const Config& config, const T* input, char* archive);
template<class T>
size_t decompress(const Config& config, const char* archive, size_t bytes, T* output);
} // namespace cpu

// Device pointers and streams belong to the selected runtime. Each namespace
// is implemented by its own library. Public headers require neither runtime.
// Device value_range returns the range on the host after synchronizing the stream.
namespace cuda {
template<class T> double value_range(const T* input, size_t n, void* stream = nullptr);
template<class T> Config resolve(const Config&, T* input, void* stream = nullptr);
size_t compressed_buffer_capacity(const Config& config);
template<class T> size_t compress(const Config&, T* input, char* archive, void* stream = nullptr);
template<class T> size_t decompress(const Config&, char* archive, size_t bytes, T* output, void* stream = nullptr);
} // namespace cuda

namespace hip {
template<class T> double value_range(const T* input, size_t n, void* stream = nullptr);
template<class T> Config resolve(const Config&, T* input, void* stream = nullptr);
size_t compressed_buffer_capacity(const Config& config);
template<class T> size_t compress(const Config&, T* input, char* archive, void* stream = nullptr);
template<class T> size_t decompress(const Config&, char* archive, size_t bytes, T* output, void* stream = nullptr);
} // namespace hip

// Low-level device API for existing callers. The caller provides an already
// resolved ABS bound for compression. T selects precision for these functions.
template<class T> size_t compressed_buffer_capacity(uint64_t num);
template<class T> void d_extrema(T*, uint64_t n, double& minimum, double& maximum, void* stream);
template<class T> size_t d_compress(const Config&, T*, char*, const char* path, void* stream);
// Trusted input only. For external archives use the checked entry point.
template<class T> size_t d_decompress(const Config&, char*, T*, const char* path, void* stream);
template<class T> size_t d_decompress_checked(const Config&, char*, size_t bytes, T*, const char* path, void* stream);
template<class T, int NDIMS> size_t d_WALTZ_compress(T*, char*, const Config&, const char* path, void* stream);
template<class T, int NDIMS> size_t d_WALTZ_decompress(char*, T*, const Config&, const char* path, void* stream);

} // namespace WALTZ
