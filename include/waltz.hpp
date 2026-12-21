#pragma once

#include "Config.hpp"
#include "Analysis.hpp"
#include "IO.hpp"
#include "Statistics.hpp"

namespace WALTZ {

// All backends require round-to-nearest (ties to even) and gradual underflow
// on the host, including worker threads.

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
size_t decompress(const Config& config, const char* archive, size_t bytes, T* output);
} // namespace cpu

// Device pointers and streams belong to the selected runtime. Each namespace
// is implemented by its own library. Public headers require neither runtime.
// Device value_range returns the range on the host after synchronizing the stream.
namespace cuda {
template<class T> double value_range(const T* input, size_t n, void* stream = nullptr);
template<class T> Config resolve(const Config&, T* input, void* stream = nullptr);
size_t archive_size_limit(const Config& config);
size_t compressed_buffer_capacity(const Config& config);
template<class T> size_t compress(const Config&, T* input, char* archive, void* stream = nullptr);
template<class T> size_t decompress(const Config&, char* archive, size_t bytes, T* output, void* stream = nullptr);
} // namespace cuda

namespace hip {
template<class T> double value_range(const T* input, size_t n, void* stream = nullptr);
template<class T> Config resolve(const Config&, T* input, void* stream = nullptr);
size_t archive_size_limit(const Config& config);
size_t compressed_buffer_capacity(const Config& config);
template<class T> size_t compress(const Config&, T* input, char* archive, void* stream = nullptr);
template<class T> size_t decompress(const Config&, char* archive, size_t bytes, T* output, void* stream = nullptr);
} // namespace hip

} // namespace WALTZ
