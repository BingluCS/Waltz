#pragma once

#include "Config.h"

#ifdef __cplusplus
#include "Analysis.hpp"
#include "IO.hpp"
#include "Statistics.hpp"

namespace WALTZ {
template<class T>
void validate_archive(const void* archive, size_t bytes, uint32_t nx, uint32_t ny, uint32_t nz);
}

extern "C" {
#endif

/* All lengths and capacities are bytes, except the element count n.
 * compress and decompress return bytes written. Size queries and codec calls
 * return 0 on failure. value_range returns max-min or -1 on failure.
 * Read last_error on the calling thread before the next call on that backend.
 * Buffers must be disjoint and match config->type. CPU input must be
 * naturally aligned for float or double.
 * Use round-to-nearest (ties to even) and gradual underflow on the host. */
size_t Waltz_cpu_compressed_buffer_capacity(const WaltzConfig* config);
size_t Waltz_cpu_archive_size_limit(const WaltzConfig* config);
size_t Waltz_cpu_compress(const WaltzConfig* config, const void* input, void* archive, size_t capacity);
size_t Waltz_cpu_decompress(const WaltzConfig* config, const void* archive, size_t bytes,
                            void* output, size_t output_bytes);
double Waltz_cpu_value_range(const void* input, size_t n, waltz_type type);
const char* Waltz_cpu_last_error(void);

/* GPU buffers reside on the device. Pass a native stream or NULL for the default stream.
 * GPU decompression requires a trusted payload. Only the header and section
 * sizes are checked. For external data, use WALTZ::validate_archive<T> on the host.
 * compressed_buffer_capacity covers the worst case. A smaller archive buffer must
 * fit both the header plus the maximum WZP payload and the actual final archive. */
size_t Waltz_cuda_compressed_buffer_capacity(const WaltzConfig* config);
size_t Waltz_cuda_archive_size_limit(const WaltzConfig* config);
size_t Waltz_cuda_compress(const WaltzConfig* config, const void* input, void* archive,
                          size_t capacity, void* stream);
size_t Waltz_cuda_decompress(const WaltzConfig* config, const void* archive, size_t bytes,
                            void* output, size_t output_bytes, void* stream);
double Waltz_cuda_value_range(const void* input, size_t n, waltz_type type, void* stream);
const char* Waltz_cuda_last_error(void);

size_t Waltz_hip_compressed_buffer_capacity(const WaltzConfig* config);
size_t Waltz_hip_archive_size_limit(const WaltzConfig* config);
size_t Waltz_hip_compress(const WaltzConfig* config, const void* input, void* archive,
                          size_t capacity, void* stream);
size_t Waltz_hip_decompress(const WaltzConfig* config, const void* archive, size_t bytes,
                            void* output, size_t output_bytes, void* stream);
double Waltz_hip_value_range(const void* input, size_t n, waltz_type type, void* stream);
const char* Waltz_hip_last_error(void);

#ifdef __cplusplus
}
#endif
