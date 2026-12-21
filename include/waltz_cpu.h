#ifndef WALTZ_CPU_H
#define WALTZ_CPU_H
#include "types.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef enum { WALTZ_CPU_AUTO=0, WALTZ_CPU_SCALAR=1, WALTZ_CPU_AVX2=2 } waltz_cpu_backend;
typedef struct {
    /* X varies fastest. Set nz=1 for a native 2D plane, including singleton X/Y axes. */
    uint32_t nx, ny, nz;
    waltz_type type;
    /* For REL, pass rel * (max - min). Zero requires a finite constant field
     * on encode and produces exactly 32 bytes. Decode ignores this member. */
    double absolute_error;
    /* AUTO selects AVX-512, AVX2 or scalar at runtime. An explicit
     * AVX2 request also requires FMA and BMI2 and excludes AVX-512. */
    waltz_cpu_backend backend;
} waltz_cpu_config;
/* Use round-to-nearest (ties to even) and gradual underflow on all threads.
 * Caller owns input/output/archive. Input samples require natural alignment.
 * Supply the same shape on decode. Constant records also check dimensions.
 * Calls return 0 on success and -1 on failure. The diagnostic is valid until
 * the next compression or decompression on this thread. Failed compression
 * sets written=0 on failure but may have modified archive memory. Output of a
 * failed decode is unchanged. The current CPU, CUDA and HIP codecs share
 * the sparse bitplane format and the 32-byte constant record. */
size_t waltz_cpu_max_compressed_bytes(const waltz_cpu_config*);
int waltz_cpu_compress(const waltz_cpu_config*,
                       const void* input, void* archive, size_t capacity, size_t* written);
int waltz_cpu_decompress(const waltz_cpu_config*,
                         const void* archive, size_t archive_bytes, void* output, size_t output_bytes);
const char* waltz_cpu_last_error(void);
int waltz_cpu_has_avx2(void);
#ifdef __cplusplus
}
#endif
#endif
