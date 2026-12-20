#ifndef WALTZ_CPU_H
#define WALTZ_CPU_H
#include "types.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Legacy C names alias the shared enum without changing the C ABI. */
typedef waltz_type waltz_cpu_type;
#define WALTZ_CPU_F32 WALTZ_F32
#define WALTZ_CPU_F64 WALTZ_F64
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
typedef struct waltz_cpu_workspace waltz_cpu_workspace;
/* Caller owns input/output/archive. Workspace is reusable but not concurrently
 * shareable. Input samples require natural type alignment. Provide the same
 * shape on decode. Constant records also check the supplied dimensions. Codec functions return 0 on
 * success and -1 on failure; last_error contains the diagnostic. Compression
 * sets written=0 on failure but may have modified archive memory. Output of a
 * failed decode is unchanged. The current CPU, CUDA and HIP codecs share
 * the sparse bitplane format and the 32-byte constant record. */
waltz_cpu_workspace* waltz_cpu_create(void);
void waltz_cpu_destroy(waltz_cpu_workspace*);
size_t waltz_cpu_max_compressed_bytes(const waltz_cpu_config*);
int waltz_cpu_compress(waltz_cpu_workspace*, const waltz_cpu_config*,
                       const void* input, void* archive, size_t capacity, size_t* written);
int waltz_cpu_decompress(waltz_cpu_workspace*, const waltz_cpu_config*,
                         const void* archive, size_t archive_bytes, void* output, size_t output_bytes);
const char* waltz_cpu_last_error(const waltz_cpu_workspace*);
int waltz_cpu_has_avx2(void);
#ifdef __cplusplus
}
#endif
#endif
