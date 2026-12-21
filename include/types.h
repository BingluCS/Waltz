#ifndef WALTZ_TYPES_H
#define WALTZ_TYPES_H

/* Values are the sample widths in bytes on every backend. */
typedef enum { FP32 = 4, FP64 = 8 } waltz_type;
typedef enum { WALTZ_ABS = 0, WALTZ_REL = 1 } waltz_error_mode;

typedef enum { WALTZ_CPU_AUTO = 0, WALTZ_CPU_SCALAR = 1, WALTZ_CPU_AVX2 = 2 } waltz_cpu_backend;

#ifdef __cplusplus
#include <stddef.h>
namespace WALTZ {
inline constexpr size_t BlobSize = 32;
}
#endif

#endif
