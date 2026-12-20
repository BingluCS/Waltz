#ifndef WALTZ_TYPES_H
#define WALTZ_TYPES_H

/* Values are the sample widths in bytes on every backend. */
typedef enum { WALTZ_F32 = 4, WALTZ_F64 = 8 } waltz_type;
typedef enum { WALTZ_ABS = 0, WALTZ_REL = 1 } waltz_error_mode;

#ifdef __cplusplus
#include <stddef.h>
namespace WALTZ {
inline constexpr size_t BlobSize = 32;
}
#endif

#endif
