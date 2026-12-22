#pragma once
#include "types.h"

#include <cstdint>
#include <cstddef>

namespace WALTZ {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define WALTZ_BLOB_HD __host__ __device__
#else
#define WALTZ_BLOB_HD
#endif

WALTZ_BLOB_HD constexpr uint64_t align_bytes(uint64_t bytes, uint64_t boundary = 8) {
    return (bytes + boundary - 1) & ~(boundary - 1);
}

enum class PweEncoding : uint8_t { Native = 0, Packed = 1 };
// Little-endian archive header; 8-byte-aligned sections follow:
// WZP magnitude/sign stream, PWE indices/errors, quantization outlier indices/values.
// Dimensions and element count come from WaltzConfig. Decode checks the element size.
// Bits 7..3 select sparse bitplanes and all-level lifting. Bits 2..0 encode
// FP64, packed repairs and the dyadic schedule, respectively.
struct WaltzBlobHeader {
    static constexpr uint8_t TransformTag = 0x98U;
    uint8_t flags, levels_xy, levels_z, reorder_bz;
    uint32_t pwe_bytes; // Native residual bytes only, or the complete packed stream.
    double q;
    uint64_t mag_comp_bytes;
    uint32_t n_pwe, n_qo;

    WALTZ_BLOB_HD static constexpr uint8_t pack_flags(bool dyadic, unsigned width, PweEncoding pwe) {
        return uint8_t(TransformTag | unsigned(dyadic) | (unsigned(pwe) << 1U) |
                       (width == 8 ? 4U : 0U));
    }
    WALTZ_BLOB_HD static constexpr bool valid_flags(uint8_t f) { return (f & 0xf8U) == TransformTag; }
    WALTZ_BLOB_HD static constexpr unsigned width(uint8_t f) { return (f & 4U) ? 8U : 4U; }
    WALTZ_BLOB_HD static constexpr PweEncoding repair_of(uint8_t f) { return PweEncoding((f >> 1U) & 1U); }
    WALTZ_BLOB_HD constexpr unsigned element_bytes() const { return width(flags); }
    WALTZ_BLOB_HD constexpr bool use_dyadic() const { return flags & 1U; }
    WALTZ_BLOB_HD constexpr PweEncoding pwe_encoding() const { return repair_of(flags); }
};
inline constexpr size_t BlobPweBytes = offsetof(WaltzBlobHeader, pwe_bytes);
inline constexpr size_t BlobQuantum = offsetof(WaltzBlobHeader, q);
inline constexpr size_t BlobWzpBytes = offsetof(WaltzBlobHeader, mag_comp_bytes);
inline constexpr size_t BlobPweCount = offsetof(WaltzBlobHeader, n_pwe);
inline constexpr size_t BlobQoutCount = offsetof(WaltzBlobHeader, n_qo);
static_assert(sizeof(WaltzBlobHeader) == BlobSize && BlobPweBytes == 4 && BlobQuantum == 8 &&
              BlobWzpBytes == 16 && BlobPweCount == 24 && BlobQoutCount == 28);
#undef WALTZ_BLOB_HD

} // namespace WALTZ
