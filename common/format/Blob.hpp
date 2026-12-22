#pragma once
#include "types.h"

#include <cstdint>
#include <cstddef>
#include <stdexcept>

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
static_assert(sizeof(WaltzBlobHeader) == BlobSize &&
              offsetof(WaltzBlobHeader, pwe_bytes) == 4 && offsetof(WaltzBlobHeader, q) == 8 &&
              offsetof(WaltzBlobHeader, mag_comp_bytes) == 16 && offsetof(WaltzBlobHeader, n_pwe) == 24 &&
              offsetof(WaltzBlobHeader, n_qo) == 28);
#undef WALTZ_BLOB_HD

// Check the complete layout before forming pointers into host or device memory.
inline void decompress_scatter(const void* input, size_t bytes, const WaltzBlobHeader& hdr,
                               const uint8_t*& wzp_data, const uint8_t*& pwe_index, const uint8_t*& pwe_error,
                               const uint8_t*& quant_index, const uint8_t*& quant_value) {
    const bool packed = hdr.pwe_encoding() == PweEncoding::Packed;
    const uint64_t index_span = align_bytes(uint64_t(hdr.n_pwe) * sizeof(uint32_t), hdr.element_bytes());
    const uint64_t error_bytes = uint64_t(hdr.n_pwe) * hdr.element_bytes();
    const uint64_t native_bytes = index_span + error_bytes;
    if (hdr.mag_comp_bytes > UINT32_MAX) throw std::runtime_error("invalid WZP size");
    if (!packed && hdr.pwe_bytes != error_bytes) throw std::runtime_error("invalid native correction section");
    if (packed && align_bytes(hdr.pwe_bytes) >= native_bytes)
        throw std::runtime_error("invalid packed correction section");

    const uint64_t pwe_offset = BlobSize + align_bytes(hdr.mag_comp_bytes);
    const uint64_t quant_offset = pwe_offset + (packed ? align_bytes(hdr.pwe_bytes) : native_bytes);
    const uint64_t quant_bytes = uint64_t(hdr.n_qo) * sizeof(uint32_t);
    if (quant_offset + 2 * quant_bytes != bytes) throw std::runtime_error("truncated archive or trailing data");

    const uint8_t* data = static_cast<const uint8_t*>(input);
    wzp_data = data + BlobSize;
    pwe_index = data + pwe_offset;
    pwe_error = packed ? pwe_index : pwe_index + index_span;
    quant_index = data + quant_offset;
    quant_value = quant_index + quant_bytes;
}

} // namespace WALTZ
