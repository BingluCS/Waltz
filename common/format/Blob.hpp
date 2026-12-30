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

// Little-endian archive header. Bits 7..3 identify the format.
// Bits 2..0 select FP64, packed PWE and dyadic lifting, respectively.
struct WaltzHeader {
    static constexpr uint8_t Magic = 0xb0;
    uint8_t flags;
    uint8_t levels_xy;
    uint8_t levels_z;
    uint8_t reorder_bz;
    uint32_t pwe_bytes; // Native residual bytes only, or the complete packed stream.
    double q;
    uint64_t wzp_bytes;
    uint32_t num_pwe;
    uint32_t num_quant_outliers;

    WALTZ_BLOB_HD constexpr bool valid() const { return (flags & 0xf8u) == Magic; }
    WALTZ_BLOB_HD constexpr bool dyadic() const { return flags & 1u; }
    WALTZ_BLOB_HD constexpr bool packed() const { return flags & 2u; }
    WALTZ_BLOB_HD constexpr bool fp64() const { return flags & 4u; }
};
static_assert(sizeof(WaltzHeader) == BlobSize &&
              offsetof(WaltzHeader, flags) == 0 && offsetof(WaltzHeader, levels_xy) == 1 &&
              offsetof(WaltzHeader, levels_z) == 2 && offsetof(WaltzHeader, reorder_bz) == 3 &&
              offsetof(WaltzHeader, pwe_bytes) == 4 && offsetof(WaltzHeader, q) == 8 &&
              offsetof(WaltzHeader, wzp_bytes) == 16 && offsetof(WaltzHeader, num_pwe) == 24 &&
              offsetof(WaltzHeader, num_quant_outliers) == 28);
#undef WALTZ_BLOB_HD

// Check the complete layout before forming pointers into host or device memory.
inline void decompress_scatter(const void* archive, size_t bytes, const WaltzHeader& hdr,
                               const uint8_t*& wzp_data, const uint8_t*& pwe_index_data, const uint8_t*& pwe_error_data,
                               const uint8_t*& quant_index_data, const uint8_t*& quant_value_data) {
    const bool packed = hdr.packed();
    const unsigned width = hdr.fp64() ? sizeof(double) : sizeof(float);
    const uint64_t index_span = align_bytes(uint64_t(hdr.num_pwe) * sizeof(uint32_t), width);
    const uint64_t error_bytes = uint64_t(hdr.num_pwe) * width;
    const uint64_t native_bytes = index_span + error_bytes;
    if (hdr.wzp_bytes > UINT32_MAX) throw std::runtime_error("invalid WZP size");
    if (!packed && hdr.pwe_bytes != error_bytes) throw std::runtime_error("invalid native correction section");
    if (packed && align_bytes(hdr.pwe_bytes) >= native_bytes)
        throw std::runtime_error("invalid packed correction section");

    const uint64_t pwe_offset = BlobSize + align_bytes(hdr.wzp_bytes);
    const uint64_t quant_offset = pwe_offset + (packed ? align_bytes(hdr.pwe_bytes) : native_bytes);
    const uint64_t quant_bytes = uint64_t(hdr.num_quant_outliers) * sizeof(uint32_t);
    if (quant_offset + 2 * quant_bytes != bytes) throw std::runtime_error("truncated archive or trailing data");

    const uint8_t* archive_data = static_cast<const uint8_t*>(archive);
    wzp_data = archive_data + BlobSize;
    pwe_index_data = archive_data + pwe_offset;
    pwe_error_data = packed ? pwe_index_data : pwe_index_data + index_span;
    quant_index_data = archive_data + quant_offset;
    quant_value_data = quant_index_data + quant_bytes;
}

} // namespace WALTZ
