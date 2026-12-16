#pragma once

#include <cstddef>
#include <cstdint>
#include "utils/gpu_compat.cuh"

namespace WALTZ::lossless {

// Waltz Zero-aware Parallel magnitude codec.  The archive is chunk independent:
// groups of 16 have a LE32 offset or UINT32_MAX for an empty group. Each active
// group starts with a LE16 mask and one LE24 record per set bit.
// Nonzero chunks use the fast bit-plane sparse
// hierarchy.  All metadata and payload remain device resident.
// Encode into a caller-owned, 8-byte aligned archive payload or use
// the internal slab when archive is null.
#if WALTZ_HIP
// HIP joins the payload length with the caller's other device counters.
// When ready is provided, the producer signals after preparing the input.
void encode_into(const uint16_t* input, const uint32_t* signs, uint32_t n,
                 gpu::Stream stream, uint32_t* payload_bytes, unsigned char* archive,
                 size_t capacity, gpu::Stream producer = nullptr, gpu::Event ready = nullptr);
size_t wzp_encoded_size(uint32_t payload_bytes);
#else
void encode_into(const uint16_t* input, const uint32_t* signs, uint32_t n,
                 gpu::Stream stream, unsigned char* archive, size_t capacity);
// Finish host readback before another operation reuses the events.
size_t finish_encode(double* ms = nullptr);
#endif
size_t wzp_maxsize(uint32_t n);

// Decode magnitudes and signs directly into dequantized coefficients.
// A non-null ms waits for completion. Otherwise the caller orders consumers.
// offset_table is rank -> row-major offset: slot 0 for regular bricks, slots
// 1..7 for short X/Y/Z combinations, each with stride 256*block_z entries.
// Edge-capable calls require the matching edge slots to have been built.
template<class T>
void wzp_decode_reordered(const void* archive, uint32_t n, T* output,
                          const uint32_t* offsets, T q, dim3 dims, uint32_t bz,
                          double* ms, gpu::Stream stream = 0);

// Select the original coefficient workspace for the low octant. Keeping the
// remaining details in the fine buffer permits out-of-place coarse synthesis.
template<class T> __device__ __forceinline__ T* dyadic_coefficient(
        T* fine,T* coarse,dim3 n,uint32_t pos) {
    const uint32_t row=pos/n.x, z=row/n.y;
    const bool low=pos-row*n.x<n.x-n.x/2 && row-z*n.y<n.y-n.y/2 && z<n.z-n.z/2;
    return (low?coarse:fine)+pos;
}
// workspace contains two adjacent n-element arrays, for fine and coarse bands.
template<class T>
void wzp_decode_dyadic(const void* archive, uint32_t n, T* workspace,
                       const uint32_t* offsets, T q, dim3 dims, uint32_t bz, gpu::Stream stream);

} // namespace WALTZ::lossless
