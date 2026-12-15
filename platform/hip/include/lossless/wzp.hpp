#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace WALTZ::lossless {

// Waltz Zero-aware Parallel magnitude codec.  The archive is chunk independent:
// groups of 16 have a LE32 offset or UINT32_MAX for an empty group. Each active
// group starts with a LE16 mask and one LE24 record per set bit.
// Nonzero chunks use the fast bit-plane sparse
// hierarchy.  All metadata and payload remain device resident.
// Encode into a caller-owned, 8-byte aligned archive payload or use
// the internal slab when archive is null.
void encode_into(const uint16_t* input, const uint32_t* signs, uint32_t n,
                 hipStream_t stream, uint32_t* payload_bytes, unsigned char* archive,
                 size_t capacity);
// Overlap with work submitted after the hand-off on producer. Both queues
// must have completed before workspace reuse. The caller owns ready.
void encode_into(const uint16_t* input, const uint32_t* signs, uint32_t n,
                 hipStream_t stream, uint32_t* payload_bytes, unsigned char* archive,
                 size_t capacity, hipStream_t producer, hipEvent_t ready);
void wzp_prealloc(uint32_t n, hipStream_t stream = 0);
size_t wzp_maxsize(uint32_t n);
size_t wzp_encode_with_sign(const uint16_t* input,
                            const uint32_t* sign_bitmap,
                            uint32_t n,
                            uint32_t* nnz,
                            double* ms,
                            hipStream_t stream = 0);
// Call finish before another WZP operation reuses the workspace/timing events.
void wzp_encode(const uint16_t* input,
                                 const uint32_t* sign_bitmap,
                                 uint32_t n,
                                 hipStream_t stream = 0);
// Publish the payload byte count on device for a joined compression readback.
void wzp_encode_archive(const uint16_t* input, const uint32_t* signs, uint32_t n,
                        hipStream_t stream, uint32_t* payload_bytes);
size_t wzp_encoded_size(uint32_t payload_bytes);
double wzp_elapsed();
size_t wzp_encode_with_sign_finish(uint32_t* nnz, double* ms);
const void* wzp_encoded_buf();
// Requires completion of the decode stream, before reusing WZP's timing events.
double wzp_decode_elapsed();
// Decoders enqueue on stream. If ms is non-null they wait and return elapsed
// time; otherwise the caller must order output consumers on the same stream
// or synchronize before host access/workspace reuse.
void wzp_decode_with_sign(const void* cmpdata,
                          uint32_t n,
                          uint16_t* output,
                          uint32_t* sign_bitmap,
                          double* ms,
                          hipStream_t stream = 0);
// offset_table is rank -> row-major offset: slot 0 for regular bricks, slots
// 1..7 for short X/Y/Z combinations, each with stride 256*block_z entries.
// Edge-capable calls require the matching edge slots to have been built.
void wzp_decode_reordered_float(const void* cmpdata,
                                uint32_t n,
                                float* output,
                                const uint32_t* offset_table,
                                float q,
                                dim3 dims,
                                uint32_t block_z,
                                double* ms,
                                hipStream_t stream = 0);
void wzp_decode_reordered_double(const void* cmpdata,
                                 uint32_t n,
                                 double* output,
                                 const uint32_t* offset_table,
                                 double q,
                                 dim3 dims,
                                 uint32_t block_z,
                                 double* ms,
                                 hipStream_t stream = 0);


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
                       const uint32_t* offsets, T q, dim3 dims, uint32_t bz, hipStream_t stream);

} // namespace WALTZ::lossless
