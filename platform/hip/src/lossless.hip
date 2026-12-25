#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <hip/hip_runtime.h>

#include <type_traits>

#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
#define WS 64
#else
#define WS 32
#endif

#include "lossless.cuh"

namespace WALTZ::lossless {
namespace {

constexpr uint32_t ITEMS_PER_THREAD = (ELEMS_PER_CHUNK + TPB - 1u) / TPB;

// Decoupled lookback, at WZP group granularity. A single atomic
// descriptor publishes both tag and value (including zero-length groups).
// Dynamic chunk tickets are issued by running CTAs in increasing order:
// before group g can finish, every predecessor chunk has a running producer
// or has already published. Never wait for a higher numbered group.
__device__ __forceinline__ uint32_t group_lookback(unsigned long long* desc,
        uint32_t g, uint32_t length) {

    constexpr unsigned long long partial = 1ull << 32, complete = 2ull << 32;
    uint32_t base = 0;
    if (g) {
        __atomic_store_n(desc+g,partial | length,__ATOMIC_RELEASE);
        for (uint32_t i = g; i != 0;) {
            --i;
            unsigned long long word;
            do { word = __atomic_load_n(desc+i,__ATOMIC_ACQUIRE); } while (!word);
            base += static_cast<uint32_t>(word);
            if (word & complete) break;
        }
    }
    __atomic_store_n(desc+g,complete | (base+length),__ATOMIC_RELEASE);
    return base;
}

__global__
__launch_bounds__(TPB)
void encode_kernel(const byte* __restrict__ input,
    uint32_t input_bytes, const uint32_t* __restrict__ sign_bitmap, byte* __restrict__ slots,
    byte* __restrict__ sign_slots, byte* __restrict__ meta,
    byte* __restrict__ cmpdata, unsigned int* __restrict__ group_done,
    unsigned long long* __restrict__ group_carry, unsigned long long* ticket, uint32_t* archive_bytes) {
    const uint32_t chunks = input_bytes / CS + (input_bytes % CS != 0U);
    __shared__ __align__(16) long long storage[(CS + TEMP_BYTES) / sizeof(long long)];
    constexpr int counter_slot = (CS + TEMP_BYTES) / sizeof(long long) - 2 - WS;
    byte* const raw = reinterpret_cast<byte*>(storage);
    byte* const transformed = raw;
    byte* const temp = raw + CS;

    __shared__ bool pack_ready;
    while (true) {
        if (threadIdx.x == 0)
            storage[counter_slot] = static_cast<long long>(atomicAdd(ticket, 1ull));
        __syncthreads();
        const uint32_t chunk = static_cast<uint32_t>(storage[counter_slot]);
        if (chunk >= chunks) {
            // The ticket is block-uniform. Keep the wavefronts converged
            // at loop exit: an immediate return can hang multi-group
            // encodes on gfx936 when the compiler folds the back edge.
            __syncthreads();
            return;
        }

        const uint32_t base = chunk * CS;
        const uint32_t raw_bytes = min(static_cast<uint32_t>(CS), input_bytes - base);
        uint32_t any = 0;
        if ((reinterpret_cast<uintptr_t>(input) & 15U) == 0U) {
            const auto* source128 = reinterpret_cast<const uint4*>(input + base);
            auto* shared128 = reinterpret_cast<uint4*>(raw);
            for (uint32_t i = threadIdx.x; i < raw_bytes / 16u; i += blockDim.x) {
                const uint4 value = source128[i];
                shared128[i] = value;
                any |= value.x | value.y | value.z | value.w;
            }
            const uint32_t extra = raw_bytes & 15u;
            if (threadIdx.x < extra) {
                const byte value = input[base + raw_bytes - extra + threadIdx.x];
                raw[raw_bytes - extra + threadIdx.x] = value;
                any |= value;
            }
        } else {
            for (uint32_t i = threadIdx.x; i < raw_bytes; i += blockDim.x) {
                const byte value = input[base + i];
                raw[i] = value;
                any |= value;
            }
        }
        if(raw_bytes<CS)for(U i=raw_bytes+threadIdx.x;i<CS;i+=TPB)raw[i]=0;
        const bool zero = __syncthreads_or(any != 0) == 0;

        uint32_t chunk_nnz = 0;
        uint32_t local_nnz = 0;
        uint32_t local_negative = 0;
        long long sign_exclusive = 0;
        byte* const chunk_sign_slot = sign_slots + static_cast<size_t>(chunk) * SIGN_SLOT_BYTES;

        if (!zero) {
            auto* sign_stage = reinterpret_cast<uint32_t*>(temp + 512);
            for (uint32_t i = threadIdx.x; i < SIGN_SLOT_BYTES / sizeof(uint32_t);
                 i += blockDim.x)
                sign_stage[i] = 0;
            __syncthreads();

            const auto* mag = reinterpret_cast<const uint16_t*>(raw);
            const uint32_t elements = raw_bytes / sizeof(uint16_t);
            const uint32_t start = threadIdx.x * ITEMS_PER_THREAD;
#if WALTZ_DCU_TUNED
            static_assert(32 % ITEMS_PER_THREAD == 0);
            const unsigned first = base / 2u + start;
            const unsigned sign_bits = start < elements ? sign_bitmap[first >> 5] >> (first & 31u) : 0;
#endif
            #pragma unroll
            for (uint32_t j = 0; j < ITEMS_PER_THREAD; ++j) {
                const uint32_t i = start + j;
                if (i < elements && mag[i] != 0) {
#if WALTZ_DCU_TUNED
                    if ((sign_bits >> j) & 1u)
#else
                    const uint32_t global = base / 2u + i;
                    if ((sign_bitmap[global >> 5u] >> (global & 31u)) & 1u)
#endif
                        local_negative |= 1u << local_nnz;
                    ++local_nnz;
                }
            }
            sign_exclusive=prefix(local_nnz,temp,chunk_nnz);
            if (local_negative != 0) {
                const uint32_t word = static_cast<uint32_t>(sign_exclusive) >> 5u;
                const uint32_t shift = static_cast<uint32_t>(sign_exclusive) & 31u;
                atomicOr(sign_stage + word, local_negative << shift);
                if (shift + local_nnz > 32u)
                    atomicOr(sign_stage + word + 1u, local_negative >> (32u - shift));
            }
            __syncthreads();
            const uint32_t sign_bytes = (chunk_nnz + 7u) / 8u;
            if (threadIdx.x*4 < sign_bytes)
                ((U*)chunk_sign_slot)[threadIdx.x] = sign_stage[threadIdx.x];
            __syncthreads();
        }

        uint32_t stored_bytes = 0;
        const byte* encoded = raw;
        bool stored_raw = false;
        if (!zero) {
            stored_bytes=pack_planes(raw,transformed,temp);
            if(stored_bytes>=raw_bytes||stored_bytes>=16383){
                stored_raw=true; stored_bytes=raw_bytes; encoded=input+base;
            }
        }
        byte* const destination = slots + static_cast<size_t>(chunk) * CS;
        if(!stored_raw){
            for(U i=threadIdx.x;i<stored_bytes/4;i+=512)((U*)destination)[i]=((const U*)encoded)[i];
            if((stored_bytes&3) && threadIdx.x<4)
                destination[(stored_bytes&~3u)+threadIdx.x]=threadIdx.x<(stored_bytes&3)?encoded[(stored_bytes&~3u)+threadIdx.x]:0;
        }else for(U i=threadIdx.x;i<((stored_bytes+3)&~3u);i+=512)destination[i]=i<stored_bytes?encoded[i]:0;
        if (threadIdx.x == 0) {
            const uint32_t sign_bytes = (chunk_nnz + 7u) / 8u;
            const uint32_t mag_code = stored_raw ? 0x3fffu : stored_bytes;
            const uint32_t sign_code = sign_bytes == SIGN_SLOT_BYTES ? 0u : sign_bytes;
            const uint32_t value = mag_code | (sign_code << 14u);
            byte* m = meta + static_cast<size_t>(chunk) * 3u;
            m[0] = static_cast<byte>(value);
            m[1] = static_cast<byte>(value >> 8u);
            m[2] = static_cast<byte>(value >> 16u);
        }
        if (!zero)
            __syncthreads();
        // Publish the slot/metadata writes. Only the last block in a group
        // acquires the other chunks and packs that group.
        if (threadIdx.x == 0) {
            const uint32_t group = chunk / GROUP_CHUNKS;
            const uint32_t count = min(GROUP_CHUNKS, chunks - group * GROUP_CHUNKS);

            pack_ready = __atomic_fetch_add(group_done+group,1U,__ATOMIC_ACQ_REL) + 1U == count;

        }
        __syncthreads();
        if (pack_ready) {
            __shared__ uint32_t group_prefix[GROUP_CHUNKS + 1];
            __shared__ uint32_t group_offset;
            auto* const group_offsets = reinterpret_cast<uint32_t*>(cmpdata);
            byte* const metadata = meta;
            __shared__ unsigned group_mask;
            byte* const payload = cmpdata + sizeof(uint32_t) * ((chunks + GROUP_CHUNKS - 1) / GROUP_CHUNKS);
            const uint32_t group = chunk / GROUP_CHUNKS;
            const uint32_t first = group * GROUP_CHUNKS;
            const uint32_t group_count = min(GROUP_CHUNKS, chunks - first);

            // One warp scans the group's lengths to obtain chunk offsets.
            if (threadIdx.x < 32) {
                const uint32_t lane = threadIdx.x;
                uint32_t bytes = 0;
                if (lane < group_count) {
                    const uint32_t m = load_meta24(metadata, first + lane);
                    bytes = decode_mag_bytes(m, min(static_cast<uint32_t>(CS),
                        input_bytes - (first + lane) * CS)) + decode_sign_bytes(m);
                }
                const uint32_t mask = uint32_t(__ballot(bytes != 0));
                uint32_t inclusive = bytes;
#pragma unroll
                for (uint32_t delta = 1; delta < GROUP_CHUNKS; delta <<= 1u) {
                    const uint32_t prior = __shfl_up(inclusive, delta, 32);
                    if (lane >= delta)
                        inclusive += prior;
                }
                if (lane == 0)
                    group_prefix[0] = 0;
                if (lane < group_count)
                    group_prefix[lane + 1u] = inclusive;
                if (lane + 1u == group_count) {
                    group_mask = mask;
                    const unsigned header = mask ? 2 + 3 * __popc(mask) : 0;
                    group_offset = group_lookback(group_carry, group, inclusive + header);
                    group_offsets[group] = mask ? group_offset : UINT32_MAX;
                    if (first + group_count == chunks) {
                        *archive_bytes = uint32_t(payload - cmpdata) + group_offset + inclusive + header;
                    }
                }
            }
            __syncthreads();

            // Each warp copies one chunk's magnitudes and signs.
            const uint32_t local = threadIdx.x >> 5u;
            const uint32_t lane = threadIdx.x & 31u;
            if (group_prefix[group_count] != 0U && local < group_count) {
                const uint32_t chunk = first + local;
                const uint32_t m = load_meta24(metadata, chunk);
                const uint32_t mag_bytes = decode_mag_bytes(m, min(static_cast<uint32_t>(CS),
                    input_bytes - chunk * CS));
                const uint32_t sign_bytes = decode_sign_bytes(m);
                byte* rec = payload + group_offset;
                if (local == 0 && lane < 2)
                    rec[lane] = byte(group_mask >> (8 * lane));
                const unsigned rank = __popc(group_mask & ((1u << local) - 1));
                if (mag_bytes && lane < 3)
                    rec[2 + rank * 3 + lane] = byte(m >> (8 * lane));
                byte* destination = rec + 2 + 3 * __popc(group_mask) + group_prefix[local];
                const byte* mag_source = slots + static_cast<size_t>(chunk) * CS;
                const byte* sign_source = sign_slots + static_cast<size_t>(chunk) * SIGN_SLOT_BYTES;
                #pragma unroll
                for (U k=0;k<2;k++){
                    const U count=k?sign_bytes:mag_bytes;
                    const byte* src=k?sign_source:mag_source;
                    byte* dst=destination+(k?mag_bytes:0);
                    U h=min(count,U(-uintptr_t(dst))&3u);
                    if(lane<h)dst[lane]=src[lane];
                    U body=(count-h)&~3u;
                    for(U i=4*lane;i<body;i+=128){
                        U v=((const U*)src)[i/4];
                        if(h)v=((v>>(h*8))|(((const U*)src)[i/4+1]<<(32-h*8)));
                        *(U*)(dst+h+i)=v;
                    }
                    if(h+body+lane<count)dst[h+body+lane]=src[h+body+lane];
                }
            }
            __syncthreads();
        }
    }
}

// A native XY plane has a single Z sample per Morton block. Whole 16x16
// Morton blocks can be written in row order. Partial Morton blocks retain their exact rank.
template<bool Zero,class T> __device__ __forceinline__ void store_plane_chunks(
    T* output,const uint32_t* offsets,unsigned nx,unsigned first,unsigned count,
    const uint16_t* mag,const uint16_t* signs,T q) {
    for(unsigned i=threadIdx.x;i<count;i+=blockDim.x) {
        const unsigned p=first+i, strip=p/(16u*nx);
        const unsigned within=p-strip*16u*nx, x0=(within>>8)*16;
        const unsigned rank=within&255u, origin=strip*16u*nx+x0;
        const bool full=x0+16<=nx;
        unsigned src=i, dst;
        if(full && rank<=i && 256-rank<=count-i) {
            dst=origin+(rank&15u)+(rank>>4)*nx;
            if constexpr(!Zero) src=i-rank+rank_16x16x2(rank);
        } else {
            dst=origin+offsets[(full ? 0u : 256u)+rank];
        }
        if constexpr(Zero) output[dst]=T(0);
        else {
            const T value=T(mag[src])*q;
            output[dst]=((signs[src>>4]>>(src&15))&1u) ? -value : value;
        }
    }
}

template <bool Plane, typename DirectT>
__global__ __launch_bounds__(TPB) void decode_kernel(
    const byte* __restrict__ cmpdata,
    uint32_t chunks,
    uint32_t groups,
    uint32_t output_bytes,
    DirectT* __restrict__ direct_coeff,
    const uint32_t* __restrict__ direct_offset,
    DirectT direct_q,
    uint32_t direct_nx, uint32_t direct_ny, uint32_t direct_nz,
    uint32_t direct_block_z, DirectT* coarse=nullptr, LowRouting route=LowRouting::Linear, unsigned store_layout=1) {
    CoefficientTarget<DirectT> target{direct_coeff,coarse,dim3(direct_nx,direct_ny,direct_nz),route};
    __shared__ __align__(16) long long storage[STORAGE_BYTES / sizeof(long long)];
    byte* const encoded = reinterpret_cast<byte*>(storage);
    byte* const expanded = encoded + CS;
    byte* const temp = expanded + CS;
    const uint32_t chunk = blockIdx.x;
    if (chunk >= chunks)
        return;

    const auto* group_offsets = reinterpret_cast<const uint32_t*>(cmpdata);
    const uint32_t group = chunk / GROUP_CHUNKS, local = chunk % GROUP_CHUNKS;
    const uint32_t off = group_offsets[group];
    const byte* body = reinterpret_cast<const byte*>(group_offsets + groups);
    const byte* rec = off == UINT32_MAX ? cmpdata : body + off;
    const unsigned mask = off == UINT32_MAX ? 0 : uint32_t(rec[0]) | (uint32_t(rec[1]) << 8);
    const byte* metadata = rec + 2;
    const byte* payload = metadata + 3 * __popc(mask);
    const uint32_t base = chunk * CS;
    const uint32_t raw_bytes = min(static_cast<uint32_t>(CS), output_bytes - base);

    const unsigned active_before = __popc(mask & ((1u << local) - 1));
    uint32_t stored_bytes = 0;
    {
        const uint32_t m = (mask & (1u << local)) ? load_meta24(metadata, active_before) : 0;
        stored_bytes = decode_mag_bytes(m, raw_bytes);
    }

    auto* const shared_begin = reinterpret_cast<uint32_t*>(storage);
    // Decode blocks used to make lane 0 serially walk every preceding chunk in
    // the group.  A warp-wide metadata scan computes the same local byte
    // offset in four shuffle steps.
    uint32_t chunk_begin = 0;
    if (stored_bytes != 0U) {
        if (threadIdx.x < 32) {
            const uint32_t lane = threadIdx.x;
            uint32_t bytes = 0;
            if (lane < active_before) {
                const uint32_t m = load_meta24(metadata, lane);
                // All predecessors of this chunk are complete.
                bytes = decode_mag_bytes(m, CS) + decode_sign_bytes(m);
            }
            for (int d = 16; d; d >>= 1) bytes += __shfl_xor(bytes, d, 32);

            if (lane == 0) *shared_begin = bytes;
        }
        __syncthreads();
        chunk_begin = *shared_begin;
        __syncthreads();
    }

    if (stored_bytes == 0) {
        if constexpr (Plane) {
            store_plane_chunks<true>(direct_coeff,direct_offset,direct_nx,base/2,raw_bytes/2,nullptr,nullptr,direct_q);
        } else {
            const uint32_t elements = raw_bytes / sizeof(uint16_t);
            const uint32_t elem_base = base / sizeof(uint16_t);
            if (store_layout == 2) {
                constexpr uint32_t BN = 16U * 16U * 2U;
                const size_t nxy = static_cast<size_t>(direct_nx) * direct_ny;
                const uint32_t first_bi = elem_base / BN;
                const uint32_t morton_block_count = elements / BN;
                auto* const origins = reinterpret_cast<size_t*>(expanded);
                if (threadIdx.x < morton_block_count)
                    origins[threadIdx.x] = target.origin(
                        first_bi + threadIdx.x, direct_nx, direct_ny, 2U);
                __syncthreads();
                // The layout contract guarantees complete 16x16x2 Morton blocks.
                // A zero chunk needs no Morton permutation; store 16 bytes
                // per lane, with each Morton block origin evaluated only once.
                constexpr uint32_t width = sizeof(uint4) / sizeof(DirectT);
                if ((reinterpret_cast<uintptr_t>(direct_coeff) & 15U) == 0U) {
                    for (uint32_t i = threadIdx.x * width; i < elements;
                         i += blockDim.x * width) {
                        const uint32_t natural = i & (BN - 1U);
                        const size_t local = (natural & 15U) +
                            static_cast<size_t>((natural >> 4U) & 15U) * direct_nx +
                            static_cast<size_t>(natural >> 8U) * nxy;
                        target.clear_vector(origins[i / BN] + local);
                    }
                } else {
                    // The caller may pass a naturally aligned T subview, not
                    // a 16-byte-aligned allocation base. No permutation is
                    // needed here either, but its stores must remain scalar.
                    for (uint32_t i = threadIdx.x; i < elements; i += blockDim.x) {
                        const uint32_t natural = i & (BN - 1U);
                        const size_t local = (natural & 15U) +
                            static_cast<size_t>((natural >> 4U) & 15U) * direct_nx +
                            static_cast<size_t>(natural >> 8U) * nxy;
                        target[origins[i / BN] + local] = static_cast<DirectT>(0);
                    }
                }
            } else if (store_layout == 3) {
                const size_t nxy = static_cast<size_t>(direct_nx) * direct_ny;
                const uint32_t first_bi = elem_base >> 12U;
                const size_t origin0 = target.origin(first_bi, direct_nx, direct_ny, 16U);
                const size_t origin1 = target.origin(first_bi + 1U, direct_nx, direct_ny, 16U);
                for (uint32_t i = threadIdx.x * 4U; i < elements; i += blockDim.x * 4U) {
                    const uint32_t natural = i & 4095U;
                    const uint32_t x = natural & 15U;
                    const uint32_t y = (natural >> 4U) & 15U;
                    const uint32_t z = natural >> 8U;
                    target.clear_vector((i < 4096U ? origin0 : origin1) +
                                 x + static_cast<size_t>(y) * direct_nx +
                                 static_cast<size_t>(z) * nxy);
                }
            } else {
                const bool full_layout = direct_nx % 16U == 0U && direct_ny % 16U == 0U &&
                                         direct_nz % direct_block_z == 0U;
                if (full_layout) {
                    const uint32_t block_n = 16U * 16U * direct_block_z;
                    if ((ELEMS_PER_CHUNK % block_n) == 0U) {
                        auto* const origins = reinterpret_cast<size_t*>(expanded);
                        const uint32_t first_bi = elem_base / block_n;
                        const uint32_t morton_block_count = (elements + block_n - 1U) / block_n;
                        if (threadIdx.x < morton_block_count)
                            origins[threadIdx.x] = target.origin(first_bi + threadIdx.x,
                                direct_nx, direct_ny, direct_block_z);
                        __syncthreads();
                        constexpr uint32_t width = sizeof(uint4) / sizeof(DirectT);
                        for (uint32_t i = threadIdx.x * width; i < elements; i += blockDim.x * width) {
                            const uint32_t pos = elem_base + i;
                            const uint32_t bi = pos / block_n;
                            const uint32_t natural = pos - bi * block_n;
                            const size_t offset = origins[bi - first_bi] +
                                (natural & 15U) + static_cast<size_t>((natural >> 4U) & 15U) * direct_nx +
                                static_cast<size_t>(natural >> 8U) * direct_nx * direct_ny;
                            target.clear_vector(offset);
                        }
                        return;
                    }
                    for (uint32_t i = threadIdx.x; i < elements; i += blockDim.x) {
                        const uint32_t pos = elem_base + i;
                        const uint32_t bi = pos / block_n;
                        const uint32_t rank = pos - bi * block_n;
                        target[target.origin(
                            bi, direct_nx, direct_ny, direct_block_z) +
                            direct_offset[rank]] = static_cast<DirectT>(0);
                    }
                } else {
                    auto* const runs = reinterpret_cast<ReorderWarp*>(expanded);
                    build_reorder_warps<true>(runs, elem_base, elements,
                        direct_nx, direct_ny, direct_nz, direct_block_z);
                    const uint32_t lane = threadIdx.x & 31U;
                    for (uint32_t warp_i = threadIdx.x & ~31U; warp_i < elements;
                         warp_i += blockDim.x) {
                        const uint32_t valid = min(32U, elements - warp_i);
                        const auto& run=runs[warp_i >> 5U];
                        constexpr unsigned width=16/sizeof(DirectT);
                        if((run.span&0x80000000U) && (run.span&0x7fffffffU)>=32 && valid==32 &&
                           ((direct_nx|run.table_rank)&(width-1U))==0 &&
                           (reinterpret_cast<uintptr_t>(direct_coeff+run.origin)&15U)==0) {
                            if(lane<32U/width) {
                                unsigned local=run.table_rank+lane*width;
                                size_t at=run.origin+(local&15U)+size_t((local>>4U)&15U)*direct_nx+size_t(local>>8U)*direct_nx*direct_ny;
                                target.clear_vector(at);
                            }
                            continue;
                        }
                        const size_t destination = reordered_warp_index<true>(
                            runs[warp_i >> 5U], elem_base + warp_i,
                            valid, direct_nx, direct_ny, direct_nz, direct_block_z, direct_offset,
                            elem_base, elements);
                        if (lane < valid) target[destination] = static_cast<DirectT>(0);
                    }
                }
            }
        }
        return;
    }

    const byte* source = payload + chunk_begin;
    for (uint32_t i = threadIdx.x; i < stored_bytes; i += blockDim.x)
        encoded[i] = source[i];
    __syncthreads();
    const byte* const decoded = encoded;
    U support=0;
    if(stored_bytes < raw_bytes){
        support=unpack_planes(encoded,expanded,temp);
    }else{
        for(U j=0;j<16;j++){
            U i=16*threadIdx.x+j;
            support|=U(i<raw_bytes/2&&((H*)encoded)[i])<<j;
        }
    }

    {
        __syncthreads();
        const auto* mag=(const H*)decoded;
        const U elements=raw_bytes/2;
        const byte* packed_sign=source+stored_bytes;
        U nn=__popc(support),total,off=prefix(nn,expanded,total);
        U bits=0;
        if(nn){
            U j=off/8,sh=off%8;
            U v=packed_sign[j];
            if(sh+nn>8)v|=U(packed_sign[j+1])<<8;
            if(sh+nn>16)v|=U(packed_sign[j+2])<<16;
            v>>=sh;
            if(support==65535)bits=v&65535;
            else for(U m=support;m;m&=m-1){if(v&1)bits|=m&-m;v>>=1;}
        }
        ((H*)temp)[threadIdx.x]=bits;
        __syncthreads();
        if constexpr (Plane) {
            store_plane_chunks<false>(direct_coeff,direct_offset,direct_nx,base/2,elements,mag,
                                      reinterpret_cast<const uint16_t*>(temp),direct_q);
        } else {
            const uint32_t elem_base = base / sizeof(uint16_t);
            if (store_layout == 2) {
                // A 16x16x2 Morton block has exactly one thread per natural element.
                // Invert the access direction so stores are row-major for every
                // aligned volume, independent of its global dimensions.
                auto* const negative_words = reinterpret_cast<uint16_t*>(temp);
                constexpr uint32_t BN = 16U * 16U * 2U;
                const uint32_t natural = threadIdx.x;
                const uint32_t source_rank = rank_16x16x2(natural);
                const uint32_t x = natural & 15U;
                const uint32_t y = (natural >> 4U) & 15U;
                const uint32_t z = natural >> 8U;
                const size_t natural_offset = x + static_cast<size_t>(y) * direct_nx +
                                              static_cast<size_t>(z) * direct_nx * direct_ny;
                uint32_t source_i = source_rank;
                const uint32_t nbx = direct_nx >> 4U;
                const uint32_t nby = direct_ny >> 4U;
                const size_t nxy = static_cast<size_t>(direct_nx) * direct_ny;
                const uint32_t first_bi = elem_base / BN;
                uint32_t bx = first_bi % nbx;
                const uint32_t byz = first_bi / nbx;
                uint32_t by = byz % nby;
                size_t morton_block_origin = static_cast<size_t>(bx * 16U) +
                                             static_cast<size_t>(by * 16U) * direct_nx +
                                             static_cast<size_t>(byz / nby * 2U) * nxy;
                for (uint32_t i = threadIdx.x; i < elements;
                     i += blockDim.x, source_i += BN) {
                    const uint32_t source_word = negative_words[source_i >> 4U];
                    const bool negative = ((source_word >> (source_i & 15U)) & 1U) != 0U;
                    const size_t destination = (route == LowRouting::PerMortonBlock
                        ? target.origin((elem_base + i) / BN, direct_nx, direct_ny, 2U)
                        : morton_block_origin) + natural_offset;
                    const DirectT value = static_cast<DirectT>(mag[source_i]) * direct_q;
                    target[destination] = negative ? -value : value;
                    if (++bx < nbx) {
                        morton_block_origin += 16U;
                    } else {
                        bx = 0U;
                        if (++by < nby) {
                            morton_block_origin += static_cast<size_t>(16U) * direct_nx -
                                                   static_cast<size_t>(nbx - 1U) * 16U;
                        } else {
                            by = 0U;
                            morton_block_origin += 2U * nxy -
                                                   static_cast<size_t>(nby - 1U) * 16U * direct_nx -
                                                   static_cast<size_t>(nbx - 1U) * 16U;
                        }
                    }
                }
            } else if (store_layout == 3) {
                // Decode/sign extraction naturally owns Morton-contiguous data.
                // Re-index the shared-memory reads instead so each warp writes
                // row-major XYZ coefficients.  This trades a few integer bit
                // operations for fully coalesced output stores and removes the
                // global rank->offset table read on complete deep Morton blocks.
                auto* const negative_words = reinterpret_cast<uint16_t*>(temp);
                const size_t nxy = static_cast<size_t>(direct_nx) * direct_ny;
                const uint32_t first_bi = elem_base >> 12U;
                const size_t origin0 = target.origin(first_bi, direct_nx, direct_ny, 16U);
                const size_t origin1 = target.origin(first_bi + 1U, direct_nx, direct_ny, 16U);
                for (uint32_t i = threadIdx.x; i < elements; i += blockDim.x) {
                    const uint32_t natural = i & 4095U;
                    const uint32_t source_rank =
                        rank_16x16_power2_z(natural, 16U);
                    const uint32_t source_i = (i & ~4095U) + source_rank;
                    const uint32_t sign_word = negative_words[source_i >> 4U];
                    const bool negative = ((sign_word >> (source_i & 15U)) & 1U) != 0U;
                    const DirectT value = static_cast<DirectT>(mag[source_i]) * direct_q;
                    const uint32_t x = natural & 15U;
                    const uint32_t y = (natural >> 4U) & 15U;
                    const uint32_t z = natural >> 8U;
                    const size_t destination =
                        (i < 4096U ? origin0 : origin1) + x +
                        static_cast<size_t>(y) * direct_nx + static_cast<size_t>(z) * nxy;
                    target[destination] = negative ? -value : value;
                }
            } else {
                const bool full_layout = direct_nx % 16U == 0U && direct_ny % 16U == 0U &&
                                         direct_nz % direct_block_z == 0U;
                if (full_layout) {
                    // Adjacent lanes handle adjacent Morton ranks. Cache each
                    // Morton block origin once, independently of the rank-offset table.
                    auto* const negative_words = reinterpret_cast<uint16_t*>(temp);
                    const uint32_t block_n = 16U * 16U * direct_block_z;
                    auto* const origins = reinterpret_cast<size_t*>(expanded);
                    const uint32_t first_bi = elem_base / block_n;
                    const uint32_t morton_block_count = (elem_base + elements - 1U) / block_n - first_bi + 1U;
                    if (threadIdx.x < morton_block_count)
                        origins[threadIdx.x] = target.origin(first_bi + threadIdx.x,
                            direct_nx, direct_ny, direct_block_z);
                    __syncthreads();
                    for (uint32_t i = threadIdx.x; i < elements; i += blockDim.x) {
                        const uint32_t pos = elem_base + i;
                        const uint32_t bi = pos / block_n;
                        const uint32_t rank = pos - bi * block_n;
                        const uint32_t sign_word = negative_words[i >> 4U];
                        const bool negative = ((sign_word >> (i & 15U)) & 1U) != 0U;
                        const DirectT value = static_cast<DirectT>(mag[i]) * direct_q;
                        const size_t origin = origins[bi - first_bi];
                        target[origin + direct_offset[rank]] = negative ? -value : value;
                    }
                } else {
                    // Unpack signs locally, then redistribute stores so adjacent
                    // lanes own adjacent ranks, for regular and short edge Morton blocks.
                    auto* const negative_words = reinterpret_cast<uint16_t*>(temp);
                    const uint32_t lane = threadIdx.x & 31U;
                    auto* const runs = reinterpret_cast<ReorderWarp*>(expanded);
                    build_reorder_warps(runs, elem_base, elements,
                        direct_nx, direct_ny, direct_nz, direct_block_z);
                    for (uint32_t warp_i = threadIdx.x & ~31U; warp_i < elements;
                         warp_i += blockDim.x) {
                        const uint32_t valid = min(32U, elements - warp_i);
                        const size_t destination = reordered_warp_index(
                            runs[warp_i >> 5U], elem_base + warp_i,
                            valid, direct_nx, direct_ny, direct_nz, direct_block_z, direct_offset);
                        if (lane < valid) {
                            const uint32_t i = warp_i + lane;
                            const uint32_t sign_word = negative_words[i >> 4U];
                            const DirectT value = static_cast<DirectT>(mag[i]) * direct_q;
                            target[destination] =
                                ((sign_word >> (i & 15U)) & 1U) ? -value : value;
                        }
                    }
                }
            }
        }
    }
}

} // namespace

void wzp_encode(const uint16_t* mag, const uint32_t* signs, uint32_t n, uint8_t* archive,
                uint8_t* work, uint32_t* bytes, gpu::Stream stream) {
    const uint32_t chunks = (n + ELEMS_PER_CHUNK - 1) / ELEMS_PER_CHUNK;
    const uint32_t groups = (chunks + GROUP_CHUNKS - 1) / GROUP_CHUNKS;
    uint8_t* sign_slots = work + size_t(chunks) * CS;
    uint8_t* metadata = sign_slots + size_t(chunks) * SIGN_SLOT_BYTES;
    uint8_t* counters = metadata + align_bytes(chunks * 3, 256);
    uint32_t* done = reinterpret_cast<uint32_t*>(counters);
    unsigned long long* carry = reinterpret_cast<unsigned long long*>(
        counters + align_bytes(groups * sizeof(uint32_t), 256));
    unsigned long long* ticket = carry + groups;
    static thread_local int cached_device = -1, units = 0;
    int device;
    gpu::check(hipGetDevice(&device));
    if (cached_device != device) {
        gpu::check(hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device));
        cached_device = device;
    }
    const unsigned workers = WALTZ_DCU_TUNED ? std::min(chunks, 2u * units) : 512;
    gpu::check(hipMemsetAsync(counters, 0, wzp_work_bytes(n) - (counters - work), stream));
    encode_kernel<<<workers, TPB, 0, stream>>>(reinterpret_cast<const byte*>(mag), n * sizeof(uint16_t),
        signs, work, sign_slots, metadata, archive, done, carry, ticket, bytes);
    gpu::check(hipGetLastError());
}

// Route the low octant per Morton block only when its boundary aligns with the blocks.
template<class T>
void wzp_decode(const void* archive, uint32_t n, T* output, const uint32_t* offsets, T q,
                const dim3& dims, uint32_t bz, T* coarse, gpu::Stream stream) {
    const uint32_t chunks = (n + ELEMS_PER_CHUNK - 1) / ELEMS_PER_CHUNK;
    const uint32_t groups = (chunks + GROUP_CHUNKS - 1) / GROUP_CHUNKS;
    const byte* input = static_cast<const byte*>(archive);
    const uint32_t bytes = n * sizeof(uint16_t);
    if (!coarse && dims.z == 1 && bz == 1 && !(dims.y & 15u) && dims.x <= UINT32_MAX / 16) {
        decode_kernel<true, T><<<chunks, TPB, 0, stream>>>(
            input, chunks, groups, bytes, output, offsets, q, dims.x, dims.y, 1, 1);
        gpu::check(hipGetLastError());
        return;
    }
    const bool whole = dims.x % 32 == 0 && dims.y % 32 == 0 && dims.z % (2 * bz) == 0;
    const LowRouting route = !coarse ? LowRouting::Linear
                             : whole ? LowRouting::PerMortonBlock : LowRouting::PerElement;
    const bool full = dims.x % 16 == 0 && dims.y % 16 == 0 && dims.z % bz == 0;
    const unsigned layout = full && bz == 2 ? 2 : (full && bz == 16 && std::is_same_v<T, float> ? 3 : 1);
    decode_kernel<false, T><<<chunks, TPB, 0, stream>>>(
        input, chunks, groups, bytes, output, offsets, q, dims.x, dims.y, dims.z, bz, coarse, route, layout);
    gpu::check(hipGetLastError());
}

template void wzp_decode<float>(const void*, uint32_t, float*, const uint32_t*, float,
                                const dim3&, uint32_t, float*, gpu::Stream);
template void wzp_decode<double>(const void*, uint32_t, double*, const uint32_t*, double,
                                 const dim3&, uint32_t, double*, gpu::Stream);

} // namespace WALTZ::lossless
