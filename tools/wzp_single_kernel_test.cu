// Public-API regression for fused encode/pack: counter reuse, capacity growth,
// split/convenience API interleaving, raw tails, and unaligned input pointers.
#include "lossless/wzp.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(2);
    }
}

// Validate the exact sentinel, mask, active records, and every physical offset.
static bool ordered_wire(const std::vector<unsigned char>& wire,uint32_t n) {
    const unsigned chunks=(n+8191)/8192, groups=(chunks+15)/16;
    size_t pos=groups*4;
    if(wire.size()<pos)return false;
    for(unsigned g=0;g<groups;++g) {
        uint32_t off;std::memcpy(&off,wire.data()+4*g,4);
        if(off==UINT32_MAX)continue;
        if(off!=pos-groups*4 || wire.size()-pos<2)return false;
        unsigned mask=wire[pos]|(uint32_t(wire[pos+1])<<8);
        const unsigned count=std::min(16u,chunks-16*g);
        if(!mask || mask>>count)return false;
        const auto* record=wire.data()+pos+2;
        pos+=2+3*__builtin_popcount(mask);
        if(pos>wire.size())return false;
        for(unsigned j=0;j<count;++j) if(mask&(1u<<j)) {
            unsigned m=record[0]|(unsigned(record[1])<<8)|(unsigned(record[2])<<16);
            record+=3; unsigned mag=m&0x3fff,sign=m>>14;
            if(!mag)return false;
            pos+=(mag==0x3fff?2u*std::min(8192u,n-(16*g+j)*8192):mag)+(sign?sign:1024u);
            if(pos>wire.size())return false;
        }
    }
    return pos==wire.size();
}

int main(int argc, char**) {
    // Optional argument: smaller racecheck run, retaining multi-group tails.
    const unsigned repeats = argc > 1 ? 3U : 9U;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    unsigned cases = 0;
    constexpr uint32_t stress = 65U * 16U * 8192U + 1U; // > 512 persistent CTA tickets
    for (uint32_t n : {1U, 17U, 8191U, 8192U, 8193U, 139387U, 1048576U, stress, 8193U, 17U}) {
        if (argc > 1 && n >= 1048576U) continue;
        for (unsigned pattern = 0; pattern < 4; ++pattern) {
            if (n == stress && pattern != 3) continue;
            std::vector<uint16_t> input(n), output(n);
            std::vector<uint32_t> signs((n + 31U) / 32U), restored(signs.size());
            uint32_t rng = 123456789U, expected_nnz = 0;
            for (uint32_t i = 0; i < n; ++i) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                input[i] = pattern == 0 ? 0U : pattern == 1 ? (i % 101U == 0U ? rng & 255U : 0U) : rng;
                // Empty groups before, between, and after nonempty groups.
                if (pattern == 3 && (i / (16u * 8192u)) % 3u != 1u) input[i] = 0;
                if (input[i]) {
                    ++expected_nnz;
                    if (i % 3U == 1U) signs[i / 32U] |= 1U << (i % 32U);
                }
            }
            for (unsigned offset : {0U, 1U}) {
                uint16_t *allocation, *decoded;
                uint32_t *sign, *decoded_sign;
                check(cudaMalloc(&allocation, (n + 8ULL) * sizeof(uint16_t)));
                check(cudaMalloc(&decoded, n * sizeof(uint16_t)));
                check(cudaMalloc(&sign, signs.size() * sizeof(uint32_t)));
                check(cudaMalloc(&decoded_sign, signs.size() * sizeof(uint32_t)));
                uint16_t* src = allocation + offset;
                check(cudaMemcpyAsync(src, input.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                check(cudaMemcpyAsync(sign, signs.data(), signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
                size_t signed_bytes = 0;
                std::vector<unsigned char> reference;
                for (unsigned rep = 0; rep < repeats; ++rep) {
                    uint32_t nnz = 0;
                    size_t bytes;
                    if (rep % 2 == 0) {
                        WALTZ::lossless::wzp_encode(src, sign, n, stream);
                        bytes = WALTZ::lossless::wzp_encode_with_sign_finish(&nnz, nullptr);
                    } else {
                        bytes = WALTZ::lossless::wzp_encode_with_sign(src, sign, n, &nnz, nullptr, stream);
                    }
                    if (bytes > WALTZ::lossless::wzp_maxsize(n)) return 3;
                    std::vector<unsigned char> wire(bytes);
                    check(cudaMemcpyAsync(wire.data(), WALTZ::lossless::wzp_encoded_buf(), bytes, cudaMemcpyDeviceToHost, stream));
                    WALTZ::lossless::wzp_decode_with_sign(WALTZ::lossless::wzp_encoded_buf(), n, decoded, decoded_sign, nullptr, stream);
                    check(cudaMemcpyAsync(restored.data(), decoded_sign, signs.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                    check(cudaMemcpyAsync(output.data(), decoded, n * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                    check(cudaStreamSynchronize(stream));
                    if (!ordered_wire(wire, n) || (rep && wire != reference) ||
                        output != input || restored != signs || nnz != expected_nnz ||
                        bytes > WALTZ::lossless::wzp_maxsize(n) || (signed_bytes && signed_bytes != bytes)) {
                        std::fprintf(stderr, "FAIL n=%u pattern=%u offset=%u rep=%u\n", n, pattern, offset, rep);
                        return 3;
                    }
                    signed_bytes = bytes;
                    if (!rep) reference.swap(wire);
                }
                check(cudaFree(allocation)); check(cudaFree(decoded));
                check(cudaFree(sign)); check(cudaFree(decoded_sign));
                ++cases;
            }
        }
    }
    check(cudaStreamDestroy(stream));
    std::printf("PASS: %u cases, %u interleaved encode/decode calls each\n", cases, repeats);
}
