#pragma once
#include "lossless/wzp.hpp"
#include <cstring>
#include <vector>

namespace waltz_test {
// On a one-row image the clipped Morton order is identity. A unit quantum
// represents every uint16 magnitude and its sign exactly, including +0.
// Exercise the real fused kernel without a second decoder in the library.
class FusedLine {
    float* device = nullptr;
    uint32_t* offsets = nullptr;
    std::vector<float> host;
public:
    explicit FusedLine(uint32_t n) : host(n) {
        uint32_t table[8 * 256];
        for (unsigned i = 0; i < 8 * 256; ++i) table[i] = i % 256;
        WALTZ::gpu::check(WALTZ_GPU(Malloc)(&offsets, sizeof(table)));
        WALTZ::gpu::check(WALTZ_GPU(Memcpy)(offsets, table, sizeof(table), WALTZ_GPU(MemcpyHostToDevice)));
        WALTZ::gpu::check(WALTZ_GPU(Malloc)(&device, n * sizeof(float)));
    }
    FusedLine(const FusedLine&) = delete;
    FusedLine& operator=(const FusedLine&) = delete;
    ~FusedLine() {
        (void)WALTZ_GPU(Free)(device);
        (void)WALTZ_GPU(Free)(offsets);
    }
    bool verify(const void* archive, const std::vector<uint16_t>& magnitudes,
                const std::vector<uint32_t>& signs, WALTZ::gpu::Stream stream = 0,
                double* ms = nullptr, uint32_t* nnz = nullptr) {
        const auto n = static_cast<uint32_t>(host.size());
        WALTZ::lossless::wzp_decode_reordered(archive, n, device, offsets, 1.0f,
                                              dim3(n, 1, 1), 1, ms, stream);
        WALTZ::gpu::check(WALTZ_GPU(MemcpyAsync)(host.data(), device, n * sizeof(float),
                                                WALTZ_GPU(MemcpyDeviceToHost), stream));
        WALTZ::gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
        uint32_t nonzero = 0;
        for (uint32_t i = 0; i < n; ++i) {
            nonzero += host[i] != 0;
            const float value = magnitudes[i];
            const float expected = (signs[i / 32] >> (i % 32)) & 1u ? -value : value;
            if (std::memcmp(&host[i], &expected, sizeof(float))) return false;
        }
        if (nnz) *nnz = nonzero;
        return true;
    }
};
} // namespace waltz_test
