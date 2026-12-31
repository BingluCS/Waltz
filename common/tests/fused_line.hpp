#pragma once
#include "format/Layout.hpp"
#include "gpu_test.hpp"
#include <cstring>
#include <vector>

namespace waltz_test {
// On a one-row image the clipped Morton order is identity. A unit quantum
// represents every uint16 magnitude and its sign exactly, including +0.
// Exercise the real fused kernel without a second decoder in the library.
class FusedLine {
    WALTZ::gpu::Timer timer;
    Device<float> device;
    Device<uint32_t> offsets{8 * 256};
    std::vector<float> host;
public:
    explicit FusedLine(uint32_t n) : device(n), host(n) {
        std::vector<uint32_t> table(8 * 256);
        for (unsigned i = 0; i < table.size(); ++i) table[i] = i % 256;
        offsets.load(table);
    }
    bool verify(const void* archive, uint32_t bytes, const std::vector<uint16_t>& magnitudes,
                const std::vector<uint32_t>& signs, WALTZ::gpu::Stream stream = 0,
                double* ms = nullptr, uint32_t* nnz = nullptr) {
        const auto n = static_cast<uint32_t>(host.size());
        if (ms) timer.start(stream);
        WALTZ::lossless::wzp_decode<float>(archive, n, bytes, device.p, offsets.p, 1.0f, dim3(n, 1, 1), 1, nullptr, stream);
        if (ms) timer.record_stop(stream);
        WALTZ::gpu::check(WALTZ_GPU(MemcpyAsync)(host.data(), device.p, n * sizeof(float),
                                                WALTZ_GPU(MemcpyDeviceToHost), stream));
        WALTZ::gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
        if (ms) *ms = timer.elapsed_ready();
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
