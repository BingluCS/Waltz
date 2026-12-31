#include "fused_line.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <fstream>
#include <vector>

namespace {
void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(error));
        std::exit(2);
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s INPUT.qmag\n", argv[0]);
        return 2;
    }
    std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
    if (!file)
        return 2;
    const size_t bytes = static_cast<size_t>(file.tellg());
    if (!bytes || (bytes & 1u) != 0 || bytes / 2 > UINT32_MAX)
        return 2;
    std::vector<uint16_t> input(bytes / 2);
    std::vector<uint32_t> sign((input.size() + 31u) / 32u, 0);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(input.data()), bytes);
    // The encoder always stores signs; use deterministic synthetic signs.
    for (size_t i = 0; i < input.size(); ++i)
        if (input[i] != 0 && (i % 3u) == 1u)
            sign[i >> 5u] |= 1u << (i & 31u);
    uint16_t *device_input = nullptr;
    uint32_t *device_sign = nullptr;
    check(cudaMalloc(&device_input, bytes), "allocate input");
    check(cudaMalloc(&device_sign, sign.size() * sizeof(uint32_t)), "allocate sign");
    check(cudaMemcpy(
              device_sign, sign.data(), sign.size() * sizeof(uint32_t), cudaMemcpyHostToDevice),
          "copy sign");
    check(cudaMemcpy(device_input, input.data(), bytes, cudaMemcpyHostToDevice), "copy input");
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    const uint32_t n = static_cast<uint32_t>(input.size());
    waltz_test::FusedLine line(n);
    double encode_ms = 0, decode_ms = 0;
    uint32_t nnz = 0;
    waltz_test::Device<uint8_t> work(WALTZ::lossless::wzp_work_bytes(n));
    waltz_test::Device<uint32_t> result(1);
    WALTZ::gpu::Timer timer;
    waltz_test::Device<uint8_t> payload(WALTZ::lossless::wzp_maxsize(n));
    timer.start(stream);
    WALTZ::lossless::wzp_encode(device_input, device_sign, n, payload.p, work.p, result.p, stream);
    timer.record_stop(stream);
    uint32_t compressed = 0;
    check(cudaMemcpyAsync(&compressed, result.p, sizeof(compressed), cudaMemcpyDeviceToHost, stream), "encoded size");
    check(cudaStreamSynchronize(stream), "encode");
    encode_ms = timer.elapsed_ready();
    if (const char* dump = std::getenv("WZP_DUMP")) {
        std::vector<unsigned char> archive(compressed);
        check(cudaMemcpy(archive.data(),
                         payload.p,
                         archive.size(),
                         cudaMemcpyDeviceToHost),
              "archive copy");
        std::ofstream out(dump, std::ios::binary);
        out.write(reinterpret_cast<const char*>(archive.data()), archive.size());
    }
    const bool same = line.verify(payload.p, compressed, input, sign, stream, &decode_ms, &nnz);
    std::printf("input=%zu compressed=%u ratio=%.6f encode=%.6fms %.3fGB/s "
                "fused_decode=%.6fms %.3fGB/s verify=%s nnz=%u\n",
                bytes,
                compressed,
                static_cast<double>(bytes) / compressed,
                encode_ms,
                bytes / (encode_ms * 1.0e6),
                decode_ms,
                bytes / (decode_ms * 1.0e6),
                same ? "OK" : "FAIL",
                nnz);
    cudaStreamDestroy(stream);
    cudaFree(device_sign);
    cudaFree(device_input);
    return same ? 0 : 1;
}
