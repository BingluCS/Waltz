#include "fused_line.hpp"
#include "utils/Config.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

static void check(hipError_t error) {
    if (error != hipSuccess)
        throw std::runtime_error(hipGetErrorString(error));
}

int main() {
    hipStream_t stream = nullptr;
    try {
        check(hipStreamCreate(&stream));
        unsigned cases = 0;
        uint32_t* result = nullptr;
        check(hipMalloc(&result, sizeof(uint32_t)));
        // Grow, reuse unchanged capacity, shrink, then grow again.
        for (uint32_t n : {33U, 8193U, 8193U, 257U, 262147U, 65U}) {
            auto* previous_blob = WALTZ::WZPConfig::cmpdata;
            const auto previous_capacity = WALTZ::WZPConfig::capacity_n;
            waltz_test::FusedLine line(n);
            std::vector<uint16_t> input(n);
            std::vector<uint32_t> signs((n + 31U) / 32U);
            uint32_t expected_nnz = 0;
            for (uint32_t i = 0; i < n; ++i) {
                // Include zero partial chunks while exercising workspace reuse.
                const bool zero_tail = n >= 8192U && i >= (n / 8192U) * 8192U;
                input[i] = zero_tail || i % 7U == 0U ? 0U : static_cast<uint16_t>(1U + i % 65535U);
                expected_nnz += input[i] != 0;
                if (input[i] && (i & 1U))
                    signs[i >> 5U] |= 1U << (i & 31U);
            }
            uint16_t *src = nullptr;
            uint32_t *src_sign = nullptr;
            check(hipMalloc(&src, n * sizeof(uint16_t)));
            check(hipMalloc(&src_sign, signs.size() * sizeof(uint32_t)));
            check(hipMemcpyAsync(src, input.data(), n * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
            check(hipMemcpyAsync(src_sign, signs.data(), signs.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
            for (int repeat = 0; repeat < 3; ++repeat) {
                uint32_t nnz = 0;
                WALTZ::lossless::encode_into(src, src_sign, n, stream, result, nullptr, 0);
                uint32_t length = 0;
                check(hipMemcpyAsync(&length, result, sizeof(length), hipMemcpyDeviceToHost, stream));
                check(hipStreamSynchronize(stream));
                const size_t bytes = WALTZ::lossless::wzp_encoded_size(length);
                if (WALTZ::WZPConfig::capacity_n < n ||
                    (previous_capacity >= n && previous_blob != WALTZ::WZPConfig::cmpdata))
                    throw std::runtime_error("workspace capacity/reuse mismatch");
                const void* slices[] = {WALTZ::WZPConfig::slots, WALTZ::WZPConfig::sign_slots,
                                        WALTZ::WZPConfig::cmpdata, WALTZ::WZPConfig::group_done,
                                        WALTZ::WZPConfig::group_carry};
                for (const auto* slice : slices)
                    if (!slice || (reinterpret_cast<uintptr_t>(slice) & 255u))
                        throw std::runtime_error("unaligned WZP slab slice");
                if (!line.verify(WALTZ::WZPConfig::cmpdata, input, signs, stream, nullptr, &nnz))
                    throw std::runtime_error("round-trip mismatch");
                if (bytes > WALTZ::lossless::wzp_maxsize(n) || nnz != expected_nnz) {
                    std::fprintf(stderr, "n=%u bytes=%zu max=%zu nnz=%u expected=%u\n",
                                 n, bytes, WALTZ::lossless::wzp_maxsize(n), nnz, expected_nnz);
                    throw std::runtime_error("encoded size/nnz mismatch");
                }
                ++cases;
            }
            check(hipFree(src));
            check(hipFree(src_sign));
        }
        check(hipFree(result));
        check(hipStreamDestroy(stream));
        std::printf("PASS %u WZP cases: growth, reuse, signs, nnz, round-trip\n", cases);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
