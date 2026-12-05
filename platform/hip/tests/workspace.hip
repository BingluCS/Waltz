#include "lossless/wzp.hpp"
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
        // Grow, reuse unchanged capacity, shrink, then grow again.
        for (uint32_t n : {33U, 8193U, 8193U, 257U, 262147U, 65U}) {
            auto* previous_blob = WALTZ::WZPConfig::cmpdata;
            const auto previous_capacity = WALTZ::WZPConfig::capacity_n;
            WALTZ::lossless::wzp_prealloc(n, stream);
            if (WALTZ::WZPConfig::capacity_n < n ||
                WALTZ::lossless::wzp_encoded_buf() != WALTZ::WZPConfig::cmpdata ||
                (previous_capacity >= n && previous_blob != WALTZ::WZPConfig::cmpdata))
                throw std::runtime_error("workspace capacity/reuse mismatch");

            const void* slices[] = {WALTZ::WZPConfig::slots, WALTZ::WZPConfig::sign_slots,
                                    WALTZ::WZPConfig::cmpdata, WALTZ::WZPConfig::group_done,
                                    WALTZ::WZPConfig::group_carry};
            for (const auto* slice : slices)
                if (!slice || (reinterpret_cast<uintptr_t>(slice) & 255u))
                    throw std::runtime_error("unaligned WZP slab slice");
            std::vector<uint16_t> input(n), output(n);
            std::vector<uint32_t> signs((n + 31U) / 32U), decoded_signs(signs.size());
            uint32_t expected_nnz = 0;
            for (uint32_t i = 0; i < n; ++i) {
                // Include zero partial chunks while exercising workspace reuse.
                const bool zero_tail = n >= 8192U && i >= (n / 8192U) * 8192U;
                input[i] = zero_tail || i % 7U == 0U ? 0U : static_cast<uint16_t>(1U + i % 65535U);
                expected_nnz += input[i] != 0;
                if (input[i] && (i & 1U))
                    signs[i >> 5U] |= 1U << (i & 31U);
            }
            uint16_t *src = nullptr, *dst = nullptr;
            uint32_t *src_sign = nullptr, *dst_sign = nullptr;
            check(hipMalloc(&src, n * sizeof(uint16_t)));
            check(hipMalloc(&dst, n * sizeof(uint16_t)));
            check(hipMalloc(&src_sign, signs.size() * sizeof(uint32_t)));
            check(hipMalloc(&dst_sign, signs.size() * sizeof(uint32_t)));
            check(hipMemcpyAsync(src, input.data(), n * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
            check(hipMemcpyAsync(src_sign, signs.data(), signs.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
            for (int repeat = 0; repeat < 3; ++repeat) {
                uint32_t nnz = 0;
                const size_t bytes = WALTZ::lossless::wzp_encode_with_sign(src, src_sign, n, &nnz, nullptr, stream);
                if (bytes > WALTZ::lossless::wzp_maxsize(n) || nnz != expected_nnz) {
                    std::fprintf(stderr, "n=%u bytes=%zu max=%zu nnz=%u expected=%u\n",
                                 n, bytes, WALTZ::lossless::wzp_maxsize(n), nnz, expected_nnz);
                    throw std::runtime_error("encoded size/nnz mismatch");
                }
                WALTZ::lossless::wzp_decode_with_sign(WALTZ::lossless::wzp_encoded_buf(), n, dst, dst_sign, nullptr, stream);
                check(hipMemcpyAsync(output.data(), dst, n * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
                check(hipMemcpyAsync(decoded_signs.data(), dst_sign, signs.size() * sizeof(uint32_t), hipMemcpyDeviceToHost, stream));
                check(hipStreamSynchronize(stream));
                if (input != output || signs != decoded_signs)
                    throw std::runtime_error("round-trip mismatch");
                ++cases;
            }
            check(hipFree(src));
            check(hipFree(dst));
            check(hipFree(src_sign));
            check(hipFree(dst_sign));
        }
        check(hipStreamDestroy(stream));
        std::printf("PASS %u WZP cases: growth, reuse, signs, nnz, round-trip\n", cases);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
