#include "waltz.h"
#include "gpu_test.hpp"
#include "relative_bounds.hpp"
#include <type_traits>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using WALTZ::gpu::check;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

using waltz_test::Device;

template<class T>
void check_device_bounds() {
    Device<T> input(32769);
    check_value_range<T>([&](const T* data, size_t n) {
        check(WALTZ_GPU(Memcpy)(input.p, data, n * sizeof(T), WALTZ_GPU(MemcpyHostToDevice)));
        return WALTZ_GPU_API(value_range)(input.p, n, WALTZ::sample_type<T>(), nullptr);
    });
    check_relative_bounds<T>([&](const WaltzConfig& c, const T* data) {
        check(WALTZ_GPU(Memcpy)(input.p, data, c.bytes(), WALTZ_GPU(MemcpyHostToDevice)));
        const size_t cap = WALTZ_GPU_API(compressed_buffer_capacity)(&c);
        Device<char> archive(cap);
        return WALTZ_GPU_API(compress)(&c, input.p, archive.p, cap, nullptr);
    });
}

template<class T>
void compare(WaltzConfig c, waltz_error_mode mode, bool constant = false) {
    c.type = WALTZ::sample_type<T>();
    c.errorBoundMode = mode;
    c.relErrorBound = 1e-3;
    c.absErrorBound = 0.002;
    std::vector<T> x(c.num, T(-3.25)), first(c.num), out(c.num);
    if (!constant)
        for (size_t i = 0; i < c.num; ++i) x[i] = T(int(i % 17) - 8) / 2;
    const double expected = mode == WALTZ_ABS ? c.absErrorBound : (constant ? 0 : 8 * c.relErrorBound);

    const size_t cap = WALTZ_GPU_API(compressed_buffer_capacity)(&c);
    Device<T> input(c.num), output(c.num);
    Device<char> archive(cap);
    input.load(x);
    WaltzConfig absolute = c;
    absolute.errorBoundMode = WALTZ_ABS;
    absolute.absErrorBound = expected;
    const size_t n = WALTZ_GPU_API(compress)(&c, input.p, archive.p, cap, nullptr);
    require(c.errorBoundMode == mode, "compress changed input configuration");
    require(n > 0 && n <= cap && (!constant || n == 32), "unexpected encoded size");
    std::vector<char> a(n), b(n);
    archive.read(a);
    require(WALTZ_GPU_API(decompress)(&c, archive.p, n, output.p, c.bytes(), nullptr) == c.bytes(),
            "device decoder failed");
    output.read(first);

    check(WALTZ_GPU(Memset)(archive.p, 0xa5, cap));
    require(WALTZ_GPU_API(compress)(&absolute, input.p, archive.p, cap, nullptr) == n,
            "ABS encoder length mismatch");
    archive.read(b);
    require(a == b, "device archive mismatch");
    check(WALTZ_GPU(Memset)(output.p, 0xff, c.bytes()));
    auto reader = c;
    reader.errorBoundMode = WALTZ_REL;
    reader.relErrorBound = 0;
    require(WALTZ_GPU_API(decompress)(&reader, archive.p, n, output.p, c.bytes(), nullptr) == c.bytes(), "device decode length");
    output.read(out);
    require(!std::memcmp(first.data(), out.data(), c.bytes()), "device reconstruction mismatch");
    for (size_t i = 0; i < c.num; ++i)
        require(std::fabs(double(out[i]) - double(x[i])) <= expected, "bound violation");
    require(!WALTZ_GPU_API(decompress)(&c, archive.p, n - 1, output.p, c.bytes(), nullptr), "accepted truncation");
    require(*WALTZ_GPU_API(last_error)(), "missing error for truncated archive");
    require(!WALTZ_GPU_API(decompress)(&c, archive.p, n, output.p, c.bytes()-1, nullptr), "short output");
    require(!WALTZ_GPU_API(compress)(&c, input.p, archive.p, n-1, nullptr), "short archive");
    require(WALTZ_GPU_API(archive_size_limit)(&reader) >= n, "archive exceeds reader limit");
    require(!*WALTZ_GPU_API(last_error)(), "stale GPU diagnostic");
    reader = c;
    ++reader.num;
    require(!WALTZ_GPU_API(decompress)(&reader, archive.p, n, output.p, c.bytes(), nullptr), "stale decode count");
    require(!WALTZ_GPU_API(compress)(&reader, input.p, archive.p, cap, nullptr), "stale encoder count");
    Device<double> wide_output(c.num);
    c.type = std::is_same_v<T, float> ? FP64 : FP32;
    require(!WALTZ_GPU_API(decompress)(&c, archive.p, n, wide_output.p, c.bytes(), nullptr), "wrong archive type");
}
} // namespace

int main() try {
    WALTZ::Waltz_report_enabled = false;
    check_device_bounds<float>();
    check_device_bounds<double>();
    const WaltzConfig large(32768, 32768);
    require(!WALTZ_GPU_API(compressed_buffer_capacity)(&large), "accepted oversized 2D field");
    compare<float>(WaltzConfig(37, 29), WALTZ_REL);
    compare<double>(WaltzConfig(17, 15, 11), WALTZ_ABS);
    compare<double>(WaltzConfig(1, 19), WALTZ_REL, true);
    compare<float>(WaltzConfig(37, 29, 1), WALTZ_REL);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
