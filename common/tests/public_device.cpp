#include "waltz.hpp"
#include "gpu_test.hpp"
#include "relative_bounds.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
#if WALTZ_HIP
namespace api = WALTZ::hip;
#else
namespace api = WALTZ::cuda;
#endif
using WALTZ::gpu::check;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F> void rejects(F call, const char* message) {
    try { call(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}

using waltz_test::Device;

template<class T>
void check_device_bounds() {
    Device<T> input(32769);
    check_value_range<T>([&](const T* data, size_t n) {
        check(WALTZ_GPU(Memcpy)(input.p, data, n * sizeof(T), WALTZ_GPU(MemcpyHostToDevice)));
        return api::value_range(input.p, n);
    });
    check_relative_bounds<T>([&](const WALTZ::Config& c, const T* data) {
        check(WALTZ_GPU(Memcpy)(input.p, data, c.bytes(), WALTZ_GPU(MemcpyHostToDevice)));
        Device<char> archive(api::compressed_buffer_capacity(c));
        api::compress(c, input.p, archive.p);
    });
}

template<class T>
void compare(WALTZ::Config c, waltz_error_mode mode, bool constant = false) {
    c.type = WALTZ::sample_type<T>();
    c.errorBoundMode = mode;
    c.relErrorBound = 1e-3;
    c.absErrorBound = 0.002;
    std::vector<T> x(c.num, T(-3.25)), first(c.num), out(c.num);
    if (!constant)
        for (size_t i = 0; i < c.num; ++i) x[i] = T(int(i % 17) - 8) / 2;
    const double expected = mode == WALTZ_ABS ? c.absErrorBound : (constant ? 0 : 8 * c.relErrorBound);

    const size_t cap = api::compressed_buffer_capacity(c);
    Device<T> input(c.num), output(c.num);
    Device<char> archive(cap);
    input.load(x);
    WALTZ::Config absolute = c;
    absolute.errorBoundMode = WALTZ_ABS;
    absolute.absErrorBound = expected;
    const size_t n = api::compress(c, input.p, archive.p);
    require(c.errorBoundMode == mode, "compress changed input configuration");
    require(n > 0 && n <= cap && (!constant || n == 32), "unexpected encoded size");
    std::vector<char> a(n), b(n);
    archive.read(a);
    require(api::decompress(c, archive.p, n, output.p) == c.bytes(),
            "device decoder failed");
    output.read(first);

    check(WALTZ_GPU(Memset)(archive.p, 0xa5, cap));
    require(api::compress(absolute, input.p, archive.p) == n,
            "ABS encoder length mismatch");
    archive.read(b);
    require(a == b, "device archive mismatch");
    check(WALTZ_GPU(Memset)(output.p, 0xff, c.bytes()));
    auto reader = c;
    reader.errorBoundMode = WALTZ_REL;
    reader.relErrorBound = 0;
    require(api::decompress(reader, archive.p, n, output.p) == c.bytes(), "device decode length");
    output.read(out);
    require(!std::memcmp(first.data(), out.data(), c.bytes()), "device reconstruction mismatch");
    for (size_t i = 0; i < c.num; ++i)
        require(std::fabs(double(out[i]) - double(x[i])) <= expected, "bound violation");
    rejects([&] { api::decompress(c, archive.p, n - 1, output.p); }, "accepted truncation");
    require(api::archive_size_limit(reader) >= n, "archive exceeds reader limit");
    reader = c;
    ++reader.num;
    rejects([&] { api::decompress(reader, archive.p, n, output.p); }, "ignored stale decode count");
    rejects([&] { api::compress(reader, input.p, archive.p); }, "ignored stale encoder count");
    c.type = sizeof(T) == 4 ? FP64 : FP32;
    rejects([&] { api::decompress(c, archive.p, n, output.p); }, "ignored output type");
    rejects([&] { api::compress(c, input.p, archive.p); }, "ignored input type");
}
} // namespace

int main() try {
    WALTZ::Waltz_report_enabled = false;
    check_device_bounds<float>();
    check_device_bounds<double>();
    rejects([] { api::compressed_buffer_capacity(WALTZ::Config(32768, 32768)); }, "accepted oversized 2D field");
    compare<float>(WALTZ::Config(37, 29), WALTZ_REL);
    compare<double>(WALTZ::Config(17, 15, 11), WALTZ_ABS);
    compare<double>(WALTZ::Config(1, 19), WALTZ_REL, true);
    compare<float>(WALTZ::Config(37, 29, 1), WALTZ_REL);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
