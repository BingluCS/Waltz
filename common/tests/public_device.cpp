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
        return api::resolve(c, input.p);
    });
}

template<class T>
void compare(WALTZ::Config c, waltz_error_mode mode, bool constant = false) {
    c.type = WALTZ::sample_type<T>();
    c.errorBoundMode = mode;
    c.relErrorBound = 1e-3;
    c.absErrorBound = 0.002;
    std::vector<T> x(c.num, T(-3.25)), old(c.num), out(c.num);
    if (!constant)
        for (size_t i = 0; i < c.num; ++i) x[i] = T(int(i % 17) - 8) / 2;
    // Independently resolve the known [-4, 4] range for the template API.
    auto legacy = c;
    legacy.errorBoundMode = WALTZ_ABS;
    if (mode == WALTZ_REL) legacy.absErrorBound = constant ? 0 : 8 * c.relErrorBound;

    const size_t cap = api::compressed_buffer_capacity(c);
    Device<T> input(c.num), output(c.num);
    Device<char> archive(cap);
    input.load(x);
    const auto resolved = api::resolve(c, input.p);
    require(resolved.errorBoundMode == WALTZ_ABS && resolved.absErrorBound == legacy.absErrorBound &&
            c.errorBoundMode == mode, "bound resolution");
    const size_t n = api::compress(c, input.p, archive.p);
    require(n > 0 && n <= cap && (!constant || n == 32), "unexpected encoded size");
    std::vector<char> a(n), b(n);
    archive.read(a);
    require(WALTZ::d_decompress<T>(legacy, archive.p, output.p, nullptr, nullptr) == c.bytes(),
            "template decoder failed");
    output.read(old);

    check(WALTZ_GPU(Memset)(archive.p, 0xa5, cap));
    require(WALTZ::d_compress<T>(legacy, input.p, archive.p, nullptr, nullptr) == n,
            "template encoder length mismatch");
    archive.read(b);
    require(a == b, "device archive mismatch");
    check(WALTZ_GPU(Memset)(output.p, 0xff, c.bytes()));
    auto reader = c;
    reader.errorBoundMode = WALTZ_REL;
    reader.relErrorBound = 0;
    require(api::decompress(reader, archive.p, n, output.p) == c.bytes(), "device decode length");
    output.read(out);
    require(!std::memcmp(old.data(), out.data(), c.bytes()), "device reconstruction mismatch");
    // Casting the archived double quantum to float must match compression.
    if (sizeof(T) == 4 && !constant) {
        std::fenv_t saved;
        require(std::fegetenv(&saved) == 0, "cannot save FP environment");
        for (int rounding : {FE_UPWARD, FE_DOWNWARD}) {
            require(std::fesetround(rounding) == 0, "cannot set rounding mode");
            require(api::compress(c, input.p, archive.p) == n, "archive length depends on rounding");
            require(std::fegetround() == rounding, "compress changed rounding");
            archive.read(b);
            require(a == b, "archive depends on rounding");
            api::decompress(reader, archive.p, n, output.p);
            require(std::fegetround() == rounding, "decode changed rounding");
            output.read(out);
            require(!std::memcmp(old.data(), out.data(), c.bytes()), "reconstruction depends on rounding");
        }
        std::fesetenv(&saved);
    }
    for (size_t i = 0; i < c.num; ++i)
        require(std::fabs(double(out[i]) - double(x[i])) <= legacy.absErrorBound, "bound violation");
    rejects([&] { api::decompress(c, archive.p, n - 1, output.p); }, "accepted truncation");
    ++reader.num;
    rejects([&] { api::decompress(reader, archive.p, n, output.p); }, "ignored stale decode count");
    rejects([&] { WALTZ::d_decompress<T>(reader, archive.p, output.p, nullptr, nullptr); },
            "trusted decoder ignored stale count");
    ++legacy.num;
    rejects([&] { api::compress(legacy, input.p, archive.p); }, "ignored stale encoder count");
    rejects([&] { WALTZ::d_compress<T>(legacy, input.p, archive.p, nullptr, nullptr); },
            "template encoder ignored stale count");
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
