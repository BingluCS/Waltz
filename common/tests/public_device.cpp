#include "waltz.hpp"
#include "gpu_compat.cuh"
#include "relative_bounds.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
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

template<class T> auto allocate(size_t n) {
    void* p = nullptr;
    check(WALTZ_GPU(Malloc)(&p, n * sizeof(T)));
    auto release = [](T* ptr) { (void)WALTZ_GPU(Free)(ptr); };
    return std::unique_ptr<T, decltype(release)>(static_cast<T*>(p), release);
}

template<class T>
void check_device_bounds() {
    auto input = allocate<T>(32769);
    check_value_range<T>([&](const T* data, size_t n) {
        check(WALTZ_GPU(Memcpy)(input.get(), data, n * sizeof(T), WALTZ_GPU(MemcpyHostToDevice)));
        return api::value_range(input.get(), n);
    });
    check_relative_bounds<T>([&](const WALTZ::Config& c, const T* data) {
        check(WALTZ_GPU(Memcpy)(input.get(), data, c.bytes(), WALTZ_GPU(MemcpyHostToDevice)));
        return api::resolve(c, input.get());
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
    auto input = allocate<T>(c.num), output = allocate<T>(c.num);
    auto archive = allocate<char>(cap);
    check(WALTZ_GPU(Memcpy)(input.get(), x.data(), c.bytes(), WALTZ_GPU(MemcpyHostToDevice)));
    const auto resolved = api::resolve(c, input.get());
    require(resolved.errorBoundMode == WALTZ_ABS && resolved.absErrorBound == legacy.absErrorBound &&
            c.errorBoundMode == mode, "bound resolution");
    const size_t n = api::compress(c, input.get(), archive.get());
    require(n > 0 && n <= cap && (!constant || n == 32), "unexpected encoded size");
    std::vector<char> a(n), b(n);
    check(WALTZ_GPU(Memcpy)(a.data(), archive.get(), n, WALTZ_GPU(MemcpyDeviceToHost)));
    require(WALTZ::d_decompress<T>(legacy, archive.get(), output.get(), nullptr, nullptr) == c.bytes(),
            "template decoder failed");
    check(WALTZ_GPU(Memcpy)(old.data(), output.get(), c.bytes(), WALTZ_GPU(MemcpyDeviceToHost)));

    check(WALTZ_GPU(Memset)(archive.get(), 0xa5, cap));
    require(WALTZ::d_compress<T>(legacy, input.get(), archive.get(), nullptr, nullptr) == n,
            "template encoder length mismatch");
    check(WALTZ_GPU(Memcpy)(b.data(), archive.get(), n, WALTZ_GPU(MemcpyDeviceToHost)));
    require(a == b, "device archive mismatch");
    check(WALTZ_GPU(Memset)(output.get(), 0xff, c.bytes()));
    auto reader = c;
    reader.errorBoundMode = WALTZ_REL;
    reader.relErrorBound = 0;
    require(api::decompress(reader, archive.get(), n, output.get()) == c.bytes(), "device decode length");
    check(WALTZ_GPU(Memcpy)(out.data(), output.get(), c.bytes(), WALTZ_GPU(MemcpyDeviceToHost)));
    require(!std::memcmp(old.data(), out.data(), c.bytes()), "device reconstruction mismatch");
    // Casting the archived double quantum to float must match compression.
    if (sizeof(T) == 4 && !constant) {
        std::fenv_t saved;
        require(std::fegetenv(&saved) == 0, "cannot save FP environment");
        for (int rounding : {FE_UPWARD, FE_DOWNWARD}) {
            require(std::fesetround(rounding) == 0, "cannot set rounding mode");
            require(api::compress(c, input.get(), archive.get()) == n, "archive length depends on rounding");
            require(std::fegetround() == rounding, "compress changed rounding");
            check(WALTZ_GPU(Memcpy)(b.data(), archive.get(), n, WALTZ_GPU(MemcpyDeviceToHost)));
            require(a == b, "archive depends on rounding");
            api::decompress(reader, archive.get(), n, output.get());
            require(std::fegetround() == rounding, "decode changed rounding");
            check(WALTZ_GPU(Memcpy)(out.data(), output.get(), c.bytes(), WALTZ_GPU(MemcpyDeviceToHost)));
            require(!std::memcmp(old.data(), out.data(), c.bytes()), "reconstruction depends on rounding");
        }
        std::fesetenv(&saved);
    }
    for (size_t i = 0; i < c.num; ++i)
        require(std::fabs(double(out[i]) - double(x[i])) <= legacy.absErrorBound, "bound violation");
    rejects([&] { api::decompress(c, archive.get(), n - 1, output.get()); }, "accepted truncation");
    ++reader.num;
    rejects([&] { api::decompress(reader, archive.get(), n, output.get()); }, "ignored stale decode count");
    rejects([&] { WALTZ::d_decompress<T>(reader, archive.get(), output.get(), nullptr, nullptr); },
            "trusted decoder ignored stale count");
    ++legacy.num;
    rejects([&] { api::compress(legacy, input.get(), archive.get()); }, "ignored stale encoder count");
    rejects([&] { WALTZ::d_compress<T>(legacy, input.get(), archive.get(), nullptr, nullptr); },
            "template encoder ignored stale count");
    c.type = sizeof(T) == 4 ? FP64 : FP32;
    rejects([&] { api::decompress(c, archive.get(), n, output.get()); }, "ignored output type");
    rejects([&] { api::compress(c, input.get(), archive.get()); }, "ignored input type");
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
