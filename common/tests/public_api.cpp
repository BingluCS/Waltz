#include "waltz.h"
#include "relative_bounds.hpp"
#include <type_traits>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F>
void rejects(F call, const char* message) {
    try { call(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}

template<class T>
void compare(WaltzConfig cfg, waltz_error_mode mode, bool constant = false) {
    cfg.type = std::is_same_v<T, float> ? FP32 : FP64;
    cfg.errorBoundMode = mode;
    cfg.absErrorBound = 0.002;
    cfg.relErrorBound = 1e-3;
    cfg.validate();
    require(cfg.bytes() == cfg.num * sizeof(T), "incorrect input size");

    std::vector<T> x(cfg.num, T(-2.5)), ref(cfg.num), out(cfg.num);
    if (!constant)
        for (size_t i = 0; i < x.size(); ++i) x[i] = T(int(i * 11 % 17) - 8) / 2;
    const auto mm = std::minmax_element(x.begin(), x.end());
    const double eb = mode == WALTZ_REL
        ? cfg.relErrorBound * (double(*mm.second) - double(*mm.first)) : cfg.absErrorBound;
    WaltzConfig absolute = cfg;
    absolute.errorBoundMode = WALTZ_ABS;
    absolute.absErrorBound = eb;
    std::vector<char> archive(Waltz_cpu_compressed_buffer_capacity(&cfg));
    std::vector<char> expected(Waltz_cpu_compressed_buffer_capacity(&absolute));
    const size_t used = Waltz_cpu_compress(&cfg, x.data(), archive.data(), archive.size());
    require(used && cfg.errorBoundMode == mode, "compression failed or changed configuration");
    WALTZ::validate_archive<T>(archive.data(), used, cfg.dimx, cfg.dimy, cfg.dimz);
    const size_t size = Waltz_cpu_compress(&absolute, x.data(), expected.data(), expected.size());
    require(size == used && !std::memcmp(archive.data(), expected.data(), size), "ABS archive mismatch");
    require(Waltz_cpu_decompress(&cfg, archive.data(), used, ref.data(), cfg.bytes()) == cfg.bytes(),
            "round-trip failed");
    if (constant) require(used == 32, "constant REL did not produce a 32-byte record");
    WaltzConfig reader = cfg;
    reader.errorBoundMode = WALTZ_REL;
    reader.relErrorBound = 0; // A reader does not need the encoder's bound.
    require(Waltz_cpu_archive_size_limit(&reader) >= used, "archive exceeds reader limit");
    require(Waltz_cpu_decompress(&reader, expected.data(), size, out.data(), cfg.bytes()) == cfg.bytes(), "decode length");
    require(!std::memcmp(out.data(), ref.data(), cfg.bytes()), "reconstruction mismatch");
    for (size_t i = 0; i < x.size(); ++i)
        require(std::fabs(double(out[i]) - double(x[i])) <= eb, "pointwise error violation");
    require(!Waltz_cpu_decompress(&cfg, archive.data(), used - 1, out.data(), cfg.bytes()), "accepted truncation");
    require(!Waltz_cpu_compress(&cfg, x.data(), archive.data(), used - 1), "ignored capacity");
    require(!Waltz_cpu_compress(&cfg, x.data(), nullptr, archive.size()), "accepted null archive");
    require(!Waltz_cpu_decompress(&reader, archive.data(), used, nullptr, cfg.bytes()), "accepted null output");
    require(!Waltz_cpu_compress(&cfg, x.data(), x.data(), archive.size()), "accepted alias");
    require(!Waltz_cpu_decompress(&reader, archive.data(), used, archive.data(), cfg.bytes()), "accepted alias");
    WaltzConfig wrong_type = reader;
    wrong_type.type = std::is_same_v<T, float> ? FP64 : FP32;
    std::vector<double> wide_output(cfg.num);
    require(!Waltz_cpu_decompress(&wrong_type, archive.data(), used, wide_output.data(),
                                  wide_output.size() * sizeof(double)), "wrong archive type");
    ++reader.num;
    require(!Waltz_cpu_archive_size_limit(&reader), "ignored stale decode count");
}
} // namespace

int main() try {
    check_value_range<float>([](const float* x, size_t n) { return Waltz_cpu_value_range(x, n, FP32); });
    check_value_range<double>([](const double* x, size_t n) { return Waltz_cpu_value_range(x, n, FP64); });
    const auto compress = [&](const WaltzConfig& c, const auto* data) {
        std::vector<char> archive(Waltz_cpu_compressed_buffer_capacity(&c));
        return Waltz_cpu_compress(&c, data, archive.data(), archive.size());
    };
    check_relative_bounds<float>(compress);
    check_relative_bounds<double>(compress);
    const WaltzConfig plane(1, 19), volume(1, 19, 1);
    require(plane.ndims == 2 && volume.ndims == 3 && plane.num == 19 && volume.num == 19,
            "declared rank lost on singleton axes");
    compare<float>(plane, WALTZ_ABS);
    compare<double>(volume, WALTZ_REL);
    compare<float>(WaltzConfig(37, 29), WALTZ_REL);
    compare<double>(WaltzConfig(17, 15, 11), WALTZ_ABS);
    compare<double>(WaltzConfig(19, 1), WALTZ_REL, true);
    rejects([] { WaltzConfig(2, 0).validate(); }, "accepted a zero axis");
    static_assert(!std::is_constructible_v<WaltzConfig, int, int, int, int>);
    WaltzConfig invalid(3, 5);
    invalid.ndims = 4;
    rejects([&] { invalid.validate(); }, "accepted rank four");
    rejects([] { WaltzConfig(uint64_t(UINT32_MAX) + 2, 1); }, "truncated an oversized dimension");
    rejects([] { WaltzConfig(UINT32_MAX, UINT32_MAX, UINT32_MAX).validate(); }, "accepted count overflow");
    WaltzConfig cfg(3, 5);
    cfg.type = FP32;
    cfg.errorBoundMode = WALTZ_REL;
    cfg.relErrorBound = 0;
    rejects([&] { cfg.validate(); }, "accepted zero REL");
    require(!Waltz_cpu_compressed_buffer_capacity(&cfg), "accepted invalid REL");
    cfg.relErrorBound = 1e-3;
    const WaltzConfig oversized(32768, 32768);
    require(!Waltz_cpu_archive_size_limit(&oversized), "accepted oversized CPU volume");
    require(!Waltz_cpu_compress(nullptr, nullptr, nullptr, 0) && *Waltz_cpu_last_error(),
            "missing error for null configuration");
    ++cfg.num;
    rejects([&] { cfg.validate(); }, "accepted stale count");
    require(!Waltz_cpu_compressed_buffer_capacity(&cfg), "ignored stale encoder count");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
