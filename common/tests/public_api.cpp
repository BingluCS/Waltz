#include "waltz.hpp"
#include "waltz_cpu.h"
#include "relative_bounds.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
namespace cpu = WALTZ::cpu;
using WALTZ::Config;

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
void compare(Config cfg, waltz_error_mode mode, bool constant = false) {
    cfg.type = sizeof(T) == 4 ? FP32 : FP64;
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
    Config absolute = cfg;
    absolute.errorBoundMode = WALTZ_ABS;
    absolute.absErrorBound = eb;
    const waltz_cpu_config c{uint32_t(cfg.dimx), uint32_t(cfg.dimy), uint32_t(cfg.dimz),
                             cfg.type, eb, WALTZ_CPU_AUTO};
    std::vector<char> expected(waltz_cpu_max_compressed_bytes(&c));
    size_t size = 0;
    std::vector<char> archive(cpu::compressed_buffer_capacity(cfg));
    const size_t used = cpu::compress(cfg, x.data(), archive.data(), archive.size());
    require(cfg.errorBoundMode == mode, "compress changed input configuration");
    const bool encoded = !waltz_cpu_compress(&c, x.data(), expected.data(), expected.size(), &size);
    const bool decoded = encoded && !waltz_cpu_decompress(&c, archive.data(), used, ref.data(), cfg.bytes());
    require(encoded, "C encode failed");
    require(decoded, "C decode failed");
    require(used == size && !std::memcmp(archive.data(), expected.data(), size), "archive mismatch");
    WALTZ::validate_archive<T>(archive.data(), used, cfg.dimx, cfg.dimy, cfg.dimz);
    require(cpu::compress(absolute, x.data(), archive.data(), archive.size()) == used &&
            !std::memcmp(archive.data(), expected.data(), size), "ABS archive mismatch");
    if (constant) require(used == 32, "constant REL did not produce a 32-byte record");
    Config reader = cfg;
    reader.errorBoundMode = WALTZ_REL;
    reader.relErrorBound = 0; // A reader does not need the encoder's bound.
    require(cpu::archive_size_limit(reader) >= used, "archive exceeds reader limit");
    require(cpu::decompress(reader, expected.data(), size, out.data()) == cfg.bytes(), "decode length");
    require(!std::memcmp(out.data(), ref.data(), cfg.bytes()), "reconstruction mismatch");
    for (size_t i = 0; i < x.size(); ++i)
        require(std::fabs(double(out[i]) - double(x[i])) <= eb, "pointwise error violation");
    rejects([&] { cpu::decompress(cfg, archive.data(), used - 1, out.data()); }, "accepted truncation");
    rejects([&] { cpu::compress(cfg, x.data(), archive.data(), used - 1); }, "ignored capacity");
    rejects([&] { cpu::compress(cfg, x.data(), nullptr, archive.size()); }, "accepted null archive");
    rejects([&] { cpu::decompress<T>(reader, archive.data(), used, nullptr); }, "accepted null output");
    rejects([&] { cpu::compress(cfg, x.data(), reinterpret_cast<char*>(x.data()), archive.size()); }, "accepted alias");
    rejects([&] { cpu::decompress<T>(reader, archive.data(), used, reinterpret_cast<T*>(archive.data())); },
            "accepted overlapping decode buffers");
    ++reader.num;
    rejects([&] { cpu::decompress(reader, archive.data(), used, out.data()); }, "ignored stale decode count");
}
} // namespace

int main() try {
    check_value_range<float>(cpu::value_range<float>);
    check_value_range<double>(cpu::value_range<double>);
    char small[32];
    const auto compress = [&](const Config& c, const auto* data) {
        cpu::compress(c, data, small, sizeof(small));
    };
    check_relative_bounds<float>(compress);
    check_relative_bounds<double>(compress);
    const Config plane(1, 19), volume(1, 19, 1);
    require(plane.ndims == 2 && volume.ndims == 3 && plane.num == 19 && volume.num == 19,
            "declared rank lost on singleton axes");
    compare<float>(plane, WALTZ_ABS);
    compare<double>(volume, WALTZ_REL);
    compare<float>(Config(37, 29), WALTZ_REL);
    compare<double>(Config(17, 15, 11), WALTZ_ABS);
    compare<double>(Config(19, 1), WALTZ_REL, true);
    rejects([] { Config(2, 0).validate(); }, "accepted a zero axis");
    rejects([] { Config(1, 2, 3, 4).validate(); }, "accepted rank four");
    rejects([] { Config(UINT32_MAX, UINT32_MAX, UINT32_MAX).validate(); }, "accepted count overflow");
    Config cfg(3, 5);
    cfg.type = FP32;
    cfg.errorBoundMode = WALTZ_REL;
    cfg.relErrorBound = 0;
    rejects([&] { cfg.validate(); }, "accepted zero REL");
    float samples[15]{};
    rejects([&] { compress(cfg, samples); }, "accepted invalid REL");
    cfg.relErrorBound = 1e-3;
    rejects([&] { cpu::archive_size_limit(Config(32768, 32768)); }, "accepted oversized CPU volume");
    double x[15]{};
    std::vector<char> archive(cpu::compressed_buffer_capacity(cfg));
    rejects([&] { cpu::compress(cfg, x, archive.data(), archive.size()); }, "accepted FP64 input for FP32");
    ++cfg.num;
    rejects([&] { cfg.validate(); }, "accepted stale count");
    rejects([&] { cpu::archive_size_limit(cfg); }, "ignored stale reader count");
    rejects([&] { cpu::compressed_buffer_capacity(cfg); }, "ignored stale encoder count");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
