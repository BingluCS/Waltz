#include "Analysis.hpp"
#include "IO.hpp"
#include "Statistics.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <class F> void rejects(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Expected invalid input to be rejected");
}

template <class T> void metrics() {
    const T input[] = {-2, 0, 1, 2};
    const T decoded[] = {-2, 1, 0, 2};
    const auto a = WALTZ::analyze(input, decoded, 4, 2 * sizeof(T));
    check(a.min == -2 && a.max == 2 && a.range == 4, "input range");
    check(a.max_error == 1 && a.max_error_index == 1, "first maximum error");
    check(a.max_relative_error == 0.25 && a.mse == 0.5 && a.cr == 2, "error and CR");
    check(std::fabs(a.psnr - 10 * std::log10(32.0)) < 1e-12, "PSNR in dB");
    check(std::fabs(a.nrmse - std::sqrt(0.5) / 4) < 1e-15, "range-normalized RMSE");

    const auto exact = WALTZ::analyze(input, input, 4);
    check(exact.psnr == std::numeric_limits<double>::infinity() && exact.nrmse == 0, "exact reconstruction");
    check(std::isnan(exact.cr), "CR without archive size");

    const auto constant = WALTZ::analyze(input + 1, decoded + 1, 1, 32);
    check(constant.range == 0 && constant.max_error == 1 && constant.cr == sizeof(T) / 32.0,
          "constant input with nonzero error");
    check(std::isnan(constant.max_relative_error) && std::isnan(constant.psnr) && std::isnan(constant.nrmse),
          "zero-range normalization");
    rejects([&] { WALTZ::analyze(input, decoded, 0); });
    rejects([&] { WALTZ::analyze<T>(nullptr, decoded, 4); });
    rejects([&] { WALTZ::analyze<T>(input, nullptr, 4); });
    const T invalid[] = {std::numeric_limits<T>::quiet_NaN(), std::numeric_limits<T>::infinity()};
    rejects([&] { WALTZ::analyze(invalid, decoded, 1); });
    rejects([&] { WALTZ::analyze(input, invalid + 1, 1); });
}

void files(const char* path) {
    check(!std::ifstream(path), "expected an unused scratch file path");
    struct Cleanup {
        const char* path;
        ~Cleanup() { std::remove(path); }
    } cleanup{path};

    const float samples[] = {-0.0f, -1.25f, 10.5f};
    WALTZ::writefile(path, samples, 3);
    float* read = WALTZ::readfile<float>(path, 3);
    const bool exact = !std::memcmp(read, samples, sizeof(samples));
    delete[] read;
    check(exact, "binary file round trip");
    rejects([&] { delete[] WALTZ::readfile<float>(path, 4); });

    const unsigned char partial[sizeof(float) + 1]{};
    WALTZ::writefile(path, partial, sizeof(partial));
    rejects([&] { delete[] WALTZ::readfile<float>(path, 1); });
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2) files(argv[1]);
        metrics<float>();
        metrics<double>();
        constexpr float f = std::numeric_limits<float>::max();
        const float input[] = {-f, f}, decoded[] = {f, -f};
        const auto a = WALTZ::analyze(input, decoded, 2);
        check(a.max_error == 2.0 * f && a.max_relative_error == 1 && a.nrmse == 1, "FP32 extrema");
        check(WALTZ::Waltz_throughput(1u << 30, 1000) == 1 && WALTZ::Waltz_throughput(1, 0) == 0,
              "binary throughput convention");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
