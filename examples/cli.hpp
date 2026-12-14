#pragma once
#include "waltz.hpp"
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace waltz_cli {

inline void usage() {
    std::printf("Usage:\n"
                "  Compress:   waltz [-f|-d] -i input -z compressed {-2 nx ny | -3 nx ny nz} -M REL|ABS bound [-o output]\n"
                "  Decompress: waltz [-f|-d] -z compressed -o output {-2 nx ny | -3 nx ny nz}\n"
                "\nOptions:\n"
                "  -h                  Print this help and exit.\n"
                "  -f / -d             float32 (default) / float64; -d selects the type, not decompression.\n"
                "  -i input            Raw input for compression.\n"
                "  -z compressed       Compressed output when compressing; compressed input when decoding.\n"
                "  -o output           Write reconstruction; with compression, also verify against the input.\n"
                "  -2 nx ny            Native 2D plane, X varies fastest.\n"
                "  -3 nx ny nz         Original 3D volume, X varies fastest.\n"
                "  -M REL|ABS bound    Compress with REL * (max - min), or an absolute error bound.\n"
                "  Supply the original dimensions and matching data type on decode.\n"
                "  Portable PWE uses 128-point packed blocks when they reduce archive size.\n"
                "  The decoder expects the current 32-byte archive header.\n"
                "\nTiming:\n"
                "  WALTZ_WARMUP=1: run each requested API once before the measured call.\n"
                "  WALTZ_REPORT_CE2E=1: print API wall time (excluding REL scan, file I/O and external transfers).\n"
                "\nExamples:\n"
                "  waltz -f -i plane.f32 -z plane.waltz -2 129 97 -M REL 1e-3\n"
                "  waltz -f -i field.f32 -z field.waltz -3 512 512 512 -M REL 1e-3\n"
                "  waltz -f -z field.waltz -o field.out.f32 -3 512 512 512\n");
}

struct Options {
    WALTZ::Config config;
    const char* input = nullptr;
    const char* archive = nullptr;
    const char* output = nullptr;
    bool fp64 = false;
};

inline Options parse(int argc, char** argv) {
    Options opt;
    bool has_bound = false;
    auto& cfg = opt.config;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        const auto next = [&]() {
            if (++i >= argc || !*argv[i] || argv[i][0] == '-')
                throw std::invalid_argument("Missing argument for " + std::string(flag));
            return argv[i];
        };
        if (flag == "-h") {
            usage();
            std::exit(EXIT_SUCCESS);
        } else if (flag == "-f" || flag == "-d") {
            opt.fp64 = flag == "-d";
        } else if (flag == "-i") {
            opt.input = next();
        } else if (flag == "-z") {
            opt.archive = next();
        } else if (flag == "-o") {
            opt.output = next();
        } else if (flag == "-2" || flag == "-3") {
            const int rank = flag[1] - '0';
            uint32_t dims[3];
            for (int axis = 0; axis < rank; ++axis) {
                const std::string_view token = next();
                const auto end = token.data() + token.size();
                const auto result = std::from_chars(token.data(), end, dims[axis]);
                if (result.ec != std::errc{} || result.ptr != end)
                    throw std::invalid_argument("Invalid dimension");
            }
            cfg.setDims(dims, dims + rank);
        } else if (flag == "-M") {
            const std::string_view mode = next();
            const char* value = next();
            char* end;
            errno = 0;
            const double bound = std::strtod(value, &end);
            if (*end || errno == ERANGE || !std::isfinite(bound) || bound < 0)
                throw std::invalid_argument("Invalid error bound");
            if (mode == "REL" || mode == "rel") {
                if (!bound) throw std::invalid_argument("REL must be positive");
                cfg.errorBoundMode = WALTZ::EB_REL;
                cfg.relErrorBound = bound;
            } else if (mode == "ABS" || mode == "abs") {
                cfg.errorBoundMode = WALTZ::EB_ABS;
                cfg.absErrorBound = bound;
            } else {
                throw std::invalid_argument("Expected -M REL or -M ABS");
            }
            has_bound = true;
        } else {
            throw std::invalid_argument("Unknown option " + std::string(flag));
        }
    }
    if (cfg.ndims != 2 && cfg.ndims != 3)
        throw std::invalid_argument("Specify -2 nx ny or -3 nx ny nz, X fastest");
    if (cfg.num > UINT32_MAX / 2U)
        throw std::invalid_argument("Field exceeds WZP capacity");
    if (!opt.archive || (opt.input != nullptr) != has_bound || (!opt.input && !opt.output))
        throw std::invalid_argument("Use -i and -M with -z to compress, or -z and -o to decode");
    return opt;
}
} // namespace waltz_cli
