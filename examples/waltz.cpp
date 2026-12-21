#include "waltz.hpp"

#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>

#if (defined(WALTZ_CLI_CPU) + defined(WALTZ_CLI_CUDA) + defined(WALTZ_CLI_HIP)) != 1
#error "Select exactly one Waltz CLI backend"
#endif

#if defined(WALTZ_CLI_CPU)
namespace backend = WALTZ::cpu;
#else
#include "gpu_compat.cuh"
#if defined(WALTZ_CLI_CUDA)
namespace backend = WALTZ::cuda;
#else
namespace backend = WALTZ::hip;
#endif
#endif

namespace {

void usage(const char* program) {
    std::printf(
        "Usage:\n"
        "  Compress:   %s [-f|-d] -i input -z archive {-2 nx ny | -3 nx ny nz} -M REL|ABS bound [-o output]\n"
        "  Decompress: %s [-f|-d] -z archive -o output {-2 nx ny | -3 nx ny nz}\n"
        "\n"
        "  -h, --help   Show help and exit.\n"
        "  -f / -d      Float32 (default) or float64 samples. X varies fastest.\n"
        "  -i input     Read the raw field for compression.\n"
        "  -z archive   Write a compressed file or read one for decompression.\n"
        "  -o output    Write the reconstruction. With -i, also report its quality.\n"
        "  -M REL|ABS   Use a fraction of the input range or an absolute error bound.\n"
        "  Supply the original shape and type on decode. Output files may be overwritten.\n"
        "\n"
        "  WALTZ_WARMUP=N runs each requested API N times before timing.\n"
        "  WALTZ_REPORT_CE2E=1 reports API time excluding REL scan, I/O and transfers.\n",
        program, program);
}

WALTZ::Config parse(int argc, char** argv, const char*& input,
                    const char*& archive, const char*& output) {
    WALTZ::Config cfg;
    input = archive = output = nullptr;
    bool has_bound = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        const auto next = [&]() {
            if (++i >= argc || !*argv[i] || argv[i][0] == '-')
                throw std::invalid_argument("Missing argument for " + std::string(flag));
            return argv[i];
        };
        if (flag == "-h" || flag == "--help") {
            usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (flag == "-f" || flag == "-d") {
            cfg.type = flag == "-d" ? FP64 : FP32;
        } else if (flag == "-i") {
            input = next();
        } else if (flag == "-z") {
            archive = next();
        } else if (flag == "-o") {
            output = next();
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
            if (value == end || *end || errno == ERANGE)
                throw std::invalid_argument("Invalid error bound");
            if (mode == "REL" || mode == "rel") {
                cfg.errorBoundMode = WALTZ_REL;
                cfg.relErrorBound = bound;
            } else if (mode == "ABS" || mode == "abs") {
                cfg.errorBoundMode = WALTZ_ABS;
                cfg.absErrorBound = bound;
            } else {
                throw std::invalid_argument("Expected -M REL or -M ABS");
            }
            has_bound = true;
        } else {
            throw std::invalid_argument("Unknown option " + std::string(flag));
        }
    }
    if (!archive || (input != nullptr) != has_bound || (!input && !output))
        throw std::invalid_argument("Use -i and -M with -z to compress, or -z and -o to decode");
    if (input) cfg.validate();
    else cfg.validateShape();
    return cfg;
}

#if !defined(WALTZ_CLI_CPU)
using WALTZ::gpu::check;

void free_device(void* samples, void* encoded, WALTZ::gpu::Stream stream) {
    if (encoded) (void)WALTZ_GPU(Free)(encoded);
    if (samples) (void)WALTZ_GPU(Free)(samples);
    if (stream) (void)WALTZ_GPU(StreamDestroy)(stream);
}
#endif

using Clock = std::chrono::steady_clock;
const bool report_time = std::getenv("WALTZ_REPORT_CE2E") != nullptr;

void print_time(const char* operation, size_t bytes, Clock::time_point start) {
    const double ms = std::chrono::duration<double, std::milli>(
        Clock::now() - start).count();
    std::printf("  [WALTZ-CE2E] %s_ms=%.6f throughput_GBs=%.6f\n",
                operation, ms, WALTZ::Waltz_throughput(bytes, ms));
}

template<class T>
void compress(const WALTZ::Config& cfg, const char* input, const char* archive, int warmups) {
    T* samples = WALTZ::readfile<T>(input, cfg.num);
    char* encoded = nullptr;
#if !defined(WALTZ_CLI_CPU)
    T* d_samples = nullptr;
    char* d_encoded = nullptr;
    WALTZ::gpu::Stream stream = nullptr;
#endif
    auto cleanup = [&] {
#if !defined(WALTZ_CLI_CPU)
        free_device(d_samples, d_encoded, stream);
#endif
        delete[] encoded;
        delete[] samples;
    };
    try {
#if defined(WALTZ_CLI_CPU)
        const auto resolved = backend::resolve(cfg, samples);
        const size_t capacity = backend::compressed_buffer_capacity(resolved);
        encoded = new char[capacity];
        for (int i = 0; i < warmups; ++i)
            backend::compress(resolved, samples, encoded, capacity);

        const auto start = report_time ? Clock::now() : Clock::time_point{};
        const size_t used = backend::compress(resolved, samples, encoded, capacity);
        if (report_time) print_time("compress", cfg.bytes(), start);
        std::printf("  Compression Ratio = %.5f\n", double(cfg.bytes()) / used);
#else
        check(WALTZ_GPU(StreamCreate)(&stream));
        check(WALTZ_GPU(Malloc)(&d_samples, cfg.bytes()));
        check(WALTZ_GPU(Memcpy)(d_samples, samples, cfg.bytes(), WALTZ_GPU(MemcpyHostToDevice)));
        const auto resolved = backend::resolve(cfg, d_samples, stream);
        check(WALTZ_GPU(Malloc)(&d_encoded, backend::compressed_buffer_capacity(resolved)));
        WALTZ::Waltz_report_enabled = false;
        for (int i = 0; i < warmups; ++i)
            backend::compress(resolved, d_samples, d_encoded, stream);
        WALTZ::Waltz_report_enabled = true;
        check(WALTZ_GPU(StreamSynchronize)(stream));

        const auto start = report_time ? Clock::now() : Clock::time_point{};
        const size_t used = backend::compress(resolved, d_samples, d_encoded, stream);
        if (report_time) {
            check(WALTZ_GPU(StreamSynchronize)(stream));
            print_time("compress", cfg.bytes(), start);
        }
        if (resolved.absErrorBound == 0)
            std::printf("  Compression Ratio = %.5f (constant field, %zu bytes)\n", double(cfg.bytes()) / used, used);
        encoded = new char[used];
        check(WALTZ_GPU(Memcpy)(encoded, d_encoded, used, WALTZ_GPU(MemcpyDeviceToHost)));
#endif
        WALTZ::writefile(archive, encoded, used);
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}

template<class T>
void decompress(const WALTZ::Config& cfg, const char* archive, const char* output, const char* original, int warmups) {
    std::ifstream file(archive, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() < static_cast<std::streamoff>(WALTZ::BlobSize))
        throw std::runtime_error("Cannot read compressed file or header is incomplete");
    const size_t size = static_cast<size_t>(file.tellg());
#if defined(WALTZ_CLI_CPU)
    const size_t limit = backend::archive_size_limit(cfg);
#else
    const size_t limit = WALTZ::compressed_buffer_capacity<T>(cfg.num);
#endif
    if (size > limit) throw std::runtime_error("Archive exceeds capacity for this shape");
    char* encoded = new char[size];
    T* samples = nullptr;
    T* reference = nullptr;
#if !defined(WALTZ_CLI_CPU)
    T* d_samples = nullptr;
    char* d_encoded = nullptr;
    WALTZ::gpu::Stream stream = nullptr;
#endif
    auto cleanup = [&] {
#if !defined(WALTZ_CLI_CPU)
        free_device(d_samples, d_encoded, stream);
#endif
        delete[] encoded;
        delete[] samples;
        delete[] reference;
    };
    try {
        if (!file.seekg(0) || !file.read(encoded, size))
            throw std::runtime_error("Cannot read compressed file");

#if defined(WALTZ_CLI_CPU)
        samples = new T[cfg.num];
        for (int i = 0; i < warmups; ++i)
            backend::decompress(cfg, encoded, size, samples);

        const auto start = report_time ? Clock::now() : Clock::time_point{};
        const size_t bytes = backend::decompress(cfg, encoded, size, samples);
        if (report_time) print_time("decompress", cfg.bytes(), start);
        std::printf("  Compression Ratio = %.5f\n", double(bytes) / size);
#else
        // Validate the host archive once before upload and use the trusted device entry point.
        WALTZ::validate_archive<T>(encoded, size, cfg.dimx, cfg.dimy, cfg.dimz);
        check(WALTZ_GPU(StreamCreate)(&stream));
        check(WALTZ_GPU(Malloc)(&d_encoded, size));
        check(WALTZ_GPU(Malloc)(&d_samples, cfg.bytes()));
        check(WALTZ_GPU(MemcpyAsync)(d_encoded, encoded, size, WALTZ_GPU(MemcpyHostToDevice), stream));
        WALTZ::Waltz_report_enabled = false;
        for (int i = 0; i < warmups; ++i)
            WALTZ::d_decompress<T>(cfg, d_encoded, d_samples, nullptr, stream);
        WALTZ::Waltz_report_enabled = true;
        check(WALTZ_GPU(StreamSynchronize)(stream));

        const auto start = report_time ? Clock::now() : Clock::time_point{};
        const size_t bytes = WALTZ::d_decompress<T>(cfg, d_encoded, d_samples, nullptr, stream);
        if (report_time) {
            check(WALTZ_GPU(StreamSynchronize)(stream));
            print_time("decompress", cfg.bytes(), start);
        }
        samples = new T[cfg.num];
        check(WALTZ_GPU(Memcpy)(samples, d_samples, cfg.bytes(), WALTZ_GPU(MemcpyDeviceToHost)));
#endif
        if (bytes != cfg.bytes()) throw std::runtime_error("Unexpected decompressed size");
        WALTZ::writefile(output, samples, cfg.num);
        if (original) {
            reference = WALTZ::readfile<T>(original, cfg.num);
            statistic(reference, samples, cfg.num);
        }
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}

template<class T>
void run(const WALTZ::Config& cfg, const char* input, const char* archive, const char* output) {
    int warmups = 0;
    if (const char* value = std::getenv("WALTZ_WARMUP")) {
        const auto end = value + std::string_view(value).size();
        const auto result = std::from_chars(value, end, warmups);
        if (result.ec != std::errc{} || result.ptr != end || warmups < 0)
            throw std::invalid_argument("WALTZ_WARMUP must be a nonnegative integer");
    }
    if (input) compress<T>(cfg, input, archive, warmups);
    if (output) decompress<T>(cfg, archive, output, input, warmups);
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 1) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }
    const char *input, *archive, *output;
    const auto cfg = parse(argc, argv, input, archive, output);
    if (cfg.type == FP64) run<double>(cfg, input, archive, output);
    else run<float>(cfg, input, archive, output);
    return EXIT_SUCCESS;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Error: %s\n", error.what());
    return EXIT_FAILURE;
}
