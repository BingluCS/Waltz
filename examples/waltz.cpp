#include "waltz.hpp"

#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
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
        "  WALTZ_WARMUP=1 runs each requested API once before timing.\n"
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
            if (*end || errno == ERANGE || !std::isfinite(bound) || bound < 0)
                throw std::invalid_argument("Invalid error bound");
            if (mode == "REL" || mode == "rel") {
                if (!bound) throw std::invalid_argument("REL must be positive");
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
    cfg.validate();
    if (!archive || (input != nullptr) != has_bound || (!input && !output))
        throw std::invalid_argument("Use -i and -M with -z to compress, or -z and -o to decode");
    return cfg;
}

#if !defined(WALTZ_CLI_CPU)
using WALTZ::gpu::check;

struct Stream {
    WALTZ::gpu::Stream handle{};
    Stream() { check(WALTZ_GPU(StreamCreate)(&handle)); }
    ~Stream() { (void)WALTZ_GPU(StreamDestroy)(handle); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

template<class T>
auto allocate(size_t count) {
    void* ptr = nullptr;
    check(WALTZ_GPU(Malloc)(&ptr, count * sizeof(T)));
    auto release = [](T* p) { (void)WALTZ_GPU(Free)(p); };
    return std::unique_ptr<T, decltype(release)>(static_cast<T*>(ptr), release);
}
#endif

template<class F>
size_t measure(const char* operation, size_t bytes, F call, [[maybe_unused]] void* stream = nullptr) {
    const char* warmup = std::getenv("WALTZ_WARMUP");
    if (warmup && std::atoi(warmup)) {
        WALTZ::Waltz_report_enabled = false;
        call();
        WALTZ::Waltz_report_enabled = true;
    }
#if !defined(WALTZ_CLI_CPU)
    const auto queue = static_cast<WALTZ::gpu::Stream>(stream);
    check(WALTZ_GPU(StreamSynchronize)(queue));
#endif
    if (!std::getenv("WALTZ_REPORT_CE2E")) return call();
    const auto start = std::chrono::steady_clock::now();
    const size_t result = call();
#if !defined(WALTZ_CLI_CPU)
    check(WALTZ_GPU(StreamSynchronize)(queue));
#endif
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    std::printf("  [WALTZ-CE2E] %s_ms=%.6f throughput_GBs=%.6f\n",
                operation, ms, WALTZ::Waltz_throughput(bytes, ms));
    return result;
}

template<class T>
void compress(const WALTZ::Config& cfg, const char* input, const char* archive) {
    std::unique_ptr<T[]> samples(WALTZ::readfile<T>(input, cfg.num));
#if defined(WALTZ_CLI_CPU)
    const auto resolved = backend::resolve(cfg, samples.get());
    const size_t capacity = backend::compressed_buffer_capacity(resolved);
    std::unique_ptr<char[]> encoded(new char[capacity]);
    const size_t used = measure("compress", cfg.bytes(), [&] {
        return backend::compress(resolved, samples.get(), encoded.get(), capacity);
    });
    std::printf("  Compression Ratio = %.5f\n", double(cfg.bytes()) / used);
#else
    Stream stream;
    auto src = allocate<T>(cfg.num);
    check(WALTZ_GPU(Memcpy)(src.get(), samples.get(), cfg.bytes(), WALTZ_GPU(MemcpyHostToDevice)));
    const auto resolved = backend::resolve(cfg, src.get(), stream.handle);
    auto dst = allocate<char>(backend::compressed_buffer_capacity(resolved));
    const size_t used = measure("compress", cfg.bytes(), [&] {
        return backend::compress(resolved, src.get(), dst.get(), stream.handle);
    }, stream.handle);
    if (resolved.absErrorBound == 0)
        std::printf("  Compression Ratio = %.5f (constant field, %zu bytes)\n", double(cfg.bytes()) / used, used);
    std::unique_ptr<char[]> encoded(new char[used]);
    check(WALTZ_GPU(Memcpy)(encoded.get(), dst.get(), used, WALTZ_GPU(MemcpyDeviceToHost)));
#endif
    WALTZ::writefile(archive, encoded.get(), used);
}

template<class T>
void decompress(const WALTZ::Config& cfg, const char* archive, const char* output, const char* original) {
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
    std::unique_ptr<char[]> encoded(new char[size]);
    if (!file.seekg(0) || !file.read(encoded.get(), size))
        throw std::runtime_error("Cannot read compressed file");

#if defined(WALTZ_CLI_CPU)
    std::unique_ptr<T[]> samples(new T[cfg.num]);
    const size_t bytes = measure("decompress", cfg.bytes(), [&] {
        return backend::decompress(cfg, encoded.get(), size, samples.get());
    });
    std::printf("  Compression Ratio = %.5f\n", double(bytes) / size);
#else
    // Validate the host archive once before upload and use the trusted device entry point.
    WALTZ::validate_archive<T>(encoded.get(), size, cfg.dimx, cfg.dimy, cfg.dimz);
    Stream stream;
    auto src = allocate<char>(size);
    auto dst = allocate<T>(cfg.num);
    check(WALTZ_GPU(MemcpyAsync)(src.get(), encoded.get(), size, WALTZ_GPU(MemcpyHostToDevice), stream.handle));
    const size_t bytes = measure("decompress", cfg.bytes(), [&] {
        return WALTZ::d_decompress<T>(cfg, src.get(), dst.get(), nullptr, stream.handle);
    }, stream.handle);
    std::unique_ptr<T[]> samples(new T[cfg.num]);
    check(WALTZ_GPU(Memcpy)(samples.get(), dst.get(), cfg.bytes(), WALTZ_GPU(MemcpyDeviceToHost)));
#endif
    if (bytes != cfg.bytes()) throw std::runtime_error("Unexpected decompressed size");
    WALTZ::writefile(output, samples.get(), cfg.num);
    if (original) {
        std::unique_ptr<T[]> input(WALTZ::readfile<T>(original, cfg.num));
        statistic(input.get(), samples.get(), cfg.num);
    }
}

template<class T>
void run(const WALTZ::Config& cfg, const char* input, const char* archive, const char* output) {
    if (input) compress<T>(cfg, input, archive);
    if (output) decompress<T>(cfg, archive, output, input);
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
