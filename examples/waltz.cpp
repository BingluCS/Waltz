#include "waltz.h"

#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>

#if (defined(WALTZ_CLI_CPU) + defined(WALTZ_CLI_CUDA) + defined(WALTZ_CLI_HIP)) != 1
#error "Select exactly one Waltz CLI backend"
#endif

#if defined(WALTZ_CLI_CPU)
#include <chrono>
#define WALTZ_API(name) Waltz_cpu_##name
#else
#include "runtime.cuh"
#include <optional>

#define WALTZ_API(name) WALTZ_GPU_API(name)
#endif

namespace {

void usage(const char* program) {
    std::printf(
        "Usage:\n"
        "  Compress:   %s [-f|-d] -i input -z archive {-2 nx ny | -3 nx ny nz} -M REL|ABS bound [-o output]\n"
        "  Decompress: %s [-f|-d] -z archive -o output {-2 nx ny | -3 nx ny nz}\n"
        "\n"
        "  -h, --help   Show help and exit.\n"
        "  -f / -d      Float32 (default) or float64 data. X varies fastest.\n"
        "  -i input     Read the raw field for compression.\n"
        "  -z archive   Write a compressed file or read one for decompression.\n"
        "  -o output    Write the reconstruction. With -i, also report its quality.\n"
        "  -M REL|ABS   Use a fraction of the input range or an absolute error bound.\n"
        "  Supply the original shape and type when decompressing. Output files may be overwritten.\n"
        "\n"
        "  WALTZ_WARMUP=N runs each requested API N times before timing.\n"
        "  WALTZ_REPORT_CE2E=1 reports CPU wall time or GPU event time.\n"
        "  Timing excludes REL scan, file I/O and external transfers.\n",
        program, program);
}

const char* next_arg(int argc, char** argv, int& i, std::string_view flag) {
    if (++i >= argc || !*argv[i] || argv[i][0] == '-')
        throw std::invalid_argument("Missing argument for " + std::string(flag));
    return argv[i];
}

WaltzConfig parse(int argc, char** argv, const char*& input,
                    const char*& archive, const char*& output) {
    waltz_type type = FP32;
    int rank = 0;
    uint32_t dims[3] = {};
    waltz_error_mode error_mode = WALTZ_ABS;
    double bound = 0;
    input = archive = output = nullptr;
    bool has_bound = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "-h" || flag == "--help") {
            usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (flag == "-f" || flag == "-d") {
            type = flag == "-d" ? FP64 : FP32;
        } else if (flag == "-i") {
            input = next_arg(argc, argv, i, flag);
        } else if (flag == "-z") {
            archive = next_arg(argc, argv, i, flag);
        } else if (flag == "-o") {
            output = next_arg(argc, argv, i, flag);
        } else if (flag == "-2" || flag == "-3") {
            rank = flag[1] - '0';
            for (int axis = 0; axis < rank; ++axis) {
                const std::string_view token = next_arg(argc, argv, i, flag);
                const char* end = token.data() + token.size();
                const std::from_chars_result result = std::from_chars(token.data(), end, dims[axis]);
                if (result.ec != std::errc{} || result.ptr != end)
                    throw std::invalid_argument("Invalid dimension");
            }
        } else if (flag == "-M") {
            const std::string_view mode = next_arg(argc, argv, i, flag);
            const char* value = next_arg(argc, argv, i, flag);
            char* end;
            errno = 0;
            bound = std::strtod(value, &end);
            if (value == end || *end || errno == ERANGE)
                throw std::invalid_argument("Invalid error bound");
            if (mode == "REL" || mode == "rel") {
                error_mode = WALTZ_REL;
            } else if (mode == "ABS" || mode == "abs") {
                error_mode = WALTZ_ABS;
            } else {
                throw std::invalid_argument("Expected -M REL or -M ABS");
            }
            has_bound = true;
        } else {
            throw std::invalid_argument("Unknown option " + std::string(flag));
        }
    }
    if (!archive || (input != nullptr) != has_bound || (!input && !output))
        throw std::invalid_argument("Use -i and -M with -z to compress, or -z and -o to decompress");
    if (!rank) throw std::invalid_argument("Use -2 or -3 to specify the field dimensions");
    WaltzConfig cfg = rank == 2 ? WaltzConfig(dims[0], dims[1]) : WaltzConfig(dims[0], dims[1], dims[2]);
    cfg.type = type;
    cfg.errorBoundMode = error_mode;
    if (error_mode == WALTZ_REL) cfg.relErrorBound = bound;
    else cfg.absErrorBound = bound;
    cfg.validate();
    return cfg;
}

#if !defined(WALTZ_CLI_CPU)
using WALTZ::gpu::check;
#endif

const bool report_time = std::getenv("WALTZ_REPORT_CE2E") != nullptr;

void print_time(const char* operation, size_t bytes, double ms) {
    std::printf("  [WALTZ-CE2E] %s_ms=%.6f throughput_GBs=%.6f\n",
                operation, ms, WALTZ::Waltz_throughput(bytes, ms));
}

template<class T>
void compress(WaltzConfig cfg, const char* input, const char* archive, int warmups) {
    T* ori_data = WALTZ::readfile<T>(input, cfg.num);
#if !defined(WALTZ_CLI_CPU)
    T* d_ori_data = nullptr;
    char* d_comp_data = nullptr;
    WALTZ::gpu::Stream stream;
    check(WALTZ_GPU(StreamCreate)(&stream));
    check(WALTZ_GPU(Malloc)(&d_ori_data, cfg.bytes()));
    check(WALTZ_GPU(Memcpy)(d_ori_data, ori_data, cfg.bytes(), WALTZ_GPU(MemcpyHostToDevice)));
#endif
    // Scan once before warm-up and timing. ABS does not need a range scan.
    if (cfg.errorBoundMode == WALTZ_REL) {
#if defined(WALTZ_CLI_CPU)
        const double range = Waltz_cpu_value_range(ori_data, cfg.num, cfg.type);
#else
        const double range = WALTZ_GPU_API(value_range)(d_ori_data, cfg.num, cfg.type, stream);
#endif
        if (range < 0) throw std::runtime_error(WALTZ_API(last_error)());
        cfg.absErrorBound = cfg.relErrorBound * range;
        if (!std::isfinite(cfg.absErrorBound) || (range != 0 && cfg.absErrorBound == 0))
            throw std::range_error("REL bound is outside the absolute error range");
        cfg.errorBoundMode = WALTZ_ABS;
    }

    const size_t capacity = WALTZ_API(compressed_buffer_capacity)(&cfg);
    if (!capacity) throw std::runtime_error(WALTZ_API(last_error)());
#if defined(WALTZ_CLI_CPU)
    char* comp_data = new char[capacity];
    for (int i = 0; i < warmups; ++i)
        if (!Waltz_cpu_compress(&cfg, ori_data, comp_data, capacity))
            throw std::runtime_error(WALTZ_API(last_error)());

    const std::chrono::steady_clock::time_point start =
        report_time ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const size_t used = Waltz_cpu_compress(&cfg, ori_data, comp_data, capacity);
    if (!used) throw std::runtime_error(WALTZ_API(last_error)());
    if (report_time) {
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
        print_time("compress", cfg.bytes(), elapsed.count());
    }
    std::printf("  Compression Ratio = %.5f\n", double(cfg.bytes()) / used);
#else
    check(WALTZ_GPU(Malloc)(&d_comp_data, capacity));
    WALTZ::Waltz_report_enabled = false;
    for (int i = 0; i < warmups; ++i)
        if (!WALTZ_GPU_API(compress)(&cfg, d_ori_data, d_comp_data, capacity, stream))
            throw std::runtime_error(WALTZ_API(last_error)());
    WALTZ::Waltz_report_enabled = true;

    std::optional<WALTZ::gpu::Timer> timer;
    if (report_time) timer.emplace().start(stream);
    const size_t used = WALTZ_GPU_API(compress)(&cfg, d_ori_data, d_comp_data, capacity, stream);
    if (!used) throw std::runtime_error(WALTZ_API(last_error)());
    if (timer) {
        timer->record_stop(stream);
        check(WALTZ_GPU(EventSynchronize)(timer->end));
        print_time("compress", cfg.bytes(), timer->elapsed_ready());
    }
    if (cfg.absErrorBound == 0)
        std::printf("  Compression Ratio = %.5f (constant field, %zu bytes)\n", double(cfg.bytes()) / used, used);
    char* comp_data = new char[used];
    check(WALTZ_GPU(Memcpy)(comp_data, d_comp_data, used, WALTZ_GPU(MemcpyDeviceToHost)));
    check(WALTZ_GPU(Free)(d_comp_data));
    check(WALTZ_GPU(Free)(d_ori_data));
    check(WALTZ_GPU(StreamDestroy)(stream));
#endif
    delete[] ori_data;
    WALTZ::writefile(archive, comp_data, used);
    delete[] comp_data;
}

template<class T>
void decompress(const WaltzConfig& cfg, const char* archive, const char* output, const char* original, int warmups) {
    std::ifstream file(archive, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() < static_cast<std::streamoff>(WALTZ::BlobSize))
        throw std::runtime_error("Cannot read compressed file or header is incomplete");
    const size_t size = static_cast<size_t>(file.tellg());
    const size_t limit = WALTZ_API(archive_size_limit)(&cfg);
    if (!limit) throw std::runtime_error(WALTZ_API(last_error)());
    if (size > limit) throw std::runtime_error("Archive exceeds capacity for this shape");
    char* comp_data = new char[size];
    if (!file.seekg(0) || !file.read(comp_data, size)) {
        delete[] comp_data;
        throw std::runtime_error("Cannot read compressed file");
    }

#if defined(WALTZ_CLI_CPU)
    T* decomp_data = new T[cfg.num];
    for (int i = 0; i < warmups; ++i)
        if (!Waltz_cpu_decompress(&cfg, comp_data, size, decomp_data, cfg.bytes()))
            throw std::runtime_error(WALTZ_API(last_error)());

    const std::chrono::steady_clock::time_point start =
        report_time ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const size_t bytes = Waltz_cpu_decompress(&cfg, comp_data, size, decomp_data, cfg.bytes());
    if (!bytes) throw std::runtime_error(WALTZ_API(last_error)());
    if (report_time) {
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
        print_time("decompress", cfg.bytes(), elapsed.count());
    }
    std::printf("  Compression Ratio = %.5f\n", double(bytes) / size);
#else
    // Validate the host archive once before upload and use the trusted device entry point.
    WALTZ::validate_archive<T>(comp_data, size, cfg.dimx, cfg.dimy, cfg.dimz);
    T* d_decomp_data = nullptr;
    char* d_comp_data = nullptr;
    WALTZ::gpu::Stream stream;
    check(WALTZ_GPU(StreamCreate)(&stream));
    check(WALTZ_GPU(Malloc)(&d_comp_data, size));
    check(WALTZ_GPU(Malloc)(&d_decomp_data, cfg.bytes()));
    check(WALTZ_GPU(MemcpyAsync)(d_comp_data, comp_data, size, WALTZ_GPU(MemcpyHostToDevice), stream));
    WALTZ::Waltz_report_enabled = false;
    for (int i = 0; i < warmups; ++i)
        if (!WALTZ::gpu::decompress(cfg, d_comp_data, size, d_decomp_data, stream, comp_data))
            throw std::runtime_error(WALTZ_API(last_error)());
    WALTZ::Waltz_report_enabled = true;

    std::optional<WALTZ::gpu::Timer> timer;
    if (report_time) timer.emplace().start(stream);
    const size_t bytes = WALTZ::gpu::decompress(cfg, d_comp_data, size, d_decomp_data, stream, comp_data);
    if (!bytes) throw std::runtime_error(WALTZ_API(last_error)());
    if (timer) {
        timer->record_stop(stream);
        check(WALTZ_GPU(EventSynchronize)(timer->end));
        print_time("decompress", cfg.bytes(), timer->elapsed_ready());
    }
    T* decomp_data = new T[cfg.num];
    check(WALTZ_GPU(Memcpy)(decomp_data, d_decomp_data, cfg.bytes(), WALTZ_GPU(MemcpyDeviceToHost)));
    check(WALTZ_GPU(Free)(d_comp_data));
    check(WALTZ_GPU(Free)(d_decomp_data));
    check(WALTZ_GPU(StreamDestroy)(stream));
#endif
    delete[] comp_data;
    if (bytes != cfg.bytes()) {
        delete[] decomp_data;
        throw std::runtime_error("Unexpected decompressed size");
    }
    WALTZ::writefile(output, decomp_data, cfg.num);
    if (original) {
        T* ori_data = WALTZ::readfile<T>(original, cfg.num);
        const WALTZ::Analysis a = WALTZ::analyze(ori_data, decomp_data, cfg.num);
        std::printf("  Max_E  = %.15lf, idx = %zu\n", a.max_error, a.max_error_index);
        if (a.range == 0) {
            std::printf("  Max_RE, PSNR, NRMSE = N/A (constant input)\n");
        } else {
            std::printf("  Max_RE = %G\n", a.max_relative_error);
            std::printf("  PSNR = %.7lf, NRMSE = %.10G\n", a.psnr, a.nrmse);
        }
        delete[] ori_data;
    }
    delete[] decomp_data;
}

template<class T>
void run(const WaltzConfig& cfg, const char* input, const char* archive, const char* output) {
    int warmups = 0;
    if (const char* value = std::getenv("WALTZ_WARMUP")) {
        const char* end = value + std::string_view(value).size();
        const std::from_chars_result result = std::from_chars(value, end, warmups);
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
    const WaltzConfig cfg = parse(argc, argv, input, archive, output);
    if (cfg.type == FP64) run<double>(cfg, input, archive, output);
    else run<float>(cfg, input, archive, output);
    return EXIT_SUCCESS;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Error: %s\n", error.what());
    return EXIT_FAILURE;
}
