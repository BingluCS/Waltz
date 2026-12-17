#include "gpu_compat.cuh"
#include "timer.cuh"
#include "utils/Blob.hpp"
#include "utils/Constant.hpp"
#include "utils/io.hpp"
#include "waltz.hpp"

#include <cstdlib>
#include <fstream>
#include <memory>

#include "cli.hpp"

template <class T>
void Waltz_compress(const char* inPath, const char* cmpPath, WALTZ::Config conf) {
    std::unique_ptr<T[]> oridata(WALTZ::readfile<T>(inPath, conf.num));

    T* d_oridata;
    char* d_cmpdata;
    WALTZ::gpu::check(WALTZ_GPU(Malloc)(reinterpret_cast<void**>(&d_oridata), conf.num * sizeof(T)));
    WALTZ::gpu::check(WALTZ_GPU(Memcpy)(d_oridata, oridata.get(), conf.num * sizeof(T), WALTZ_GPU(MemcpyHostToDevice)));
    WALTZ::gpu::Stream stream;
    WALTZ::gpu::check(WALTZ_GPU(StreamCreate)(&stream));
    // Resolve REL once, outside both warm-up and compression API timing.
    if (conf.errorBoundMode == WALTZ::EB_REL) {
        double dmin = 0.0, dmax = 0.0;
        WALTZ::d_extrema<T>(d_oridata, static_cast<uint64_t>(conf.num), dmin, dmax, stream);
        conf.absErrorBound = conf.relErrorBound * (dmax - dmin);
        conf.errorBoundMode = WALTZ::EB_ABS;
    }
    const size_t cmp_capacity = conf.absErrorBound == 0
        ? WALTZ::constant::size : WALTZ::compressed_buffer_capacity<T>(conf.num);
    WALTZ::gpu::check(WALTZ_GPU(Malloc)(reinterpret_cast<void**>(&d_cmpdata), cmp_capacity));
    const char* warmup = std::getenv("WALTZ_WARMUP");
    if (warmup != nullptr && std::atoi(warmup) != 0) {
        WALTZ::Waltz_report_enabled = false;
        WALTZ::d_compress<T>(conf, d_oridata, d_cmpdata, cmpPath, stream);
        WALTZ::Waltz_report_enabled = true;
    }
    WALTZ::gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
    const WALTZ::WaltzE2ETimer ce2e_timer;
    size_t outSize = WALTZ::d_compress<T>(conf, d_oridata, d_cmpdata, cmpPath, stream);
    ce2e_timer.report("compress", conf.num * sizeof(T), stream);

    if (conf.absErrorBound == 0)
        std::printf("  Compression Ratio = %.5f (constant field, %zu bytes)\n",
                    double(conf.num * sizeof(T)) / outSize, outSize);
    if (outSize > 0) {
        std::unique_ptr<char[]> h_cmpdata(new char[outSize]);
        WALTZ::gpu::check(WALTZ_GPU(Memcpy)(h_cmpdata.get(), d_cmpdata, outSize, WALTZ_GPU(MemcpyDeviceToHost)));
        WALTZ::writefile(cmpPath, h_cmpdata.get(), outSize);
    }
    WALTZ::gpu::check(WALTZ_GPU(Free)(d_cmpdata));
    WALTZ::gpu::check(WALTZ_GPU(Free)(d_oridata));
    WALTZ::gpu::check(WALTZ_GPU(StreamDestroy)(stream));
}

template <class T>
void Waltz_decompress(const char* cmpPath, const char* decPath, const WALTZ::Config& conf,
                      const char* originalPath = nullptr) {
    std::ifstream file(cmpPath, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() < static_cast<std::streamoff>(sizeof(WALTZ::WaltzBlobHeader)))
        throw std::runtime_error("Cannot read compressed file or header is incomplete");
    const size_t cmp_size = static_cast<size_t>(file.tellg());
    if (cmp_size > WALTZ::compressed_buffer_capacity<T>(conf.num))
        throw std::runtime_error("Archive exceeds capacity for this shape");
    std::unique_ptr<char[]> h_cmpdata(new char[cmp_size]);
    file.seekg(0);
    if (!file.read(h_cmpdata.get(), cmp_size))
        throw std::runtime_error("Cannot read compressed file");

    WALTZ::validate_archive<T>(h_cmpdata.get(), cmp_size, conf.dimx, conf.dimy, conf.dimz);

    char* d_cmpdata = nullptr;
    T* d_decdata = nullptr;
    WALTZ::gpu::Stream stream;
    WALTZ::gpu::check(WALTZ_GPU(StreamCreate)(&stream));
    WALTZ::gpu::check(WALTZ_GPU(Malloc)(reinterpret_cast<void**>(&d_cmpdata), cmp_size));
    WALTZ::gpu::check(WALTZ_GPU(Malloc)(reinterpret_cast<void**>(&d_decdata), conf.num * sizeof(T)));
    WALTZ::gpu::check(WALTZ_GPU(MemcpyAsync)(d_cmpdata, h_cmpdata.get(), cmp_size, WALTZ_GPU(MemcpyHostToDevice), stream));
    const char* warmup = std::getenv("WALTZ_WARMUP");
    if (warmup != nullptr && std::atoi(warmup) != 0) {
        WALTZ::Waltz_report_enabled = false;
        WALTZ::d_decompress<T>(conf, d_cmpdata, d_decdata, nullptr, stream);
        WALTZ::Waltz_report_enabled = true;
    }
    WALTZ::gpu::check(WALTZ_GPU(StreamSynchronize)(stream));
    const WALTZ::WaltzE2ETimer ce2e_timer;
    const size_t bytes = WALTZ::d_decompress<T>(conf, d_cmpdata, d_decdata, nullptr, stream);
    ce2e_timer.report("decompress", conf.num * sizeof(T), stream);
    if (bytes != conf.num * sizeof(T))
        throw std::runtime_error("Unexpected decompressed size");
    std::unique_ptr<T[]> output(new T[conf.num]);
    WALTZ::gpu::check(WALTZ_GPU(Memcpy)(output.get(), d_decdata, bytes, WALTZ_GPU(MemcpyDeviceToHost)));
    WALTZ::writefile(decPath, output.get(), conf.num);
    WALTZ::gpu::check(WALTZ_GPU(Free)(d_decdata));
    WALTZ::gpu::check(WALTZ_GPU(Free)(d_cmpdata));
    WALTZ::gpu::check(WALTZ_GPU(StreamDestroy)(stream));
    // Optional host-side verification, outside the kernel and API e2e timers.
    if (originalPath != nullptr) {
        std::unique_ptr<T[]> original(WALTZ::readfile<T>(originalPath, conf.num));
        statistic<T>(original.get(), output.get(), conf.num);
    }
}

template<class T>
void run(const waltz_cli::Options& opt) {
    if (opt.input)
        Waltz_compress<T>(opt.input, opt.archive, opt.config);
    if (opt.output)
        Waltz_decompress<T>(opt.archive, opt.output, opt.config, opt.input);
}

int main(int argc, char** argv) try {
    if (argc == 1) {
        waltz_cli::usage();
        return EXIT_FAILURE;
    }
    const auto opt = waltz_cli::parse(argc, argv);
    if (opt.fp64) run<double>(opt);
    else run<float>(opt);
    return EXIT_SUCCESS;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Error: %s\n", error.what());
    return EXIT_FAILURE;
}
