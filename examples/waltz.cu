#include "utils/Blob.hpp"
#include "../include/utils/Constant.hpp"
#include "utils/io.hpp"
#include "waltz.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <cuda_runtime.h>

inline void usage() {
    std::printf("Usage:\n"
                "  Compress:   waltz [-f|-d] -i input -z compressed {-2 nx ny | -3 nx ny nz} -M REL|ABS bound [-o output]\n"
                "  Decompress: waltz [-f|-d] -z compressed -o output {-2 nx ny | -3 nx ny nz}\n"
                "              (-i compressed -o output also works without -M)\n"
                "\nOptions:\n"
                "  -h                  Print this help and exit.\n"
                "  -f / -d             float32 (default) / float64; -d selects the type, not decompression.\n"
                "  -i input            Raw input when compressing; compressed input when decoding without -M.\n"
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

template <class T>
void Waltz_compress(const char* inPath, const char* cmpPath, WALTZ::Config conf) {
    std::unique_ptr<T[]> oridata(WALTZ::readfile<T>(inPath, conf.num));

    T* d_oridata;
    char* d_cmpdata;
    cudaMalloc(reinterpret_cast<void**>(&d_oridata), conf.num * sizeof(T));
    cudaMemcpy(d_oridata, oridata.get(), conf.num * sizeof(T), cudaMemcpyHostToDevice);
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    // Resolve REL once, outside both warm-up and compression API timing.
    if (conf.errorBoundMode == WALTZ::EB_REL) {
        if (!(conf.relErrorBound > 0) || !std::isfinite(conf.relErrorBound))
            throw std::invalid_argument("REL must be finite and positive");
        double dmin = 0.0, dmax = 0.0;
        WALTZ::d_extrema<T>(d_oridata, static_cast<uint64_t>(conf.num), dmin, dmax, stream);
        conf.absErrorBound = conf.relErrorBound * (dmax - dmin);
        conf.errorBoundMode = WALTZ::EB_ABS;
    }
    const size_t cmp_capacity = conf.absErrorBound == 0
        ? WALTZ::constant::size : WALTZ::compressed_buffer_capacity<T>(conf.num);
    cudaMalloc(reinterpret_cast<void**>(&d_cmpdata), cmp_capacity);
    const char* warmup = std::getenv("WALTZ_WARMUP");
    if (warmup != nullptr && std::atoi(warmup) != 0) {
        WALTZ::Waltz_report_enabled = false;
        WALTZ::d_compress<T>(conf, d_oridata, d_cmpdata, cmpPath, stream);
        WALTZ::Waltz_report_enabled = true;
    }
    cudaStreamSynchronize(stream);
    const WALTZ::WaltzE2ETimer ce2e_timer;
    size_t outSize = WALTZ::d_compress<T>(conf, d_oridata, d_cmpdata, cmpPath, stream);
    ce2e_timer.report("compress", conf.num * sizeof(T), stream);

    if (conf.absErrorBound == 0)
        std::printf("  Compression Ratio = %.5f (constant field, %zu bytes)\n",
                    double(conf.num * sizeof(T)) / outSize, outSize);
    if (outSize > 0) {
        std::unique_ptr<char[]> h_cmpdata(new char[outSize]);
        cudaMemcpy(h_cmpdata.get(), d_cmpdata, outSize, cudaMemcpyDeviceToHost);
        WALTZ::writefile(cmpPath, h_cmpdata.get(), outSize);
    }
    cudaFree(d_cmpdata);
    cudaFree(d_oridata);
    cudaStreamDestroy(stream);
}

template <class T>
void Waltz_decompress(const char* cmpPath, const char* decPath, const WALTZ::Config& conf,
                      const char* originalPath = nullptr) {
    std::ifstream file(cmpPath, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() < static_cast<std::streamoff>(sizeof(WALTZ::WaltzBlobHeader)))
        throw std::runtime_error("Cannot read compressed file or header is incomplete");
    const size_t cmp_size = static_cast<size_t>(file.tellg());
    std::unique_ptr<char[]> h_cmpdata(new char[cmp_size]);
    file.seekg(0);
    if (!file.read(h_cmpdata.get(), cmp_size))
        throw std::runtime_error("Cannot read compressed file");

    if (WALTZ::constant::tagged(static_cast<unsigned char>(h_cmpdata[0])) &&
        cmp_size != WALTZ::constant::size)
        throw std::runtime_error("Invalid constant archive length");

    char* d_cmpdata = nullptr;
    T* d_decdata = nullptr;
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaMalloc(reinterpret_cast<void**>(&d_cmpdata), cmp_size);
    cudaMalloc(reinterpret_cast<void**>(&d_decdata), conf.num * sizeof(T));
    cudaMemcpyAsync(d_cmpdata, h_cmpdata.get(), cmp_size, cudaMemcpyHostToDevice, stream);
    const char* warmup = std::getenv("WALTZ_WARMUP");
    if (warmup != nullptr && std::atoi(warmup) != 0) {
        WALTZ::Waltz_report_enabled = false;
        WALTZ::d_decompress<T>(conf, d_cmpdata, d_decdata, nullptr, stream);
        WALTZ::Waltz_report_enabled = true;
    }
    cudaStreamSynchronize(stream);
    const WALTZ::WaltzE2ETimer ce2e_timer;
    const size_t bytes = WALTZ::d_decompress<T>(conf, d_cmpdata, d_decdata, nullptr, stream);
    ce2e_timer.report("decompress", conf.num * sizeof(T), stream);
    if (bytes != conf.num * sizeof(T))
        throw std::runtime_error("Unexpected decompressed size");
    std::unique_ptr<T[]> output(new T[conf.num]);
    cudaMemcpy(output.get(), d_decdata, bytes, cudaMemcpyDeviceToHost);
    WALTZ::writefile(decPath, output.get(), conf.num);
    cudaFree(d_decdata);
    cudaFree(d_cmpdata);
    cudaStreamDestroy(stream);
    // Optional host-side verification, outside the kernel and API e2e timers.
    if (originalPath != nullptr) {
        std::unique_ptr<T[]> original(WALTZ::readfile<T>(originalPath, conf.num));
        statistic<T>(original.get(), output.get(), conf.num);
    }
}

int main(int argc, char* argv[]) try {
    bool compression = false;
    bool decompression = false;

    int dataType = WALTZ_FLOAT;

    char* inPath = nullptr;
    char* cmpPath = nullptr;
    char* decPath = nullptr;

    char* errBoundMode = nullptr;
    char* errBound = nullptr;

    size_t r4 = 0;
    unsigned rank = 0;
    size_t r3 = 0;
    size_t r2 = 0;
    size_t r1 = 0;

    int i = 0;
    if (argc == 1) {
        usage();
        return EXIT_FAILURE;
    }
    int width = -1;

    for (i = 1; i < argc; i++) {
        if (std::strlen(argv[i]) != 2 || argv[i][0] != '-') {
            usage();
            return EXIT_FAILURE;
        }

        switch (argv[i][1]) {
        case 'h':
            usage();
            return EXIT_SUCCESS;
        case 'z':
            compression = true;
            if (i + 1 < argc) {
                cmpPath = argv[i + 1];
                if (cmpPath[0] != '-')
                    i++;
                else
                    cmpPath = nullptr;
            }
            break;
        case 'o':
            decompression = true;
            if (i + 1 < argc) {
                decPath = argv[i + 1];
                if (decPath[0] != '-')
                    i++;
                else
                    decPath = nullptr;
            }
            break;
        case 'f':
            dataType = WALTZ_FLOAT;
            break;
        case 'd':
            dataType = WALTZ_DOUBLE;
            break;
        case 'I':
            if (++i == argc || sscanf(argv[i], "%d", &width) != 1) {
                usage();
                return EXIT_FAILURE;
            }
            if (width == 32) {
                dataType = WALTZ_INT32;
            } else if (width == 64) {
                dataType = WALTZ_INT64;
            } else {
                usage();
                return EXIT_FAILURE;
            }
            break;
        case 'i':
            if (++i == argc) {
                usage();
                return EXIT_FAILURE;
            }
            inPath = argv[i];
            break;
        case '1':
            rank = 1;
            if (++i == argc || sscanf(argv[i], "%zu", &r1) != 1) {
                usage();
                return EXIT_FAILURE;
            }
            break;
        case '2':
            rank = 2;
            if (++i == argc || sscanf(argv[i], "%zu", &r1) != 1 || ++i == argc ||
                sscanf(argv[i], "%zu", &r2) != 1) {
                usage();
                return EXIT_FAILURE;
            }
            break;
        case '3':
            rank = 3;
            if (++i == argc || sscanf(argv[i], "%zu", &r1) != 1 || ++i == argc ||
                sscanf(argv[i], "%zu", &r2) != 1 || ++i == argc || sscanf(argv[i], "%zu", &r3) != 1) {
                usage();
                return EXIT_FAILURE;
            }
            break;
        case '4':
            rank = 4;
            if (++i == argc || sscanf(argv[i], "%zu", &r1) != 1 || ++i == argc ||
                sscanf(argv[i], "%zu", &r2) != 1 || ++i == argc ||
                sscanf(argv[i], "%zu", &r3) != 1 || ++i == argc || sscanf(argv[i], "%zu", &r4) != 1) {
                usage();
                return EXIT_FAILURE;
            }
            break;
        case 'M':
            if (++i == argc) {
                usage();
                return EXIT_FAILURE;
            }
            errBoundMode = argv[i];
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                errBound = argv[++i];
            }
            break;
        default:
            usage();
            return EXIT_FAILURE;
        }
    }

    if ((inPath == nullptr) && (cmpPath == nullptr)) {
        printf("Error: you need to specify either a raw binary data file or a compressed data file "
               "as input\n");
        usage();
        return EXIT_FAILURE;
    }

    char cmpPathTmp[1024];
    if (inPath != nullptr && cmpPath == nullptr && decPath != nullptr && errBoundMode != nullptr) {
        compression = true;
        decompression = true;
        snprintf(cmpPathTmp, 1024, "%s.waltz.tmp", inPath);
        cmpPath = cmpPathTmp;
    }
    if (inPath == nullptr || errBoundMode == nullptr) {
        compression = false;
    }
    if (!compression && !decompression) {
        usage();
        return EXIT_FAILURE;
    }
    if (decompression && decPath == nullptr) {
        usage();
        return EXIT_FAILURE;
    }
    if (compression && cmpPath == nullptr) {
        usage();
        return EXIT_FAILURE;
    }
    if (!compression && cmpPath == nullptr)
        cmpPath = inPath;

    WALTZ::Config conf;
    if ((rank != 2 && rank != 3) || !r1 || !r2 || (rank == 3 && !r3))
        throw std::invalid_argument("Specify positive original dimensions with -2 nx ny or -3 nx ny nz");
    conf = rank == 2 ? WALTZ::Config(r1, r2) : WALTZ::Config(r1, r2, r3);

    if (errBoundMode != nullptr) {

        WALTZ::match_enum(errBoundMode, WALTZ::EB_MAP, conf.errorBoundMode);
        if (!errBound) throw std::invalid_argument("Missing error bound");
        char* end = nullptr;
        errno = 0;
        const double bound = std::strtod(errBound, &end);
        if (end == errBound || *end || errno == ERANGE || !std::isfinite(bound) || bound < 0)
            throw std::invalid_argument("Invalid error bound");
        if (conf.errorBoundMode == WALTZ::EB_ABS) {
            conf.absErrorBound = bound;
        } else if (conf.errorBoundMode == WALTZ::EB_REL) {
            conf.relErrorBound = bound;
        } else if (conf.errorBoundMode == WALTZ::EB_PSNR) {
            conf.psnrErrorBound = bound;
        } else {
            printf("Error: wrong error bound mode setting by using the option '-M'\n");
            usage();
            return EXIT_FAILURE;
        }
    }

    if (compression) {
        if (dataType == WALTZ_FLOAT) {
            Waltz_compress<float>(inPath, cmpPath, conf);
        } else if (dataType == WALTZ_DOUBLE) {
            Waltz_compress<double>(inPath, cmpPath, conf);
        } else {
            printf("Error: data type not supported \n");
            usage();
            return EXIT_FAILURE;
        }
    }
    if (decompression) {
        if (dataType == WALTZ_FLOAT) {
            Waltz_decompress<float>(cmpPath, decPath, conf, compression ? inPath : nullptr);
        } else if (dataType == WALTZ_DOUBLE) {
            Waltz_decompress<double>(cmpPath, decPath, conf, compression ? inPath : nullptr);
        } else {
            std::fprintf(stderr, "Error: data type not supported\n");
            usage();
            return EXIT_FAILURE;
        }
    }

    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "Error: %s\n", error.what());
    return EXIT_FAILURE;
}
