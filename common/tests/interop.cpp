#include "gpu_compat.cuh"
#include "waltz_cpu.h"
#include "waltz.hpp"
#include "utils/Blob.hpp"
#include "packed_pwe.hpp"
#include <vector>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <dlfcn.h>
#include <limits.h>

namespace {
unsigned checks = 0, failures = 0, cases = 0;
bool offset_io = false;
const char* dump_prefix = nullptr;

void check(bool good, const char* what) {
    ++checks;
    if (!good) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what); }
}
bool gpu_ok(WALTZ::gpu::Error rc, const char* what) {
    if (rc != WALTZ_GPU(Success)) std::fprintf(stderr, "%s: %s\n", what, WALTZ_GPU(GetErrorString)(rc));
    check(rc == WALTZ_GPU(Success), what);
    return rc == WALTZ_GPU(Success);
}

struct Host {
    unsigned char* data;
    size_t bytes;
    explicit Host(size_t n) : data(static_cast<unsigned char*>(std::malloc(n))), bytes(n) {
        if (!data) { std::fprintf(stderr, "host allocation failed\n"); std::exit(2); }
    }
    ~Host() { std::free(data); }
    Host(const Host&) = delete;
    Host& operator=(const Host&) = delete;
};
struct Device {
    void* data = nullptr;
    void* allocation = nullptr;
    explicit Device(size_t n, size_t offset = 0) {
        if (!gpu_ok(WALTZ_GPU(Malloc)(&allocation, n + offset), "device allocation")) throw "device allocation failed";
        data = static_cast<unsigned char*>(allocation) + offset;
    }
    ~Device() { if (allocation) (void)WALTZ_GPU(Free)(allocation); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
struct Workspace {
    waltz_cpu_workspace* data = waltz_cpu_create();
    Workspace() { if (!data) { std::fprintf(stderr, "workspace allocation failed\n"); std::exit(2); } }
    ~Workspace() { waltz_cpu_destroy(data); }
};

bool loaded_expected_library() {
    Dl_info info{};
    const auto symbol = &WALTZ::d_WALTZ_compress<float, 3>;
    if (!dladdr(reinterpret_cast<const void*>(symbol), &info) || !info.dli_fname) {
        std::fprintf(stderr, "cannot resolve loaded GPU library identity\n"); return false;
    }
    char actual[PATH_MAX], expected[PATH_MAX];
    if (!realpath(info.dli_fname, actual) || !realpath(WALTZ_PRODUCTION_LIBRARY, expected)) return false;
    std::printf("IDENTITY loaded_library=%s\n", actual);
    const bool match = std::strcmp(actual, expected) == 0;
    check(match, "loaded configured GPU shared object");
    return match;
}

template <typename T>
void fill(T* values, const waltz_cpu_config& c, unsigned pattern) {
    uint32_t rng = 0x39a4b1d7;
    for (uint32_t z = 0; z < c.nz; ++z)
        for (uint32_t y = 0; y < c.ny; ++y)
            for (uint32_t x = 0; x < c.nx; ++x) {
                const size_t i = (size_t(z) * c.ny + y) * c.nx + x;
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                double value;
                if (pattern == 0) value = 0;
                else if (pattern == 1) value = 1.25;
                else if (pattern == 3) value = double(rng & 0xffffffU) / double(1U << 23) - 1;
                else if (pattern == 5) value = i == 0 ? 1 : 0;
                else if (pattern == 4) value = ((x + y + z) & 1) ? -4 : 4;
                else value = std::sin(0.17 * x) + std::cos(0.21 * y) - 0.03 * z +
                             ((x + 3 * y + 7 * z) % 19 == 0 ? 0.125 : 0);
                values[i] = static_cast<T>(value);
            }
}

template <typename T>
bool bounds(const T* input, const T* decoded, size_t n, double bound, const char* label) {
    bool good = true;
    long double maximum = 0;
    for (size_t i = 0; i < n; ++i) {
        const long double error = std::fabs(static_cast<long double>(input[i]) - decoded[i]);
        if (!std::isfinite(decoded[i]) || !(error <= static_cast<long double>(bound))) {
            if (good) std::fprintf(stderr, "  %s bound violation index=%zu input=%.17g output=%.17g error=%.21Lg bound=%.17g\n",
                                   label, i, double(input[i]), double(decoded[i]), error, bound);
            good = false;
        }
        if (error > maximum) maximum = error;
    }
    std::printf("  BOUND %s max_error=%.21Lg eb=%.17g result=%s\n", label, maximum, bound, good ? "PASS" : "FAIL");
    check(good, label);
    return good;
}

template <typename T>
bool same_bits(const T* cpu, const T* gpu, size_t n, const char* label, const Host* wire = nullptr) {
    size_t mismatches = 0, first = 0;
    size_t repaired_mismatches = 0;
    auto* repaired = static_cast<unsigned char*>(wire ? std::calloc(n, 1) : nullptr);
    if (wire && !repaired) std::exit(2);
    if (wire && WALTZ::WaltzBlobHeader::valid_flags(wire->data[0])) {
        WALTZ::WaltzBlobHeader h{};
        std::memcpy(&h, wire->data, sizeof(h));
        const size_t at = (WALTZ::BlobSize + size_t(h.mag_comp_bytes) + 7) & ~size_t(7);
        if(h.pwe_encoding()==WALTZ::PweEncoding::Packed) {
            std::vector<uint32_t> indices(h.n_pwe);std::vector<T> values(h.n_pwe);
            waltz_cpu_detail::unpack_repairs(wire->data+at,h.pwe_bytes,h.n_pwe,unsigned(n),indices.data(),values.data());
            for(auto idx:indices)repaired[idx]=1;
        } else for (uint32_t j = 0; j < h.n_pwe; ++j) {
            uint32_t index = 0;
            std::memcpy(&index, wire->data + at + size_t(j) * 4, 4);
            if (index < n) repaired[index] = 1;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(cpu + i, gpu + i, sizeof(T))) {
            if (!mismatches) first = i;
            ++mismatches;
            if (repaired && repaired[i]) ++repaired_mismatches;
        }
    }
    if (mismatches) {
        uint64_t a = 0, b = 0;
        std::memcpy(&a, cpu + first, sizeof(T)); std::memcpy(&b, gpu + first, sizeof(T));
        std::fprintf(stderr, "  %s bit mismatch count=%zu first=%zu cpu=%.17g gpu=%.17g cpu_bits=%016llx gpu_bits=%016llx\n",
                     label, mismatches, first, double(cpu[first]), double(gpu[first]),
                     static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
    }
    std::printf("  BITS %s mismatches=%zu result=%s\n", label, mismatches, mismatches ? "FAIL" : "PASS");
    if (wire && mismatches)
        std::printf("  MISMATCH_LOCATION repaired=%zu unrepaired=%zu first_repaired=%u\n",
                    repaired_mismatches, mismatches - repaired_mismatches, unsigned(repaired[first]));
    std::free(repaired);
    check(mismatches == 0, label);
    return mismatches == 0;
}

void header(const Host& archive, size_t written, const char* origin) {
    if (written == WALTZ::BlobSize) {
        std::printf("  ARCHIVE origin=%s bytes=%zu constant field\n", origin, written);
        return;
    }
    WALTZ::WaltzBlobHeader h{};
    if (written >= sizeof(h)) std::memcpy(&h, archive.data, sizeof(h));
    std::printf("  ARCHIVE origin=%s bytes=%zu dyadic=%u levels=%u/%u bz=%u pwe_encoding=%u pwe_bytes=%u n_pwe=%u n_qo=%u q=%.17g\n",
                origin, written, h.use_dyadic(), h.levels_xy, h.levels_z,
                h.reorder_bz, unsigned(h.pwe_encoding()), h.pwe_bytes, h.n_pwe, h.n_qo, h.q);
}

template <typename T>
void dump(const Host& archive, size_t bytes, uint32_t nx, uint32_t ny, uint32_t nz,
          unsigned pattern, double bound, const char* origin) {
    if (!dump_prefix) return;
    char path[PATH_MAX];
    uint64_t bound_bits = 0;
    std::memcpy(&bound_bits, &bound, sizeof(bound_bits));
    const int length = std::snprintf(path, sizeof(path), "%s_f%zu_%ux%ux%u_p%u_eb%016llx_%s.wlt2",
                                     dump_prefix, sizeof(T) * 8, nx, ny, nz, pattern,
                                     static_cast<unsigned long long>(bound_bits), origin);
    if (length < 0 || size_t(length) >= sizeof(path)) { check(false, "archive dump path length"); return; }
    FILE* file = std::fopen(path, "wb");
    check(file != nullptr, "open requested archive dump");
    if (!file) return;
    const bool good = std::fwrite(archive.data, 1, bytes, file) == bytes;
    const bool closed = std::fclose(file) == 0;
    check(good && closed, "write requested archive dump");
    std::printf("  FILE origin=%s path=%s bytes=%zu\n", origin, path, bytes);
}

template <typename T>
void run_case(Workspace& w, uint32_t nx, uint32_t ny, uint32_t nz, unsigned pattern, double bound,
              bool plane = false, const char* field = nullptr) {
    ++cases;
    const unsigned before = failures;
    const size_t n = size_t(nx) * ny * nz, bytes = n * sizeof(T);
    waltz_cpu_config cc{nx, ny, nz, sizeof(T) == 4 ? WALTZ_CPU_F32 : WALTZ_CPU_F64, bound, WALTZ_CPU_SCALAR};
    WALTZ::Config gc = plane ? WALTZ::Config(nx, ny) : WALTZ::Config(nx, ny, nz);
    gc.errorBoundMode = WALTZ::EB_ABS;
    gc.absErrorBound = bound;
    if (plane) {
        check(gc.ndims == 2 && gc.dimx == nx && gc.dimy == ny && gc.dimz == 1 && gc.num == n,
              "2D public configuration preserves both declared axes");
    }
    const size_t cpu_capacity = waltz_cpu_max_compressed_bytes(&cc);
    const size_t gpu_capacity = WALTZ::compressed_buffer_capacity<T>(n);
    const size_t capacity = cpu_capacity > gpu_capacity ? cpu_capacity : gpu_capacity;
    Host input(bytes), saved(bytes), cpu_decoded(bytes), gpu_decoded(bytes), alternate(bytes), archive(capacity), cpu_archive(capacity);
    const size_t offset = offset_io ? sizeof(T) : 0;
    Device device_input(bytes, offset), device_output(bytes, offset), device_archive(capacity);
    if (field) {
        FILE* f = std::fopen(field, "rb");
        if (!f) throw std::runtime_error("cannot open field");
        const bool read = std::fread(input.data, sizeof(T), n, f) == n && std::fgetc(f) == EOF;
        std::fclose(f);
        if (!read) throw std::runtime_error("field size mismatch");
        const T* first = reinterpret_cast<T*>(input.data);
        const auto extremes = std::minmax_element(first, first + n);
        bound *= double(*extremes.second) - double(*extremes.first);
        cc.absolute_error = gc.absErrorBound = bound;
    } else {
        fill(reinterpret_cast<T*>(input.data), cc, pattern);
    }
    std::memcpy(saved.data, input.data, bytes);
    std::printf("CASE f%zu %ux%ux%u pattern=%u eb=%.17g\n", 8 * sizeof(T), nx, ny, nz, pattern, bound);

    // CPU -> GPU. Each decoder sees this very same byte stream. Comparing
    // independently encoded streams would conflate atomic residual ordering
    // with a decoding/arithmetic interoperability defect.
    size_t written = 0;
    int rc = waltz_cpu_compress(w.data, &cc, input.data, archive.data, archive.bytes, &written);
    if (rc) std::fprintf(stderr, "CPU encode: %s\n", waltz_cpu_last_error(w.data));
    check(rc == 0 && written <= capacity, "CPU archive encode");
    if (rc || written > capacity) return;
    if (bound == 0) check(written == WALTZ::BlobSize, "constant archive length");
    header(archive, written, "CPU");
    dump<T>(archive, written, nx, ny, nz, pattern, bound, "CPU");
    const size_t cpu_written = written;
    std::memcpy(cpu_archive.data, archive.data, cpu_written);
    check(std::memcmp(input.data, saved.data, bytes) == 0, "CPU encode preserves input");
    rc = waltz_cpu_decompress(w.data, &cc, archive.data, written, cpu_decoded.data, bytes);
    if (rc) std::fprintf(stderr, "CPU decode CPU stream: %s\n", waltz_cpu_last_error(w.data));
    check(rc == 0, "CPU decode CPU archive");
    if (rc) return;
    if (bound == 0 && !field)
        check(!std::memcmp(input.data, cpu_decoded.data, bytes), "constant sample bits");
    if (!gpu_ok(WALTZ_GPU(Memcpy)(device_archive.data, archive.data, written, WALTZ_GPU(MemcpyHostToDevice)), "upload CPU archive")) return;
    const size_t gpu_bytes = WALTZ::d_decompress<T>(gc, static_cast<char*>(device_archive.data),
                                                  static_cast<T*>(device_output.data), nullptr, nullptr);
    check(gpu_bytes == bytes, "GPU decode CPU archive output length");
    if (!gpu_ok(WALTZ_GPU(Memcpy)(gpu_decoded.data, device_output.data, bytes, WALTZ_GPU(MemcpyDeviceToHost)), "download CPU->GPU reconstruction")) return;
    same_bits(reinterpret_cast<T*>(cpu_decoded.data), reinterpret_cast<T*>(gpu_decoded.data), n, "CPU archive CPU/GPU decode", &archive);
    bounds(reinterpret_cast<T*>(input.data), reinterpret_cast<T*>(cpu_decoded.data), n, bound, "CPU archive CPU strict bound");
    bounds(reinterpret_cast<T*>(input.data), reinterpret_cast<T*>(gpu_decoded.data), n, bound, "CPU archive GPU strict bound");

    if (waltz_cpu_has_avx2()) {
        cc.backend = WALTZ_CPU_AVX2;
        size_t avx_written = 0;
        rc = waltz_cpu_compress(w.data, &cc, input.data, archive.data, capacity, &avx_written);
        check(rc == 0, "AVX2 archive encode");
        check(!rc && avx_written == cpu_written && !std::memcmp(archive.data, cpu_archive.data, cpu_written),
              "scalar/AVX2 complete encoded archive bytes");
        if (!rc) dump<T>(archive, avx_written, nx, ny, nz, pattern, bound, "AVX2");
        cc.backend = WALTZ_CPU_SCALAR;
    }

    // The ordinary encoder must emit CPU-identical bytes with default settings.
    if (!gpu_ok(WALTZ_GPU(Memcpy)(device_input.data, input.data, bytes, WALTZ_GPU(MemcpyHostToDevice)), "upload original data")) return;
    const auto start = std::chrono::steady_clock::now();
    written = WALTZ::d_compress<T>(gc, static_cast<T*>(device_input.data),
                                  static_cast<char*>(device_archive.data), nullptr, nullptr);
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::printf("  WALL GPU_d_compress_ms=%.6f\n", wall_ms);
    check(written >= WALTZ::BlobSize && written <= capacity, "GPU archive length");
    if (written > capacity || written < WALTZ::BlobSize) return;
    if (!gpu_ok(WALTZ_GPU(Memcpy)(archive.data, device_archive.data, written, WALTZ_GPU(MemcpyDeviceToHost)), "download GPU archive")) return;
    header(archive, written, "GPU");
    dump<T>(archive, written, nx, ny, nz, pattern, bound, "GPU");
    const bool bytes_equal = written == cpu_written && !std::memcmp(archive.data, cpu_archive.data, written);
    check(bytes_equal, "CPU/scalar/AVX2/GPU complete encoded archive bytes");
    if (!bytes_equal) {
        const size_t common = written < cpu_written ? written : cpu_written;
        size_t first = 0;
        while (first < common && archive.data[first] == cpu_archive.data[first]) ++first;
        std::fprintf(stderr, "  archive mismatch CPU_bytes=%zu GPU_bytes=%zu first_difference=%zu\n", cpu_written, written, first);
        header(cpu_archive, cpu_written, "CPU-reference");
    }
    // Poison unused storage before encoding again so nondeterministic
    // ordering or uncleared padding cannot accidentally compare equal.
    if (!gpu_ok(WALTZ_GPU(Memset)(device_archive.data, 0xa5, capacity), "poison archive")) return;
    const size_t repeat = WALTZ::d_compress<T>(gc, static_cast<T*>(device_input.data),
                                              static_cast<char*>(device_archive.data), nullptr, nullptr);
    if (!gpu_ok(WALTZ_GPU(Memcpy)(archive.data, device_archive.data, written, WALTZ_GPU(MemcpyDeviceToHost)), "download repeated encoding")) return;
    check(repeat == cpu_written && written == cpu_written && !std::memcmp(archive.data, cpu_archive.data, written),
          "repeated ordinary encoding matches CPU archive");
    const size_t gpu_bytes2 = WALTZ::d_decompress<T>(gc, static_cast<char*>(device_archive.data),
                                                   static_cast<T*>(device_output.data), nullptr, nullptr);
    check(gpu_bytes2 == bytes, "GPU decode GPU archive output length");
    if (!gpu_ok(WALTZ_GPU(Memcpy)(gpu_decoded.data, device_output.data, bytes, WALTZ_GPU(MemcpyDeviceToHost)), "download GPU->GPU reconstruction")) return;
    rc = waltz_cpu_decompress(w.data, &cc, archive.data, written, cpu_decoded.data, bytes);
    if (rc) std::fprintf(stderr, "CPU decode GPU stream: %s\n", waltz_cpu_last_error(w.data));
    check(rc == 0, "CPU decode GPU archive");
    if (!rc) {
        same_bits(reinterpret_cast<T*>(cpu_decoded.data), reinterpret_cast<T*>(gpu_decoded.data), n, "GPU archive CPU/GPU decode", &archive);
        bounds(reinterpret_cast<T*>(input.data), reinterpret_cast<T*>(cpu_decoded.data), n, bound, "GPU archive CPU strict bound");
        if (waltz_cpu_has_avx2()) {
            cc.backend = WALTZ_CPU_AVX2;
            rc = waltz_cpu_decompress(w.data, &cc, archive.data, written, alternate.data, bytes);
            check(rc == 0, "AVX2 decode GPU archive");
            if (!rc) same_bits(reinterpret_cast<T*>(cpu_decoded.data), reinterpret_cast<T*>(alternate.data), n,
                               "GPU archive scalar/AVX2 decode");
        }
    }
    bounds(reinterpret_cast<T*>(input.data), reinterpret_cast<T*>(gpu_decoded.data), n, bound, "GPU archive GPU strict bound");
    std::printf("RESULT f%zu %ux%ux%u pattern=%u %s\n", 8 * sizeof(T), nx, ny, nz, pattern,
                failures == before ? "PASS" : "FAIL");
}

template <typename T>
void suite_2d(Workspace& w, bool full) {
    const unsigned shapes[][2] = {{1,1}, {1,17}, {17,1}, {3,5}, {8,9}, {63,65},
                                  {64,64}, {129,97}, {16,257}, {257,16}};
    for (const auto& shape : shapes)
        run_case<T>(w, shape[0], shape[1], 1, 2, 0.001, true);
    // The exact unit impulse exceeds this bound but its FP32 residual
    // equals the rounded threshold. Scalar, AVX2 and GPU must repair it.
    run_case<T>(w, 17, 19, 1, 5, std::nextafter(1.0, 0.0), true);
    run_case<T>(w, 63, 65, 1, 0, 0.0, true);
    run_case<T>(w, 17, 19, 1, 1, 0.0, true);
    run_case<T>(w, 63, 65, 1, 0, 0.001, true);
    run_case<T>(w, 129, 97, 1, 3, 0.0001, true);
    if (full) {
        run_case<T>(w, 1800, 3600, 1, 2, 0.001, true);
        run_case<T>(w, 9, 524289, 1, 3, 0.001, true);
    }
}

template <typename T>
void suite(Workspace& w, bool full) {
    run_case<T>(w, 2, 3, 5, 2, 0.001);
    run_case<T>(w, 16, 16, 16, 2, 0.001);
    run_case<T>(w, 17, 19, 23, 2, 0.001);
    run_case<T>(w, 48, 32, 9, 2, 0.001);
    run_case<T>(w, 9, 11, 65, 3, 0.001);
    run_case<T>(w, 17, 19, 23, 1, 0.0);
    run_case<T>(w, 16, 16, 16, 0, 0.001);
    run_case<T>(w, 17, 19, 23, 1, 0.001);
    if (full) {
        run_case<T>(w, 1, 1, 1, 2, 0.001);
        run_case<T>(w, 1, 17, 33, 2, 0.001);
        run_case<T>(w, 33, 31, 17, 4, 0.001);
        run_case<T>(w, 64, 64, 64, 2, 0.001);
        run_case<T>(w, 128, 96, 65, 3, 0.0001);
        // Eligible for optional compact fused Z; the default must match CPU.
        if constexpr (std::is_same_v<T,float>)
            run_case<T>(w, 72, 70, 25, 2, 0.001);
        // Exercise nonempty quantization-outlier index/value radix sorting;
        // the ordinary error bounds above usually keep all magnitudes u16.
        run_case<T>(w, 17, 19, 23, 2, 0.00001);
    }
}
} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    int device = 0;
    bool plane = false;
    const char* field = nullptr;
    bool full = false, identity_only = false, custom = false, f64 = false;
    uint32_t nx = 16, ny = 16, nz = 16;
    unsigned pattern = 2;
    double bound = 0.001;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--device") && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--offset-io")) offset_io = true;
        else if (!std::strcmp(argv[i], "--full")) full = true;
        else if (!std::strcmp(argv[i], "--2d")) plane = true;
        else if (!std::strcmp(argv[i], "--field3d") && i + 6 < argc) {
            custom = true;
            f64 = !std::strcmp(argv[++i], "f64");
            nx = uint32_t(std::stoul(argv[++i]));
            ny = uint32_t(std::stoul(argv[++i]));
            nz = uint32_t(std::stoul(argv[++i]));
            bound = std::stod(argv[++i]);
            field = argv[++i];
        }
        else if (!std::strcmp(argv[i], "--field2d") && i + 5 < argc) {
            plane = custom = true;
            f64 = !std::strcmp(argv[++i], "f64");
            nx = uint32_t(std::stoul(argv[++i]));
            ny = uint32_t(std::stoul(argv[++i]));
            nz = 1;
            bound = std::stod(argv[++i]);
            field = argv[++i];
        }
        else if (!std::strcmp(argv[i], "--dump-prefix") && i + 1 < argc) dump_prefix = argv[++i];
        else if (!std::strcmp(argv[i], "--identity-only")) identity_only = true;
        else if (!std::strcmp(argv[i], "--case") && i + 6 < argc) {
            custom = true; f64 = !std::strcmp(argv[++i], "f64");
            nx = uint32_t(std::strtoul(argv[++i], nullptr, 10));
            ny = uint32_t(std::strtoul(argv[++i], nullptr, 10));
            nz = uint32_t(std::strtoul(argv[++i], nullptr, 10));
            bound = std::strtod(argv[++i], nullptr); pattern = unsigned(std::strtoul(argv[++i], nullptr, 10));
        } else {
            std::fprintf(stderr, "usage: %s [--device N] [--2d] [--full] [--offset-io] [--field2d TYPE NX NY REL PATH] [--field3d TYPE NX NY NZ REL PATH] [--identity-only] [--dump-prefix PATH] [--case f32|f64 NX NY NZ EB PATTERN]\n", argv[0]);
            return 2;
        }
    }
    if (!loaded_expected_library()) return 2;
    if (identity_only) return failures ? 1 : 0; // Does not call the GPU API.
    if ((plane && custom && nz != 1) || !nx || !ny || !nz || !(bound > 0) || !std::isfinite(bound)) return 2;
    if (!gpu_ok(WALTZ_GPU(SetDevice)(device), "select GPU")) return 2;
#if WALTZ_HIP
    hipDeviceProp_t prop{};
#else
    cudaDeviceProp prop{};
#endif
    if (!gpu_ok(WALTZ_GPU(GetDeviceProperties)(&prop, device), "read GPU properties")) return 2;
    std::printf("DEVICE id=%d name=%s cc=%d.%d\n", device, prop.name, prop.major, prop.minor);
    Workspace w;
    try {
        if (custom) {
            if (f64) run_case<double>(w, nx, ny, nz, pattern, bound, plane, field);
            else run_case<float>(w, nx, ny, nz, pattern, bound, plane, field);
        } else if (plane) { suite_2d<float>(w, full); suite_2d<double>(w, full); }
        else { suite<float>(w, full); suite<double>(w, full); }
    } catch (const std::exception& error) {
        ++failures; std::fprintf(stderr, "GPU codec exception: %s\n", error.what());
    } catch (const char* error) {
        ++failures; std::fprintf(stderr, "%s\n", error);
    }
    std::printf("SUMMARY cases=%u checks=%u failures=%u\n", cases, checks, failures);
    return failures ? 1 : 0;
}
