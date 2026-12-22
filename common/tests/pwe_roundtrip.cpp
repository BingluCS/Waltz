// Public headers must compile before either GPU runtime is included.
#include "waltz.h"
#include "gpu_test.hpp"
#include "format/Blob.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using WALTZ::gpu::check;
using waltz_test::Device;

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
static size_t align8(size_t n) { return (n+7U)&~size_t(7U); }
static unsigned compact_cases = 0, native_cases = 0, zero_cases = 0;

template<class T> void roundtrip(dim3 dims, bool constant, double offset, bool plane=false) {
    const size_t n = size_t(dims.x)*dims.y*dims.z;
    std::vector<T> input(n), output(n), again(n);
    double low = INFINITY, high = -INFINITY;
    for (size_t i=0; i<n; ++i) {
        input[i] = constant ? T(100) : T(offset + std::sin(i*0.071)*3.0 +
            std::cos(i*0.019)*0.7 + (i%113==0 ? 10.0 : 0.0));
        low = std::min(low,double(input[i])); high = std::max(high,double(input[i]));
    }
    const double bound = constant ? 0.01 : (high-low)*1e-3;
    WaltzConfig config = plane ? WaltzConfig(dims.x, dims.y) : WaltzConfig(dims.x, dims.y, dims.z);
    config.type = WALTZ::sample_type<T>();
    config.errorBoundMode = WALTZ_ABS;
    config.absErrorBound = bound;
    WALTZ::gpu::Stream stream;
    check(WALTZ_GPU(StreamCreateWithFlags)(&stream,WALTZ_GPU(StreamNonBlocking)));
    Device<T> src(n), dst(n);
    T* source = src.p;
    T* decoded = dst.p;
    const size_t capacity=WALTZ_GPU_API(compressed_buffer_capacity)(&config);
    Device<char> buffer(capacity);
    char* archive = buffer.p;
    check(WALTZ_GPU(MemcpyAsync)(source,input.data(),n*sizeof(T),WALTZ_GPU(MemcpyHostToDevice),stream));
    {
        const size_t bytes=WALTZ_GPU_API(compress)(&config, source, archive, capacity, stream);
        check(WALTZ_GPU(StreamSynchronize)(stream));
        require(bytes && bytes<=capacity,"compressed capacity exceeded");
        WALTZ::WaltzBlobHeader header{};
        check(WALTZ_GPU(Memcpy)(&header,archive,sizeof(header),WALTZ_GPU(MemcpyDeviceToHost)));
        if (plane)
            require(config.ndims == 2 && header.levels_z == 0 && header.reorder_bz == 1,
                    "native plane acquired a Z level or a multi-plane reorder band");
        require(WALTZ::WaltzBlobHeader::valid_flags(header.flags) &&
                header.element_bytes()==sizeof(T),"wrong Waltz header");
        if (header.pwe_encoding() == WALTZ::PweEncoding::Packed) {
            ++compact_cases;
            const size_t native_bytes = align8(size_t(header.n_pwe) * (sizeof(uint32_t) + sizeof(T)));
            require(align8(header.pwe_bytes) < native_bytes, "packed representation saves no space");
            uint32_t first_offset;
            check(WALTZ_GPU(Memcpy)(&first_offset, archive + align8(sizeof(header) + header.mag_comp_bytes),
                                     sizeof(first_offset), WALTZ_GPU(MemcpyDeviceToHost)));
            require(first_offset == 4 * ((header.n_pwe + 127) / 128), "wrong PWE directory size");
        } else {
            ++native_cases;
            require(header.pwe_bytes==size_t(header.n_pwe)*sizeof(T),"wrong native residual length");
        }
        if (!header.n_pwe) ++zero_cases;
        require(WALTZ_GPU_API(decompress)(&config, archive, bytes, decoded, config.bytes(), stream) == config.bytes(),
                "device decompression failed");
        check(WALTZ_GPU(StreamSynchronize)(stream));
        dst.read(output);
        for (size_t i=0; i<n; ++i) {
            long double error=fabsl(static_cast<long double>(output[i])-input[i]);
            require(std::isfinite(output[i]) && error<=static_cast<long double>(bound),"strict pointwise failure");
        }
        std::vector<char> saved(bytes);
        buffer.read(saved);
        bool truncated = false;
        try { WALTZ::validate_archive<T>(saved.data(), bytes - 1, dims.x, dims.y, dims.z); }
        catch (const std::runtime_error&) { truncated = true; }
        require(truncated,"truncated archive accepted");
        size_t offset_bytes = sizeof(header);
        auto section = [&](size_t length, size_t alignment = 8) {
            const size_t end = offset_bytes + length;
            offset_bytes = (end + alignment - 1) & ~(alignment - 1);
            require(offset_bytes <= bytes, "section exceeds archive");
            for (size_t k = end; k < offset_bytes; ++k)
                require(saved[k] == 0, "uninitialized section padding");
        };
        section(header.mag_comp_bytes);
        if (header.pwe_encoding() == WALTZ::PweEncoding::Native)
            section(size_t(header.n_pwe) * sizeof(uint32_t), alignof(T));
        section(header.pwe_bytes);
        section(2 * size_t(header.n_qo) * sizeof(uint32_t));
        require(offset_bytes == bytes, "archive section size mismatch");
        const size_t repeated = WALTZ_GPU_API(compress)(&config, source, archive, capacity, stream);
        check(WALTZ_GPU(StreamSynchronize)(stream));
        require(repeated == bytes, "repeated compression changed archive size");
        std::vector<char> copy(bytes);
        buffer.read(copy);
        require(copy == saved, "repeated compression changed archive bytes");

        // Decode an independently allocated, exact-size copy with a poisoned destination.
        Device<char> fresh(bytes);
        fresh.load(copy);
        check(WALTZ_GPU(MemsetAsync)(decoded, 0xff, n * sizeof(T), stream));
        require(WALTZ_GPU_API(decompress)(&config, fresh.p, bytes, decoded, config.bytes(), stream) == config.bytes(),
                "device decompression failed");
        check(WALTZ_GPU(StreamSynchronize)(stream));
        dst.read(again);
        require(!std::memcmp(again.data(), output.data(), n * sizeof(T)),
                "archive round-trip mismatch");

        auto invalid = header;
        for (unsigned flags : {0u, 0x20u, 0x57u, 0xc8u, 0xd0u, 0xf8u, 255u, 0x90u | (header.flags & 7u), 0xd8u | (header.flags & 7u)}) {
            invalid.flags = uint8_t(flags);
            check(WALTZ_GPU(MemcpyAsync)(fresh.p, &invalid, sizeof(invalid), WALTZ_GPU(MemcpyHostToDevice), stream));
            require(!WALTZ_GPU_API(decompress)(&config, fresh.p, bytes, decoded, config.bytes(), stream),
                    "invalid archive flags accepted");
        }
        std::cout<<"PASS type="<<sizeof(T)<<" shape="<<dims.x<<"x"<<dims.y<<"x"<<dims.z
                 <<" constant="<<constant<<" offset="<<offset<<" pwe="<<header.n_pwe<<"\n";
    }
    if (constant) {
        const T nan=std::numeric_limits<T>::quiet_NaN();
        check(WALTZ_GPU(MemcpyAsync)(source,&nan,sizeof(nan),WALTZ_GPU(MemcpyHostToDevice),stream));
        require(!WALTZ_GPU_API(compress)(&config, source, archive, capacity, stream),
                "default encoder accepted a nonfinite input");
        require(!WALTZ_GPU_API(compress)(&config, source, source, capacity, stream),
                "default encoder accepted overlapping buffers");
    }
    check(WALTZ_GPU(StreamDestroy)(stream));
}

int main(int argc, char** argv) try {
    check(WALTZ_GPU(SetDevice)(0));WALTZ::Waltz_report_enabled=false;
    if (argc == 2 && std::string(argv[1]) == "--halo") {
        // Short or odd axes, partial tiles and non-power-of-two Morton brick depths.
        for (dim3 d : {dim3(65,65,65), dim3(65,67,33), dim3(64,64,64), dim3(128,128,128),
                       dim3(192,192,192), dim3(48,48,48), dim3(32,32,3), dim3(32,32,12),
                       dim3(17,19,8193), dim3(9,9,9), dim3(7,7,7), dim3(2,2,32), dim3(32,32,2),
                       dim3(17,19,129), dim3(32,32,98), dim3(32,32,100)}) {
            roundtrip<float>(d, false, 100.0);
            roundtrip<double>(d, false, 100.0);
        }
        roundtrip<float>(dim3(257,257,257), false, 100.0);
        roundtrip<double>(dim3(256,256,256), false, 100.0);
        return 0;
    }
    for (dim3 dims : {dim3(65,67,33),dim3(64,64,64)}) {
        roundtrip<float>(dims,false,100.0);roundtrip<double>(dims,false,100.0);
        roundtrip<float>(dims,true,0.0);roundtrip<double>(dims,true,0.0);
    }
    roundtrip<float>(dim3(65,67,33),false,1e5);
    roundtrip<double>(dim3(65,67,33),false,1e12);
    roundtrip<float>(dim3(72,70,25),false,100.0);
    roundtrip<double>(dim3(72,70,25),false,100.0);
    // One, two and three native repairs exercise both index parities.
    for (unsigned rows : {13u, 18u, 22u}) {
        roundtrip<float>(dim3(9, rows, 1), false, 0.0, true);
        roundtrip<double>(dim3(9, rows, 1), false, 0.0, true);
    }
    roundtrip<float>(dim3(63,65,1),false,0.0,true);
    roundtrip<double>(dim3(129,97,1),false,0.0,true);
    require(compact_cases && native_cases && zero_cases,"missing compact/native/zero coverage");
    std::cout<<"PASS compact="<<compact_cases<<" native="<<native_cases<<" zero="<<zero_cases<<"\n";
} catch (const std::exception& error) {
    std::cerr<<error.what()<<"\n";return 1;
}
