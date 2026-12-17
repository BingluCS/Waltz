// Public headers must compile before either GPU runtime is included.
#include "waltz.hpp"
#include "gpu_compat.cuh"
#include "utils/Blob.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static void ck(WALTZ::gpu::Error status) {
    if (status != WALTZ_GPU(Success)) throw std::runtime_error(WALTZ_GPU(GetErrorString)(status));
}
static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class T> T* gpu(size_t n) {
    T* data = nullptr;
    ck(WALTZ_GPU(Malloc)(&data, n*sizeof(T)));
    return data;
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
    WALTZ::Config config = plane ? WALTZ::Config(dims.x, dims.y) : WALTZ::Config(dims.x, dims.y, dims.z);
    config.errorBoundMode = WALTZ::EB_ABS;
    config.absErrorBound = bound;
    WALTZ::gpu::Stream stream;
    ck(WALTZ_GPU(StreamCreateWithFlags)(&stream,WALTZ_GPU(StreamNonBlocking)));
    T* source=gpu<T>(n), *decoded=gpu<T>(n);
    const size_t capacity=WALTZ::compressed_buffer_capacity<T>(n);
    char* archive=gpu<char>(capacity);
    ck(WALTZ_GPU(MemcpyAsync)(source,input.data(),n*sizeof(T),WALTZ_GPU(MemcpyHostToDevice),stream));
    {
        const size_t bytes=WALTZ::d_compress<T>(config,source,archive,nullptr,stream);
        ck(WALTZ_GPU(StreamSynchronize)(stream));
        require(bytes<=capacity,"compressed capacity exceeded");
        WALTZ::WaltzBlobHeader header{};
        ck(WALTZ_GPU(Memcpy)(&header,archive,sizeof(header),WALTZ_GPU(MemcpyDeviceToHost)));
        if (plane)
            require(config.ndims == 2 && header.levels_z == 0 && header.reorder_bz == 1,
                    "native plane acquired a Z level or a multi-plane reorder band");
        require(WALTZ::WaltzBlobHeader::valid_flags(header.flags) &&
                header.element_bytes()==sizeof(T),"wrong Waltz header");
        if (header.pwe_encoding() == WALTZ::PweEncoding::Packed) {
            ++compact_cases;
            require(align8(header.pwe_bytes)<align8(size_t(header.n_pwe)*sizeof(T))+align8(size_t(header.n_pwe)*4),
                    "packed representation expanded");
            double step;
            ck(WALTZ_GPU(Memcpy)(&step,archive+align8(sizeof(header)+header.mag_comp_bytes),8,WALTZ_GPU(MemcpyDeviceToHost)));
            require(step==1.875*bound,"wrong stored repair step");
        } else {
            ++native_cases;
            require(header.pwe_bytes==size_t(header.n_pwe)*sizeof(T),"wrong native residual length");
        }
        if (!header.n_pwe) ++zero_cases;
        WALTZ::d_decompress<T>(config,archive,decoded,nullptr,stream);
        ck(WALTZ_GPU(Memcpy)(output.data(),decoded,n*sizeof(T),WALTZ_GPU(MemcpyDeviceToHost)));
        for (size_t i=0; i<n; ++i) {
            long double error=fabsl(static_cast<long double>(output[i])-input[i]);
            require(std::isfinite(output[i]) && error<=static_cast<long double>(bound),"strict pointwise failure");
        }
        std::vector<char> saved(bytes);
        ck(WALTZ_GPU(Memcpy)(saved.data(),archive,bytes,WALTZ_GPU(MemcpyDeviceToHost)));
        bool truncated = false;
        try { WALTZ::validate_archive<T>(saved.data(), bytes - 1, dims.x, dims.y, dims.z); }
        catch (const std::runtime_error&) { truncated = true; }
        require(truncated,"truncated archive accepted");
        size_t section_offset=align8(sizeof(header));
        const size_t lengths[]={size_t(header.mag_comp_bytes),header.pwe_encoding()==WALTZ::PweEncoding::Native?size_t(header.n_pwe)*4U:0U,
            size_t(header.pwe_bytes),size_t(header.n_qo)*4U,size_t(header.n_qo)*4U};
        for(size_t length:lengths) {
            const size_t end=section_offset+length;
            for(size_t k=end;k<align8(end);++k)require(saved[k]==0,"uninitialized section padding");
            section_offset=align8(end);
        }
        require(section_offset==bytes,"archive section size mismatch");
        ck(WALTZ_GPU(MemsetAsync)(archive,0,capacity,stream));
        ck(WALTZ_GPU(MemsetAsync)(decoded,0xff,n*sizeof(T),stream));
        ck(WALTZ_GPU(MemcpyAsync)(archive,saved.data(),bytes,WALTZ_GPU(MemcpyHostToDevice),stream));
        WALTZ::d_decompress_checked<T>(config,archive,bytes,decoded,nullptr,stream);
        ck(WALTZ_GPU(Memcpy)(again.data(),decoded,n*sizeof(T),WALTZ_GPU(MemcpyDeviceToHost)));
        require(std::memcmp(again.data(),output.data(),n*sizeof(T))==0,"archive round-trip mismatch");
        auto invalid=header;
        invalid.flags = 0xd8U | (header.flags & 7U); // Previous transform format.
        ck(WALTZ_GPU(MemcpyAsync)(archive,&invalid,sizeof(invalid),WALTZ_GPU(MemcpyHostToDevice),stream));
        bool rejected=false;
        try { WALTZ::d_decompress<T>(config,archive,decoded,nullptr,stream); }
        catch(const std::runtime_error&) { rejected=true; }
        require(rejected,"invalid archive flags accepted");
        std::cout<<"PASS type="<<sizeof(T)<<" shape="<<dims.x<<"x"<<dims.y<<"x"<<dims.z
                 <<" constant="<<constant<<" offset="<<offset<<" pwe="<<header.n_pwe<<"\n";
    }
    if (constant) {
        const T nan=std::numeric_limits<T>::quiet_NaN();
        ck(WALTZ_GPU(MemcpyAsync)(source,&nan,sizeof(nan),WALTZ_GPU(MemcpyHostToDevice),stream));
        bool rejected=false;
        try { WALTZ::d_compress<T>(config,source,archive,nullptr,stream); }
        catch(const std::runtime_error&) { rejected=true; }
        require(rejected,"default encoder accepted a nonfinite input");
        rejected=false;
        try { WALTZ::d_compress<T>(config,source,reinterpret_cast<char*>(source),nullptr,stream); }
        catch(const std::invalid_argument&) { rejected=true; }
        require(rejected,"default encoder accepted overlapping buffers");
    }
    ck(WALTZ_GPU(Free)(source));ck(WALTZ_GPU(Free)(decoded));ck(WALTZ_GPU(Free)(archive));ck(WALTZ_GPU(StreamDestroy)(stream));
}

int main() try {
    ck(WALTZ_GPU(SetDevice)(0));WALTZ::Waltz_report_enabled=false;
    for (dim3 dims : {dim3(65,67,33),dim3(64,64,64)}) {
        roundtrip<float>(dims,false,100.0);roundtrip<double>(dims,false,100.0);
        roundtrip<float>(dims,true,0.0);roundtrip<double>(dims,true,0.0);
    }
    roundtrip<float>(dim3(65,67,33),false,1e5);
    roundtrip<double>(dim3(65,67,33),false,1e12);
    roundtrip<float>(dim3(72,70,25),false,100.0);
    roundtrip<double>(dim3(72,70,25),false,100.0);
    roundtrip<float>(dim3(63,65,1),false,0.0,true);
    roundtrip<double>(dim3(129,97,1),false,0.0,true);
    require(compact_cases && native_cases && zero_cases,"missing compact/native/zero coverage");
    std::cout<<"PASS compact="<<compact_cases<<" native="<<native_cases<<" zero="<<zero_cases<<"\n";
} catch (const std::exception& error) {
    std::cerr<<error.what()<<"\n";return 1;
}
