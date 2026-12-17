#include <cuda_runtime.h>
#include "waltz.hpp"
#include "utils/Blob.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static void require(bool b,const char* s){if(!b)throw std::runtime_error(s);}
template<class T> static void check_case(dim3 dims) {
    const size_t n=size_t(dims.x)*dims.y*dims.z,bytes=n*sizeof(T);
    std::vector<T> input(n),out(n),first(n);
    double lo=INFINITY,hi=-INFINITY;
    for(size_t j=0;j<n;++j){input[j]=T(100+3*std::sin(j*.071)+.7*std::cos(j*.019)+(j%113==0?10:0));lo=std::min(lo,double(input[j]));hi=std::max(hi,double(input[j]));}
    const double eps=(hi-lo)*1e-3;
    WALTZ::Config cfg(dims.x,dims.y,dims.z);cfg.errorBoundMode=WALTZ::EB_ABS;cfg.absErrorBound=eps;
    cudaStream_t stream;ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    T *src=nullptr,*dst=nullptr;char* archive=nullptr;
    ck(cudaMalloc(&src,bytes));ck(cudaMalloc(&dst,bytes));ck(cudaMalloc(&archive,WALTZ::compressed_buffer_capacity<T>(n)));
    ck(cudaMemcpyAsync(src,input.data(),bytes,cudaMemcpyHostToDevice,stream));
    for(int repeat=0;repeat<2;++repeat) {
        const size_t packed=WALTZ::d_compress<T>(cfg,src,archive,nullptr,stream);
        WALTZ::WaltzBlobHeader h{};ck(cudaMemcpyAsync(&h,archive,sizeof(h),cudaMemcpyDeviceToHost,stream));ck(cudaStreamSynchronize(stream));
        require(WALTZ::WaltzBlobHeader::valid_flags(h.flags),"wrong archived synthesis");
        // Poison the destination and decode from an independent copy.
        std::vector<char> saved(packed);ck(cudaMemcpyAsync(saved.data(),archive,packed,cudaMemcpyDeviceToHost,stream));ck(cudaStreamSynchronize(stream));
        char* fresh=nullptr;ck(cudaMalloc(&fresh,packed));ck(cudaMemcpyAsync(fresh,saved.data(),packed,cudaMemcpyHostToDevice,stream));
        ck(cudaMemsetAsync(dst,0xff,bytes,stream));
        WALTZ::d_decompress<T>(cfg,fresh,dst,nullptr,stream);
        ck(cudaMemcpyAsync(out.data(),dst,bytes,cudaMemcpyDeviceToHost,stream));ck(cudaStreamSynchronize(stream));
        for(size_t j=0;j<n;++j) require(std::isfinite(out[j]) && fabsl(static_cast<long double>(out[j])-input[j])<=static_cast<long double>(eps),"strict pointwise failure");
        if(repeat)require(std::memcmp(first.data(),out.data(),bytes)==0,"repeated compression changed reconstruction");else first=out;
        for (uint8_t bad_flags : {uint8_t(0),uint8_t(0x20),uint8_t(0x57),uint8_t(0xc8),uint8_t(0xd0),uint8_t(0xf8),uint8_t(255)}) {
            auto invalid=h;invalid.flags=bad_flags;
            ck(cudaMemcpyAsync(fresh,&invalid,sizeof(invalid),cudaMemcpyHostToDevice,stream));
            bool rejected=false;try{WALTZ::d_decompress<T>(cfg,fresh,dst,nullptr,stream);}catch(const std::runtime_error&){rejected=true;}
            require(rejected,"invalid archive flags accepted");
        }
        ck(cudaFree(fresh));
    }
    ck(cudaFree(src));ck(cudaFree(dst));ck(cudaFree(archive));ck(cudaStreamDestroy(stream));
    std::cout<<"PASS halo type="<<sizeof(T)<<" shape="<<dims.x<<"x"<<dims.y<<"x"<<dims.z<<"\n";
}
int main() try {
    ck(cudaSetDevice(0));WALTZ::Waltz_report_enabled=false;
    for (auto d : {dim3(65,65,65),dim3(65,67,33),dim3(64,64,64)}) {
        check_case<float>(d); check_case<double>(d);
    }
    check_case<float>(dim3(257,257,257));
    check_case<float>(dim3(128,128,128));
    check_case<double>(dim3(128,128,128));
    check_case<double>(dim3(256,256,256));
    // Full Morton bricks with non-power-of-two BZ must not use bit-shift
    // addressing. 192^3/48^3 choose BZ=6; plane 32x32x3 chooses BZ=3.
    for(dim3 d:{dim3(192,192,192),dim3(48,48,48),dim3(32,32,3),dim3(32,32,12),dim3(17,19,8193)}) {
        check_case<float>(d);check_case<double>(d);
    }
    for(dim3 d:{dim3(9,9,9),dim3(7,7,7),dim3(2,2,32),dim3(32,32,2),dim3(17,19,129)}) {
        check_case<float>(d);check_case<double>(d);
    }
    for(dim3 d:{dim3(32,32,98),dim3(32,32,100)}) {
        check_case<float>(d);check_case<double>(d);
    }
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
