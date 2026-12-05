#include "packed_pwe.cuh"
#include "../cpu/src/packed_pwe.hpp"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>
namespace pw=WALTZ::packed_pwe;

static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Device {
    T* p{};
    explicit Device(size_t n){check(cudaMalloc(&p,n*sizeof(T)));}
    ~Device(){cudaFree(p);}
};
template<class T> void test(unsigned n,unsigned pattern) {
    const unsigned ng=pw::groups(n), volume=n*9+1;
    const double step=1.875;
    std::vector<unsigned> ix(n);std::vector<T> residual(n),ref(volume,T(10)),restored(volume);
    for(unsigned i=0;i<n;++i) {
        ix[i]=i*9+i%5;
        T v=T((i%7+1)*step*(i%2?-1:1));
        if(pattern==0 || (pattern==1 && i%11==0))v=T(v+T(.0071*(1+i%13)));
        residual[i]=v;ref[ix[i]]-=v;
    }
    const size_t length=waltz_cpu_detail::pack_repairs(ix.data(),residual.data(),n,step,nullptr);
    std::vector<uint8_t> expected(length),wire(length);
    waltz_cpu_detail::pack_repairs(ix.data(),residual.data(),n,step,expected.data());
    Device<unsigned> keys(n),sizes(ng),offsets(ng+1);
    Device<T> values(n),out(volume);Device<uint8_t> slots(ng*pw::slot_bytes<T>),archive(length);
    check(cudaMemcpy(keys.p,ix.data(),4*n,cudaMemcpyHostToDevice));
    check(cudaMemcpy(values.p,residual.data(),sizeof(T)*n,cudaMemcpyHostToDevice));
    pw::encode_groups<T><<<ng,128>>>(keys.p,values.p,n,step,slots.p,sizes.p);
    pw::directory<<<1,256>>>(sizes.p,offsets.p,ng);
    unsigned bytes;check(cudaMemcpy(&bytes,offsets.p+ng,4,cudaMemcpyDeviceToHost));
    if(bytes!=length)throw std::runtime_error("CPU/GPU PWE size mismatch");
    pw::assemble<T><<<ng,128>>>(slots.p,offsets.p,step,archive.p);
    check(cudaMemcpy(wire.data(),archive.p,length,cudaMemcpyDeviceToHost));
    if(wire!=expected)throw std::runtime_error("CPU/GPU PWE wire mismatch");
    std::fill(restored.begin(),restored.end(),T(10));
    check(cudaMemcpy(out.p,restored.data(),volume*sizeof(T),cudaMemcpyHostToDevice));
    pw::apply<T><<<ng,128>>>(out.p,archive.p,n,bytes,volume);
    check(cudaMemcpy(restored.data(),out.p,volume*sizeof(T),cudaMemcpyDeviceToHost));
    if(std::memcmp(ref.data(),restored.data(),volume*sizeof(T)))throw std::runtime_error("nonidentical PWE reconstruction");
}
int main()try {
    unsigned cases=0;
    for(unsigned n:{1,3,7,31,32,33,127,128,129,255,256,257,1025,131073})
        for(unsigned p=0;p<3;++p){test<float>(n,p);test<double>(n,p);cases+=2;}
    std::printf("PASS %u parallel PWE CPU/GPU wire and reconstruction checks\n",cases);
} catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
