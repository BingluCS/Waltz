#include "lossless/wzp.hpp"
#include "wzp_cpu.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
template<class T> struct Device {
    T* data = nullptr;
    explicit Device(size_t n) { check(hipMalloc(&data, n*sizeof(T))); }
    ~Device() { if (data) (void)hipFree(data); }
    Device(const Device&) = delete;
    void load(const std::vector<T>& v) {
        check(hipMemcpy(data, v.data(), v.size()*sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> read(size_t n) const {
        std::vector<T> v(n);
        check(hipMemcpy(v.data(), data, n*sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
};

void run(unsigned n, unsigned pattern) {
    using namespace WALTZ::lossless;
    std::vector<uint16_t> mag(n), codes(n), escapes(n);
    std::vector<uint32_t> signs((n+31)/32);
    uint32_t state=19;
    for (unsigned i=0; i<n; ++i) {
        state=1664525u*state+1013904223u;
        unsigned value=0;
        if (pattern==1 && i%113==0) value=1u+(i%17);
        if (pattern==2) value=(state>>8)&65535u;
        if (pattern==3 && (i/8192)%18==16) value=1+(i%192);
        if (pattern==4 && (i%29)<16) {
            constexpr unsigned edge[]={1,32766,32767,32768,65534,65535};
            value=edge[i%6];
        }
        mag[i]=uint16_t(value);
        const unsigned neg=value ? state>>31 : 0;
        signs[i>>5]|=neg<<(i&31);
        codes[i]=uint16_t(std::min(value,32767u)|(neg<<15));
        if (value>=32767) escapes[i]=uint16_t(value);
    }
    std::vector<uint8_t> expected(waltz_cpu_detail::wzp_max_bytes(n));
    const size_t size=waltz_cpu_detail::wzp_encode(mag.data(),signs.data(),n,expected.data(),expected.size(),false);
    expected.resize(size);
    Device<uint16_t> in(n),decoded(n);
    Device<uint32_t> bits((n+31)/32), result(1);
    in.load(mag);
    bits.load(signs);
    auto compare=[&] {
        const size_t actual=wzp_encoded_size(result.read(1)[0]);
        if(actual!=size) throw std::runtime_error("archive length");
        std::vector<uint8_t> wire(size);
        check(hipMemcpy(wire.data(),wzp_encoded_buf(),size,hipMemcpyDeviceToHost));
        if(wire!=expected) throw std::runtime_error("archive bytes");
    };
    wzp_encode_archive(in.data,bits.data,n,0,result.data);
    compare();
#if WALTZ_TEST_PACKED
    Device<uint32_t> escape_words((n+1)/2);
    check(hipMemcpy(escape_words.data,escapes.data(),n*sizeof(uint16_t),hipMemcpyHostToDevice));
    in.load(codes);
    wzp_encode_packed_archive(in.data,escape_words.data,n,0,result.data);
    compare();
#endif
    Device<uint8_t> archive(size);
    archive.load(expected);
    check(hipMemset(bits.data,0xcd,signs.size()*sizeof(uint32_t)));
    wzp_decode_with_sign(archive.data,n,decoded.data,bits.data,nullptr);
    if(decoded.read(n)!=mag || bits.read(signs.size())!=signs) throw std::runtime_error("decoded magnitudes or signs");
}
}

int main() {
    unsigned n=0, pattern=0;
    try {
        for (unsigned size : {1u,31u,32u,8191u,8192u,8193u,16u*8192+31u,19u*8192+7u}) {
            n=size;
            for (pattern=0;pattern<5;++pattern) run(n,pattern);
        }
        std::puts("40/40 scalar-wire and device-decode fixtures passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"n=%u pattern=%u: %s\n",n,pattern,e.what());
        return 1;
    }
}
