#include "fused_line.hpp"
#include "codec.hpp"
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using waltz_test::Device;

void run(unsigned n, unsigned pattern) {
    using namespace WALTZ::lossless;
    std::vector<uint16_t> mag(n);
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
    }
    std::vector<uint8_t> expected(waltz_cpu_detail::wzp_max_bytes(n));
    uint8_t* work = new uint8_t[waltz_cpu_detail::wzp_work_bytes(n)];
    const size_t size = waltz_cpu_detail::wzp_encode(mag.data(), signs.data(), n, expected.data(), expected.size(), work);
    delete[] work;
    expected.resize(size);
    Device<uint16_t> in(n);
    Device<uint32_t> bits(signs.size());
    Device<uint8_t> out(wzp_maxsize(n)), archive(size);
    in.load(mag);
    bits.load(signs);
    Device<uint8_t> scratch(wzp_work_bytes(n));
    Device<uint32_t> bytes(1);
    wzp_encode(in.p, bits.p, n, out.p, scratch.p, bytes.p, nullptr);
    uint32_t written;
    waltz_test::check(WALTZ_GPU(Memcpy)(&written, bytes.p, sizeof(written), WALTZ_GPU(MemcpyDeviceToHost)));
    if (written != size)
        throw std::runtime_error("archive length");
    std::vector<uint8_t> wire(size);
    out.read(wire);
    if (wire != expected) throw std::runtime_error("archive bytes");
    archive.load(expected);
    if (!waltz_test::FusedLine(n).verify(archive.p, written, mag, signs))
        throw std::runtime_error("decoded magnitudes or signs");
}
}

int main() {
    unsigned n=0, pattern=0;
    try {
        for (unsigned size : {1u,31u,32u,8191u,8192u,8193u,16u*8192+31u,19u*8192+7u}) {
            n=size;
            for (pattern=0;pattern<5;++pattern) run(n,pattern);
        }
        std::puts("40/40 CPU and GPU WZP interoperability cases passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"n=%u pattern=%u: %s\n",n,pattern,e.what());
        return 1;
    }
}
