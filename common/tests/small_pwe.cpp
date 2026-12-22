#include "packed_pwe.cuh"
#include "packed_pwe.hpp"
#include "gpu_test.hpp"
#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>
namespace pw=WALTZ::packed_pwe;

using waltz_test::Device;
using WALTZ::gpu::check;

template<class T> void test(unsigned n,unsigned pattern) {
    const unsigned ng=pw::groups(n), volume=n*9+1;
    std::vector<unsigned> ix(n);std::vector<T> residual(n),ref(volume,T(10)),restored(volume);
    for(unsigned i=0;i<n;++i) {
        // Include contiguous indices (zero gap width) and byte-stream joins
        // at different offsets within a 32-bit word.
        ix[i] = pattern == 2 ? i : i * 9 + i % 5;
        T v = T(1);
        if (pattern == 0) v = T(.0071 * (1 + i % 13));
        if (pattern == 1) v = i % 2 ? std::numeric_limits<T>::max() : std::numeric_limits<T>::denorm_min();
        if (i % 2) v = -v;
        residual[i] = v;
        ref[ix[i]] -= v;
    }
    std::vector<uint8_t> expected(ng * (4 + pw::slot_bytes<T>));
    const size_t length = waltz_cpu_detail::pack_repairs(ix.data(), residual.data(), n,
                                                         expected.data(), expected.size());
    if (!length) throw std::runtime_error("PWE section too large");
    expected.resize(length);
    std::vector<uint8_t> wire(length);
    if (waltz_cpu_detail::pack_repairs(ix.data(), residual.data(), n, wire.data(), length - 1))
        throw std::runtime_error("PWE pack accepted insufficient space");
    std::vector<unsigned> indices(n);
    std::vector<T> errors(n);
    WALTZ::unpack_repairs(expected.data(), length, n, volume, indices.data(), errors.data());
    if (indices != ix || std::memcmp(errors.data(), residual.data(), n * sizeof(T)))
        throw std::runtime_error("PWE index or residual bits changed");
    Device<unsigned> keys(n),sizes(ng),offsets(ng+1);
    Device<T> values(n),out(volume);Device<uint8_t> slots(ng*pw::slot_bytes<T>),archive(length);
    keys.load(ix);
    values.load(residual);
    pw::encode_groups<T><<<ng,128>>>(keys.p,values.p,n,slots.p,sizes.p);
    pw::directory<<<1,256>>>(sizes.p,offsets.p,ng);
    unsigned bytes;check(WALTZ_GPU(Memcpy)(&bytes,offsets.p+ng,4,WALTZ_GPU(MemcpyDeviceToHost)));
    if(bytes!=length)throw std::runtime_error("CPU/GPU PWE size mismatch");
    pw::assemble<T><<<ng,128>>>(slots.p,offsets.p,archive.p);
    archive.read(wire);
    if(wire!=expected)throw std::runtime_error("CPU/GPU PWE wire mismatch");
    std::fill(restored.begin(),restored.end(),T(10));
    out.load(restored);
    pw::apply<T><<<ng,128>>>(out.p,archive.p,n,bytes,volume);
    out.read(restored);
    if(std::memcmp(ref.data(),restored.data(),volume*sizeof(T)))throw std::runtime_error("nonidentical PWE reconstruction");
}
int main()try {
    // Simulate a directory larger than 4 GiB without allocating its payload.
    // Each of the two CTA iterations contributes 2 GiB to the running sum.
    {
        const unsigned groups = 512;
        Device<unsigned> sizes(groups), offsets(groups + 1);
        sizes.load(std::vector<unsigned>(groups, 1u << 23));
        pw::directory<<<1,256>>>(sizes.p, offsets.p, groups);
        std::vector<unsigned> end(1);
        offsets.read(end, groups);
        if (end[0] != 0) throw std::runtime_error("PWE directory size wrapped");
    }
    unsigned cases=0;
    for(unsigned n:{1,2,3,4,5,6,7,8,9,31,32,33,127,128,129,255,256,257,1025,131073})
        for(unsigned p=0;p<3;++p){test<float>(n,p);test<double>(n,p);cases+=2;}
    std::printf("PASS %u parallel PWE CPU/GPU wire and reconstruction checks\n",cases);
} catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
