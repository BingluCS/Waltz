#include "gpu_test.hpp"
#include "transform.cuh"
#include <cstdio>
#include <cstring>
#include <type_traits>

using WALTZ::gpu::check;
using waltz_test::Device;

template<class T> struct Store {
    T* p;
    __device__ void operator()(T v, size_t i) const { p[i] = v; }
};

template<class T, bool SingleFold>
void launch(dim3 d, const T* src, T* out) {
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    constexpr unsigned shared = Z * 16 * 64 * sizeof(T);
#if WALTZ_HIP
    constexpr int threads = WALTZ_DCU_TUNED ? 512 : 256;
#else
    constexpr int threads = 256;
    check(cudaFuncSetAttribute(halo3d::inverse<Z,T,Store<T>,SingleFold>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
#endif
    const dim3 grid((d.x + 55) / 56, (d.y + 7) / 8, (d.z + Z - 1) / Z);
    halo3d::inverse<Z,T,Store<T>,SingleFold><<<grid, threads, shared>>>(src, d.x, d.y, d.z, Store<T>{out});
    check(WALTZ_GPU(GetLastError)());
}

template<class T> void compare(dim3 d) {
    const size_t n = size_t(d.x) * d.y * d.z, bytes = n * sizeof(T);
    std::vector<T> src(n), a(n), b(n);
    for (size_t i = 0; i < n; ++i) src[i] = T(int((i * 137) % 1237) - 618) / T(32);
    Device<T> input(n), x(n), y(n);
    input.load(src);
    check(WALTZ_GPU(Memset)(x.p, 0x55, bytes));
    check(WALTZ_GPU(Memset)(y.p, 0xaa, bytes));
    launch<T,false>(d, input.p, x.p);
    launch<T,true>(d, input.p, y.p);
    x.read(a);
    y.read(b);
    if (std::memcmp(a.data(), b.data(), bytes)) throw std::runtime_error("inverse bitwise mismatch");
}

int main() try {
    // Single reflection is valid only for axes of at least 64 samples.
    for (int n = 64; n <= 4096; ++n)
        for (int p = -4; p < n + 59; ++p)
            if (halo3d::coeff(p,n) != halo3d::inverse_coeff<true>(p,n))
                throw std::runtime_error("address mismatch");
    for (dim3 d : {dim3(64,64,64), dim3(65,67,69), dim3(112,64,64), dim3(127,129,65), dim3(257,128,99)}) {
        compare<float>(d);
        compare<double>(d);
    }
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
