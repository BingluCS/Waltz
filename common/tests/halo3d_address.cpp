#include "gpu_test.hpp"
#include <cstdio>
#include <cstring>
#include <type_traits>

using WALTZ::gpu::check;
using waltz_test::Device;

namespace waltz_test {
void check_halo_addresses();
template <class T, bool SingleFold>
void launch_halo(dim3 dims, const T* input, T* output);
} // namespace waltz_test

template<class T> void compare(dim3 d) {
    const size_t n = size_t(d.x) * d.y * d.z, bytes = n * sizeof(T);
    std::vector<T> src(n), a(n), b(n);
    for (size_t i = 0; i < n; ++i) src[i] = T(int((i * 137) % 1237) - 618) / T(32);
    Device<T> input(n), x(n), y(n);
    input.load(src);
    check(WALTZ_GPU(Memset)(x.p, 0x55, bytes));
    check(WALTZ_GPU(Memset)(y.p, 0xaa, bytes));
    waltz_test::launch_halo<T, false>(d, input.p, x.p);
    waltz_test::launch_halo<T, true>(d, input.p, y.p);
    x.read(a);
    y.read(b);
    if (std::memcmp(a.data(), b.data(), bytes)) throw std::runtime_error("inverse bitwise mismatch");
}

int main() try {
    waltz_test::check_halo_addresses();
    for (dim3 d : {dim3(64,64,64), dim3(65,67,69), dim3(112,64,64), dim3(127,129,65), dim3(257,128,99)}) {
        compare<float>(d);
        compare<double>(d);
    }
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
