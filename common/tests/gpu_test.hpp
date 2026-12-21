#pragma once
#include "gpu_compat.cuh"
#include <vector>

namespace waltz_test {
using WALTZ::gpu::check;

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { check(WALTZ_GPU(Malloc)(&p, n * sizeof(T))); }
    ~Device() { (void)WALTZ_GPU(Free)(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    void load(const std::vector<T>& v, size_t offset = 0) {
        check(WALTZ_GPU(Memcpy)(p + offset, v.data(), v.size() * sizeof(T), WALTZ_GPU(MemcpyHostToDevice)));
    }
    void read(std::vector<T>& v, size_t offset = 0) const {
        check(WALTZ_GPU(Memcpy)(v.data(), p + offset, v.size() * sizeof(T), WALTZ_GPU(MemcpyDeviceToHost)));
    }
};
} // namespace waltz_test
