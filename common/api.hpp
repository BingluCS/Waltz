#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <new>

namespace WALTZ {

// Reuse the allocation across calls. Scratch contents need not survive growth.
struct AlignedBuffer {
    void* data = nullptr;
    size_t capacity = 0;

    AlignedBuffer() = default;
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    ~AlignedBuffer() { std::free(data); }

    template<class T> T* get(size_t count) {
        if (count > capacity / sizeof(T)) {
            if (count > (SIZE_MAX - 63) / sizeof(T)) throw std::bad_alloc();
            const size_t bytes = (count * sizeof(T) + 63) & ~size_t(63);
            void* p = std::aligned_alloc(64, bytes);
            if (!p) throw std::bad_alloc();
            std::free(data);
            data = p;
            capacity = bytes;
        }
        return static_cast<T*>(data);
    }
};

} // namespace WALTZ

// Each backend compiles this boundary in its own codec translation unit.
// Keep diagnostics local to the library and the calling thread.
namespace {
thread_local char last_error[256];

inline size_t save_error(const char* message) noexcept {
    std::snprintf(last_error, sizeof(last_error), "%s", message);
    return 0;
}

// Keep C++ exceptions inside the library. Only value_range returns -1 on error.
template<class F, class Result = size_t>
Result api_call(F call, Result failure = 0) noexcept {
    last_error[0] = 0;
    try {
        return call();
    } catch (const std::exception& e) {
        save_error(e.what());
    } catch (...) {
        save_error("Unknown Waltz error");
    }
    return failure;
}

} // namespace
