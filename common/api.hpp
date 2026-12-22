#pragma once

#include "waltz.h"
#include <cstdio>
#include <exception>

// Each backend compiles this boundary in its own codec translation unit.
// Keep diagnostics local to the library and the calling thread.
namespace {
thread_local char last_error[256];

size_t save_error(const char* message) noexcept {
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
