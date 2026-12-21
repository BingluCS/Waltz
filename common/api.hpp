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

// Translate the current exception for C callers.
size_t save_error() noexcept {
    try {
        throw;
    } catch (const std::exception& e) {
        return save_error(e.what());
    } catch (...) {
        return save_error("Unknown Waltz error");
    }
}

} // namespace
