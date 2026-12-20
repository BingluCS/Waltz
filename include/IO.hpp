//
// Created by Bing LU on 25/5/26.
//

#pragma once

#include <cstddef>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace WALTZ {

namespace detail {
template <class T> std::streamsize file_bytes(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T) ||
        count > std::numeric_limits<std::streamsize>::max() / sizeof(T))
        throw std::overflow_error("File size exceeds stream capacity");
    return static_cast<std::streamsize>(count * sizeof(T));
}
} // namespace detail

// Counts are in elements. The caller owns the returned array (delete[]).
template <typename T> T* readfile(const char* path, std::size_t count) {
    const auto bytes = detail::file_bytes<T>(count);
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::invalid_argument(std::string("Cannot open input: ") + path);
    if (static_cast<std::streamoff>(file.tellg()) != bytes)
        throw std::invalid_argument("File size is not equal to the input setting");
    std::unique_ptr<T[]> data(new T[count]);
    if (!file.seekg(0) || !file.read(reinterpret_cast<char*>(data.get()), bytes))
        throw std::runtime_error(std::string("Cannot read input: ") + path);
    return data.release();
}

template <typename T>
void writefile(const char* path, const T* data, std::size_t count) {
    const auto bytes = detail::file_bytes<T>(count);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(data), bytes);
    file.close();
    if (!file)
        throw std::runtime_error(std::string("Cannot write output: ") + path);
}

} // namespace WALTZ
