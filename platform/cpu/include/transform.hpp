#ifndef WALTZ_CPU_TRANSFORM_HPP
#define WALTZ_CPU_TRANSFORM_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace waltz_cpu {

struct Shape {
    std::uint32_t nx, ny, nz;
};

// Number of T elements required by either transform. The scratch range must
// not overlap data. No transform allocates memory.
// Includes line-local lifting state for very thin geometries; this is
// not necessarily equal to the number of input elements.
inline std::size_t workspace_elements(Shape shape) {
    if (!shape.nx || !shape.ny || !shape.nz)
        throw std::invalid_argument("Waltz CPU: dimensions must be positive");
    const std::size_t maximum = std::numeric_limits<std::size_t>::max();
    if (std::size_t(shape.nx) > maximum / shape.ny || std::size_t(shape.nx) * shape.ny > maximum / shape.nz)
        throw std::overflow_error("Waltz CPU: transform shape overflow");
    const std::size_t volume = std::size_t(shape.nx) * shape.ny * shape.nz;
    const std::size_t longest = std::max({shape.nx, shape.ny, shape.nz});
    if (longest > maximum / 32) throw std::overflow_error("Waltz CPU: line scratch overflow");
    return std::max(volume, longest * 32);
}

// In-place split-band/octant layout, x fastest. Both directions use all-level lifting.
// Compile transform.cpp with -ffp-contract=off -fno-fast-math. The caller must
// use round-to-nearest and preserve subnormals for GPU bitwise compatibility.
// Inverse endpoint expressions preserve the GPU arithmetic profile.
template<class T, bool Inverse, bool Vector = false>
void transform(T* data, T* scratch, Shape shape, unsigned levels_xy, unsigned levels_z,
               bool dyadic);

} // namespace waltz_cpu

#endif
