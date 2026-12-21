#ifndef WALTZ_CPU_TRANSFORM_HPP
#define WALTZ_CPU_TRANSFORM_HPP

#include <cstddef>
#include <cstdint>

namespace waltz_cpu {

struct Shape {
    std::uint32_t nx, ny, nz;
};

// Number of T elements required by either transform. The scratch range must
// not overlap data. No transform allocates memory.
// Includes line-local lifting state for very thin geometries; this is
// not necessarily equal to the number of input elements.
std::size_t workspace_elements(Shape shape);
bool transform_has_avx2() noexcept;

// In-place split-band/octant layout, x fastest. Both directions use all-level lifting.
// avx2=true requests runtime-checked AVX2/FMA; unavailable CPUs use scalar.
// Compile transform.cpp with -ffp-contract=off -fno-fast-math. The caller must
// use round-to-nearest and preserve subnormals for GPU bitwise compatibility.
// Inverse endpoint expressions preserve the GPU arithmetic profile.
template<class T, bool Inverse>
void transform(T* data, T* scratch, Shape shape, unsigned levels_xy, unsigned levels_z,
               bool dyadic, bool avx2 = false);

} // namespace waltz_cpu

#endif
