#pragma once
namespace WALTZ::sparse {
using U = unsigned;
struct Map {
    U *live;
    U nx, ny, bx, by, bz;
    // For a clipped brick the linear origin includes the last slab/row
    // extents. A 256-symbol subchunk can straddle multiple such bricks.
    __device__ __forceinline__ U brick(U p, U nz) const {
        U plane = nx * ny, zb = (p / plane) / bz, dz = min(bz, nz - zb * bz);
        p -= zb * bz * plane;
        U yb = (p / (nx * dz)) / 16, dy = min(16u, ny - yb * 16);
        p -= yb * 16 * nx * dz;
        return (zb * by + yb) * bx + p / (16 * dy * dz);
    }
    __device__ __forceinline__ void unpack(U p, U end, U nz) const {
        if (((nx | ny) & 15u) == 0 && nz % bz == 0) {
            U i = (p >> 8) / bz;
            atomicOr(live + i, 1u);
            return;
        }
        U a = brick(p, nz), b = brick(end, nz);
        for (U i = a; i <= b; i++) atomicOr(live + i, 1u);
    }
};
inline thread_local Map input{};
struct ScopedMap {
    explicit ScopedMap(Map map) { input = map; }
    ~ScopedMap() { input = {}; }
};
}
