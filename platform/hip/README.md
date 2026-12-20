# Waltz on Hygon DCU

The HIP backend supports 2D and 3D fields in FP32 and FP64. It shares
the [sparse bitplane format](../../docs/bitplanes.md), CLI parser and
CPU implementation with the CUDA build. The native wave64 path separates
depth and plane lifting when the grid and alignment permit. Compression
writes the group payload directly into the final archive. The standard
32-byte constant record is unchanged.

HIP-specific lifting and wave primitives live in `include/`. The HIP codec
and tests are in `src/` and `tests/`. The [shared GPU kernels](../../common/gpu/),
[CLI](../../examples/) and [CPU codec](../cpu/) are built from this same
checkout. The [top-level build](../../README.md#hip-and-cpu) also enables
CPU interoperability tests when both backends and tests are enabled.

In Plane mode, the tuned Z transform assigns one column to each thread
when there are at least two Z levels and the column count exceeds the
device's compute unit count times its maximum resident threads per unit.
Otherwise it keeps the Z-tiled schedule. The forward transform passes low
samples directly to the next level. The inverse combines pairs of levels
and uses the original single-level kernel for an odd final level. Neither
schedule changes the coefficient layout or endpoint rounding.

## Standalone build with DTK 26.04

Run these commands from the Waltz repository root. The temporary directory must allow execution.

```bash
source /opt/dtk/env.sh
work=$(mktemp -d /dev/shm/waltz_dcu_build_XXXXXXXX)
mkdir "$work/tmp" "$work/cache"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
cmake -S platform/hip -B "$work/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/dtk/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/dtk \
  -DCMAKE_PREFIX_PATH=/opt/dtk -DCMAKE_HIP_ARCHITECTURES=gfx936 \
  -DCMAKE_HIP_FLAGS="--gcc-install-dir=$(dirname "$(g++ -print-libgcc-file-name)")" \
  -DCMAKE_INSTALL_PREFIX="$PWD/install" -DWALTZ_DCU_TUNED=ON
cmake --build "$work/build" -j12
HIP_VISIBLE_DEVICES=0 ctest --test-dir "$work/build" --output-on-failure
cmake --install "$work/build"
rm -r "$work"
```

Use `WALTZ_DCU_TUNED=OFF` for the baseline wavefront schedule.
`WALTZ_BUILD_TESTS` enables HIP tests and `WALTZ_CPU_BUILD_TESTS` enables CPU tests.
Use `-DWALTZ_BUILD_CPU=OFF` to build HIP without CPU interchange tests.

Some DTK Clang builds warn about missing returns in ordinary `void` functions.
CMake probes for this diagnostic. Only on affected compilers, HIP targets
disable `-Wreturn-type`, which also covers non-void return warnings.

## C++ API

Include `<waltz.hpp>` and link `waltz_hip` (in-tree target `Waltz::hip`).
Use the [shared configuration](../../README.md#library-api) with HIP device
buffers and an optional HIP stream. Allocate at least
`WALTZ::hip::compressed_buffer_capacity(cfg)` bytes for the archive.

```cpp
const auto used = WALTZ::hip::compress(cfg, d_input, d_archive, stream);
WALTZ::hip::decompress(cfg, d_archive, used, d_output, stream);
```

The decoder validates the archive using its actual compressed length.
The installed API does not depend on private headers in `common/gpu/` or
`platform/hip/include/`.

## Native CLI

The X dimension varies fastest. Supply dimensions and precision when decoding.

```bash
source /opt/dtk/env.sh
export HIP_VISIBLE_DEVICES=0
install/bin/waltz -f -i plane.f32 -z plane.wz -2 3600 1800 -M REL 1e-3
install/bin/waltz -f -z plane.wz -o plane.dec.f32 -2 3600 1800
install/bin/waltz_cpu_cli d f32 -2 3600 1800 1 plane.wz plane.cpu.f32 avx2
cmp plane.dec.f32 plane.cpu.f32
```

For 3D use the GPU CLI's -3 NX NY NZ or the CPU CLI's NX NY NZ. The CPU CLI accepts an absolute bound or `REL:1e-3`. The decoder reads the quantizer scale from the archive.
