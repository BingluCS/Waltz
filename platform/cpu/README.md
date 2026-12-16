# Waltz CPU

The CPU C API is [waltz_cpu.h](../../include/waltz_cpu.h). A scalar path is the
reference. CPU builds work independently of the CUDA and HIP toolchains.
The implementation lives in `src/`, tests in `tests/`, and the CLI in
`tools/`. Run from the repository root.

```bash
cmake -S platform/cpu -B build-cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j4
ctest --test-dir build-cpu --output-on-failure
cmake --install build-cpu --prefix "$PWD/install-cpu"
```

The CPU CLI accepts an absolute tolerance or `REL:<fraction>`. For a
finite constant array, REL resolves to zero. The encoder stores a single
exact sample in a 32-byte record that CUDA and HIP can also read.
For the C API pass the resolved tolerance (including zero) as
`absolute_error`. Nonconstant data require a positive tolerance.

```bash
build-cpu/waltz_cpu_cli c f32 -2 3600 1800 REL:1e-3 constant.f32 constant.waltz auto
build-cpu/waltz_cpu_cli d f32 -2 3600 1800 0 constant.waltz restored.f32 auto
```

For a 3D field with an absolute tolerance:

```bash
build-cpu/waltz_cpu_cli c f32 72 70 25 0.001 input.f32 field.waltz auto
build-cpu/waltz_cpu_cli d f32 72 70 25 0.001 field.waltz output.f32 auto
```

## Runtime dispatch

On x86-64, CMake builds the vector kernels in separate objects when the
compiler supports their flags. Keep global compiler flags at the baseline
ISA for the target machine. The `auto` entry point checks CPUID, OSXSAVE
and XCR0 before entering vector code.

- The AVX2 path uses FMA, BMI/BMI2, LZCNT and POPCNT.
- The wide path additionally requires AVX-512F, BW, DQ and VL and OS support
  for saving mask and ZMM registers. It uses paired Morton writes for
  complete rows. Both vector paths use cache-blocked lifting and the same
  AVX2/BMI2 lossless encoder and decoder.
- Other CPUs, including Apple silicon, use scalar code. To build only
  the scalar codec, pass `-DWALTZ_CPU_SIMD=OFF`.

For comparisons, set `WALTZ_LIMIT_ISA=avx2` or `WALTZ_LIMIT_ISA=scalar`
before starting the process. This can only disable faster paths.
The optional `-DWALTZ_CPU_OPENMP=ON` enables parallel work on independent
tiles and groups. Use `OMP_NUM_THREADS` to control the team size.
Transform order, numerical boundaries and archive order are independent
of thread count. See the [format specification](../../include/lossless/README.md).

## GPU interchange

For CUDA interchange, use the normal [WALTZ::d_compress](../../include/waltz.hpp)
API with default settings. Build the interop test against the CUDA library
from this checkout:

```bash
cmake -S platform/cpu -B build-cpu-interop -DCMAKE_BUILD_TYPE=Release \
  -DWALTZ_CPU_BUILD_GPU_INTEROP=ON -DWALTZ_GPU_LIBRARY="$PWD/build/libwaltz.so" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build-cpu-interop -j4
CUDA_VISIBLE_DEVICES=0 build-cpu-interop/waltz_cpu_gpu_interop --full
```

The interop executable compares the entire CPU and CUDA archives, then
decodes each archive on both backends. Add `--2d` to run the plane suite.
All backends use the same lifting schedule and choose packed or native
repair records according to the encoded size.
