# Waltz CPU

The CPU library supports the [shared C++ API](../../README.md#library-api)
and a [C99 API](#c99-api).
CPU builds work independently of the CUDA and HIP toolchains.
[include/](include/) contains private CPU headers, [src/](src/) contains
the C++ source files, and [tests/](tests/) contains CPU tests. Only the
[public headers](../../include/) are installed. The CLI uses
[the shared driver](../../examples/waltz.cpp).
Run from the repository root.

```bash
cmake -S platform/cpu -B build-cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j4
ctest --test-dir build-cpu --output-on-failure
cmake --install build-cpu --prefix "$PWD/install-cpu"
```

## C++ API

Include `<waltz.hpp>` and link `waltz_cpu` (in-tree target `Waltz::cpu`).
The [host example](../../README.md#host-round-trip-and-quality-analysis)
uses `WALTZ::cpu::compress` and `WALTZ::cpu::decompress` with host buffers.
Pass either ABS or REL directly to `compress`. Use `WALTZ::cpu::value_range`
if you need the input range separately.

## C99 API

Include [waltz_cpu.h](../../include/waltz_cpu.h). Set `waltz_cpu_config.type`
to `FP32` or `FP64` from the shared [waltz_type](../../include/types.h) enum.

Set `nz = 1` for a 2D field and supply a resolved `absolute_error` when
encoding. For REL use `fraction * (maximum - minimum)`. A zero tolerance
requires a constant field. Allocate the archive with
`waltz_cpu_max_compressed_bytes(&cfg)`. Pass the configuration directly to
`waltz_cpu_compress` and `waltz_cpu_decompress`. Both return 0 on success
and -1 on failure. Read `waltz_cpu_last_error()` on the calling thread
before its next compression or decompression.

Both APIs reuse temporary memory on the calling thread. The allocation
grows with the largest field processed and is freed when the thread exits.

## Command line

`waltz_cpu` uses the [same flags](../../README.md#usage) as CUDA and HIP.
It selects the ISA automatically and overwrites existing output files.
Use `WALTZ_WARMUP=1` for one warm-up call and `WALTZ_REPORT_CE2E=1`
for API wall time. Stage timings are GPU-only.

```bash
build-cpu/waltz_cpu -f -i plane.f32 -z plane.waltz -2 3600 1800 -M REL 1e-3
build-cpu/waltz_cpu -f -z plane.waltz -o restored.f32 -2 3600 1800
build-cpu/waltz_cpu -d -i input.f64 -z field.waltz -3 72 70 25 -M ABS 0.001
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
of thread count. See the [format specification](../../docs/bitplanes.md).

## GPU interchange

The CPU, CUDA and HIP APIs share the same archive format. For a standalone
CPU/CUDA interchange check, build the test against the CUDA library from
this checkout.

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
