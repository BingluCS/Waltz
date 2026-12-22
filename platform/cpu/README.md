# Waltz CPU

The CPU library shares the [C99 and C++17 API](../../README.md#library-api) with CUDA and HIP.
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

## C and C++ API

Include [waltz.h](../../include/waltz.h) and link `waltz_cpu` (CMake target
`Waltz::cpu`). The [C99 test](../../common/tests/c_api.c) and
[C++ example](../../README.md#host-round-trip-and-quality-analysis) call
`Waltz_cpu_compress` and `Waltz_cpu_decompress` with the same `WaltzConfig`.
Use ABS or REL directly. Both calls return bytes written or zero on error.
Read `Waltz_cpu_last_error()` before the next operation on the calling thread.

CPU input must be naturally aligned for its sample type. Use separate input
and output buffers. Temporary memory grows to fit the largest field on each
calling thread and is freed when the thread exits.

## Command line

`waltz_cpu` uses the [same flags](../../README.md#usage) as CUDA and HIP.
It overwrites existing output files.
Use `WALTZ_WARMUP=1` for one warm-up call and `WALTZ_REPORT_CE2E=1`
for API wall time. Stage timings are GPU-only.

```bash
build-cpu/waltz_cpu -f -i plane.f32 -z plane.waltz -2 3600 1800 -M REL 1e-3
build-cpu/waltz_cpu -f -z plane.waltz -o restored.f32 -2 3600 1800
build-cpu/waltz_cpu -d -i input.f64 -z field.waltz -3 72 70 25 -M ABS 0.001
```

## CPU instruction set

CMake selects one implementation for both the library and the CLI. Set
`-DWALTZ_CPU_ISA=AVX2`, for example, when building for an AVX2 server.

| WALTZ_CPU_ISA | Target |
| --- | --- |
| `NATIVE` (default) | On x86-64 with GCC or Clang, choose AVX-512, AVX2 or scalar at configure time using the compiler's `-march=native` feature macros. Cross builds and other targets default to scalar. |
| `SCALAR` | Portable codec without explicit x86 SIMD |
| `AVX2` | x86-64 with AVX2, FMA, BMI, BMI2, LZCNT and POPCNT |
| `AVX512` | All AVX2 target features plus AVX-512F, BW, DQ and VL |

Explicit vector builds require GCC or Clang and an OS with the corresponding
vector state enabled. There is no runtime fallback. For deployment on multiple
machines choose a common target or build separate libraries in separate
build directories. Use a fresh build directory if the build host changes.

Start in [codec.cpp](src/codec.cpp) for the compression and decompression
pipelines, including archive assembly and parsing. All three builds use
the same sequence of operations.

| Source | Responsibility |
| --- | --- |
| [transform.cpp](src/transform.cpp) | CDF 9/7 `dwt` and `idwt`. Scalar builds use axis-by-axis lifting. AVX2 and AVX-512 builds use the tiled kernels in [blocked_transform.hpp](include/blocked_transform.hpp). |
| [quantize.cpp](src/quantize.cpp) | Input range and constant checks, quantization with Morton ordering, and inverse ordering with dequantization. |
| [morton_decode_avx2.cpp](src/morton_decode_avx2.cpp) | AVX2 routine for unpacking one Morton brick into signed, dequantized coefficients. |
| [repair_avx2.cpp](src/repair_avx2.cpp) | Scalar and vector comparisons against the original data to collect pointwise error corrections. |
| [wzp_cpu.cpp](src/wzp_cpu.cpp) | Lossless coding and decoding of coefficient magnitudes and signs. |

The quantizer produces integer codes and writes back the coefficients for
the verification IDWT in the same loop. Vector builds pack each row of bricks
in Morton order before processing the next row. PWE collection starts after
the IDWT and preserves input order across threads.

Quantization and constant-field comparisons process eight floats or four
doubles per AVX2 vector and sixteen floats or eight doubles per AVX-512
vector. The remaining elements use scalar operations.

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
