# Waltz

Waltz is a research implementation of error-bounded lossy compression for
2D and 3D scientific float32 and float64 fields. It combines CDF 9/7 wavelet transforms,
quantization, Morton ordering, sparse bitplane coding, and
reconstruction-error correction. It includes a CUDA codec, a CPU codec with
scalar, AVX2 and AVX-512 paths and a separate native AMD/DCU HIP backend.

## Current implementation

- The level count for each axis group is computed from its dimensions, capped
  at five. Equal XY and Z level counts select dyadic (XYZ at each level);
  otherwise plane applies all Z levels then all XY levels. No data sampling.
- CPU, CUDA and HIP apply CDF 9/7 lifting at every level. The inverse
  transform uses the same arithmetic on all three backends.
- The encoder splits reordered coefficients into groups of 16 chunks. Each
  chunk holds up to 8,192 magnitudes and a local stream of nonzero signs.
  A bitmap skips zero tiles. The [bitplane format](docs/bitplanes.md)
  specifies plane descriptors and raw storage for incompressible chunks.
- CUDA and HIP use group lookback to write the ordered stream directly after
  the archive header. Both fuse sign restoration, inverse Morton ordering and
  dequantization in the decoder. CPU workers use the same group ordering.
- The encoder sorts repair and quantization-outlier records by index.
  It packs repairs in groups of 128 when that saves space and stores them
  at native precision otherwise. Both encodings preserve the same values.

**Format change.** Transform archives use a 32-byte header with
`(flags & 0xf8) == 0x90`. Readers reject the previous `0xd8` format.
To migrate old transform archives, decode them with the matching earlier
release before recompressing. The [32-byte constant record](#constant-fields)
is unchanged. CPU, CUDA and HIP use the same representation.
See the [CPU interoperability tests](platform/cpu/README.md#gpu-interchange).

## Layout

| Directory | Contents |
| --- | --- |
| [include](include/) | Public GPU and CPU APIs, shared archive definitions and host utilities |
| [common/gpu](common/gpu/) | Private CUDA/HIP code for quantization, Morton order, bitplanes, repairs and runtime calls |
| [common/tests](common/tests/) | Shared GPU regression and interchange tests |
| [docs](docs/) | Bitplane stream specification |
| [platform/cuda](platform/cuda/) | CUDA transforms, CUDA codec, tests and diagnostic tool |
| [platform/hip](platform/hip/) | HIP transforms, wave64 execution, HIP codec and tests |
| [platform/cpu](platform/cpu/) | CPU codec, scalar and SIMD backends, CLI and tests |
| [examples](examples/) | GPU command-line driver and shared argument parser |
| [cmake](cmake/) | Installed CUDA package configuration |

Only the headers under `include/` form the installed API. A C++17 consumer can
include `waltz.hpp` without GPU runtime headers. Include the CUDA or HIP runtime
explicitly when calling its allocation, copy or stream functions.

## Build

Use CMake 3.21 or later and C++17. Each backend also has a standalone
CMake entry point. Run the following commands from the repository root.
Use a fresh build directory after switching from the old layout.

### CUDA and CPU

The default build enables CUDA and CPU. Select a CUDA architecture supported
by your toolkit and GPU. The example targets sm_90.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DWALTZ_BUILD_TESTS=ON
cmake --build build -j4
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/install"
```

This builds `build/libwaltz.so` and `build/waltz` on Linux. Tests include
both 2D and 3D CPU/CUDA interchange. Use `-DWALTZ_BUILD_CPU=OFF` to omit
the CPU library, or see the [standalone CUDA build](platform/cuda/README.md).
The installed CUDA package supports `find_package(Waltz CONFIG REQUIRED)`
and `target_link_libraries(myapp PRIVATE Waltz::waltz)`.

### HIP and CPU

Load DTK first. See the [HIP guide](platform/hip/README.md) for the compiler
and GCC settings used on BW150 and for the standalone HIP build.

```bash
source /opt/dtk/env.sh
cmake -S . -B build-hip -DWALTZ_BUILD_CUDA=OFF -DWALTZ_BUILD_HIP=ON \
  -DCMAKE_HIP_COMPILER=/opt/dtk/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/dtk -DCMAKE_PREFIX_PATH=/opt/dtk \
  -DCMAKE_HIP_FLAGS="--gcc-install-dir=$(dirname "$(g++ -print-libgcc-file-name)")" \
  -DCMAKE_HIP_ARCHITECTURES=gfx936 -DWALTZ_BUILD_TESTS=ON
cmake --build build-hip -j4
HIP_VISIBLE_DEVICES=0 ctest --test-dir build-hip --output-on-failure
cmake --install build-hip --prefix "$PWD/install-hip"
```

### CPU only

```bash
cmake -S . -B build-cpu -DWALTZ_BUILD_CUDA=OFF -DWALTZ_BUILD_TESTS=ON
cmake --build build-cpu -j4
ctest --test-dir build-cpu --output-on-failure
```

The [CPU guide](platform/cpu/README.md) covers the standalone build,
runtime dispatch, optional OpenMP support, and the CPU CLI.

## Usage

Run `./build/waltz -h` to print help and exit successfully. No dataset or GPU
initialization is needed for help.

```text
Compress:
  waltz [-f|-d] -i input -z compressed {-2 nx ny | -3 nx ny nz} -M REL|ABS bound [-o output]

Decompress:
  waltz [-f|-d] -z compressed -o output {-2 nx ny | -3 nx ny nz}
```

| Option | Meaning |
| --- | --- |
| `-h` | Print help and exit. |
| `-f` | float32 input/output (default). |
| `-d` | float64 input/output; this is a type flag, not a decompression flag. |
| `-i input` | Raw input for compression. |
| `-z compressed` | Compressed output for compression; compressed input for standalone decode. |
| `-o output` | Write reconstruction. With compression, also decode and verify against the original input. |
| `-2 nx ny` or `-3 nx ny nz` | Original dimensions, required for both operations. |
| `-M REL bound` | Compress using absolute tolerance `bound * (max(input) - min(input))`. |
| `-M ABS bound` | Compress using the supplied absolute tolerance. |

Input is a headerless, native-endian array with X varying fastest and exactly
`nx * ny * nz` elements (use `nz = 1` for 2D). Supply the original
dimensions and matching `-f`/`-d` type on decode.

### Constant fields

For a positive REL tolerance, a finite field with `max == min` has zero
absolute tolerance. Waltz stores its first sample at full precision once,
together with its type and dimensions, in a **32-byte** record. Decoding
fills the array directly. No transform, quantization or repair data are needed.
This works for 2D and 3D, FP32 and FP64 on CPU, CUDA and HIP. For example:

```bash
./build/waltz -f -i constant.f32 -z constant.waltz -2 3600 1800 -M REL 1e-3
./build/waltz -f -z constant.waltz -o restored.f32 -2 3600 1800
```

The API checks that every sample equals the first before accepting an
absolute bound of zero. Mixed signed zeros are numerically equal and decode
with the sign of the first zero. For zero range, report maximum absolute
error, leaving range-normalized metrics (including PSNR) undefined.
Use the same shape and type on decode.

### Compression only

```bash
./build/waltz -f -i field.f32 -z field.waltz \
  -3 512 512 512 -M REL 1e-3
```

Without `-o`, the command writes the compressed file but does not run the
standalone decompression or host-side quality check.

### Compression, reconstruction and verification

```bash
./build/waltz -d -i density.d64 -z density.waltz -o density.out.d64 \
  -3 384 384 256 -M REL 1e-3
```

The driver reopens the compressed file, reconstructs it, then prints
`Max_E`, `Max_RE`, `PSNR` and `NRMSE` against the original.
Compression and decompression each print `Compression Ratio` to five decimal
places. Use `-M ABS 1e-6` instead for an absolute tolerance.

### Standalone decompression

```bash
./build/waltz -f -z field.waltz -o field.out.f32 -3 512 512 512
```

Pass the archive with `-z` and the output with `-o`. Omit `-M` and `-i`.
Standalone decode has no original field for quality comparison.

## Warm-up and timing

```bash
CUDA_VISIBLE_DEVICES=0 WALTZ_WARMUP=1 WALTZ_REPORT_CE2E=1 \
  ./build/waltz -f -i field.f32 -z field.waltz -o field.out.f32 \
  -3 512 512 512 -M REL 1e-3
```

- `WALTZ_WARMUP=1`: run each requested API once without normal reporting,
  then run it again for the reported result. If both operations are requested,
  compression and decompression each receive their own warm-up call.
  Warm-up is disabled when unset or zero.
- `WALTZ_REPORT_CE2E=1`: print API wall time around the measured
  `WALTZ::d_compress` / `WALTZ::d_decompress` call, including the final stream
  synchronization. Internally this switch is enabled by the variable's presence;
  unset it to disable reporting.
- REL range calculation occurs once before compression warm-up and timing.
  File I/O, external input/output transfers, caller-owned buffer allocations,
  and host-side verification are outside these API timers.
  Internal API allocations/work, synchronization and reporting remain inside.
- Stage timings and API wall time are different measurements. Compression's
  printed stage total uses `max(WZP, IDWT + repair packing)` for the
  overlapping work; it is not a complete GPU timeline or process wall time.
- A cached or unnecessary decode offset table reports `block-offset = 0`.
  `unquant = 0` when there are no quantization outliers to restore; normal
  dequantization is already included in WZP decoding.
- Throughput labels currently say GB/s but use GiB/s (bytes divided by
  `1024^3`, then divided by seconds).

## Library API

The APIs consume CUDA device pointers and take a stream as an opaque `void*`.
The caller must resolve REL to an absolute bound before calling
`d_compress`; the CLI already does this outside its API timer.

```cpp
#include <waltz.hpp>
#include <cuda_runtime.h>

WALTZ::Config conf(nx, ny, nz);
conf.relErrorBound = 1e-3;  // Used here only to compute the absolute bound.
conf.errorBoundMode = WALTZ::EB_ABS;

cudaStream_t stream;
cudaStreamCreate(&stream);
float *d_input = nullptr, *d_output = nullptr;
char* d_compressed = nullptr;
const size_t bytes = conf.num * sizeof(float);
cudaMalloc(&d_input, bytes);
cudaMalloc(&d_output, bytes);
cudaMalloc(&d_compressed, WALTZ::compressed_buffer_capacity<float>(conf.num));
cudaMemcpyAsync(d_input, h_input, bytes, cudaMemcpyHostToDevice, stream);

// h_input is the caller's populated host array.
double minimum = 0.0, maximum = 0.0;
WALTZ::d_extrema<float>(d_input, conf.num, minimum, maximum, stream);
conf.absErrorBound = conf.relErrorBound * (maximum - minimum);
// For an ABS bound, set conf.absErrorBound directly and omit d_extrema.

const size_t compressed_bytes =
    WALTZ::d_compress<float>(conf, d_input, d_compressed, nullptr, stream);
const size_t output_bytes =
    WALTZ::d_decompress<float>(conf, d_compressed, d_output, nullptr, stream);
cudaStreamSynchronize(stream);

// Consume/save the output before releasing caller-owned buffers.
cudaFree(d_compressed);
cudaFree(d_output);
cudaFree(d_input);
cudaStreamDestroy(stream);
```

The compressed-output pointer is required; its capacity must be at least
`compressed_buffer_capacity<T>(conf.num)`. The compression path argument
does not enable/disable output and does not write a file. File I/O belongs to
the caller. Supply the original shape and matching template type on decode.

Use an 8-byte-aligned device archive buffer. The standard `d_decompress`
call assumes trusted device input from `d_compress`. When reading an external
file, use `WALTZ::validate_archive<T>(host, bytes, nx, ny, nz)` before upload,
as the GPU CLIs do. For an existing device buffer, use
`WALTZ::d_decompress_checked<T>(conf, archive, bytes, output, nullptr, stream)`.
The checked entry point copies the archive to the host for validation.
The CPU API always takes the actual archive length. These checks detect
structural errors and truncation. The format has no checksum.

## Licensing

No project-wide license has been declared. See [third-party notices](THIRD_PARTY_NOTICES.md).
