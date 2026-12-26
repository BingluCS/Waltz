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
  It packs index gaps and the exact floating-point bits of each residual
  in groups of 128. If packing saves no bytes after alignment, the encoder
  writes the original indices and residuals directly.

**Archive layout.** Transform archives use a 32-byte header with
`(flags & 0xf8) == 0x98`. Earlier development builds used the same tag
with different inverse lifting rounding at tile boundaries. Pointwise repairs
depend on that rounding, so use the matching decoder before recompressing
those archives. The [32-byte constant record](#constant-fields)
is unchanged. CPU, CUDA and HIP use the same representation.
See the [CPU interoperability tests](platform/cpu/README.md#gpu-interchange).

## Layout

| Directory | Contents |
| --- | --- |
| [include](include/) | Shared C and C++ API, sample types, configuration, quality analysis, timing and file I/O |
| [common/api.hpp](common/api.hpp) | Per-thread diagnostics and error-bound conversion shared by all three backends |
| [common/format](common/format/) | Shared transform layout, Morton ranks, archive validation, bitplanes and repair records |
| [common/gpu](common/gpu/) | Shared CUDA/HIP pipeline, lifting kernels, quantization, bitplanes, error correction and archive layout |
| [common/tests](common/tests/) | Public API, analysis, GPU regression and interchange tests |
| [docs](docs/) | Bitplane stream specification |
| [platform/cuda](platform/cuda/) | CUDA scheduling, transforms, lossless kernels, tests and diagnostic tool |
| [platform/hip](platform/hip/) | HIP scheduling, wave64 transforms and lossless kernels |
| [platform/cpu](platform/cpu/) | Internal declarations in [codec.hpp](platform/cpu/include/codec.hpp), scalar and SIMD sources in [src/](platform/cpu/src/), and tests |
| [examples/waltz.cpp](examples/waltz.cpp) | Command-line driver shared by CPU, CUDA and HIP |
| [cmake](cmake/) | CLI targets, public header installation and CUDA package configuration |

Both GPU implementations use the same source layout.

| Stage | CUDA | HIP | Shared implementation |
| --- | --- | --- | --- |
| Compression and decompression | [codec.cu](platform/cuda/src/codec.cu) | [codec.hip](platform/hip/src/codec.hip) | [codec.cuh](common/gpu/codec.cuh) runs the pipeline and [assembles the archive](common/gpu/archive.cuh). The platform files schedule WZP encoding and verification on separate streams. |
| CDF 9/7 | [transform.cu](platform/cuda/src/transform.cu) | [transform.hip](platform/hip/src/transform.hip) | Both backends use the [same lifting steps and halo kernels](common/gpu/transform.cuh). The DWT [quantizes](common/gpu/quantize.cuh) each finished subband. The verification IDWT [checks the error](common/gpu/pwe.cuh) as it produces each sample. |
| Lossless coding | [lossless.cu](platform/cuda/src/lossless.cu) | [lossless.hip](platform/hip/src/lossless.hip) | [WZP](common/gpu/lossless.cuh) decodes bitplanes, restores signs, reverses Morton ordering and dequantizes in one kernel. |

Every backend installs the same public headers from `include/`. Link the
libraries for the backends you use. Applications need no include path into
`common/` or `platform/`. Include the matching GPU runtime header explicitly
only when using its allocation, copy or stream APIs.

## Build

Use CMake 3.21 or later and C++17. Each backend also has a standalone
CMake entry point. Run the following commands from the repository root.
Use a fresh build directory after switching from the old layout.

Enable any combination of `WALTZ_BUILD_CPU`, `WALTZ_BUILD_CUDA` and
`WALTZ_BUILD_HIP` with the corresponding toolchains. By default each
enabled backend builds its own CLI in the build root and installs it in
`bin/`. Each executable links only its own Waltz backend. Set
`-DWALTZ_BUILD_EXAMPLES=OFF` to skip all three CLIs.

### CUDA and CPU

The default build enables CUDA and CPU. Select a CUDA architecture supported
by your toolkit and GPU. The example targets sm_90.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DWALTZ_BUILD_CPU=ON -DWALTZ_BUILD_CUDA=ON -DWALTZ_BUILD_HIP=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DWALTZ_BUILD_TESTS=ON
cmake --build build -j4
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/install"
```

This installs `install/bin/waltz_cpu` and `install/bin/waltz_cuda` together.
Tests include 2D and 3D CPU/CUDA interchange. Use `-DWALTZ_BUILD_CPU=OFF` to omit
the CPU library, or see the [standalone CUDA build](platform/cuda/README.md).
The installed CUDA package supports `find_package(Waltz CONFIG REQUIRED)`
and `target_link_libraries(myapp PRIVATE Waltz::cuda)`.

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
cmake --install build-cpu --prefix "$PWD/install-cpu"
```

CMake selects the CPU instruction set at configure time. The default is
`-DWALTZ_CPU_ISA=NATIVE`. Set `SCALAR`, `AVX2` or `AVX512` explicitly when
building for another host. See the [CPU guide](platform/cpu/README.md)
for target requirements, OpenMP support and the standalone CLI.

## Usage

Use `waltz_cpu`, `waltz_cuda` or `waltz_hip` with the same flags. Replace the
old GPU command `waltz` with `waltz_cuda` or `waltz_hip` in existing scripts.
For the old positional CPU tool, see the [CPU guide](platform/cpu/README.md#command-line).
**Existing output files are overwritten.** Use separate paths for the input,
archive and reconstruction.

```text
Compress:
  waltz_cpu [-f|-d] -i input -z compressed {-2 nx ny | -3 nx ny nz} -M REL|ABS bound [-o output]

Decompress:
  waltz_cpu [-f|-d] -z compressed -o output {-2 nx ny | -3 nx ny nz}
```

| Option | Meaning |
| --- | --- |
| `-h` or `--help` | Print help and exit. |
| `-f` | float32 input/output (default). |
| `-d` | Select float64 for input and output. |
| `-i input` | Raw input for compression. |
| `-z compressed` | Archive to write during compression or read during standalone decode. |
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
This works for 2D and 3D, FP32 and FP64 on CPU, CUDA and HIP.

```bash
./build/waltz_cpu -f -i constant.f32 -z constant.waltz -2 3600 1800 -M REL 1e-3
./build/waltz_cpu -f -z constant.waltz -o restored.f32 -2 3600 1800
```

The API checks that every sample equals the first before accepting an
absolute bound of zero. Mixed signed zeros are numerically equal and decode
with the sign of the first zero. For zero range, report maximum absolute
error, leaving range-normalized metrics (including PSNR) undefined.
Use the same shape and type on decode.

### Compression only

```bash
./build/waltz_cuda -f -i field.f32 -z field.waltz \
  -3 512 512 512 -M REL 1e-3
```

Without `-o`, the command writes the compressed file but does not run the
standalone decompression or host-side quality check.

### Compression, reconstruction and verification

```bash
./build/waltz_cuda -d -i density.d64 -z density.waltz -o density.out.d64 \
  -3 384 384 256 -M REL 1e-3
```

The driver reopens the compressed file, reconstructs it, then prints
`Max_E`, `Max_RE`, `PSNR` and `NRMSE` against the original.
Compression and decompression each print `Compression Ratio` to five decimal
places. Use `-M ABS 1e-6` instead for an absolute tolerance.

### Standalone decompression

```bash
./build/waltz_cpu -f -z field.waltz -o field.out.f32 -3 512 512 512
```

Pass the archive with `-z` and the output with `-o`. Omit `-M` and `-i`.
Standalone decode has no original field for quality comparison.

## Warm-up and timing

All three CLIs support warm-up and API timing. Only CUDA and HIP report
individual GPU stages.

```bash
CUDA_VISIBLE_DEVICES=0 WALTZ_WARMUP=1 WALTZ_REPORT_CE2E=1 \
  ./build/waltz_cuda -f -i field.f32 -z field.waltz -o field.out.f32 \
  -3 512 512 512 -M REL 1e-3
```

- `WALTZ_WARMUP=N` runs each requested operation N times before the measured call.
  The default is zero. For example, `WALTZ_WARMUP=10` runs ten warm-ups and one measured call.
- `WALTZ_REPORT_CE2E=1` reports CPU wall time or CUDA/HIP event time for each operation.
  Unset this variable to disable reporting.
- The timers exclude REL range calculation, file I/O, caller buffer
  allocation, external transfers and reconstruction quality checks.
  GPU decoding uses the header already in host memory.
  GPU events bracket the API call on the caller stream. The interval includes
  waits for auxiliary streams and can include idle gaps during host work.
  CPU decoding includes the library's archive checks.
- The GPU compression stage total uses `max(WZP, IDWT + repair packing)`
  to account for overlap. GPU decode reports `block-offset = 0` for cached
  or unnecessary offset tables and `unquant = 0` when there are no
  quantization outliers to restore.
- Throughput labels currently say GB/s but use GiB/s (bytes divided by
  `1024^3`, then divided by seconds).

## Library API

C99 and C++17 callers include [waltz.h](include/waltz.h) and use the same
[WaltzConfig](include/Config.h) and functions. Link only the backends you use.

| Function prefix | Library | Data buffers | Stream argument |
| --- | --- | --- | --- |
| `Waltz_cpu_` | `waltz_cpu` | Host | None |
| `Waltz_cuda_` | `waltz` | CUDA device | CUDA stream or `NULL` |
| `Waltz_hip_` | `waltz_hip` | HIP device | HIP stream or `NULL` |

Compression and decompression return bytes written. Zero indicates failure
for both operations and for size queries. Range queries return `-1.0` on error.
Read the backend's `last_error()` on the same thread before its next operation.
All buffers belong to the caller. Inputs and outputs must be disjoint.
The caller must match the buffer element type to `cfg.type`.

This API replaces the previous C++ backend namespaces and CPU-only C API.
Recompile callers with the new header. Existing archive bytes are unaffected.

### Host round trip and quality analysis

```cpp
#include <waltz.h>
#include <stdexcept>
#include <vector>

WALTZ::Analysis round_trip(const float* input, unsigned nx, unsigned ny) {
    WaltzConfig cfg(nx, ny);
    cfg.type = FP32;
    cfg.errorBoundMode = WALTZ_REL;
    cfg.relErrorBound = 1e-3;

    const size_t cap = Waltz_cpu_compressed_buffer_capacity(&cfg);
    if (!cap) throw std::runtime_error(Waltz_cpu_last_error());
    std::vector<char> archive(cap);
    std::vector<float> output(cfg.num);
    const size_t used = Waltz_cpu_compress(&cfg, input, archive.data(), cap);
    if (!used || !Waltz_cpu_decompress(&cfg, archive.data(), used, output.data(), cfg.bytes()))
        throw std::runtime_error(Waltz_cpu_last_error());
    return WALTZ::analyze(input, output.data(), cfg.num, used);
}
```

Use `WaltzConfig(nx, ny, nz)` for 3D. X varies fastest. The constructor records
the declared rank in `ndims` and the sample count in `num`. Set `type` to
`FP32` for `float` or `FP64` for `double`. Before allocating from
`cfg.bytes()`, call `cfg.validateShape()` or use a backend capacity function
to check the configuration. The byte count itself is a multiplication.
For an absolute tolerance set
`cfg.errorBoundMode = WALTZ_ABS` and `cfg.absErrorBound = 1e-6`. With
`WALTZ_REL`, `compress` computes the absolute bound from the input range in
double precision. A constant field gives a zero bound. For repeated compression
of an unchanged field, you can call the backend's `value_range` once, set
`cfg.absErrorBound = cfg.relErrorBound * range`, and switch to `WALTZ_ABS`.

In C99 initialize the same fields explicitly. For a 2D array, set
`dimz = 1` and `ndims = 2`. The [C test](common/tests/c_api.c) shows a
complete round trip.

```c
WaltzConfig cfg = {
    .dimx = nx, .dimy = ny, .dimz = 1, .ndims = 2, .num = (uint64_t)nx * ny,
    .type = FP32, .errorBoundMode = WALTZ_REL, .relErrorBound = 1e-3
};
```

Use the default floating-point environment on all calling and worker threads
for compression and decompression (round to nearest, ties to even, with
gradual underflow). Waltz leaves these settings to the caller. Nondefault
rounding or flushing subnormals to zero can change archive bytes and
reconstructed values.

For the range of a nonempty finite array call
`Waltz_cpu_value_range(input, n, FP32)` or pass a device pointer and stream
to `Waltz_cuda_value_range(d_input, n, FP32, stream)` or its HIP equivalent.
Here `n` counts elements. GPU range queries synchronize the stream and return
the range as a host `double`.

[analyze](include/Analysis.hpp) accepts finite host arrays and returns
extrema, range, maximum absolute error and its first index, range-normalized
maximum error, MSE, PSNR in dB, NRMSE and CR. Omit the archive byte count
to leave CR undefined (NaN). Constant fields have NaN for all range-based
metrics. Exact reconstruction of a nonconstant field gives infinite PSNR.

### Device buffers and archive validation

This example assumes FP64 CUDA buffers, with a separate 8-byte-aligned
archive allocated using the capacity returned for this configuration.
For HIP, replace the `Waltz_cuda_` prefix with `Waltz_hip_`.

```cpp
WaltzConfig cfg(nx, ny, nz);
cfg.type = FP64;
cfg.absErrorBound = 1e-6;
const size_t cap = Waltz_cuda_compressed_buffer_capacity(&cfg);
if (!cap) throw std::runtime_error(Waltz_cuda_last_error());
// Allocate cap bytes for d_archive to cover the worst case.
const size_t used = Waltz_cuda_compress(&cfg, d_input, d_archive, cap, stream);
if (!used || !Waltz_cuda_decompress(&cfg, d_archive, used, d_output, cfg.bytes(), stream))
    throw std::runtime_error(Waltz_cuda_last_error());
```

The capacity query allows for one quantization outlier per coefficient and
one repair per sample. It is an upper bound, not the actual archive size.
CUDA and HIP grow their internal record buffers on demand. If a reservation
is exceeded, the encoder regenerates the records once and reuses the WZP
payload. The caller owns the output buffer. A smaller GPU buffer must fit
the header, the worst-case WZP payload, and the final archive. On insufficient
space compression returns zero. Discard partial output before retrying.

Supply the original shape, sample type, exact compressed length and actual
output capacity in bytes. The reader ignores the encoder tolerance. Use
`Waltz_cuda_archive_size_limit(&cfg)` or the corresponding CPU or HIP function
to bound file size before allocating. The CUDA and HIP APIs read back only
the 32-byte header. The GPU CLIs use the header already in host memory.
Both check the header and section sizes and require trusted payloads.
Corrupt offsets or indices can cause incorrect output or invalid device
memory accesses without a reliable error. C++ callers can explicitly check a
host archive with `WALTZ::validate_archive<T>(data, bytes, nx, ny, nz)`.
The format has no checksum.

## Licensing

No project-wide license has been declared. See [third-party notices](THIRD_PARTY_NOTICES.md).
