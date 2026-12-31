# Waltz CUDA

Start in [codec.cu](src/codec.cu) for stream scheduling. CUDA runs
[WZP encoding](src/lossless.cu) on the caller stream and the verification
IDWT on a second stream. [transform.cu](src/transform.cu) selects
CUDA's sliding, sparse and plane kernels for each CDF 9/7 level.
The forward kernels quantize coefficients as they finish each subband.
The verification kernels detect pointwise errors during reconstruction.
[codec.cuh](include/codec.cuh) contains the private declarations and GPU runtime types.

The [independent lifting test](tests/all_halo_transform.cu) checks the transform.
CUDA uses the shared [C and C++ API](../../include/waltz.h),
[archive format](../../common/format/), [GPU regression and interchange tests](../../common/tests/)
and [CLI](../../examples/waltz.cpp).

## Standalone build

Run from the repository root with a CUDA toolkit and a supported C++17 compiler.
Replace `90` with your target architecture, for example `89` or `120`.

```bash
cmake -S platform/cuda -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=90 -DWALTZ_BUILD_TESTS=ON -DWALTZ_BUILD_TOOLS=ON
cmake --build build-cuda -j4
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build-cuda --output-on-failure
cmake --install build-cuda --prefix "$PWD/install-cuda"
```

Use `-DBUILD_SHARED_LIBS=OFF` for a static CUDA library. The
[CLI](../../README.md#usage) is `build-cuda/waltz_cuda` or
`install-cuda/bin/waltz_cuda` after installation. Use
`-DWALTZ_BUILD_EXAMPLES=OFF` to skip it.

The optional `wzp_gpu_bench` reads uint16 magnitudes.
It times encoding and **fused** reconstruction using a unit quantum and
a one-row identity permutation. It verifies the decoded signs and magnitudes.
Set `WZP_DUMP` to a filename to save the encoded stream.

The standalone suite checks kernel round trips, repair packing and numerical
tiles. Use the [combined build](../../README.md#cuda-and-cpu) for the full
CPU/CUDA interchange tests.

## C and C++ API

Include `<waltz.h>` and link `Waltz::cuda`. Installed builds support `find_package(Waltz CONFIG REQUIRED)`.
The [device example](../../README.md#device-buffers-and-archive-validation)
uses the shared `WaltzConfig` with device buffers. Pass a native stream or
`NULL` for the default stream. For worst-case output, allocate
`Waltz_cuda_compressed_buffer_capacity(&cfg)` bytes. Both
`Waltz_cuda_compress` and `Waltz_cuda_decompress` return the byte count on
success. On zero, read `Waltz_cuda_last_error()` on the calling thread.
