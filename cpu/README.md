# Waltz CPU and canonical CUDA profile

The CPU C API is [waltz_cpu.h](include/waltz_cpu.h). A scalar path is the
reference, and runtime dispatch enables AVX2/FMA where available. Build and
test without CUDA:

```bash
cmake -S cpu -B cpu/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpu/build -j4
ctest --test-dir cpu/build --output-on-failure
```

The CPU CLI accepts an absolute tolerance or `REL:<fraction>`. For a
finite constant array, REL resolves to zero. The encoder stores a single
exact sample in a 32-byte record that CUDA and HIP can also read.
For the C API pass the resolved tolerance (including zero) as
`absolute_error`. Nonconstant data require a positive tolerance.

```bash
cpu/build/waltz_cpu_cli c f32 -2 3600 1800 REL:1e-3 constant.f32 constant.waltz auto
cpu/build/waltz_cpu_cli d f32 -2 3600 1800 0 constant.waltz restored.f32 auto
```

For a 3D field with an absolute tolerance:

```bash
cpu/build/waltz_cpu_cli c f32 72 70 25 0.001 input.f32 field.waltz auto
cpu/build/waltz_cpu_cli d f32 72 70 25 0.001 field.waltz output.f32 auto
```

On AVX2/FMA CPUs, `auto` fuses FP32 quantization and Morton ordering: each
brick writes magnitudes and signs directly for the existing WZP encoder.
This avoids a full-volume intermediate pass without changing the archive
bytes. FP64 and scalar encoding keep their original paths.

For CUDA interchange, use the normal [WALTZ::d_compress](../include/waltz.hpp)
API with default settings. Build the interop test against the CUDA library
from this checkout:

```bash
cmake -S cpu -B cpu/build-interop -DCMAKE_BUILD_TYPE=Release \
  -DWALTZ_CPU_BUILD_GPU_INTEROP=ON -DWALTZ_GPU_LIBRARY="$PWD/build/libwaltz.so" \
  -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build cpu/build-interop -j4
CUDA_VISIBLE_DEVICES=0 cpu/build-interop/waltz_cpu_gpu_interop --full
```

The default encoder uses all-level lifting and native residuals. WZP lookback
orders the coefficient groups; only the sparse repair and quantization-outlier
pairs need sorting. The encoder checks reconstructed values when generating
repairs, without decoding its own archive. The test independently compares
the full archive bytes and both decoders. CUDA-only short-Z convolution and
compact repairs remain opt-in and are not part of the byte-identical profile.
