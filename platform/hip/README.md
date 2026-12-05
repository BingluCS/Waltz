# Waltz on Hygon DCU

This HIP port builds the Round 5 compact archive codec, native 2D and 3D transforms, and strict boundary rounding for FP32 and FP64. The CPU companion supports scalar and runtime-dispatched AVX2/FMA on x86. Source and installed executables reside under /home/lb/Waltz-DCU on HPDPS-6.

## Build with DTK 26.04

Run these commands on HPDPS-6. The temporary directory must allow execution.

```bash
source /opt/dtk/env.sh
cd /home/lb/Waltz-DCU
work=$(mktemp -d /dev/shm/waltz_dcu_build_XXXXXXXX)
mkdir "$work/tmp" "$work/cache"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
cmake -S . -B "$work/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/dtk/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/dtk \
  -DCMAKE_PREFIX_PATH=/opt/dtk -DCMAKE_HIP_ARCHITECTURES=gfx936 \
  -DCMAKE_HIP_FLAGS="--gcc-install-dir=$(dirname "$(g++ -print-libgcc-file-name)")" \
  -DCMAKE_INSTALL_PREFIX="$PWD/install" -DWALTZ_DCU_TUNED=ON
cmake --build "$work/build" -j12
HIP_VISIBLE_DEVICES=0 taskset -c 0-15,128-143 ctest --test-dir "$work/build" --output-on-failure
cmake --install "$work/build"
rm -r "$work"
```

Use a separate build with WALTZ_DCU_TUNED=OFF to reproduce the initial native scheduling baseline. BUILD_TESTING controls the HIP regression and paired benchmark targets. WALTZ_CPU_BUILD_TESTS controls the CPU regression targets. The benchmark uses the system libcrypto SHA-256 routine. The optimized library and CLI use DTK's native HIP runtime.

## Native CLI

The X dimension varies fastest. The archive uses the Round 5 little-endian format. Supply dimensions and precision when decoding.

```bash
source /opt/dtk/env.sh
export HIP_VISIBLE_DEVICES=0
install/bin/waltz -f -i plane.f32 -z plane.wz -2 1800 3600 -M REL 1e-3
install/bin/waltz -f -z plane.wz -o plane.dec.f32 -2 1800 3600
install/bin/waltz_cpu_cli d f32 -2 1800 3600 1 plane.wz plane.cpu.f32 avx2
cmp plane.dec.f32 plane.cpu.f32
```

For 3D use the GPU CLI's -3 NX NY NZ or the CPU CLI's NX NY NZ. The CPU encoder takes an absolute bound. The decoder reads the quantizer scale from the archive.
