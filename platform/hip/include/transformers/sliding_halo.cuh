#pragma once
namespace halo3d {
template <int P, class T> __device__ __forceinline__ void exact_sz(T (&e)[P], T (&o)[P]) {
    const T first = o[0], last = o[P - 1];
#pragma unroll
    for (int j = 0; j < P; ++j) {
        e[j] *= Constants<T>::IK;
        o[j] *= -Constants<T>::K;
    }
#pragma unroll
    for (int j = 1; j < P; ++j) {
        const T sum = j == 1       ? madd(first, -Constants<T>::K, o[1])
                      : j == P - 1 ? madd(last, -Constants<T>::K, o[P - 2])
                                   : o[j - 1] + o[j];
        e[j] = madd(-Constants<T>::D, sum, e[j]);
    }
#pragma unroll
    for (int j = 1; j < P - 1; ++j) o[j] = madd(-Constants<T>::G, e[j] + e[j + 1], o[j]);
#pragma unroll
    for (int j = 2; j < P - 1; ++j) e[j] = madd(-Constants<T>::B, o[j - 1] + o[j], e[j]);
#pragma unroll
    for (int j = 2; j < P - 2; ++j) o[j] = madd(-Constants<T>::A, e[j] + e[j + 1], o[j]);
}

template <int Z, class T, class Emit, bool SingleFold = false>
__global__ __launch_bounds__(WALTZ_DCU_TUNED ? 512 : 256) void slide_i(const T *__restrict__ src, int nx,
                                                                       int ny, int nz, Emit emit, int count) {
    static_assert(Z >= 2 && Z <= 64 && Z % 2 == 0, "bounded even halo tile required");
    extern __shared__ __align__(16) unsigned char halo_storage[];
    T *sm = reinterpret_cast<T *>(halo_storage);
    constexpr int P = Z / 2 + 4, XY = 64 * 15;
    const int xbase = int(blockIdx.x) * 56 - 4, yb = int(blockIdx.y) * 8 * count - 4;
    const int z0 = int(blockIdx.z) * Z - 4;
    const size_t plane = size_t(nx) * ny;
    // Row zero cannot reach the retained synthesis pairs. Keep 15 live rows
    // per plane, and put the column-independent offsets outside this ring.
    auto *rows = reinterpret_cast<unsigned *>(sm + Z * XY);
    auto *po = rows + 4 * 8 + 8;
    if (threadIdx.x < 8 * count + 8)
        rows[threadIdx.x] = unsigned(inverse_coeff<true>(yb + threadIdx.x, ny)) * nx;
    if (threadIdx.x < Z + 8) po[threadIdx.x] = unsigned(inverse_coeff<true>(z0 + threadIdx.x, nz)) * plane;
    __syncthreads();
#pragma unroll 1
    for (int r = 0; r < count; r++) {
        const int ybase = yb + 8 * r;
        if (ybase + 4 >= ny) break;
        if (r) __syncthreads();
        for (int nc = threadIdx.x + (r ? 512 : 64); nc < 1024; nc += blockDim.x) {
            const int x = inverse_coeff<true>(xbase + 2 * (nc % 32) + (nc % 64) / 32, nx);
            const unsigned at = rows[8 * r + nc / 64] + x;
            const int c = ((8 * r + nc / 64 - 1) % 15) * 64 + nc % 64;
            T e[P], o[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                e[j] = src[po[2 * j] + at];
                o[j] = src[po[2 * j + 1] + at];
            }
            exact_sz(e, o);
#pragma unroll
            for (int j = 2; j < P - 2; ++j) {
                sm[(2 * j - 4) * XY + c] = e[j];
                sm[(2 * j - 3) * XY + c] = o[j];
            }
        }
        __syncthreads();
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        const int ix = xbase + 2 * lane;
        for (int k = warp; k < Z; k += blockDim.x / 32) {
            if (z0 + 4 + k >= nz) continue; // Warp uniform.
            T e0[8], o0[8], e1[8], o1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int at = k * XY + ((8 * r + 2 * j + 14) % 15) * 64 + lane;
                const int odd = k * XY + ((8 * r + 2 * j) % 15) * 64 + lane;
                T el = j ? sm[at] : T(0), ol = j ? sm[at + 32] : T(0);
                T eh = sm[odd], oh = sm[odd + 32];
                synthesis_x<true>(el, ol);
                synthesis_x<true>(eh, oh);
                e0[j] = el;
                e1[j] = ol;
                o0[j] = eh;
                o1[j] = oh;
            }
            exact_sz(e0, o0);
            exact_sz(e1, o1);
#pragma unroll
            for (int j = 2; j < 6; ++j) {
                const int y = ybase + 2 * j;
                const size_t at = size_t(z0 + 4 + k) * plane + size_t(y) * nx + ix;
                if (lane >= 2 && lane < 30 && ix < nx) {
                    if (y < ny) {
                        emit(e0[j], at);
                        if (ix + 1 < nx) emit(e1[j], at + 1);
                    }
                    if (y + 1 < ny) {
                        emit(o0[j], at + nx);
                        if (ix + 1 < nx) emit(o1[j], at + nx + 1);
                    }
                }
            }
        }
    }
}
}
