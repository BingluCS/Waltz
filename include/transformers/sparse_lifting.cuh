#pragma once
namespace WALTZ::sparse {

template <class T> __device__ __forceinline__ void synth_low(T &e, T &o) {
    using namespace warp97;
    e *= Constants<T>::IK;
    e = madd(-Constants<T>::D, -T(0), e);
    o = madd(-Constants<T>::G, e + __shfl_down_sync(0xffffffff, e, 1), -T(0));
    e = madd(-Constants<T>::B, o + __shfl_up_sync(0xffffffff, o, 1), e);
    o = madd(-Constants<T>::A, e + __shfl_down_sync(0xffffffff, e, 1), o);
}
struct Span {
    int l, h;
};
// Bound the reflected physical coordinates of all even or all odd samples.
// Extend conservatively across parity at each end; never cross subbands.
__device__ __forceinline__ Span range(int x, int core, int n, int high) {
    int a = x - 4, b = x + core + 3;
    int lo = max(0, min(a, 2 * (n - 1) - b)), hi = min(n - 1, max(-a, b));
    int base = high ? (n + 1) / 2 : 0;
    return {(lo / 2) + base, min(hi / 2 + base, high ? n - 1 : (n - 1) / 2)};
}
__device__ __forceinline__ U vote(bool v) {
    return __ballot_sync(0xffffffffu, v);
}
template <bool xyz>
__device__ __forceinline__ U bands(Map m, int x, int y, int z, int rows, int depth, int nz) {
    int t = threadIdx.x % 32;
    int b = t & (xyz ? 7 : 3), r = t / (xyz ? 8 : 4);
    Span ix = range(x, 56, m.nx, b & 1), iy = range(y, rows, m.ny, b & 2);
    Span iz = xyz ? range(z, depth, nz, b & 4) : Span{z, z};
    int zz0 = iz.l / m.bz, zz1 = iz.h / m.bz;
    int xa = ix.l >> 4, xb = ix.h >> 4, ya = iy.l >> 4, yb = iy.h >> 4;
    U value = 0;
    if constexpr (!xyz) {
        int i = xa + (r & 3), j = ya + (r >> 2);
        if (xb - xa >= 4 || yb - ya >= 2)
            value = 1;
        else if (i <= xb && j <= yb)
            value = m.live[i + m.bx * (j + m.by * zz0)];
    } else {
        for (int j = ya; j <= yb; j++)
            for (int k = zz0; k <= zz1; k++)
                for (int i = xa + r; i <= xb; i += 4) value |= m.live[i + m.bx * (j + m.by * k)];
    }
    U bits = vote(value != 0);
    bits |= bits >> 16;
    bits |= bits >> 8;
    if constexpr (!xyz) bits |= bits >> 4;
    return (bits & (xyz ? 255u : 15u)) | 1u;
}
}
namespace halo3d {
template <int Z, class T, class Emit, bool SingleFold = false>
__global__ void __launch_bounds__(512, 2) skip_i(const T *__restrict__ src, int nx, int ny, int nz, Emit emit,
                                                 int count, WALTZ::sparse::Map proof) {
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
    auto *band = rows + 96;
    if (threadIdx.x < 32) {
        unsigned f = WALTZ::sparse::bands<true>(proof, xbase + 4, yb + 4, z0 + 4, 8 * count, Z, nz);
        if (threadIdx.x == 0) *band = f;
    }
    if (threadIdx.x < 8 * count + 8)
        rows[threadIdx.x] = unsigned(inverse_coeff<true>(yb + threadIdx.x, ny)) * nx;
    if (threadIdx.x < Z + 8) po[threadIdx.x] = unsigned(inverse_coeff<true>(z0 + threadIdx.x, nz)) * plane;
    __syncthreads();
#pragma unroll 1
    for (int r = 0; r < count; r++) {
        const int ybase = yb + 8 * r;
        unsigned flags = *band;
        if (ybase + 4 >= ny) break;
        if (r) __syncthreads();
        for (int nc = threadIdx.x + (r ? 512 : 64); nc < 1024; nc += blockDim.x) {
            const int x = inverse_coeff<true>(xbase + 2 * (nc % 32) + (nc % 64) / 32, nx);
            const unsigned at = rows[8 * r + nc / 64] + x;
            const int c = ((8 * r + nc / 64 - 1) % 15) * 64 + nc % 64;
            unsigned mask = (flags >> ((nc % 64) / 32 + 2 * ((nc / 64) & 1))) & 17;
            if (!mask) continue;
            T e[P], o[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                e[j] = (mask & 1) ? src[po[2 * j] + at] : T(0);
                o[j] = (mask & 16) ? src[po[2 * j + 1] + at] : T(0);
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
            unsigned xy = (flags | (flags >> 4)) & 15;
            if (xy == 1 || xy == 15) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int at = k * XY + ((8 * r + 2 * j + 14) % 15) * 64 + lane;
                    const int odd = k * XY + ((8 * r + 2 * j) % 15) * 64 + lane;
                    T el = j ? sm[at] : T(0), ol = T(0), eh = T(0), oh = T(0);
                    if (xy == 15) {
                        if (j) {
                            ol = sm[at + 32];
                            synthesis_x(el, ol);
                        }
                        eh = sm[odd];
                        oh = sm[odd + 32];
                        synthesis_x(eh, oh);
                    } else if (j)
                        WALTZ::sparse::synth_low(el, ol);
                    e0[j] = el;
                    e1[j] = ol;
                    o0[j] = eh;
                    o1[j] = oh;
                }
                exact_sz(e0, o0);
                exact_sz(e1, o1);
            } else if (xy) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int at = k * XY + ((8 * r + 2 * j + 14) % 15) * 64 + lane;
                    const int odd = k * XY + ((8 * r + 2 * j) % 15) * 64 + lane;
                    T el = (xy & 1) && j ? sm[at] : T(0), ol = (xy & 2) && j ? sm[at + 32] : T(0);
                    T eh = (xy & 4) ? sm[odd] : T(0), oh = (xy & 8) ? sm[odd + 32] : T(0);
                    if (j && (xy & 3)) synthesis_x(el, ol);
                    if (xy & 12) synthesis_x(eh, oh);
                    e0[j] = el;
                    e1[j] = ol;
                    o0[j] = eh;
                    o1[j] = oh;
                }
                exact_sz(e0, o0);
                exact_sz(e1, o1);
            }
#pragma unroll
            for (int j = 2; j < 6; ++j) {
                const int y = ybase + 2 * j;
                const size_t at = size_t(z0 + 4 + k) * plane + size_t(y) * nx + ix;
                if (lane >= 2 && lane < 30 && ix < nx) {
                    if (y < ny) {
                        emit(xy ? e0[j] : T(0), at);
                        if (ix + 1 < nx) emit(xy ? e1[j] : T(0), at + 1);
                    }
                    if (y + 1 < ny) {
                        emit(xy ? o0[j] : T(0), at + nx);
                        if (ix + 1 < nx) emit(xy ? o1[j] : T(0), at + nx + 1);
                    }
                }
            }
        }
    }
}
}
