#include "transform.cuh"
#include "quantize.cuh"
#include "pwe.cuh"
#include <type_traits>

// CUDA slides the forward window in Z and reuses the inverse work across Y.

namespace halo3d {

template <int Z, class T, class Emit>
__global__ void __launch_bounds__(448, 2) slide_f(const T* __restrict__ src, int nx, int ny, int nz, Emit emit, int) {
    const int count = 4;
    static_assert(Z >= 2 && Z <= 64 && Z % 2 == 0, "bounded even halo tile required");
    extern __shared__ __align__(16) unsigned char halo_storage[];
    T* sm = reinterpret_cast<T*>(halo_storage);
    constexpr int P = Z / 2 + 4, XY = 56 * 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int ix = int(blockIdx.x) * 56 + 2 * lane - 4, iy = int(blockIdx.y) * 8 - 4;
    const int zb = int(blockIdx.z) * Z * count - 4;
    const int x0 = mirror(ix, nx), x1 = mirror(ix + 1, nx);
    const size_t plane = size_t(nx) * ny;
    // Y and Z halo offsets are shared by all columns and warps in this CTA.
    __shared__ size_t row_offset[16], plane_offset[4 * Z + 8];
    if (threadIdx.x < 16) row_offset[threadIdx.x] = size_t(mirror(iy + int(threadIdx.x), ny)) * nx;
    if (threadIdx.x < count * Z + 8) plane_offset[threadIdx.x] = size_t(mirror(zb + int(threadIdx.x), nz)) * plane;
    __syncthreads();
    const int first_x = int(blockIdx.x) * 56 - 4;
#pragma unroll 1
    for (int r = 0; r < count; r++) {
        const int z0 = zb + r * Z;
        if (z0 + 4 >= nz) break;
        if (r) __syncthreads();
        const bool adjacent = first_x >= 0 && first_x + 64 <= nx &&

                              !(nx & 1) && (reinterpret_cast<std::uintptr_t>(src) % (2 * sizeof(T)) == 0);
        for (int k = warp + (r ? 8 : 0); k < Z + 8; k += blockDim.x / 32) {
            const size_t zo = plane_offset[r * Z + k];
            T e0[8], o0[8], e1[8], o1[8];
            if (adjacent) {
                using Pair = std::conditional_t<std::is_same_v<T, float>, float2, double2>;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const Pair a = *reinterpret_cast<const Pair*>(src + zo + row_offset[2 * j] + ix);
                    const Pair b = *reinterpret_cast<const Pair*>(src + zo + row_offset[2 * j + 1] + ix);
                    e0[j] = a.x;
                    e1[j] = a.y;
                    o0[j] = b.x;
                    o1[j] = b.y;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const size_t a = zo + row_offset[2 * j];
                    const size_t b = zo + row_offset[2 * j + 1];
                    e0[j] = src[a + x0];
                    e1[j] = src[a + x1];
                    o0[j] = src[b + x0];
                    o1[j] = src[b + x1];
                }
            }
            lift_forward(e0, o0);
            lift_forward(e1, o1);
#pragma unroll
            for (int j = 2; j < 6; ++j) {
                T ll = e0[j] * CDF97::scale<T>, hl = e1[j] * CDF97::scale<T>, lh = o0[j] * (-CDF97::inv_scale<T>),
                  hh = o1[j] * (-CDF97::inv_scale<T>);
                analysis_x(ll, hl);
                analysis_x(lh, hh);
                if (lane >= 2 && lane < 30) {
                    const int at = ((unsigned(r) * Z + k) % (Z + 8)) * XY + (j - 2) * 56 + lane - 2;
                    sm[at] = ll;
                    sm[at + 28] = hl;
                    sm[at + 4 * 56] = lh;
                    sm[at + 4 * 56 + 28] = hh;
                }
            }
        }
        __syncthreads();
        for (int c = threadIdx.x; c < XY; c += blockDim.x) {
            const int ry = c / 56, rx = c % 56;
            const int px = int(blockIdx.x) * 56 + 2 * (rx % 28) + (rx / 28);
            const int py = int(blockIdx.y) * 8 + 2 * (ry % 4) + (ry / 4);
            if (px >= nx || py >= ny) continue;
            const int ox = px / 2 + (px % 2 ? (nx + 1) / 2 : 0), oy = py / 2 + (py % 2 ? (ny + 1) / 2 : 0);
            const size_t out = size_t(oy) * nx + ox;
            T e[P], o[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                e[j] = sm[((unsigned(r) * Z + 2 * j) % (Z + 8)) * XY + c];
                o[j] = sm[((unsigned(r) * Z + 2 * j + 1) % (Z + 8)) * XY + c];
            }
            warp97::analysis_z(e, o);
#pragma unroll
            for (int j = 2; j < P - 2; ++j) {
                const int z = z0 + 2 * j;
                if (z < nz) emit(e[j], size_t(z / 2) * plane + out, ox, oy, z / 2);
                if (z + 1 < nz) emit(o[j], size_t((nz + 1) / 2 + z / 2) * plane + out, ox, oy, (nz + 1) / 2 + z / 2);
            }
        }
    }
}

// Each column carries four lifting values across the next eight-row boundary.
template <int J, class T>
__device__ __forceinline__ void advance_y(T (&state)[4], T low, T high, T& a, T& odd, T& side) {
    auto& [o, d, g, b] = state;
    T e = low * CDF97::inv_scale<T>, on = high * (-CDF97::scale<T>);
    T dn = madd(-CDF97::delta<T>, (J == 3 ? madd(-CDF97::scale<T>, high, o) : o + on), e);
    T gn = madd(-CDF97::gamma<T>, d + dn, o);
    T bn = madd(-CDF97::beta<T>, g + gn, d);
    a = b;
    odd = madd(-CDF97::alpha<T>, b + bn, g);
    if constexpr (J == 0) side = high;
    if constexpr (J == 1) side = madd(-CDF97::delta<T>, madd(-CDF97::scale<T>, side, on), e);
    if constexpr (J == 2) side = madd(-CDF97::gamma<T>, side + dn, o);
    if constexpr (J == 3) {
        dn = madd(-CDF97::delta<T>, o + on, e);
        gn = madd(-CDF97::gamma<T>, d + dn, o);
        bn = madd(-CDF97::beta<T>, side + gn, d);
    }
    o = on;
    d = dn;
    g = gn;
    b = bn;
}

// One warp per output z. Stage 8 fresh rows, compute X, then advance
// both interleaved Y columns. The two edge FMAs must remain distinct.
template <int Z, int R, class T, class Emit>
__global__ void __launch_bounds__(32 * Z, 2) bridge(const T* __restrict__ src, int nx, int ny, int nz, Emit emit) {
    constexpr int P = Z / 2 + 4, ROW = 64, SIZE = 8 * ROW;
    __shared__ T sm[SIZE * Z];
    __shared__ unsigned ys[8 * (R + 1)], zs[Z + 8];
    const int t = threadIdx.x, w = t / 32, lane = t & 31;
    const int bx = blockIdx.x * 56 - 4, by = blockIdx.y * 8 * R - 4, bz = blockIdx.z * Z - 4;
    const unsigned pitch = unsigned(nx) * ny;
    if (t < 8 * (R + 1)) ys[t] = unsigned(inverse_coeff<true>(by + t, ny)) * nx;
    if (t < Z + 8) zs[t] = unsigned(inverse_coeff<true>(bz + t, nz)) * pitch;
    const int col = inverse_coeff<true>(bx + 2 * lane + ((t >> 5) & 1), nx);
    const int ix = bx + lane * 2, iz = bz + 4 + w;
    T even[4]{}, odd[4]{};
#pragma unroll 1
    for (int r = 0; r <= R; r++) {
        if (r > 1 && by + 8 * r - 4 >= ny) break;
        __syncthreads();
#pragma unroll
        for (int s = t; s < SIZE; s += 32 * Z) {
            unsigned at = ys[r * 8 + (s >> 6)] + col;
            T e[P], o[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                e[j] = src[zs[2 * j] + at];
                o[j] = src[zs[2 * j + 1] + at];
            }
            warp97::lift_inverse(e, o);
#pragma unroll
            for (int j = 2; j < P - 2; ++j) {
                sm[(2 * j - 4) * SIZE + s] = e[j];
                sm[(2 * j - 3) * SIZE + s] = o[j];
            }
        }
        __syncthreads();
        if (w < Z && iz < nz) {
            T u{}, v{};
            auto pair = [&](auto jj) {
                constexpr int j = decltype(jj)::value;
                const int off = w * SIZE + 2 * j * ROW + lane;
                T e0 = sm[off], e1 = sm[off + 32], h0 = sm[off + ROW], h1 = sm[off + ROW + 32];
                synthesis_x(e0, e1);
                synthesis_x(h0, h1);
                T a, b, c, d;
                advance_y<j>(even, e0, h0, a, b, u);
                advance_y<j>(odd, e1, h1, c, d, v);
                const int y = by + 8 * r - 4 + 2 * j;
                if (r && lane >= 2 && lane < 30 && ix < nx) {
                    const unsigned pos = unsigned(iz) * pitch + unsigned(y) * nx + ix;
                    if (y < ny) {
                        emit(a, pos);
                        if (ix + 1 < nx) emit(c, pos + 1);
                    }
                    if (y + 1 < ny) {
                        emit(b, pos + nx);
                        if (ix + 1 < nx) emit(d, pos + nx + 1);
                    }
                }
            };
            pair(std::integral_constant<int, 0>{});
            pair(std::integral_constant<int, 1>{});
            pair(std::integral_constant<int, 2>{});
            pair(std::integral_constant<int, 3>{});
        }
    }
}
} // namespace halo3d

// Sparse reconstruction uses a warp-wide test that covers the halo.

namespace WALTZ::sparse {

template <class T> __device__ __forceinline__ void synth_low(T& e, T& o) {
    using namespace warp97;
    e *= CDF97::inv_scale<T>;
    e = madd(-CDF97::delta<T>, -T(0), e);
    o = madd(-CDF97::gamma<T>, e + __shfl_down_sync(0xffffffff, e, 1), -T(0));
    e = madd(-CDF97::beta<T>, o + __shfl_up_sync(0xffffffff, o, 1), e);
    o = madd(-CDF97::alpha<T>, e + __shfl_down_sync(0xffffffff, e, 1), o);
}

// Bound the reflected physical coordinates of all even or all odd samples.
// Extend conservatively across parity at each end; never cross subbands.
__device__ __forceinline__ int2 range(int x, int core, int n, int high) {
    int a = x - 4, b = x + core + 3;
    int lo = max(0, min(a, 2 * (n - 1) - b)), hi = min(n - 1, max(-a, b));
    int base = high ? (n + 1) / 2 : 0;
    return {(lo / 2) + base, min(hi / 2 + base, high ? n - 1 : (n - 1) / 2)};
}

__device__ __forceinline__ U vote(bool v) {
    return __ballot_sync(0xffffffffu, v);
}

template <bool xyz> __device__ __forceinline__ U bands(Map m, int x, int y, int z, int rows, int depth, int nz) {
    int t = threadIdx.x % 32;
    int b = t & (xyz ? 7 : 3), r = t / (xyz ? 8 : 4);
    const int2 ix = range(x, 56, m.nx, b & 1), iy = range(y, rows, m.ny, b & 2);
    const int2 iz = xyz ? range(z, depth, nz, b & 4) : make_int2(z, z);
    int zz0 = iz.x / m.bz, zz1 = iz.y / m.bz;
    int xa = ix.x >> 4, xb = ix.y >> 4, ya = iy.x >> 4, yb = iy.y >> 4;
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
} // namespace WALTZ::sparse

namespace halo3d {
template <int Z, class T, class Emit, bool SingleFold = false>
__global__ void __launch_bounds__(512, 2)
    skip_i(const T* __restrict__ src, int nx, int ny, int nz, Emit emit, int count, WALTZ::sparse::Map proof) {
    static_assert(Z >= 2 && Z <= 64 && Z % 2 == 0, "bounded even halo tile required");
    extern __shared__ __align__(16) unsigned char halo_storage[];
    T* sm = reinterpret_cast<T*>(halo_storage);
    constexpr int P = Z / 2 + 4, XY = 64 * 15;
    const int xbase = int(blockIdx.x) * 56 - 4, yb = int(blockIdx.y) * 8 * count - 4;
    const int z0 = int(blockIdx.z) * Z - 4;
    const size_t plane = size_t(nx) * ny;
    // Row zero cannot reach the retained synthesis pairs. Keep 15 live rows
    // per plane, and put the column-independent offsets outside this ring.
    auto* rows = reinterpret_cast<unsigned*>(sm + Z * XY);
    auto* po = rows + 4 * 8 + 8;
    auto* band = rows + 96;
    if (threadIdx.x < 32) {
        unsigned f = WALTZ::sparse::bands<true>(proof, xbase + 4, yb + 4, z0 + 4, 8 * count, Z, nz);
        if (threadIdx.x == 0) *band = f;
    }
    if (threadIdx.x < 8 * count + 8) rows[threadIdx.x] = unsigned(inverse_coeff<true>(yb + threadIdx.x, ny)) * nx;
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
            warp97::lift_inverse(e, o);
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
                warp97::lift_inverse(e0, o0);
                warp97::lift_inverse(e1, o1);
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
                warp97::lift_inverse(e0, o0);
                warp97::lift_inverse(e1, o1);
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
} // namespace halo3d

namespace WALTZ::allhalo {

// FP32 plane kernels group four adjacent tiles per block.
namespace xy2d {
using U = unsigned;

// Four warps process adjacent numerical tiles. Only the aligned
// forward interior can use a pair load without mirroring.
template <bool I, bool Fast, class E> __device__ __forceinline__ void work(Read<float> src, dim3 n, E dst, U tx, U ty) {
    U lane = threadIdx.x % 32, pitch = src.full.x;
    int x = tx * 56 + 2 * lane - 4;
    U x0 = Fast ? (I ? x / 2 : x) : plane_sample<64, I>(x, n.x),
      x1 = Fast ? (I ? x / 2 + (n.x + 1) / 2 : x + 1) : plane_sample<64, I>(x + 1, n.x);
    const float* base = src.base;
    const float* low = src.low ? src.low : base;
    int by = ty * 8 - 4;
    float a[8], b[8], c[8], d[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        U ya = Fast ? (I ? (by / 2 + j) * pitch : (by + 2 * j) * pitch) : plane_sample<16, I>(by + j * 2, n.y) * pitch;
        U yb = Fast ? (I ? (by / 2 + j + (n.y + 1) / 2) * pitch : (by + 2 * j + 1) * pitch)
                    : plane_sample<16, I>(by + j * 2 + 1, n.y) * pitch;
        if constexpr (I) {
            float u = 0, v = 0;
            if (j) {
                u = low[ya + x0];
                v = base[ya + x1];
                synthesis_x(u, v);
            }
            a[j] = u;
            c[j] = v;
            float g = base[yb + x0], h = base[yb + x1];
            synthesis_x(g, h);
            b[j] = g;
            d[j] = h;
        } else {
            const float* ptr = base;
            U l = ya + x0, k = yb + x0;
            if constexpr (Fast) {
                auto f = *reinterpret_cast<const float2*>(ptr + l), g = *reinterpret_cast<const float2*>(ptr + k);
                a[j] = f.x;
                c[j] = f.y;
                b[j] = g.x;
                d[j] = g.y;
            } else {
                a[j] = ptr[l];
                c[j] = ptr[l - x0 + x1];
                b[j] = ptr[k];
                d[j] = ptr[k - x0 + x1];
            }
        }
    }
    if constexpr (I) {
        warp97::lift_inverse(a, b);
        warp97::lift_inverse(c, d);
    } else {
        lift_forward(a, b);
        lift_forward(c, d);
    }
#pragma unroll
    for (int j = 2; j < 6; ++j) {
        U y = by + 2 * j;
        if constexpr (I) {
            if (lane >= 2 && lane < 30 && x < n.x) {
                if (y < n.y) {
                    dst(a[j], y * pitch + x);
                    if (x + 1 < n.x) dst(c[j], y * pitch + x + 1);
                }
                if (y + 1 < n.y) {
                    dst(b[j], (y + 1) * pitch + x);
                    if (x + 1 < n.x) dst(d[j], (y + 1) * pitch + x + 1);
                }
            }
        } else {
            float e = a[j] * CDF97::scale<float>, f = c[j] * CDF97::scale<float>;
            float g = b[j] * (-CDF97::inv_scale<float>), h = d[j] * (-CDF97::inv_scale<float>);
            analysis_x(e, f);
            analysis_x(g, h);
            if (lane >= 2 && lane < 30 && (Fast || x < n.x)) {
                U ox = x / 2, oy = y / 2, hx = ox + (n.x + 1) / 2, hy = oy + (n.y + 1) / 2;
                if (Fast || y < n.y) {
                    dst(e, oy * pitch + ox, ox, oy, 0);
                    if (Fast || x + 1 < n.x) dst(f, oy * pitch + hx, hx, oy, 0);
                }
                if (Fast || y + 1 < n.y) {
                    dst(g, hy * pitch + ox, ox, hy, 0);
                    if (Fast || x + 1 < n.x) dst(h, hy * pitch + hx, hx, hy, 0);
                }
            }
        }
    }
}

template <bool I, class E> __global__ void tile(Read<float> src, dim3 n, E dst) {
    U tx = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, ty = blockIdx.y;
    if (tx * 56 >= n.x) return;
    if constexpr (!I) {
        if (tx && ty && tx * 56 + 60 <= n.x && ty * 8 + 12 <= n.y && !(src.full.x & 1)) {
            work<false, true>(src, n, dst, tx, ty);
            return;
        }
    }
    work<I, false>(src, n, dst, tx, ty);
}

} // namespace xy2d

template <bool Inverse, class T, class Emit>
inline void launch_xy(Read<T> source, dim3 n, Emit emit, cudaStream_t stream) {
    const unsigned columns = (n.x + 55) / 56, rows = (n.y + 7) / 8;
    if constexpr (std::is_same_v<T, float>) {
        if (n.z == 1 && source.full.z == 1 && rows <= 65535 && size_t(source.full.x) * source.full.y <= 0xffffffffu &&
            source.full.x < 0x40000000u && !(size_t(source.base) & 7u)) {
            dim3 g((columns + 3) / 4, rows);
            xy2d::tile<Inverse><<<g, 128, 0, stream>>>(source, n, emit);
            return;
        }
    }
    if (n.z == 1 && rows > 65535) {
        xy<T, Inverse, Emit, true><<<columns * rows, 32, 0, stream>>>(source, n, emit);
        return;
    }
    const unsigned warps = n.z == 1 ? 1 : 4;
    xy<T, Inverse><<<dim3(columns, rows, (n.z + warps - 1) / warps), 32 * warps, 0, stream>>>(source, n, emit);
}

// One thread owns a complete vertical column, including both numerical levels.
// No inter-thread exchange or round-off changes between the two levels.
template <bool Rev, int N, class T, class Emit>
__global__ void pairz(const T* base, const T* low, T* band, dim3 n, Emit emit) {
    __shared__ T cache[64][N];
    unsigned col = blockIdx.x * N + threadIdx.x;
    const unsigned pitch = n.x * n.y;
    if (col >= pitch) return;
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8, P = Z / 2 + 4;
    const int height = n.z, mid = (height + 1) >> 1;
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        int len = (Rev != bool(pass)) ? mid : height;
#pragma unroll 1
        for (int start = 0; start < len; start += Z) {
            T e[P], o[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                int a = plane_sample<Z + 4, Rev>(start - 4 + 2 * j, len);
                int b = plane_sample<Z + 4, Rev>(start - 3 + 2 * j, len);
                if constexpr (Rev) {
                    e[j] = pass ? cache[a][threadIdx.x] : low[a * pitch + col];
                    o[j] = base[b * pitch + col];
                } else {
                    e[j] = pass ? cache[a][threadIdx.x] : base[a * pitch + col];
                    o[j] = pass ? cache[b][threadIdx.x] : base[b * pitch + col];
                }
            }
            if constexpr (Rev)
                warp97::lift_inverse(e, o);
            else
                warp97::analysis_z(e, o);
#pragma unroll
            for (int j = 2; j < P - 2; ++j) {
                int pos = start + 2 * j - 4;
                if constexpr (Rev) {
                    if (pass) {
                        if (pos < len) emit(e[j], pos * pitch + col);
                        if (pos + 1 < len) emit(o[j], (pos + 1) * pitch + col);
                    } else {
                        if (pos < len) cache[pos][threadIdx.x] = e[j];
                        if (pos + 1 < len) cache[pos + 1][threadIdx.x] = o[j];
                    }
                } else {
                    int lo = pos / 2, hi = (len + 1) / 2 + lo;
                    if (pos < len) {
                        if (pass)
                            emit(e[j], lo * pitch + col, 0, 0, lo);
                        else
                            cache[lo][threadIdx.x] = e[j];
                    }
                    if (pos + 1 < len) band[hi * pitch + col] = o[j];
                }
            }
        }
    }
}

// A complete, uncapped Z pyramid fits in two alternating low-pass strips.
// Rows ceil(z/2) and ceil(z/4) suffice in either direction; terminal high
// bands go directly to their final indices. Capped pyramids can be arbitrarily
// long, so they retain the existing bounded-memory pair/line implementation.
template <class T> inline bool on_chip_pyramid(int levels) {
    // Only fuse if doing so removes a global low-pass round trip.
    // The existing FP32 path already fuses two levels per launch.
    constexpr int levels_per_pass = std::is_same_v<T, float> ? 2 : 1;
    return levels > levels_per_pass && levels < CDF97_MAX_LEVELS;
}

inline size_t pyramid_elements(unsigned z) {
    return size_t(32) * ((z + 1) / 2 + (z + 3) / 4);
}

// All active axes have length >= 9. The largest sample in a strip is at
// most length + 18. For lengths 9 and 10 it is at most 19, so in
// every case |p| <= 3*(length-1) and two folds suffice.
__device__ __forceinline__ int pyramid_mirror(int p, int length) {
    const int u = abs(p);
    return abs(min(u, 2 * (length - 1) - u));
}

template <bool Inverse, class T, class Emit>
__global__ void plane_pyramid(const T* __restrict__ input, dim3 n, int levels, Emit emit) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto* low = reinterpret_cast<T(*)[32]>(storage);
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    constexpr int P = Z / 2 + 4;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned pitch = n.x * n.y, col = blockIdx.x * 32 + lane;
    const int depth = (n.z + 1) / 2;
    for (int step = 0; step < levels; ++step) {
        const int level = Inverse ? levels - 1 - step : step;
        const int length = (n.z + (1u << level) - 1) >> level;
        const int parent = (level & 1) ? 0 : depth;
        const int child = depth - parent;
        // Inactive lanes still participate in the level barrier.
        if (step) __syncthreads();
#pragma unroll 1
        for (int start = Z * warp; start < length; start += Z * 2) {
            if (col >= pitch) continue;
            T e[P], o[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                const int p = start + 2 * j - 4;
                const int a = pyramid_mirror(p, length);
                const int b = pyramid_mirror(p + 1, length);
                if constexpr (Inverse) {
                    e[j] = step ? low[child + a / 2][lane] : input[(a / 2) * pitch + col];
                    o[j] = input[((length + 1) / 2 + b / 2) * pitch + col];
                } else {
                    e[j] = step ? low[parent + a][lane] : input[a * pitch + col];
                    o[j] = step ? low[parent + b][lane] : input[b * pitch + col];
                }
            }
            if constexpr (Inverse)
                warp97::lift_inverse(e, o);
            else
                warp97::analysis_z(e, o);
#pragma unroll
            for (int j = 2; j < P - 2; ++j) {
                const int z = start + 2 * j - 4;
                if constexpr (Inverse) {
                    if (level == 0) {
                        if (z < length) emit(e[j], z * pitch + col);
                        if (z + 1 < length) emit(o[j], (z + 1) * pitch + col);
                    } else {
                        if (z < length) low[parent + z][lane] = e[j];
                        if (z + 1 < length) low[parent + z + 1][lane] = o[j];
                    }
                } else {
                    if (z < length) {
                        if (step + 1 == levels)
                            emit(e[j], (z / 2) * pitch + col);
                        else
                            low[child + z / 2][lane] = e[j];
                    }
                    if (z + 1 < length) emit(o[j], ((length + 1) / 2 + z / 2) * pitch + col);
                }
            }
        }
    }
}

template <class T, class Emit> inline void launch_finest(const T* src, dim3 n, Emit emit, cudaStream_t stream) {
    // Same new halo arithmetic, specialized for contiguous finest-level input.
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    static thread_local int configured = -1;
    int device = -1;
    cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    if (configured != device) {
        e = cudaFuncSetAttribute(halo3d::inverse<Z, T, Emit>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        if constexpr (std::is_same_v<T, double>) {
            e = cudaFuncSetAttribute(halo3d::inverse<Z, T, Emit, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     65536);
            if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        }
        configured = device;
    }
    const dim3 grid((n.x + 55) / 56, (n.y + 7) / 8, (n.z + Z - 1) / Z);
    if constexpr (std::is_same_v<T, double>)
        if (n.x >= 64 && n.y >= 64 && n.z >= 64) {
            halo3d::inverse<Z, T, Emit, true><<<grid, 256, 65536, stream>>>(src, n.x, n.y, n.z, emit);
            return;
        }
    halo3d::inverse<Z, T, Emit><<<grid, 256, 65536, stream>>>(src, n.x, n.y, n.z, emit);
}

template <class T, class Emit> inline void launch_inverse_xyz(Read<T> src, dim3 n, Emit emit, cudaStream_t stream) {
    constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
    static thread_local int configured = -1;
    int device = -1;
    cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    if (configured != device) {
        e = cudaFuncSetAttribute(inverse_xyz<Z, T, Emit>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        if constexpr (std::is_same_v<T, double>) {
            e = cudaFuncSetAttribute(inverse_xyz<Z, T, Emit, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        }
        configured = device;
    }
    const dim3 grid((n.x + 55) / 56, (n.y + 7) / 8, (n.z + Z - 1) / Z);
    if constexpr (std::is_same_v<T, double>) {
        if (n.x >= 64 && n.y >= 64 && n.z >= 64) {
            inverse_xyz<Z, T, Emit, true><<<grid, 256, 65536, stream>>>(src, n, emit);
            return;
        }
    }
    inverse_xyz<Z, T, Emit><<<grid, 256, 65536, stream>>>(src, n, emit);
}

// Warp XY, column-resident entire Z pyramid. No global XY-Z intermediate.
// Synthesis preserves the order of the split passes and their rounding sites.
template <bool I, class T, class Emit>
__global__ void __launch_bounds__(896, 1) cascade(Read<T> src, dim3 n, int levels, Emit emit) {
    constexpr int XY = 56 * 8, Z = std::is_same_v<T, float> ? 16 : 8, P = Z / 2 + 4;
    extern __shared__ __align__(16) unsigned char memory[];
    T* tile = reinterpret_cast<T*>(memory);
    const int tid = threadIdx.x, lane = tid & 31;
    const int bx = blockIdx.x * 56, by = blockIdx.y * 8;
    const int x = bx + lane * 2 - 4;
    const int x0 = plane_sample<64, I>(x, n.x), x1 = plane_sample<64, I>(x + 1, n.x);
    const unsigned pitch = n.x * n.y;
    __shared__ unsigned row[16];
    if (tid < 16) row[tid] = plane_sample<16, I>(by + tid - 4, n.y) * n.x;
    __syncthreads();
#pragma unroll 1
    for (int z = tid / 32; z < int(n.z); z += blockDim.x / 32) {
        const T *p = src.base + pitch * z, *q = I && src.low ? src.low + pitch * z : p;
        T e[8], o[8], u[8], v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned a = row[2 * i], b = row[2 * i + 1];
            e[i] = (I && !i) ? T(0) : q[a + x0];
            u[i] = (I && !i) ? T(0) : p[a + x1];
            o[i] = p[b + x0];
            v[i] = p[b + x1];
            if constexpr (I) {
                synthesis_x(e[i], u[i]);
                synthesis_x(o[i], v[i]);
            }
        }
        int slot = z;
        if constexpr (I) {
            // A coefficient at scale j lives at an index with exactly j trailing zeros.
            slot = z << levels;
            for (int j = 0; j < levels; j++) {
                int low = (n.z + (1u << (j + 1)) - 1) >> (j + 1);
                if (z >= low) {
                    slot = (2 * (z - low) + 1) << j;
                    break;
                }
            }
            warp97::lift_inverse(e, o);
            warp97::lift_inverse(u, v);
        } else {
            lift_forward(e, o);
            lift_forward(u, v);
        }
#pragma unroll
        for (int j = 2; j < 6; ++j) {
            if constexpr (I) {
                if (lane >= 2 && lane < 30) {
                    int i = slot * XY + (2 * j - 4) * 56 + 2 * (lane - 2);
                    tile[i] = e[j];
                    tile[i + 1] = u[j];
                    tile[i + 56] = o[j];
                    tile[i + 57] = v[j];
                }
            } else {
                T a = e[j] * CDF97::scale<T>, b = u[j] * CDF97::scale<T>;
                T c = o[j] * (-CDF97::inv_scale<T>), d = v[j] * (-CDF97::inv_scale<T>);
                analysis_x(a, b);
                analysis_x(c, d);
                if (lane >= 2 && lane < 30) {
                    int i = slot * XY + (j - 2) * 56 + lane - 2;
                    tile[i] = a;
                    tile[i + 28] = b;
                    tile[i + 224] = c;
                    tile[i + 252] = d;
                }
            }
        }
    }
    __syncthreads();
    // At level 0 split each column across two teams. For forward lifting
    // keep raw support of the left team immutable until it is exhausted.
    // Stage its low output in the first quarter, stage right output four
    // samples into its own half (past left halo), then join at level 1.
    int c = tid % XY, team = tid / XY;
    const int rx = c % 56, ry = c / 56;
    const int px = I ? bx + rx : bx + 2 * (rx % 28) + rx / 28;
    const int py = I ? by + ry : by + 2 * (ry % 4) + ry / 4;
    const int ox = I ? px : px / 2 + (px % 2 ? (n.x + 1) / 2 : 0);
    const int oy = I ? py : py / 2 + (py % 2 ? (n.y + 1) / 2 : 0);
    const unsigned col = oy * n.x + ox;
    const int m = (n.z + 3) / 4;
    const bool live = px < n.x && py < n.y;
    auto root = [&]() {
        const int length = n.z, cut = 2 * m;
        if (!live) return;
        const int first = I ? team * Z : team * cut;
        const int end = (I || team) ? length : cut;
#pragma unroll 1
        for (int start = first; start < end; start += I ? 2 * Z : Z) {
            T e[P], o[P];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                const int z = start + 2 * j - 4;
                e[j] = tile[c + pyramid_mirror(I ? z : min(z, end + 3), length) * XY];
                o[j] = tile[c + pyramid_mirror(I ? z + 1 : min(z + 1, end + 3), length) * XY];
            }
            if constexpr (I)
                warp97::lift_inverse(e, o);
            else
                warp97::analysis_z(e, o);
#pragma unroll
            for (int j = 2; j < P - 2; ++j) {
                const int z = start + 2 * j - 4;
                if constexpr (I) {
                    if (z < end) emit(e[j], z * pitch + col);
                    if (z + 1 < end) emit(o[j], (z + 1) * pitch + col);
                } else {
                    const int h = (length + 1) / 2 + z / 2;
                    if (z < end) tile[c + (z / 2 + team * (m + 4)) * XY] = e[j];
                    if (z + 1 < end) emit(o[j], h * pitch + col, ox, oy, h);
                }
            }
        }
    };
    if constexpr (!I) {
        root();
        __syncthreads();
    }
    if (live && !team)
        for (int step = 0; step < levels - 1; step++) {
            const int level = I ? levels - step - 1 : step + 1;
            const int length = (n.z + (1u << level) - 1) >> level;
            const int stride = I ? XY << level : XY;
            T pending[4] = {};
#pragma unroll 1
            for (int start = 0; start < length; start += Z) {
                T e[P], o[P];
#pragma unroll
                for (int j = 0; j < P; ++j) {
                    const int z = start + 2 * j - 4;
                    auto idx = [&](int z) {
                        int r = pyramid_mirror(z, length);
                        if constexpr (!I)
                            if (!step && r >= m) r += m + 4;
                        return c + r * stride;
                    };
                    e[j] = tile[idx(z)];
                    o[j] = tile[idx(z + 1)];
                }
                if constexpr (I) {
                    if (start) {
#pragma unroll
                        for (int j = 0; j < 4; j++) tile[c + (start - 4 + j) * stride] = pending[j];
                    }
                    warp97::lift_inverse(e, o);
                } else
                    warp97::analysis_z(e, o);
#pragma unroll
                for (int j = 2; j < P - 2; ++j) {
                    const int z = start + 2 * j - 4;
                    if constexpr (I) {
                        if (j >= P - 4 && start + Z < length) {
                            int k = 2 * (j - P + 4);
                            if (k >= 0) {
                                pending[k] = e[j];
                                pending[k + 1] = o[j];
                            }
                        } else {
                            if (z < length) tile[c + z * stride] = e[j];
                            if (z + 1 < length) tile[c + (z + 1) * stride] = o[j];
                        }
                    } else {
                        int h = (length + 1) / 2 + z / 2;
                        if (z < length) {
                            if (level + 1 == levels)
                                emit(e[j], z / 2 * pitch + col, ox, oy, z / 2);
                            else
                                tile[c + z / 2 * XY] = e[j];
                        }
                        if (z + 1 < length) emit(o[j], h * pitch + col, ox, oy, h);
                    }
                }
            }
        }
    if constexpr (I) {
        __syncthreads();
        root();
    }
}

template <bool I, class T, class E>
inline bool try_cascade(Read<T> src, dim3 n, int levels, E emit, cudaStream_t stream, bool dry = false) {
    if (!std::is_same_v<T, float> || !on_chip_pyramid<T>(levels) || n.y > 8 * 65535u || n.x < 2 || n.y < 2) return false;
    // The uncapped depth test above implies 32 < Z <= 128 for float,
    // so mirror needs at most two folds even on the last strip.
    const size_t bytes = size_t(56) * 8 * n.z * sizeof(T);
    int device;
    cudaGetDevice(&device);
    static thread_local int configured = -1, cap = 0, units = 0;
    if (configured != device) {
        int shared = 0;
        if (cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return false;
        cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        cudaFuncAttributes a{};
        cudaFuncGetAttributes(&a, cascade<I, T, E>);
        cap = shared - int(a.sharedSizeBytes);
        if (a.maxThreadsPerBlock < 2 * 56 * 8) cap = 0;
        if (cap > 0) {
            auto status = cudaFuncSetAttribute(cascade<I, T, E>, cudaFuncAttributeMaxDynamicSharedMemorySize, cap);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }
        configured = device;
    }
    if (cap <= 0 || bytes > size_t(cap)) return false;
    // Coverage model. One full CTA wave must be available. Treat both
    // boundary columns and the final partial wave as empty output slots.
    // Compare nominal per-tile 64x16 loads + 56x8 stores to that traffic
    // plus a separate read and write of the Z intermediate. This is a
    // conservative dispatch heuristic, not a bound on hardware throughput.
    constexpr size_t useful = 56 * 8, traffic = 64 * 16 + useful;
    const size_t blocks = ((size_t(n.x) + 55) / 56) * ((size_t(n.y) + 7) / 8);
    if (units <= 0 || blocks < size_t(units)) return false;
    const size_t scheduled = ((blocks + units - 1) / units) * units;
    if (size_t(n.x) * n.y * (traffic + 2 * useful) < scheduled * useful * traffic) return false;
    if (dry) return true;
    cascade<I><<<dim3((n.x + 55) / 56, (n.y + 7) / 8), 896, bytes, stream>>>(src, n, levels, emit);
    return true;
}

template <class T, class Emit> __global__ void sparse_xy(Read<T> src, dim3 n, Emit dst, WALTZ::sparse::Map proof) {
    using namespace warp97;
    int lane = threadIdx.x % 32, w = threadIdx.x / 32;
    int tx = blockIdx.x, z = blockIdx.z;
    if (n.z == 1)
        tx = tx * (blockDim.x / 32) + w;
    else
        z = z * (blockDim.x / 32) + w;
    if (z >= n.z || tx * 56 >= n.x) return;
    int bx = tx * 56, by = int(blockIdx.y) * 8;
    unsigned bits = WALTZ::sparse::bands<false>(proof, bx, by, z, 8, 1, n.z);
    int x = bx + 2 * lane - 4;
    T e0[8], o0[8], e1[8], o1[8];
    if (bits) {
        int a = plane_sample<64, true>(x, n.x), b = plane_sample<64, true>(x + 1, n.x);
        size_t base = size_t(z) * n.x * n.y;
        auto h = src.base + base;
        auto l = src.low ? src.low + base : h;
        if (bits == 1) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned i = plane_sample<16, true>(by + 2 * j - 4, n.y) * n.x;
                T el = j ? l[i + a] : T(0), ol = T(0);
                if (j) WALTZ::sparse::synth_low(el, ol);
                e0[j] = el;
                e1[j] = ol;
                o0[j] = o1[j] = T(0);
            }
        } else if (bits == 15) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned i = plane_sample<16, true>(by + 2 * j - 4, n.y) * n.x;
                unsigned k = plane_sample<16, true>(by + 2 * j - 3, n.y) * n.x;
                T el = j ? l[i + a] : T(0), ol = j ? h[i + b] : T(0), eh = h[k + a], oh = h[k + b];
                if (j) synthesis_x(el, ol);
                synthesis_x(eh, oh);
                e0[j] = el;
                e1[j] = ol;
                o0[j] = eh;
                o1[j] = oh;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned i = plane_sample<16, true>(by + 2 * j - 4, n.y) * n.x;
                unsigned k = plane_sample<16, true>(by + 2 * j - 3, n.y) * n.x;
                T el = (bits & 1) && j ? l[i + a] : T(0), ol = (bits & 2) && j ? h[i + b] : T(0);
                T eh = (bits & 4) ? h[k + a] : T(0), oh = (bits & 8) ? h[k + b] : T(0);
                if (j && (bits & 3)) synthesis_x(el, ol);
                if (bits & 12) synthesis_x(eh, oh);
                e0[j] = el;
                e1[j] = ol;
                o0[j] = eh;
                o1[j] = oh;
            }
        }
        warp97::lift_inverse(e0, o0);
        warp97::lift_inverse(e1, o1);
    }
    if (lane < 2 || lane >= 30 || x >= n.x) return;
#pragma unroll
    for (int j = 2; j < 6; ++j) {
        int y = by + 2 * j - 4;
        if (y < n.y) {
            size_t off = src.index(x, y, z);
            dst(bits ? e0[j] : T(0), off);
            if (x + 1 < n.x) dst(bits ? e1[j] : T(0), off + 1);
            if (y + 1 < n.y) {
                dst(bits ? o0[j] : T(0), off + n.x);
                if (x + 1 < n.x) dst(bits ? o1[j] : T(0), off + n.x + 1);
            }
        }
    }
}

template <class T, class Emit, class Stream> inline void start_sparse_xy(Read<T> src, dim3 n, Emit dst, Stream st) {
    const int w = n.z == 1 ? 2 : 4;
    dim3 g(n.z == 1 ? (n.x + 56 * w - 1) / (56 * w) : (n.x + 55) / 56, (n.y + 7) / 8, (n.z + w - 1) / w);
    sparse_xy<T><<<g, 32 * w, 0, st>>>(src, n, dst, WALTZ::sparse::input);
}

// Native 2D uses only XY levels. The last level still emits quantized coefficients.
template <class T, bool Regular>
void dwt2d(const T* input, T* a, T* b, dim3 full, int levels, gpu::Stream stream) {
    if (!levels) {
        identity<T, true><<<(size_t(full.x) * full.y + 255) / 256, 256, 0, stream>>>(
            Read<T>{input, nullptr, full, dim3(0, 0, 0)}, full, Quant<T, Regular>{nullptr, full, full, false, true});
        return;
    }
    dim3 active = full;
    for (int level = 0; level < levels; ++level) {
        T* next = (level & 1) ? a : b;
        launch_xy<false>(Read<T>{input, nullptr, full, dim3(0, 0, 0)}, active,
                         Quant<T, Regular>{next, full, active, false, level + 1 == levels}, stream);
        input = next;
        active = shrink(active, 2);
    }
}

template <CoefficientLayout Layout, class T, class Final>
void idwt2d(T* coefficients, T* a, T* b, dim3 full, int levels, Final final, gpu::Stream stream) {
    if (!levels) {
        identity<T, false><<<(size_t(full.x) * full.y + 255) / 256, 256, 0, stream>>>(
            Read<T>{coefficients, nullptr, full, dim3(0, 0, 0)}, full, final);
        return;
    }
    dim3 sizes[CDF97_MAX_LEVELS];
    sizes[0] = full;
    for (int level = 1; level < levels; ++level)
        sizes[level] = shrink(sizes[level - 1], 2);

    Read<T> read{coefficients, nullptr, full, dim3(0, 0, 0)};
    for (int level = levels - 1; level > 0; --level) {
        T* dst = (level & 1) ? a : b;
        launch_xy<true>(read, sizes[level], Store<T>{dst}, stream);
        read.low = dst;
        read.low_dims = sizes[level];
    }
    if (Layout == CoefficientLayout::Decode && WALTZ::sparse::input.live)
        start_sparse_xy(read, full, final, stream);
    else
        launch_xy<true>(read, full, final, stream);
}

template <class T, bool Regular>
void dwt3d(const T* input, T* a, T* b, T* coefficients, dim3 full, int lxy, int lz, bool dyadic, gpu::Stream stream) {
    // Dyadic transforms XYZ together. Plane finishes Z before the XY pyramid.
    const T* current = input;
    if (dyadic) {
        dim3 active = full;
        for (int l = 0; l < lxy; ++l) {
            T* next = (l & 1) ? b : a;
            constexpr int Z = std::is_same_v<T, float> ? 8 : 4;
            const dim3 grid((active.x + 55) / 56, (active.y + 7) / 8, (active.z + Z - 1) / Z);
            const auto emit = Quant<T, Regular>{next, full, active, true, l + 1 == lxy};
            if (l == 0 && lxy > 1) {
                // Fine detail coefficients and the working low band occupy disjoint octants.
                const auto fine = Quant<T, Regular, true>{a, full, active, true, false};
                // Keep the original coalesced, regular FP32 path. Reuse
                // eight XY planes on partial bricks and on double precision.
                if ((!Regular || std::is_same_v<T, double>) && active.x >= 64 && active.y >= 16 && active.z >= Z &&
                    active.z <= 65535u * Z && grid.y <= 65535)
                    halo3d::slide_f<Z>
                        <<<dim3(grid.x, grid.y, (grid.z + 3) / 4), 256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(
                            current, active.x, active.y, active.z, fine, 4);
                else
                    halo3d::forward<Z><<<grid, 256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(current, active.x, active.y,
                                                                                            active.z, fine);
            } else if (l == 0)
                halo3d::forward<Z>
                    <<<grid, 256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(current, active.x, active.y, active.z, emit);
            else
                forward_xyz<Z><<<grid, 256, 56 * 8 * (Z + 8) * sizeof(T), stream>>>(
                    Read<T>{current, nullptr, full, dim3(0, 0, 0)}, active, emit);
            current = next;
            active = shrink(active, 3);
        }
    } else {
        // Keep Z subbands in a. Alternate low-band buffers so a CTA
        // never overwrites a neighboring tile's halo.
        dim3 active = full;
        if (on_chip_pyramid<T>(lz)) {
            plane_pyramid<false><<<(full.x * full.y + 31) / 32, 64, pyramid_elements(full.z) * sizeof(T), stream>>>(
                input, full, lz, Store<T>{a});
        } else
            for (int l = 0; l < lz; ++l) {
                if (std::is_same_v<T, float> && l + 1 < lz && active.z <= 128 && active.z >= 4) {
                    T* lo2 = (l & 1) ? b : coefficients;
                    pairz<false, 64, T><<<(active.x * active.y + 63) / 64, 64, 0, stream>>>(
                        current, current, a, active, ZSplit<T>{a, lo2, int((active.z + 3) / 4), l + 2 == lz});
                    active = shrink(shrink(active, 1), 1);
                    current = lo2;
                    ++l;
                    continue;
                }
                T* next = (l & 1) ? coefficients : b;
                constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
                zline<Z, T, false, ZSplit<T>, 32>
                    <<<dim3((active.x * active.y + 255) / 256, (active.z + 31) / 32), 256, 0, stream>>>(
                        Read<T>{current, nullptr, full, dim3(0, 0, 0)}, active,
                        ZSplit<T>{a, next, int((active.z + 1) / 2), l + 1 == lz});
                current = next;
                active = shrink(active, 1);
            }
        current = lz ? a : input;
        active = full;
        for (int l = 0; l < lxy; ++l) {
            T* next = (l & 1) ? a : b;
            launch_xy<false>(Read<T>{current, nullptr, full, dim3(0, 0, 0)}, active,
                             Quant<T, Regular>{next, full, active, false, l + 1 == lxy}, stream);
            current = next;
            active = shrink(active, 2);
        }
    }
    if (lxy == 0) {
        identity<T, true><<<(size_t(full.x) * full.y * full.z + 255) / 256, 256, 0, stream>>>(
            Read<T>{current, nullptr, full, dim3(0, 0, 0)}, full, Quant<T, Regular>{nullptr, full, full, false, true});
    }
}

// The last level writes the output or checks it against the input for PWE.
template <CoefficientLayout Layout, class T, class Final>
void idwt3d(T* coefficients, T* a, T* b, dim3 full, int lxy, int lz, bool dyadic, Final final, gpu::Stream stream) {
    dim3 sizes[CDF97_MAX_LEVELS];
    dim3 active = full;
    for (int l = 0; l < lxy; ++l) {
        sizes[l] = active;
        active = shrink(active, dyadic ? 3 : 2);
    }
    const T* previous = nullptr;
    if (dyadic) {
        // Quantization and fused WZP decode place the fine details and the
        // coarser coefficients in separate existing workspaces. The penultimate
        // level can now write its full result directly to the fine low octant.
        T* fine = (Layout == CoefficientLayout::Compression && lxy > 1) ? a : coefficients;
        const T* coarse = Layout == CoefficientLayout::Compression ? coefficients : a;
        if constexpr (Layout == CoefficientLayout::Contiguous) {
            // A standalone transform may receive a single conventional coefficient
            // array. Stage its coarse octant before any synthesis writes to it.
            if (lxy > 1) {
                const dim3 low = sizes[1];
                const size_t row_bytes = size_t(full.x) * sizeof(T);
                cudaMemcpy3DParms copy{};
                copy.srcPtr = make_cudaPitchedPtr(coefficients, row_bytes, row_bytes, full.y);
                copy.dstPtr = make_cudaPitchedPtr(a, row_bytes, row_bytes, full.y);
                copy.extent = make_cudaExtent(size_t(low.x) * sizeof(T), low.y, low.z);
                copy.kind = cudaMemcpyDeviceToDevice;
                const cudaError_t status = cudaMemcpy3DAsync(&copy, stream);
                if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            }
        }
        for (int l = lxy - 1; l >= 1; --l) {
            const Read<T> read{coarse, previous, full, l + 1 < lxy ? sizes[l + 1] : dim3(0, 0, 0)};
            T* dst = (l & 1) ? fine : b;
            launch_inverse_xyz(read, sizes[l], Store<T>{dst}, stream);
            previous = dst;
        }
        auto proof = WALTZ::sparse::input;
        bool sparse = proof.live != nullptr;
        if constexpr (Layout == CoefficientLayout::Decode)
            if (sparse && lxy > 1) {
                constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
                const int step =
                    (std::is_same_v<T, float> && (Layout != CoefficientLayout::Compression || ((full.x | full.y) & 15u))) ? 2 : 1;
                constexpr int bytes = 65536;
                static thread_local int configured = -1;
                int id;
                cudaGetDevice(&id);
                if (configured != id) {
                    auto e = cudaFuncSetAttribute(halo3d::skip_i<Z, T, Final>,
                                                  cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
                    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
                    configured = id;
                }
                halo3d::skip_i<Z>
                    <<<dim3((full.x + 55) / 56, (full.y + step * 8 - 1) / (step * 8), (full.z + Z - 1) / Z), 512, bytes,
                       stream>>>(fine, full.x, full.y, full.z, final, step, proof);
                return;
            }
        if constexpr (std::is_same_v<T, float>) {
            // Avoid crowding out concurrent lossless work on complete XY
            // bricks. The decoder has no concurrent encoder in this stage.
            constexpr bool repair = Layout == CoefficientLayout::Compression;
            const bool slide = !repair || ((full.x | full.y) & 15u);
            if (slide && lxy && full.x >= 64 && full.y >= 64 && full.z >= 64 && full.y <= 65535 * 8 &&
                full.z <= 65535 * 8) {
                constexpr int Z = 16, bytes = 65536;
                static thread_local int prev_gpu = -1;
                int gpu;
                cudaGetDevice(&gpu);
                if (prev_gpu != gpu) {
                    auto status = cudaFuncSetAttribute(halo3d::slide_i<Z, T, Final>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
                    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
                    prev_gpu = gpu;
                }
                halo3d::slide_i<Z>
                    <<<dim3((full.x + 55) / 56, (full.y + 15) / 16, (full.z + Z - 1) / Z), 512, bytes, stream>>>(
                        fine, full.x, full.y, full.z, final, 2);
                return;
            }
        }
        // Preserve both existing sparse and sliding kernels. Replace only
        // the original non-sliding, finest-level verification pass.
        if constexpr (Layout == CoefficientLayout::Compression) {
            if (lxy && full.x >= 64 && full.y >= 64 && full.z >= 64 && full.y <= 65535 * 8 && full.z <= 65535 * 8) {
                constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
                constexpr int R = 8;
                halo3d::bridge<Z, R><<<dim3((full.x + 55) / 56, (full.y + 8 * R - 1) / (8 * R), (full.z + Z - 1) / Z),
                                       32 * Z, 0, stream>>>(fine, full.x, full.y, full.z, final);
                return;
            }
        }
        if (lxy) launch_finest(fine, full, final, stream);
    } else {
        bool invertAll = lxy && try_cascade<true>(Read<T>{coefficients, nullptr, full, dim3(0, 0, 0)}, full, lz, final,
                                                  stream, true);
        for (int l = lxy - 1; l >= 0; --l) {
            const auto read = Read<T>{coefficients, previous, full, l + 1 < lxy ? sizes[l + 1] : dim3(0, 0, 0)};
            // When Z follows, keep its immutable full-volume input in a.
            T* dst = (lz && !invertAll) ? ((l & 1) ? b : a) : ((l & 1) ? a : b);
            const dim3 n = sizes[l];
            if (invertAll && l == 0 && try_cascade<true>(read, n, lz, final, stream)) return;
            if (Layout == CoefficientLayout::Decode && l == 0 && WALTZ::sparse::input.live) {
                if (!lz)
                    start_sparse_xy(read, n, final, stream);
                else
                    start_sparse_xy(read, n, Store<T>{dst}, stream);
            } else if (l == 0 && !lz)
                launch_xy<true>(read, n, final, stream);
            else
                launch_xy<true>(read, n, Store<T>{dst}, stream);
            previous = dst;
        }
        T* zbase = lxy ? a : coefficients;
        T* aux = lxy ? coefficients : a;
        active = full;
        for (int l = 0; l < lz; ++l) {
            sizes[l] = active;
            active = shrink(active, 1);
        }
        previous = nullptr;
        if (on_chip_pyramid<T>(lz)) {
            plane_pyramid<true><<<(full.x * full.y + 31) / 32, 64, pyramid_elements(full.z) * sizeof(T), stream>>>(
                zbase, full, lz, final);
        } else
            for (int l = lz - 1; l >= 0; --l) {
                if (std::is_same_v<T, float> && l >= 1 && sizes[l].z <= 64 && sizes[l - 1].z >= 4) {
                    T* out = (l & 1) ? b : aux;
                    const T* low = previous ? previous : zbase;
                    if (l == 1)
                        pairz<true, 64, T>
                            <<<(full.x * full.y + 63) / 64, 64, 0, stream>>>(zbase, low, zbase, sizes[l - 1], final);
                    else
                        pairz<true, 64, T><<<(full.x * full.y + 63) / 64, 64, 0, stream>>>(zbase, low, zbase,
                                                                                           sizes[l - 1], Store<T>{out});
                    previous = out;
                    --l;
                    continue;
                }
                const auto read = Read<T>{zbase, previous, full, l + 1 < lz ? sizes[l + 1] : dim3(0, 0, 0)};
                T* dst = (l & 1) ? aux : b;
                const dim3 n = sizes[l];
                constexpr int Z = std::is_same_v<T, float> ? 16 : 8;
                const dim3 grid((n.x * n.y + 255) / 256, (n.z + 31) / 32);
                if (l == 0)
                    zline<Z, T, true, Final, 32><<<grid, 256, 0, stream>>>(read, n, final);
                else
                    zline<Z, T, true, Store<T>, 32><<<grid, 256, 0, stream>>>(read, n, Store<T>{dst});
                previous = dst;
            }
    }
    if (lxy == 0 && lz == 0)
        identity<T, false><<<(size_t(full.x) * full.y * full.z + 255) / 256, 256, 0, stream>>>(
            Read<T>{coefficients, nullptr, full, dim3(0, 0, 0)}, full, final);
}

template void dwt2d<float, true>(const float*, float*, float*, dim3, int, gpu::Stream);
template void dwt3d<float, true>(const float*, float*, float*, float*, dim3, int, int, bool, gpu::Stream);
template void dwt2d<float, false>(const float*, float*, float*, dim3, int, gpu::Stream);
template void dwt3d<float, false>(const float*, float*, float*, float*, dim3, int, int, bool, gpu::Stream);
template void idwt2d<CoefficientLayout::Compression>(float*, float*, float*, dim3, int,
                                                   native_repairs::Emit<float>, gpu::Stream);
template void idwt3d<CoefficientLayout::Compression>(float*, float*, float*, dim3, int, int, bool,
                                                   native_repairs::Emit<float>, gpu::Stream);
template void idwt2d<CoefficientLayout::Decode>(float*, float*, float*, dim3, int, Store<float>, gpu::Stream);
template void idwt3d<CoefficientLayout::Decode>(float*, float*, float*, dim3, int, int, bool,
                                                   Store<float>, gpu::Stream);

template void dwt2d<double, true>(const double*, double*, double*, dim3, int, gpu::Stream);
template void dwt3d<double, true>(const double*, double*, double*, double*, dim3, int, int, bool, gpu::Stream);
template void dwt2d<double, false>(const double*, double*, double*, dim3, int, gpu::Stream);
template void dwt3d<double, false>(const double*, double*, double*, double*, dim3, int, int, bool, gpu::Stream);
template void idwt2d<CoefficientLayout::Compression>(double*, double*, double*, dim3, int,
                                                   native_repairs::Emit<double>, gpu::Stream);
template void idwt3d<CoefficientLayout::Compression>(double*, double*, double*, dim3, int, int, bool,
                                                   native_repairs::Emit<double>, gpu::Stream);
template void idwt2d<CoefficientLayout::Decode>(double*, double*, double*, dim3, int, Store<double>, gpu::Stream);
template void idwt3d<CoefficientLayout::Decode>(double*, double*, double*, dim3, int, int, bool, Store<double>,
                                              gpu::Stream);

#ifdef WALTZ_BUILD_TESTS
template void idwt2d<CoefficientLayout::Contiguous>(float*, float*, float*, dim3, int, Store<float>, gpu::Stream);
template void idwt3d<CoefficientLayout::Contiguous>(float*, float*, float*, dim3, int, int, bool, Store<float>,
                                                  gpu::Stream);
template void idwt2d<CoefficientLayout::Contiguous>(double*, double*, double*, dim3, int, Store<double>, gpu::Stream);
template void idwt3d<CoefficientLayout::Contiguous>(double*, double*, double*, dim3, int, int, bool, Store<double>,
                                                  gpu::Stream);
#endif

} // namespace WALTZ::allhalo
