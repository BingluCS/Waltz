#pragma once
#include <stdexcept>
#include <type_traits>
#include "quant_params.cuh"
#include "halo3d.cuh"
#include "dyadic_wave64.cuh"
#include "plane_z.cuh"

// All-level native halo/lifting implementation. The dyadic schedule transforms
// XYZ at each level. Plane keeps all Z levels followed by all XY levels (and
// the exact reverse schedule for synthesis).
#include "sliding_halo.cuh"
namespace WALTZ::allhalo {
using namespace warp97;

template<class T> struct Read {
    const T* base;
    const T* low;
    dim3 full, low_dims;
    __device__ __forceinline__ size_t index(int x,int y,int z) const {
        // The archive stores indices in 32 bits and validates the element count.
#if WALTZ_DCU_TUNED
        return (unsigned(z)*full.y+unsigned(y))*full.x+unsigned(x);
#else
        return (size_t(z)*full.y+y)*full.x+x;
#endif
    }
    __device__ __forceinline__ T get(int x,int y,int z) const {
        const size_t at=index(x,y,z);
        // The previous inverse level owns only this low-frequency rectangle.
        // Untouched high bands remain in the immutable coefficient array.
        if(low && x<int(low_dims.x) && y<int(low_dims.y) && z<int(low_dims.z)) return low[at];
        return base[at];
    }
};
template<class T> struct Store {
    T* output;
    __device__ __forceinline__ void pair(T left,T right,size_t at) const {
        if constexpr (std::is_same_v<T,float>) {
            if ((reinterpret_cast<uintptr_t>(output+at)&7u)==0) {
                *reinterpret_cast<float2*>(output+at)=make_float2(left,right);
                return;
            }
        }
        output[at]=left;
        output[at+1]=right;
    }
    __device__ __forceinline__ void operator()(T v,size_t i) const {output[i]=v;}
    __device__ __forceinline__ void operator()(T v,size_t i,int,int,int) const {output[i]=v;}
};
template<class T,bool Regular,bool FineTarget=false> struct Quant {
    T* low;
    dim3 full, active;
    bool include_z;
    bool last;
    __device__ __forceinline__ void operator()(T v,size_t at,int x,int y,int z) const {
        if(last || x>=int((active.x+1)/2) || y>=int((active.y+1)/2) ||
           (include_z && z>=int((active.z+1)/2)))
            CDF97::quantization<Regular,T,FineTarget>(v,at,x,y,z,full,low);
        else low[at]=v;
    }
};
template<class T> struct ZSplit {
    T* bands;
    T* low;
    int low_z;
    bool last;
    __device__ __forceinline__ void operator()(T v,size_t at,int,int,int z) const {
        if(last || z>=low_z) bands[at]=v; else low[at]=v;
    }
};
template<int Z,class T,class Emit> __global__ void forward_xyz(Read<T> src,dim3 n,Emit emit) {
    extern __shared__ __align__(16) unsigned char memory[];
    T* sm=reinterpret_cast<T*>(memory);
    constexpr int P=Z/2+4,XY=56*8;
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const int ix=int(blockIdx.x)*56+2*lane-4,iy=int(blockIdx.y)*8-4,z0=int(blockIdx.z)*Z-4;
    const int x0=halo3d::mirror(ix,n.x),x1=halo3d::mirror(ix+1,n.x);
    for(int k=warp;k<Z+8;k+=blockDim.x/32) {
        const int z=halo3d::mirror(z0+k,n.z);
        T e0[8],o0[8],e1[8],o1[8];
        #pragma unroll
        for(int j=0;j<8;++j) {
            const int y0=halo3d::mirror(iy+2*j,n.y),y1=halo3d::mirror(iy+2*j+1,n.y);
            e0[j]=src.get(x0,y0,z);e1[j]=src.get(x1,y0,z);
            o0[j]=src.get(x0,y1,z);o1[j]=src.get(x1,y1,z);
        }
        analysis_y(e0,o0);analysis_y(e1,o1);
        #pragma unroll
        for(int j=2;j<6;++j) {
            T ll=e0[j]*Constants<T>::K,hl=e1[j]*Constants<T>::K;
            T lh=o0[j]*(-Constants<T>::IK),hh=o1[j]*(-Constants<T>::IK);
            analysis_x<true>(ll,hl);analysis_x<true>(lh,hh);
            if(lane>=2 && lane<30) {
                const int at=k*XY+(j-2)*56+lane-2;
                sm[at]=ll;sm[at+28]=hl;sm[at+4*56]=lh;sm[at+4*56+28]=hh;
            }
        }
    }
    __syncthreads();
    for(int c=threadIdx.x;c<XY;c+=blockDim.x) {
        const int ry=c/56,rx=c%56;
        const int px=int(blockIdx.x)*56+2*(rx%28)+rx/28,py=int(blockIdx.y)*8+2*(ry%4)+ry/4;
        if(px>=n.x || py>=n.y)continue;
        const int x=px/2+(px%2?(n.x+1)/2:0),y=py/2+(py%2?(n.y+1)/2:0);
        T e[P],o[P];
        #pragma unroll
        for(int j=0;j<P;++j){e[j]=sm[2*j*XY+c];o[j]=sm[(2*j+1)*XY+c];}
        halo3d::az(e,o);
        #pragma unroll
        for(int j=2;j<P-2;++j) {
            const int p=z0+2*j,z=p/2,zh=(n.z+1)/2+z;
            if(p<n.z)emit(e[j],src.index(x,y,z),x,y,z);
            if(p+1<n.z)emit(o[j],src.index(x,y,zh),x,y,zh);
        }
    }
}

template<int Z,class T,class Emit,bool SingleFold=false> __global__ __launch_bounds__(WALTZ_DCU_TUNED ? 512 : 256) void inverse_xyz(Read<T> src,dim3 n,Emit emit) {
    extern __shared__ __align__(16) unsigned char memory[];
    T* sm=reinterpret_cast<T*>(memory);
    constexpr int P=Z/2+4,XY=64*16;
    const int xb=int(blockIdx.x)*56-4,yb=int(blockIdx.y)*8-4,zb=int(blockIdx.z)*Z-4;
    const size_t plane = size_t(src.full.x) * src.full.y;
    // Reuse the unconsumed first even Y row of each Z slice for addressing.
    // The input element-count limit permits 32-bit offsets in the FP64 kernel.
    using AxisOffset = std::conditional_t<std::is_same_v<T, double>, uint32_t, size_t>;
    auto* rows = reinterpret_cast<AxisOffset*>(sm);
    auto plane_offset = [sm](unsigned i) -> AxisOffset& {
        return reinterpret_cast<AxisOffset*>(sm + (1 + i / 16) * XY)[i % 16];
    };
    if (threadIdx.x < 16)
        rows[threadIdx.x] = size_t(halo3d::inverse_coeff<SingleFold>(yb + int(threadIdx.x), n.y)) * src.full.x;
    if (threadIdx.x < Z + 8)
        plane_offset(threadIdx.x) = size_t(halo3d::inverse_coeff<SingleFold>(zb + int(threadIdx.x), n.z)) * plane;
    __syncthreads();
    // Each warp reads a contiguous low-X or high-X row. Keep that layout
    // in shared memory so the XY shuffles load both bands at unit stride.
    // The first even Y coefficient cannot reach the four retained synthesis
    // pairs. Its adjacent odd row still feeds the first inverse lifting step.
    for(int c=threadIdx.x+64;c<XY;c+=blockDim.x) {
        const int x=halo3d::inverse_coeff<SingleFold>(xb+2*(c%32)+(c%64)/32,n.x);
        const auto row = rows[c/64];
        const auto at = row + x;
        const T* low_xy = src.low && x < int(src.low_dims.x) && row < size_t(src.low_dims.y) * src.full.x
                        ? src.low : src.base;
        const size_t low_end = size_t(src.low_dims.z) * plane;
        T e[P],o[P];
        #pragma unroll
        for(int j=0;j<P;++j) {
            const auto even = plane_offset(2*j), odd = plane_offset(2*j+1);
            e[j] = (even < low_end ? low_xy : src.base)[even + at];
            o[j] = (odd < low_end ? low_xy : src.base)[odd + at];
        }
        halo3d::sz(e,o);
        #pragma unroll
        for(int j=2;j<P-2;++j){sm[(2*j-4)*XY+c]=e[j];sm[(2*j-3)*XY+c]=o[j];}
    }
    __syncthreads();
    const int lane=threadIdx.x%32,warp=threadIdx.x/32,x=xb+2*lane;
    for(int k=warp;k<Z;k+=blockDim.x/32) {
        const int z=zb+4+k;if(z>=n.z)continue;
        T e0[8],o0[8],e1[8],o1[8];
        #pragma unroll
        for(int j=0;j<8;++j) {
            const int at=k*XY+2*j*64+lane;
            T el = j ? sm[at] : T(0), ol = j ? sm[at+32] : T(0);
            T eh = sm[at+64], oh = sm[at+96];
            synthesis_x<true>(el,ol);synthesis_x<true>(eh,oh);
            e0[j]=el;e1[j]=ol;o0[j]=eh;o1[j]=oh;
        }
        synthesis_y(e0,o0);synthesis_y(e1,o1);
        #pragma unroll
        for(int j=2;j<6;++j) {
            const int y=yb+2*j;
            if(lane>=2 && lane<30 && x<n.x) {
                if(y<n.y){emit(e0[j],src.index(x,y,z));if(x+1<n.x)emit(e1[j],src.index(x+1,y,z));}
                if(y+1<n.y){emit(o0[j],src.index(x,y+1,z));if(x+1<n.x)emit(o1[j],src.index(x+1,y+1,z));}
            }
        }
    }
}

// The tile origin is inside the active axis and its halo is bounded by
// TileExtent. Short axes use periodic reflection for repeated folds.
template<int TileExtent,bool Inverse>
__device__ __forceinline__ int plane_sample(int p,int n) {
    int r;
    if (n >= TileExtent) {
        const int u=abs(p);
        r=min(u,2*(n-1)-u);
    } else {
        r=halo3d::periodic_mirror(p,n);
    }
    if constexpr (Inverse) return r/2 + ((p&1) ? (n+1)/2 : 0);
    return r;
}

template<class T,bool Inverse,class Emit,bool FlatGrid=false> __global__ void xy(Read<T> src,dim3 n,Emit emit) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int warps = blockDim.x / 32;
    int tile_x = blockIdx.x, tile_y = blockIdx.y;
    int z = int(blockIdx.z) * warps + warp;
#if WALTZ_DCU_TUNED
    // Two adjacent XY tiles fill a physical wave when Z has only one plane.
    if (n.z == 1) {
        const unsigned pairs = ((n.x + 55) / 56 + 1) / 2;
        tile_x = 2 * int(FlatGrid ? blockIdx.x % pairs : blockIdx.x) + warp;
        if constexpr (FlatGrid) tile_y = blockIdx.x / pairs;
        z = 0;
    } else
#endif
    if constexpr (FlatGrid) {
        const unsigned columns = (n.x + 55) / 56;
        tile_x = blockIdx.x % columns;
        tile_y = blockIdx.x / columns;
    } else if constexpr (!Inverse || WALTZ_DCU_TUNED) {
        // Transpose the warp mapping inside complete axis-by-Z groups. Adjacent
        // warps read overlapping halo rows/columns. Partial groups retain the
        // original one-to-one mapping and the original legal grid dimensions.
        const int group = int(blockIdx.x) / warps * warps;
        const int first_z = int(blockIdx.z) * warps;
        if (group + warps <= int(gridDim.x) && first_z + warps <= int(n.z)) {
            tile_x = group + warp;
            z = first_z + int(blockIdx.x) - group;
        }
    }
    using Offset = std::conditional_t<WALTZ_DCU_TUNED, uint32_t, size_t>;
    __shared__ Offset inverse_rows[16];
    if constexpr (Inverse) {
        if (threadIdx.x < 16) {
            const int y = tile_y * 8 - 4 + int(threadIdx.x);
            inverse_rows[threadIdx.x] = size_t(plane_sample<16,true>(y, n.y)) * src.full.x;
        }
        __syncthreads();
    }
    if (z >= int(n.z) || tile_x * 56 >= int(n.x)) return;
    const int xb = tile_x*56-4, yb=tile_y*8-4, x=xb+2*lane;
    const int x0=plane_sample<64,Inverse>(x,n.x), x1=plane_sample<64,Inverse>(x+1,n.x);
    const size_t offset=size_t(z)*src.full.x*src.full.y;
    const T* base=src.base+offset;
    // XY lifting keeps Z fixed. Only even X / even Y reads belong to the
    // previous low quadrant, including after parity-preserving reflection.
    const T* low=Inverse && src.low ? src.low+offset : base;
    // Forward row loads share a contiguous, aligned pair in every interior tile.
    const bool paired = WALTZ_DCU_TUNED && !Inverse && xb >= 0 && xb + 64 <= int(n.x) &&
                        !(src.full.x & 1) && !(reinterpret_cast<uintptr_t>(base) % (2*sizeof(T)));
    T e0[8],o0[8],e1[8],o1[8];
    #pragma unroll
    for(int j=0;j<8;++j) {
        const Offset row0=Inverse ? inverse_rows[2*j] : size_t(plane_sample<16,Inverse>(yb+2*j,n.y))*src.full.x;
        const Offset row1=Inverse ? inverse_rows[2*j+1] : size_t(plane_sample<16,Inverse>(yb+2*j+1,n.y))*src.full.x;
        if (paired) {
            using Pair = std::conditional_t<std::is_same_v<T,float>,float2,double2>;
            const Pair a = *reinterpret_cast<const Pair*>(base + row0 + x);
            const Pair b = *reinterpret_cast<const Pair*>(base + row1 + x);
            e0[j]=a.x; e1[j]=a.y; o0[j]=b.x; o1[j]=b.y;
        } else {
            e0[j]=low[row0+x0]; e1[j]=base[row0+x1];
            o0[j]=base[row1+x0]; o1[j]=base[row1+x1];
        }
        if constexpr(Inverse){synthesis_x(e0[j],e1[j]);synthesis_x(o0[j],o1[j]);}
    }
    if constexpr(Inverse){synthesis_y(e0,o0);synthesis_y(e1,o1);}
    else {analysis_y(e0,o0);analysis_y(e1,o1);}
    #pragma unroll
    for(int j=2;j<6;++j) {
        const int y=yb+2*j;
        if constexpr(Inverse) {
            if(lane>=2 && lane<30 && x<n.x) {
                if(y<n.y){emit(e0[j],src.index(x,y,z));if(x+1<n.x)emit(e1[j],src.index(x+1,y,z));}
                if(y+1<n.y){emit(o0[j],src.index(x,y+1,z));if(x+1<n.x)emit(o1[j],src.index(x+1,y+1,z));}
            }
        } else {
            T ll=e0[j]*Constants<T>::K,hl=e1[j]*Constants<T>::K;
            T lh=o0[j]*(-Constants<T>::IK),hh=o1[j]*(-Constants<T>::IK);
            analysis_x(ll,hl);analysis_x(lh,hh);
            if(lane>=2 && lane<30 && x<n.x) {
                const int ox=x/2,hx=(n.x+1)/2+ox,oy=y/2,hy=(n.y+1)/2+oy;
                if(y<n.y){emit(ll,src.index(ox,oy,z),ox,oy,z);if(x+1<n.x)emit(hl,src.index(hx,oy,z),hx,oy,z);}
                if(y+1<n.y){emit(lh,src.index(ox,hy,z),ox,hy,z);if(x+1<n.x)emit(hh,src.index(hx,hy,z),hx,hy,z);}
            }
        }
    }
}

// One warp covers a plane tile. Linearize very tall planes when their tile
// count exceeds CUDA's grid.y limit, keeping the usual 3D warp mapping intact.
template<bool Inverse, class T, class Emit>
inline void launch_xy(Read<T> source, dim3 n, Emit emit, hipStream_t stream) {
    const unsigned columns = (n.x + 55) / 56, rows = (n.y + 7) / 8;
#if WALTZ_DCU_TUNED
    if (n.z == 1) {
        const unsigned pairs = (columns + 1) / 2;
        if (rows > 65535)
            xy<T,Inverse,Emit,true><<<pairs * rows, 64, 0, stream>>>(source, n, emit);
        else
            xy<T,Inverse><<<dim3(pairs, rows), 64, 0, stream>>>(source, n, emit);
        return;
    }
#endif
    if (n.z == 1 && rows > 65535) {
        xy<T,Inverse,Emit,true><<<columns * rows, 32, 0, stream>>>(source, n, emit);
        return;
    }
    const unsigned warps = n.z == 1 ? 1 : 4;
    xy<T,Inverse><<<dim3(columns, rows, (n.z + warps - 1) / warps), 32 * warps, 0, stream>>>(
        source, n, emit);
}

template<int Z,class T,bool Inverse,class Emit,int Step=Z> __global__ void zline(Read<T> src,dim3 n,Emit emit) {
    const unsigned col=blockIdx.x*blockDim.x+threadIdx.x;
    const size_t plane=size_t(n.x)*n.y;
    // All columns in a CTA reference the same reflected Z planes.
    using Offset = std::conditional_t<WALTZ_DCU_TUNED, uint32_t, size_t>;
    __shared__ Offset even_plane[Step/2+4],odd_plane[Step/2+4];
    if(threadIdx.x<Step/2+4) {
        const int sample=int(blockIdx.y)*Step-4+2*threadIdx.x;
        even_plane[threadIdx.x]=size_t(plane_sample<Step+4,Inverse>(sample,n.z))*plane;
        odd_plane[threadIdx.x]=size_t(plane_sample<Step+4,Inverse>(sample+1,n.z))*plane;
    }
    __syncthreads();
    if(col>=plane)return;
    const int x=col%n.x,y=col/n.x;
    // Plane Z passes always cover the full XY grid. A reflected even sample
    // addresses the low Z band, and an odd sample always addresses the base.
    const T* low=Inverse && src.low ? src.low : src.base;
    constexpr int P=Z/2+4;
    // Adjacent lifting microtiles share the four pairs of input halo.
    static_assert(Step % Z == 0);
    T carry_e[4],carry_o[4];
    #pragma unroll 1
    for(int slice=0;slice<Step/Z;++slice) {
        const int start=int(blockIdx.y)*Step+slice*Z;
        if(start>=n.z)break;
        const int zb=start-4;
        T e[P],o[P];
        #pragma unroll
        for(int j=0;j<P;++j) {
            if(j<4 && slice) {
                e[j]=carry_e[j];
                o[j]=carry_o[j];
                continue;
            }
            const int pair=slice*(Z/2)+j;
            e[j]=low[even_plane[pair]+col];
            o[j]=src.base[odd_plane[pair]+col];
        }
        #pragma unroll
        for(int t=0;t<4;++t) {carry_e[t]=e[P-4+t];carry_o[t]=o[P-4+t];}
        if constexpr(Inverse)halo3d::sz(e,o);else halo3d::az(e,o);
        #pragma unroll
        for(int j=2;j<P-2;++j) {
            const int z=zb+2*j;
            if constexpr(Inverse) {
                if(z<n.z)emit(e[j],size_t(z)*plane+col);
                if(z+1<n.z)emit(o[j],size_t(z+1)*plane+col);
            } else {
                const int l=z/2,h=(n.z+1)/2+l;
                if(z<n.z)emit(e[j],size_t(l)*plane+col,x,y,l);
                if(z+1<n.z)emit(o[j],size_t(h)*plane+col,x,y,h);
            }
        }
    }
}
template<class T,bool Forward,class Emit> __global__ void identity(Read<T> src,dim3 n,Emit emit) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=size_t(n.x)*n.y*n.z)return;
    const int x=i%n.x,y=(i/n.x)%n.y,z=i/(size_t(n.x)*n.y);
    if constexpr(Forward)emit(src.get(x,y,z),src.index(x,y,z),x,y,z);
    else emit(src.get(x,y,z),src.index(x,y,z));
}

inline dim3 shrink(dim3 d,int axes){if(axes!=1){d.x=(d.x+1)/2;d.y=(d.y+1)/2;}if(axes!=2)d.z=(d.z+1)/2;return d;}
// Separate Z and XY use one dead full-volume workspace. Device constant
// dimensions are used only for stencil depth. No LDS is used on this path.
namespace split_wave {
using namespace warp97;
using U = unsigned;
using Stream = hipStream_t;
template <bool Rev> __device__ __forceinline__ int idx(int p, int n) {
    int a = p < 0 ? -p : p;
    int j = a < n ? a : 2 * n - 2 - a;
    if constexpr (Rev) return (j >> 1) + ((p & 1) ? (n + 1) / 2 : 0);
    return j;
}
template <class T, bool Rev, class Emit>
__global__ void depth(const T *__restrict__ input, dim3 n, Emit dst, int steps) {
    constexpr int Z = (sizeof(T) == 4 ? 8 : 4) * (Rev ? 2 : 1);
    constexpr int P = Z / 2 + 4;
    constexpr int Width = 1;
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    U plane = n.x * n.y;
    if (i * Width >= plane) return;
    U x = (i * Width) % n.x, y = (i * Width) / n.x;
    T keepE[Width][4], keepO[Width][4];
#pragma unroll 1
    for (int slice = 0; slice < steps; slice++) {
        const int z0 = (int(blockIdx.y) * steps + slice) * Z - 4;
        if (z0 + 4 >= int(n.z)) break;
        T e[Width][P], o[Width][P];
#pragma unroll
        for (int j = 0; j < P; j++) {
            if (j < 4 && slice) {
#pragma unroll
                for (int b = 0; b < Width; b++) {
                    e[b][j] = keepE[b][j];
                    o[b][j] = keepO[b][j];
                }
            } else {
                const U a = idx<Rev>(z0 + 2 * j, n.z) * plane + i * Width;
                const U b = idx<Rev>(z0 + 2 * j + 1, n.z) * plane + i * Width;
                e[0][j] = input[a];
                o[0][j] = input[b];
            }
        }
#pragma unroll
        for (int b = 0; b < Width; b++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                keepE[b][j] = e[b][P - 4 + j];
                keepO[b][j] = o[b][P - 4 + j];
            }
            if constexpr (Rev)
                halo3d::exact_sz(e[b], o[b]);
            else
                halo3d::az(e[b], o[b]);
        }
#pragma unroll
        for (int j = 2; j < P - 2; j++) {
            const U z = z0 + 2 * j;
            {
#pragma unroll
                for (int b = 0; b < Width; b++) {
                    const U at = i * Width + b;
                    if constexpr (Rev) {
                        if (z < n.z) dst(e[b][j], z * plane + at);
                        if (z + 1 < n.z) dst(o[b][j], (z + 1) * plane + at);
                    } else {
                        const U a = z / 2, h = a + (n.z + 1) / 2;
                        if (z < n.z) dst(e[b][j], a * plane + at, x + b, y, a);
                        if (z + 1 < n.z) dst(o[b][j], h * plane + at, x + b, y, h);
                    }
                }
            }
        }
    }
}
template <int W, bool Up, class T> __device__ __forceinline__ T shift(T x) {
    if constexpr (sizeof(T) == 4) {
        const U r = __builtin_amdgcn_mov_dpp(__float_as_uint(x), Up ? 0x138 : 0x130, 15, 15, false);
        return (threadIdx.x & (W - 1)) == (Up ? 0 : W - 1) ? x : __uint_as_float(r);
    } else if constexpr (Up)
        return __shfl_up(x, 1, W);
    else
        return __shfl_down(x, 1, W);
}
template <int W, bool Rev, int M, class T> __device__ __forceinline__ void horizontal(T (&v)[2 * M]) {
    using C = Constants<T>;
    if constexpr (Rev) {
#pragma unroll
        for (int j = 0; j < M; j++) {
            v[2 * j] *= C::IK;
            v[2 * j + 1] *= -C::K;
        }
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const T q = Rev ? (k == 0   ? -C::D
                           : k == 1 ? -C::G
                           : k == 2 ? -C::B
                                    : -C::A)
                        : (k == 0   ? C::A
                           : k == 1 ? C::B
                           : k == 2 ? C::G
                                    : C::D);
        if (((k & 1) == 0) == Rev) {
            const T prev = shift<W, true>(v[2 * M - 1]);
#pragma unroll
            for (int j = 0; j < M; j++)
                v[2 * j] = madd(q, v[2 * j + 1] + (j ? v[2 * j - 1] : prev), v[2 * j]);
        } else {
            const T next = shift<W, false>(v[0]);
#pragma unroll
            for (int j = 0; j < M; j++)
                v[2 * j + 1] = madd(q, v[2 * j] + (j + 1 < M ? v[2 * j + 2] : next), v[2 * j + 1]);
        }
    }
    if constexpr (!Rev) {
#pragma unroll
        for (int j = 0; j < M; j++) {
            v[2 * j] *= C::K;
            v[2 * j + 1] *= -C::IK;
        }
    }
}
template <class T, bool Rev, class Emit> __global__ void strip(const T *__restrict__ in, dim3 n, Emit emit) {
    constexpr int W = 64, M = 1;
    constexpr int Core = 2 * M * W - 8;
    using C = Constants<T>;
    U lane = threadIdx.x % W;
    int x = int(blockIdx.x) * Core + int(lane) * 2 * M - 4;
    int y0 = int(blockIdx.y) * 8 - 4;
    U z = blockIdx.z * (blockDim.x / W) + threadIdx.x / W;
    if (z >= n.z) return;
    U base = z * n.x * n.y;
    T e[2 * M][8], o[2 * M][8];
    U columns[2 * M];
#pragma unroll
    for (int k = 0; k < 2 * M; k++) columns[k] = idx<Rev>(x + k, n.x);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        T ev[2 * M], od[2 * M];
        const T *lo = in + base + idx<Rev>(y0 + 2 * j, n.y) * n.x;
        const T *hi = in + base + idx<Rev>(y0 + 2 * j + 1, n.y) * n.x;
#pragma unroll
        for (int k = 0; k < 2 * M; k++) {
            ev[k] = j == 0 && Rev ? T(0) : lo[columns[k]];
            od[k] = hi[columns[k]];
        }
        if constexpr (Rev) {
            if (j) horizontal<W, true, M>(ev);
            horizontal<W, true, M>(od);
        }
#pragma unroll
        for (int k = 0; k < 2 * M; k++) {
            e[k][j] = ev[k];
            o[k][j] = od[k];
        }
    }
#pragma unroll
    for (int k = 0; k < 2 * M; k++) {
        if constexpr (Rev)
            halo3d::exact_sz(e[k], o[k]);
        else
            analysis_y(e[k], o[k]);
    }
#pragma unroll
    for (int j = 2; j < 6; j++) {
        U y = y0 + 2 * j;
        if constexpr (Rev) {
            if (lane >= 2 / M && lane < W - 2 / M && y < n.y) {
#pragma unroll
                for (int k = 0; k < 2 * M; k++)
                    if (U(x + k) < n.x) {
                        U off = base + y * n.x + x + k;
                        emit(e[k][j], off);
                        if (y + 1 < n.y) emit(o[k][j], off + n.x);
                    }
            }
        } else {
            T ev[2 * M], od[2 * M];
#pragma unroll
            for (int k = 0; k < 2 * M; k++) {
                ev[k] = e[k][j] * C::K;
                od[k] = o[k][j] * (-C::IK);
            }
            horizontal<W, false, M>(ev);
            horizontal<W, false, M>(od);
            if (lane >= 2 / M && lane < W - 2 / M && y < n.y) {
                U a = base + (y / 2) * n.x, b = a + ((n.y + 1) / 2) * n.x;
#pragma unroll
                for (int k = 0; k < 2 * M; k++)
                    if (U(x + k) < n.x) {
                        U col = (x + k) / 2 + (k & 1 ? (n.x + 1) / 2 : 0);
                        emit(ev[k], a + col);
                        if (y + 1 < n.y) emit(od[k], b + col);
                    }
            }
        }
    }
}
template <class T> inline bool valid(dim3 n, const T *src, T *tmp) {
    // A single reflection suffices at both boundaries, and the grid fits HIP.
    return n.x >= 128 && n.y >= 16 && n.z >= 64 && n.y <= 8 * 65535 && n.z <= 4 * 65535 && src != tmp && tmp;
}
template <class T, bool Rev, class Emit>
inline void split(const T *src, T *tmp, dim3 n, Emit out, Stream st, int steps) {
    constexpr int Z = (sizeof(T) == 4 ? 8 : 4) * (Rev ? 2 : 1);
    constexpr int threads = 128;
    dim3 zg((n.x * n.y + threads - 1) / threads, (n.z + steps * Z - 1) / (steps * Z));
    dim3 grid((n.x + 119) / 120, (n.y + 7) / 8, (n.z + 3) / 4);
    if constexpr (Rev) {
        depth<T, true><<<zg, threads, 0, st>>>(src, n, Store<T>{tmp}, steps);
        strip<T, true><<<grid, 256, 0, st>>>(tmp, n, out);
    } else {
        strip<T, false><<<grid, 256, 0, st>>>(src, n, Store<T>{tmp});
        depth<T, false><<<zg, threads, 0, st>>>(tmp, n, out, steps);
    }
}
}

template <class T, class Emit>
inline void launch_finest(const T *src, dim3 n, Emit emit, hipStream_t stream) {
    // Same new halo arithmetic, specialized for contiguous finest-level input.
    // Tile depth is part of the endpoint rounding contract.
    constexpr int Z=sizeof(T)==4?16:8;
    constexpr unsigned shared_bytes = Z * 16 * 64 * sizeof(T);
    const dim3 grid((n.x+55)/56,(n.y+7)/8,(n.z+Z-1)/Z);
    if(n.x>=64 && n.y>=64 && n.z>=64) {
        halo3d::inverse<Z,T,Emit,true><<<grid,WALTZ_DCU_TUNED ? 512 : 256,shared_bytes,stream>>>(src,n.x,n.y,n.z,emit);return;
    }
    halo3d::inverse<Z,T,Emit><<<grid,WALTZ_DCU_TUNED ? 512 : 256,shared_bytes,stream>>>(src,n.x,n.y,n.z,emit);
}
template<class T,class Emit> inline void launch_inverse_xyz(Read<T> src,dim3 n,Emit emit,hipStream_t stream) {
    // Tile depth is part of the endpoint rounding contract.
    constexpr int Z=sizeof(T)==4?16:8;
    constexpr unsigned shared_bytes = Z * 16 * 64 * sizeof(T);
    const dim3 grid((n.x+55)/56,(n.y+7)/8,(n.z+Z-1)/Z);
    if(n.x>=64 && n.y>=64 && n.z>=64) {
        inverse_xyz<Z,T,Emit,true><<<grid,WALTZ_DCU_TUNED ? 512 : 256,shared_bytes,stream>>>(src,n,emit);
        return;
    }
    inverse_xyz<Z,T,Emit><<<grid,WALTZ_DCU_TUNED ? 512 : 256,shared_bytes,stream>>>(src,n,emit);
}

template<class T,bool Regular,bool SplitCoarse=false> inline void forward(const T* input,T* a,T* b,T* coefficients,
    dim3 full,int lxy,int lz,bool dyadic,hipStream_t stream,bool /* canonical profile */=false) {
    const T* current=input;
    if(dyadic) {
        dim3 active=full;
        for(int l=0;l<lxy;++l) {
            T* next=(l&1)?b:a;
            constexpr int Z=sizeof(T)==4?8:4;
            const dim3 grid((active.x+55)/56,(active.y+7)/8,(active.z+Z-1)/Z);
            const auto emit=Quant<T,Regular>{next,full,active,true,l+1==lxy};
            if(SplitCoarse && l==0 && lxy>1) {
                // Fine detail coefficients and the working low band occupy disjoint octants.
                const auto fine=Quant<T,Regular,true>{a,full,active,true,false};
                // Scalar columns avoid strided paired operations in Z. Each lane
                // processes a pair in X with native cross-wave-neighbor shifts.
                const int steps=(sizeof(T)==4 && !(active.x%4))?4:3;
                if(split_wave::valid(active,current,b))
                    split_wave::split<T,false>(current,b,active,fine,stream,steps);
                else halo3d::forward<Z><<<grid,256,56*8*(Z+8)*sizeof(T),stream>>>(current,active.x,active.y,active.z,fine);
            } else if(l==0)halo3d::forward<Z><<<grid,256,56*8*(Z+8)*sizeof(T),stream>>>(current,active.x,active.y,active.z,emit);
            else forward_xyz<Z><<<grid,256,56*8*(Z+8)*sizeof(T),stream>>>(Read<T>{current,nullptr,full,dim3(0,0,0)},active,emit);
            current=next;active=shrink(active,3);
        }
    } else {
        // Persistent Z subbands live in a; two separate low-band workspaces
        // avoid any in-place halo reads/writes between CTAs.
        dim3 active=full;
        if (plane_z::use_pipeline(full, lz)) {
            constexpr int block = plane_z::threads;
            plane_z::forward<<<(full.x*full.y+block-1)/block,block,0,stream>>>(input, full, lz, a);
        } else {
            for(int l=0;l<lz;++l) {
                T* next=(l&1)?coefficients:b;
                constexpr int Z=sizeof(T)==4?16:8;
                constexpr int step = 32;
                constexpr int threads = sizeof(T) == 4 ? 128 : 256;
                zline<Z,T,false,ZSplit<T>,step><<<dim3((active.x*active.y + threads - 1) / threads,(active.z+step-1)/step),threads,0,stream>>>(
                    Read<T>{current,nullptr,full,dim3(0,0,0)},active,ZSplit<T>{a,next,int((active.z+1)/2),l+1==lz});
                current=next;active=shrink(active,1);
            }
        }
        current=lz?a:input;active=full;
        for(int l=0;l<lxy;++l) {
            T* next=(l&1)?a:b;
            launch_xy<false>(Read<T>{current,nullptr,full,dim3(0,0,0)}, active,
                             Quant<T,Regular>{next,full,active,false,l+1==lxy}, stream);
            current=next;active=shrink(active,2);
        }
    }
    if(lxy==0) {
        identity<T,true><<<(size_t(full.x)*full.y*full.z+255)/256,256,0,stream>>>(
            Read<T>{current,nullptr,full,dim3(0,0,0)},full,Quant<T,Regular>{nullptr,full,full,false,true});
    }
}

enum class CoefficientLayout { Contiguous, Compression, Decode };

template<CoefficientLayout Layout,class T,class Final> inline void inverse_layout(T* coefficients,T* a,T* b,dim3 full,
    int lxy,int lz,bool dyadic,Final final,hipStream_t stream,bool /* canonical profile */=false) {
    dim3 sizes[CDF97_MAX_LEVELS];
    dim3 active=full;
    for(int l=0;l<lxy;++l){sizes[l]=active;active=shrink(active,dyadic?3:2);}
    const T* previous=nullptr;
    if(dyadic) {
        // Quantization and fused WZP decode place the fine details and the
        // coarser coefficients in separate existing workspaces. The penultimate
        // level can now write its full result directly to the fine low octant.
        T* fine=(Layout==CoefficientLayout::Compression && lxy>1) ? a : coefficients;
        const T* coarse=Layout==CoefficientLayout::Compression ? coefficients : a;
        if constexpr(Layout==CoefficientLayout::Contiguous) {
            // A standalone transform may receive a single conventional coefficient
            // array. Stage its coarse octant before any synthesis writes to it.
            if(lxy>1) {
                const dim3 low=sizes[1];
                const size_t row_bytes=size_t(full.x)*sizeof(T);
                hipMemcpy3DParms copy{};
                copy.srcPtr=make_hipPitchedPtr(coefficients,row_bytes,row_bytes,full.y);
                copy.dstPtr=make_hipPitchedPtr(a,row_bytes,row_bytes,full.y);
                copy.extent=make_hipExtent(size_t(low.x)*sizeof(T),low.y,low.z);
                copy.kind=hipMemcpyDeviceToDevice;
                const hipError_t status=hipMemcpy3DAsync(&copy,stream);
                if(status!=hipSuccess)throw std::runtime_error(hipGetErrorString(status));
            }
        }
        for(int l=lxy-1;l>=1;--l) {
            const Read<T> read{coarse,previous,full,l+1<lxy?sizes[l+1]:dim3(0,0,0)};
            T *dst = (l & 1) ? fine : b;
            launch_inverse_xyz(read, sizes[l], Store<T>{dst}, stream);
            previous = dst;
        }
        if constexpr (Layout != CoefficientLayout::Contiguous) {
            // Leave the fast aligned FP32 baseline intact. The extra cost
            // of a temporary on FP64 is amortized only for the repair emitter.
            const bool native = std::is_same_v<T, float> && full.y >= 128 && !(full.x % 4);
            T *stage = fine == a ? coefficients : a;
            if (lxy && !native && split_wave::valid(full, fine, stage)) {
                if constexpr (Layout == CoefficientLayout::Compression) {
                    constexpr int steps = sizeof(T) == 4 ? 2 : 4;
                    split_wave::split<T, true>(fine, stage, full, final, stream, steps);
                    return;
                } else if constexpr (sizeof(T) == 4) {
                    if (full.y >= 64 && full.z <= 65535 * 8) {
                        halo3d::slide_i<16>
                            <<<dim3((full.x + 55) / 56, (full.y + 23) / 24, (full.z + 15) / 16), 512, 65536,
                               stream>>>(fine, full.x, full.y, full.z, final, 3);
                        return;
                    }
                }
            }
        }
        if constexpr (WALTZ_DCU_TUNED && std::is_same_v<T, float> &&
                      Layout != CoefficientLayout::Contiguous) {
            T *const stage = fine == a ? coefficients : a;
            if (lxy && full.x >= 128 && full.y >= 128 && full.y <= 65535 && full.z >= 64 &&
                (full.x & 3u) == 0 && (full.z + 3u) / 4u <= 65535 &&
                ((reinterpret_cast<uintptr_t>(stage) | reinterpret_cast<uintptr_t>(fine)) & 7u) == 0) {
                wave64::inverse_zpairs<<<dim3((full.x+255u)/256u,full.y,(full.z+15u)/16u),128,0,stream>>>(
                    fine, full, stage);
                wave64::inverse_xy_pairs<<<dim3((full.x+119u)/120u,(full.y+7u)/8u,(full.z+3u)/4u),256,0,stream>>>(
                    stage, full, final);
                return;
            }
        }
        if(lxy)launch_finest(fine,full,final,stream);
    } else {
        for(int l=lxy-1;l>=0;--l) {
            const auto read=Read<T>{coefficients,previous,full,l+1<lxy?sizes[l+1]:dim3(0,0,0)};
            // When Z follows, keep its immutable full-volume input in a.
            T* dst=lz?((l&1)?b:a):((l&1)?a:b);
            const dim3 n=sizes[l];
            if(l==0 && !lz) launch_xy<true>(read,n,final,stream);
            else launch_xy<true>(read,n,Store<T>{dst},stream);
            previous=dst;
        }
        T* zbase=lxy?a:coefficients;
        T* aux=lxy?coefficients:a;
        active=full;for(int l=0;l<lz;++l){sizes[l]=active;active=shrink(active,1);}
        previous=nullptr;
        const bool pipeline = plane_z::use_pipeline(full, lz);
        for(int l=lz-1;l>=0;--l) {
            if (pipeline && l >= 1) {
                constexpr int block = plane_z::threads;
                const dim3 grid((full.x*full.y+block-1)/block);
                const T* low = previous ? previous : zbase;
                if (l == 1) {
                    plane_z::inverse_pair<<<grid,block,0,stream>>>(zbase, low, sizes[l-1], final);
                } else {
                    // Count pairs from the output end: b may alias final.
                    // The last intermediate must go to aux, including when
                    // an odd number of levels leaves a single zline pass.
                    T* dst = ((l/2) & 1) ? aux : b;
                    plane_z::inverse_pair<<<grid,block,0,stream>>>(zbase, low, sizes[l-1], Store<T>{dst});
                    previous = dst;
                }
                --l;
                continue;
            }
            const auto read=Read<T>{zbase,previous,full,l+1<lz?sizes[l+1]:dim3(0,0,0)};
            T* dst=(l&1)?aux:b;const dim3 n=sizes[l];
            constexpr int Z=sizeof(T)==4?16:8;
            constexpr int step = 32;
            constexpr int threads = sizeof(T) == 4 ? 128 : 256;
            const dim3 grid((n.x*n.y + threads - 1) / threads,(n.z+step-1)/step);
            if(l==0)zline<Z,T,true,Final,step><<<grid,threads,0,stream>>>(read,n,final);
            else zline<Z,T,true,Store<T>,step><<<grid,threads,0,stream>>>(read,n,Store<T>{dst});
            previous=dst;
        }
    }
    if(lxy==0 && lz==0)identity<T,false><<<(size_t(full.x)*full.y*full.z+255)/256,256,0,stream>>>(
        Read<T>{coefficients,nullptr,full,dim3(0,0,0)},full,final);
}
// Standalone callers supply ordinary, contiguous coefficient storage.
template<class T,class Final> inline void inverse(T* coefficients,T* a,T* b,dim3 full,
    int lxy,int lz,bool dyadic,Final final,hipStream_t stream,bool /* canonical profile */=false) {
    inverse_layout<CoefficientLayout::Contiguous>(coefficients,a,b,full,
        lxy,lz,dyadic,final,stream);
}
} // namespace WALTZ::allhalo
