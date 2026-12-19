#pragma once
#include <stdexcept>
#include <type_traits>
#include "quant_params.cuh"
#include "halo3d.cuh"

// All-level native halo/lifting implementation. The dyadic schedule transforms
// XYZ at each level. Plane keeps all Z levels followed by all XY levels (and
// the exact reverse schedule for synthesis).
#include "sliding_halo.cuh"
#include "sparse_map.cuh"
#include "sparse_lifting.cuh"
namespace WALTZ::allhalo {
using namespace warp97;

template<class T> struct Read {
    const T* base;
    const T* low;
    dim3 full, low_dims;
    __device__ __forceinline__ size_t index(int x,int y,int z) const {
        return (size_t(z)*full.y+y)*full.x+x;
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
            analysis_x(ll,hl);analysis_x(lh,hh);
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

template<int Z,class T,class Emit,bool SingleFold=false> __global__ void inverse_xyz(Read<T> src,dim3 n,Emit emit) {
    extern __shared__ __align__(16) unsigned char memory[];
    T* sm=reinterpret_cast<T*>(memory);
    constexpr int P=Z/2+4,XY=64*16;
    const int xb=int(blockIdx.x)*56-4,yb=int(blockIdx.y)*8-4,zb=int(blockIdx.z)*Z-4;
    const size_t plane = size_t(src.full.x) * src.full.y;
    // Reuse the unconsumed first even Y row of each Z slice for addressing.
    // Sixteen 64-bit offsets fit even in a 64-float row.
    auto* rows = reinterpret_cast<size_t*>(sm);
    auto plane_offset = [sm](unsigned i) -> size_t& {
        return reinterpret_cast<size_t*>(sm + (1 + i / 16) * XY)[i % 16];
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
        const size_t row = rows[c/64];
        const size_t at = row + x;
        const T* low_xy = src.low && x < int(src.low_dims.x) && row < size_t(src.low_dims.y) * src.full.x
                        ? src.low : src.base;
        const size_t low_end = size_t(src.low_dims.z) * plane;
        T e[P],o[P];
        #pragma unroll
        for(int j=0;j<P;++j) {
            const size_t even = plane_offset(2*j), odd = plane_offset(2*j+1);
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
            synthesis_x(el,ol);synthesis_x(eh,oh);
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
    if constexpr (FlatGrid) {
        const unsigned columns = (n.x + 55) / 56;
        tile_x = blockIdx.x % columns;
        tile_y = blockIdx.x / columns;
    } else if constexpr (!Inverse) {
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
    __shared__ size_t inverse_rows[16];
    if constexpr (Inverse) {
        if (threadIdx.x < 16) {
            const int y = tile_y * 8 - 4 + int(threadIdx.x);
            inverse_rows[threadIdx.x] = size_t(plane_sample<16,true>(y, n.y)) * src.full.x;
        }
        __syncthreads();
    }
    if (z >= int(n.z)) return;
    const int xb = tile_x*56-4, yb=tile_y*8-4, x=xb+2*lane;
    const int x0=plane_sample<64,Inverse>(x,n.x), x1=plane_sample<64,Inverse>(x+1,n.x);
    const size_t offset=size_t(z)*src.full.x*src.full.y;
    const T* base=src.base+offset;
    // XY lifting keeps Z fixed. Only even X / even Y reads belong to the
    // previous low quadrant, including after parity-preserving reflection.
    const T* low=Inverse && src.low ? src.low+offset : base;
    T e0[8],o0[8],e1[8],o1[8];
    #pragma unroll
    for(int j=0;j<8;++j) {
        const size_t row0=Inverse ? inverse_rows[2*j] : size_t(plane_sample<16,Inverse>(yb+2*j,n.y))*src.full.x;
        const size_t row1=Inverse ? inverse_rows[2*j+1] : size_t(plane_sample<16,Inverse>(yb+2*j+1,n.y))*src.full.x;
        e0[j]=low[row0+x0]; e1[j]=base[row0+x1];
        o0[j]=base[row1+x0]; o1[j]=base[row1+x1];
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
namespace xy2d {
using U = unsigned;
// Four warps process adjacent numerical tiles. Only the aligned
// forward interior can use a pair load without mirroring.
template <bool I, bool Fast, class E>
__device__ __forceinline__ void work(Read<float> src, dim3 n, E dst, U tx, U ty) {
    U lane = threadIdx.x % 32, pitch = src.full.x;
    int x = tx * 56 + 2 * lane - 4;
    U x0 = Fast ? (I ? x / 2 : x) : plane_sample<64, I>(x, n.x),
      x1 = Fast ? (I ? x / 2 + (n.x + 1) / 2 : x + 1) : plane_sample<64, I>(x + 1, n.x);
    const float *base = src.base;
    const float *low = src.low ? src.low : base;
    int by = ty * 8 - 4;
    float a[8], b[8], c[8], d[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        U ya = Fast ? (I ? (by / 2 + j) * pitch : (by + 2 * j) * pitch)
                    : plane_sample<16, I>(by + j * 2, n.y) * pitch;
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
            const float *ptr = base;
            U l = ya + x0, k = yb + x0;
            if constexpr (Fast) {
                auto f = *reinterpret_cast<const float2 *>(ptr + l),
                     g = *reinterpret_cast<const float2 *>(ptr + k);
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
        synthesis_y(a, b);
        synthesis_y(c, d);
    } else {
        analysis_y(a, b);
        analysis_y(c, d);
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
            float e = a[j] * Constants<float>::K, f = c[j] * Constants<float>::K;
            float g = b[j] * (-Constants<float>::IK), h = d[j] * (-Constants<float>::IK);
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

}
template <bool Inverse, class T, class Emit>
inline void launch_xy(Read<T> source, dim3 n, Emit emit, cudaStream_t stream) {
    const unsigned columns = (n.x + 55) / 56, rows = (n.y + 7) / 8;
    if constexpr (std::is_same_v<T, float>) {
        if (n.z == 1 && source.full.z == 1 && rows <= 65535 &&
            size_t(source.full.x) * source.full.y <= 0xffffffffu && source.full.x < 0x40000000u &&
            !(size_t(source.base) & 7u)) {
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
    xy<T,Inverse><<<dim3(columns, rows, (n.z + warps - 1) / warps), 32 * warps, 0, stream>>>(
        source, n, emit);
}

template<int Z,class T,bool Inverse,class Emit,int Step=Z> __global__ void zline(Read<T> src,dim3 n,Emit emit) {
    const unsigned col=blockIdx.x*blockDim.x+threadIdx.x;
    const size_t plane=size_t(n.x)*n.y;
    // All columns in a CTA reference the same reflected Z planes.
    __shared__ size_t even_plane[Step/2+4],odd_plane[Step/2+4];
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

// One thread owns a complete vertical column, including both numerical levels.
// No inter-thread exchange or round-off changes between the two levels.
template<bool Rev,int N,class T,class Emit>
__global__ void pairz(const T* base,const T* low,T* band,dim3 n,Emit emit){
    __shared__ T cache[64][N];
    unsigned col=blockIdx.x*N+threadIdx.x;
    const unsigned pitch=n.x*n.y;
    if(col>=pitch)return;
    constexpr int Z=sizeof(T)==4?16:8, P=Z/2+4;
    const int height=n.z,mid=(height+1)>>1;
    #pragma unroll
    for(int pass=0;pass<2;pass++){
        int len=(Rev!=bool(pass))?mid:height;
        #pragma unroll 1
        for(int start=0;start<len;start+=Z){
            T e[P],o[P];
            #pragma unroll
            for(int j=0;j<P;++j){
                int a=plane_sample<Z+4,Rev>(start-4+2*j,len);
                int b=plane_sample<Z+4,Rev>(start-3+2*j,len);
                if constexpr(Rev){
                    e[j]=pass?cache[a][threadIdx.x]:low[a*pitch+col];
                    o[j]=base[b*pitch+col];
                }else{
                    e[j]=pass?cache[a][threadIdx.x]:base[a*pitch+col];
                    o[j]=pass?cache[b][threadIdx.x]:base[b*pitch+col];
                }
            }
            if constexpr(Rev)halo3d::exact_sz(e,o);else halo3d::az(e,o);
            #pragma unroll
            for(int j=2;j<P-2;++j){
                int pos=start+2*j-4;
                if constexpr(Rev){
                    if(pass){
                        if(pos<len)emit(e[j],pos*pitch+col);
                        if(pos+1<len)emit(o[j],(pos+1)*pitch+col);
                    }else{
                        if(pos<len)cache[pos][threadIdx.x]=e[j];
                        if(pos+1<len)cache[pos+1][threadIdx.x]=o[j];
                    }
                }else{
                    int lo=pos/2,hi=(len+1)/2+lo;
                    if(pos<len){
                        if(pass)emit(e[j],lo*pitch+col,0,0,lo);
                        else cache[lo][threadIdx.x]=e[j];
                    }
                    if(pos+1<len)band[hi*pitch+col]=o[j];
                }
            }
        }
    }
}

// A complete, uncapped Z pyramid fits in two alternating low-pass strips.
// Rows ceil(z/2) and ceil(z/4) suffice in either direction; terminal high
// bands go directly to their final indices. Capped pyramids can be arbitrarily
// long, so they retain the existing bounded-memory pair/line implementation.
template<class T> inline bool on_chip_pyramid(int levels) {
    // Only fuse if doing so removes a global low-pass round trip.
    // The existing FP32 path already fuses two levels per launch.
    constexpr int levels_per_pass = sizeof(T) == 4 ? 2 : 1;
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

template<bool Inverse, class T, class Emit>
__global__ void plane_pyramid(const T* __restrict__ input, dim3 n, int levels, Emit emit) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto* low = reinterpret_cast<T (*)[32]>(storage);
    constexpr int Z = sizeof(T) == 4 ? 16 : 8;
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
            if constexpr (Inverse) halo3d::exact_sz(e, o);
            else halo3d::az(e, o);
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
                        if (step + 1 == levels) emit(e[j], (z / 2) * pitch + col);
                        else low[child + z / 2][lane] = e[j];
                    }
                    if (z + 1 < length) emit(o[j], ((length + 1) / 2 + z / 2) * pitch + col);
                }
            }
        }
    }
}

template<class T,class Emit> inline void launch_finest(const T* src,dim3 n,Emit emit,cudaStream_t stream) {
    // Same new halo arithmetic, specialized for contiguous finest-level input.
    constexpr int Z=sizeof(T)==4?16:8;
    static thread_local int configured=-1;
    int device=-1;cudaError_t e=cudaGetDevice(&device);
    if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
    if(configured!=device) {
        e=cudaFuncSetAttribute(halo3d::inverse<Z,T,Emit>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536);
        if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
        if constexpr(std::is_same_v<T,double>) {
            e=cudaFuncSetAttribute(halo3d::inverse<Z,T,Emit,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536);
            if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
        }
        configured=device;
    }
    const dim3 grid((n.x+55)/56,(n.y+7)/8,(n.z+Z-1)/Z);
    if constexpr(std::is_same_v<T,double>)if(n.x>=64 && n.y>=64 && n.z>=64) {
        halo3d::inverse<Z,T,Emit,true><<<grid,256,65536,stream>>>(src,n.x,n.y,n.z,emit);return;
    }
    halo3d::inverse<Z,T,Emit><<<grid,256,65536,stream>>>(src,n.x,n.y,n.z,emit);
}
template<class T,class Emit> inline void launch_inverse_xyz(Read<T> src,dim3 n,Emit emit,cudaStream_t stream) {
    constexpr int Z=sizeof(T)==4?16:8;
    static thread_local int configured=-1;
    int device=-1;cudaError_t e=cudaGetDevice(&device);
    if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
    if(configured!=device) {
        e=cudaFuncSetAttribute(inverse_xyz<Z,T,Emit>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536);
        if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
        if constexpr(std::is_same_v<T,double>) {
            e=cudaFuncSetAttribute(inverse_xyz<Z,T,Emit,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536);
            if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
        }
        configured=device;
    }
    const dim3 grid((n.x+55)/56,(n.y+7)/8,(n.z+Z-1)/Z);
    if constexpr(std::is_same_v<T,double>) {
        if(n.x>=64 && n.y>=64 && n.z>=64) {
            inverse_xyz<Z,T,Emit,true><<<grid,256,65536,stream>>>(src,n,emit);return;
        }
    }
    inverse_xyz<Z,T,Emit><<<grid,256,65536,stream>>>(src,n,emit);
}

// Warp XY, column-resident entire Z pyramid. No global XY-Z intermediate.
// Forward does XY first. Inverse keeps the usual order and FP contraction sites.
template<bool I,class T,class Emit>
__global__ void __launch_bounds__(896,1) cascade(Read<T> src,dim3 n,int levels,Emit emit) {
    constexpr int XY=56*8, Z=sizeof(T)==4?16:8, P=Z/2+4;
    extern __shared__ __align__(16) unsigned char memory[];
    T* tile=reinterpret_cast<T*>(memory);
    const int tid=threadIdx.x, lane=tid&31;
    const int bx=blockIdx.x*56, by=blockIdx.y*8;
    const int x=bx+lane*2-4;
    const int x0=plane_sample<64,I>(x,n.x), x1=plane_sample<64,I>(x+1,n.x);
    const unsigned pitch=n.x*n.y;
    __shared__ unsigned row[16];
    if (tid<16) row[tid]=plane_sample<16,I>(by+tid-4,n.y)*n.x;
    __syncthreads();
    #pragma unroll 1
    for(int z=tid/32;z<int(n.z);z+=blockDim.x/32) {
        const T *p=src.base+pitch*z, *q=I&&src.low?src.low+pitch*z:p;
        T e[8],o[8],u[8],v[8];
        #pragma unroll
        for(int i=0;i<8;++i) {
            const unsigned a=row[2*i], b=row[2*i+1];
            e[i]=(I&&!i)?T(0):q[a+x0]; u[i]=(I&&!i)?T(0):p[a+x1];
            o[i]=p[b+x0];v[i]=p[b+x1];
            if constexpr (I){synthesis_x(e[i],u[i]);synthesis_x(o[i],v[i]);}
        }
        int slot=z;
        if constexpr(I) {
            // A coefficient at scale j lives at an index with exactly j trailing zeros.
            slot=z<<levels;
            for(int j=0;j<levels;j++){
                int low=(n.z+(1u<<(j+1))-1)>>(j+1);
                if(z>=low){slot=(2*(z-low)+1)<<j;break;}
            }
            synthesis_y(e,o);synthesis_y(u,v);
        }else {analysis_y(e,o);analysis_y(u,v);}
        #pragma unroll
        for(int j=2;j<6;++j){
            if constexpr(I) {
                if(lane>=2 && lane<30){
                    int i=slot*XY+(2*j-4)*56+2*(lane-2);
                    tile[i]=e[j];tile[i+1]=u[j];tile[i+56]=o[j];tile[i+57]=v[j];
                }
            }else{
                T a=e[j]*Constants<T>::K, b=u[j]*Constants<T>::K;
                T c=o[j]*(-Constants<T>::IK),d=v[j]*(-Constants<T>::IK);
                analysis_x(a,b);analysis_x(c,d);
                if(lane>=2&&lane<30){
                    int i=slot*XY+(j-2)*56+lane-2;
                    tile[i]=a;tile[i+28]=b;tile[i+224]=c;tile[i+252]=d;
                }
            }
        }
    }
    __syncthreads();
    // At level 0 split each column across two teams. For forward lifting
    // keep raw support of the left team immutable until it is exhausted.
    // Stage its low output in the first quarter, stage right output four
    // samples into its own half (past left halo), then join at level 1.
    int c=tid%XY,team=tid/XY;
    const int rx=c%56,ry=c/56;
    const int px=I?bx+rx:bx+2*(rx%28)+rx/28;
    const int py=I?by+ry:by+2*(ry%4)+ry/4;
    const int ox=I?px:px/2+(px%2?(n.x+1)/2:0);
    const int oy=I?py:py/2+(py%2?(n.y+1)/2:0);
    const unsigned col=oy*n.x+ox;
    const int m=(n.z+3)/4;
    const bool live=px<n.x&&py<n.y;
    auto root=[&](){
        const int length=n.z,cut=2*m;
        if(!live)return;
        const int first=I?team*Z:team*cut;
        const int end=(I||team)?length:cut;
        #pragma unroll 1
        for(int start=first;start<end;start+=I?2*Z:Z){
            T e[P],o[P];
            #pragma unroll
            for(int j=0;j<P;++j) {
                const int z=start+2*j-4;
                e[j]=tile[c+pyramid_mirror(I?z:min(z,end+3),length)*XY];
                o[j]=tile[c+pyramid_mirror(I?z+1:min(z+1,end+3),length)*XY];
            }
            if constexpr(I)halo3d::exact_sz(e,o);else halo3d::az(e,o);
            #pragma unroll
            for(int j=2;j<P-2;++j){
                const int z=start+2*j-4;
                if constexpr(I){
                    if(z<end)emit(e[j],z*pitch+col);
                    if(z+1<end)emit(o[j],(z+1)*pitch+col);
                }else{
                    const int h=(length+1)/2+z/2;
                    if(z<end)tile[c+(z/2+team*(m+4))*XY]=e[j];
                    if(z+1<end)emit(o[j],h*pitch+col,ox,oy,h);
                }
            }
        }
    };
    if constexpr(!I){root();__syncthreads();}
    if(live && !team)for(int step=0;step<levels-1;step++) {
        const int level=I?levels-step-1:step+1;
        const int length=(n.z+(1u<<level)-1)>>level;
        const int stride=I?XY<<level:XY;
        T pending[4]={};
        #pragma unroll 1
        for(int start=0;start<length;start+=Z) {
            T e[P],o[P];
            #pragma unroll
            for(int j=0;j<P;++j) {
                const int z=start+2*j-4;
                auto idx=[&](int z){int r=pyramid_mirror(z,length);
                    if constexpr(!I)if(!step && r>=m)r+=m+4;
                    return c+r*stride;
                };
                e[j]=tile[idx(z)];o[j]=tile[idx(z+1)];
            }
            if constexpr(I){
                if(start){
                    #pragma unroll
                    for(int j=0;j<4;j++)tile[c+(start-4+j)*stride]=pending[j];
                }
                halo3d::exact_sz(e,o);
            }else halo3d::az(e,o);
            #pragma unroll
            for(int j=2;j<P-2;++j) {
                const int z=start+2*j-4;
                if constexpr(I){
                    if(j>=P-4 && start+Z<length){
                        int k=2*(j-P+4);
                        if(k>=0){pending[k]=e[j];pending[k+1]=o[j];}
                    }else{
                        if(z<length)tile[c+z*stride]=e[j];
                        if(z+1<length)tile[c+(z+1)*stride]=o[j];
                    }
                }else{
                    int h=(length+1)/2+z/2;
                    if(z<length){
                      if(level+1==levels)emit(e[j],z/2*pitch+col,ox,oy,z/2);
                      else tile[c+z/2*XY]=e[j];
                    }
                    if(z+1<length)emit(o[j],h*pitch+col,ox,oy,h);
                }
            }
        }
    }
    if constexpr(I){__syncthreads();root();}
}
template<bool I,class T,class E>
inline bool try_cascade(Read<T> src,dim3 n,int levels,E emit,cudaStream_t stream,bool dry=false) {
    if (sizeof(T)!=4 || !on_chip_pyramid<T>(levels) || n.y>8*65535u || n.x<2 || n.y<2) return false;
    // The uncapped depth test above implies 32 < Z <= 128 for float,
    // so mirror needs at most two folds even on the last strip.
    const size_t bytes = size_t(56) * 8 * n.z * sizeof(T);
    int device;
    cudaGetDevice(&device);
    static thread_local int configured=-1,cap=0,units=0;
    if(configured!=device) {
      int shared=0;
      if (cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, device)!=cudaSuccess) return false;
      cudaDeviceGetAttribute(&shared,cudaDevAttrMaxSharedMemoryPerBlockOptin,device);
      cudaFuncAttributes a{};cudaFuncGetAttributes(&a,cascade<I,T,E>);
      cap=shared-int(a.sharedSizeBytes);
      if (a.maxThreadsPerBlock < 2*56*8) cap=0;
      if (cap>0) {
          auto status=cudaFuncSetAttribute(cascade<I,T,E>,cudaFuncAttributeMaxDynamicSharedMemorySize,cap);
          if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
      }
      configured=device;
    }
    if(cap<=0 || bytes>size_t(cap))return false;
    // Coverage model. One full CTA wave must be available. Treat both
    // boundary columns and the final partial wave as empty output slots.
    // Compare nominal per-tile 64x16 loads + 56x8 stores to that traffic
    // plus a separate read and write of the Z intermediate. This is a
    // conservative dispatch heuristic, not a bound on hardware throughput.
    constexpr size_t useful=56*8, traffic=64*16+useful;
    const size_t blocks=((size_t(n.x)+55)/56)*((size_t(n.y)+7)/8);
    if (units<=0 || blocks<size_t(units)) return false;
    const size_t scheduled=((blocks+units-1)/units)*units;
    if (size_t(n.x)*n.y*(traffic+2*useful) < scheduled*useful*traffic) return false;
    if(dry)return true;
    cascade<I><<<dim3((n.x+55)/56,(n.y+7)/8),896,bytes,stream>>>(src,n,levels,emit);
    return true;
}

template<class T,bool Regular,bool SplitCoarse=false> inline void forward(const T* input,T* a,T* b,T* coefficients,
    dim3 full,int lxy,int lz,bool dyadic,cudaStream_t stream) {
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
                // Keep the original coalesced, regular FP32 path. Reuse
                // eight XY planes on partial bricks and on double precision.
                if((!Regular || sizeof(T)==8) && active.x>=64 && active.y>=16 && active.z>=Z && active.z<=65535u*Z && grid.y<=65535)
                    halo3d::slide_f<Z><<<dim3(grid.x,grid.y,(grid.z+3)/4),256,56*8*(Z+8)*sizeof(T),stream>>>(current,active.x,active.y,active.z,fine,4);
                else halo3d::forward<Z><<<grid,256,56*8*(Z+8)*sizeof(T),stream>>>(current,active.x,active.y,active.z,fine);
            } else if(l==0)halo3d::forward<Z><<<grid,256,56*8*(Z+8)*sizeof(T),stream>>>(current,active.x,active.y,active.z,emit);
            else forward_xyz<Z><<<grid,256,56*8*(Z+8)*sizeof(T),stream>>>(Read<T>{current,nullptr,full,dim3(0,0,0)},active,emit);
            current=next;active=shrink(active,3);
        }
    } else {
        // Persistent Z subbands live in a; two separate low-band workspaces
        // avoid any in-place halo reads/writes between CTAs.
        dim3 active=full;
        if (on_chip_pyramid<T>(lz)) {
            plane_pyramid<false><<<(full.x * full.y + 31) / 32, 64, pyramid_elements(full.z) * sizeof(T), stream>>>(
                input, full, lz, Store<T>{a});
        } else for(int l=0;l<lz;++l) {
            if(sizeof(T)==4 && l+1<lz && active.z<=128 && active.z>=4){
                T* lo2=(l&1)?b:coefficients;
                pairz<false,64,T><<<(active.x*active.y+63)/64,64,0,stream>>>(current,current,a,active,ZSplit<T>{a,lo2,int((active.z+3)/4),l+2==lz});
                active=shrink(shrink(active,1),1);current=lo2;++l;continue;
            }
            T* next=(l&1)?coefficients:b;
            constexpr int Z=sizeof(T)==4?16:8;
            zline<Z,T,false,ZSplit<T>,32><<<dim3((active.x*active.y+255)/256,(active.z+31)/32),256,0,stream>>>(
                Read<T>{current,nullptr,full,dim3(0,0,0)},active,ZSplit<T>{a,next,int((active.z+1)/2),l+1==lz});
            current=next;active=shrink(active,1);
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

template <class T, class Emit>
__global__ void sparse_xy(Read<T> src, dim3 n, Emit dst, WALTZ::sparse::Map proof) {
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
        halo3d::exact_sz(e0, o0);
        halo3d::exact_sz(e1, o1);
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
template <class T, class Emit, class Stream>
inline void start_sparse_xy(Read<T> src, dim3 n, Emit dst, Stream st) {
    const int w = n.z == 1 ? 2 : 4;
    dim3 g(n.z == 1 ? (n.x + 56 * w - 1) / (56 * w) : (n.x + 55) / 56, (n.y + 7) / 8, (n.z + w - 1) / w);
    sparse_xy<T><<<g, 32 * w, 0, st>>>(src, n, dst, WALTZ::sparse::input);
}

enum class CoefficientLayout { Contiguous, Compression, Decode };

template <CoefficientLayout Layout, class T, class Final>
inline void inverse_layout(T *coefficients, T *a, T *b, dim3 full, int lxy, int lz, bool dyadic, Final final,
                           cudaStream_t stream) {
    dim3 sizes[CDF97_MAX_LEVELS];
    dim3 active = full;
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
                cudaMemcpy3DParms copy{};
                copy.srcPtr=make_cudaPitchedPtr(coefficients,row_bytes,row_bytes,full.y);
                copy.dstPtr=make_cudaPitchedPtr(a,row_bytes,row_bytes,full.y);
                copy.extent=make_cudaExtent(size_t(low.x)*sizeof(T),low.y,low.z);
                copy.kind=cudaMemcpyDeviceToDevice;
                const cudaError_t status=cudaMemcpy3DAsync(&copy,stream);
                if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
            }
        }
        for(int l=lxy-1;l>=1;--l) {
            const Read<T> read{coarse,previous,full,l+1<lxy?sizes[l+1]:dim3(0,0,0)};
            T* dst=(l&1)?fine:b;
            launch_inverse_xyz(read,sizes[l],Store<T>{dst},stream);
            previous=dst;
        }
        auto proof = WALTZ::sparse::input;
        bool sparse = proof.live != nullptr;
        if constexpr (Layout == CoefficientLayout::Decode)
            if (sparse && lxy > 1) {
                constexpr int Z = sizeof(T) == 4 ? 16 : 8;
                const int step = (sizeof(T) == 4 &&
                                  (Layout != CoefficientLayout::Compression || ((full.x | full.y) & 15u)))
                                     ? 2
                                     : 1;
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
                    <<<dim3((full.x + 55) / 56, (full.y + step * 8 - 1) / (step * 8), (full.z + Z - 1) / Z),
                       512, bytes, stream>>>(fine, full.x, full.y, full.z, final, step, proof);
                return;
            }
        if constexpr (sizeof(T) == 4) {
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
                halo3d::slide_i<Z><<<dim3((full.x + 55) / 56, (full.y + 15) / 16, (full.z + Z - 1) / Z), 512,
                                     bytes, stream>>>(fine, full.x, full.y, full.z, final, 2);
                return;
            }
        }
        // Preserve both existing sparse and sliding kernels. Replace only
        // the original non-sliding, finest-level verification pass.
        if constexpr (Layout == CoefficientLayout::Compression) {
            if (lxy && full.x >= 64 && full.y >= 64 && full.z >= 64 &&
                full.y <= 65535 * 8 && full.z <= 65535 * 8) {
                constexpr int Z = sizeof(T) == 4 ? 16 : 8;
                constexpr int R = 8;
                halo3d::bridge<Z, R>
                    <<<dim3((full.x + 55) / 56, (full.y + 8 * R - 1) / (8 * R), (full.z + Z - 1) / Z),
                       32 * Z, 0, stream>>>(fine, full.x, full.y, full.z, final);
                return;
            }
        }
        if(lxy)launch_finest(fine,full,final,stream);
    } else {
        bool invertAll=lxy && try_cascade<true>(Read<T>{coefficients,nullptr,full,dim3(0,0,0)},full,lz,final,stream,true);
        for(int l=lxy-1;l>=0;--l) {
            const auto read=Read<T>{coefficients,previous,full,l+1<lxy?sizes[l+1]:dim3(0,0,0)};
            // When Z follows, keep its immutable full-volume input in a.
            T* dst=(lz&&!invertAll)?((l&1)?b:a):((l&1)?a:b);
            const dim3 n=sizes[l];
            if (invertAll && l==0 && try_cascade<true>(read,n,lz,final,stream)) return;
            if(Layout==CoefficientLayout::Decode&&l==0 && WALTZ::sparse::input.live){
              if(!lz)start_sparse_xy(read,n,final,stream);
              else start_sparse_xy(read,n,Store<T>{dst},stream);
            }else if(l==0 && !lz) launch_xy<true>(read,n,final,stream);
            else launch_xy<true>(read,n,Store<T>{dst},stream);
            previous=dst;
        }
        T* zbase=lxy?a:coefficients;
        T* aux=lxy?coefficients:a;
        active=full;for(int l=0;l<lz;++l){sizes[l]=active;active=shrink(active,1);}
        previous=nullptr;
        if (on_chip_pyramid<T>(lz)) {
            plane_pyramid<true><<<(full.x * full.y + 31) / 32, 64, pyramid_elements(full.z) * sizeof(T), stream>>>(
                zbase, full, lz, final);
        } else for(int l=lz-1;l>=0;--l) {
            if(sizeof(T)==4 && l>=1 && sizes[l].z<=64 && sizes[l-1].z>=4){
                T* out=(l&1)?b:aux;
                const T* low=previous?previous:zbase;
                if(l==1)pairz<true,64,T><<<(full.x*full.y+63)/64,64,0,stream>>>(zbase,low,zbase,sizes[l-1],final);
                else pairz<true,64,T><<<(full.x*full.y+63)/64,64,0,stream>>>(zbase,low,zbase,sizes[l-1],Store<T>{out});
                previous=out;--l;continue;
            }
            const auto read=Read<T>{zbase,previous,full,l+1<lz?sizes[l+1]:dim3(0,0,0)};
            T* dst=(l&1)?aux:b;const dim3 n=sizes[l];
            constexpr int Z=sizeof(T)==4?16:8;
            const dim3 grid((n.x*n.y+255)/256,(n.z+31)/32);
            if(l==0)zline<Z,T,true,Final,32><<<grid,256,0,stream>>>(read,n,final);
            else zline<Z,T,true,Store<T>,32><<<grid,256,0,stream>>>(read,n,Store<T>{dst});
            previous=dst;
        }
    }
    if(lxy==0 && lz==0)identity<T,false><<<(size_t(full.x)*full.y*full.z+255)/256,256,0,stream>>>(
        Read<T>{coefficients,nullptr,full,dim3(0,0,0)},full,final);
}
// Standalone callers supply ordinary, contiguous coefficient storage.
template<class T,class Final> inline void inverse(T* coefficients,T* a,T* b,dim3 full,
    int lxy,int lz,bool dyadic,Final final,cudaStream_t stream) {
    inverse_layout<CoefficientLayout::Contiguous>(coefficients,a,b,full,
        lxy,lz,dyadic,final,stream);
}
} // namespace WALTZ::allhalo
