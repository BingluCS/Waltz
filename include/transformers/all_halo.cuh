#pragma once
#include <stdexcept>
#include <type_traits>
#include "ICDF97.hpp"
#include "halo3d.cuh"

// All-level native halo/lifting implementation. The dyadic schedule transforms
// XYZ at each level. Plane keeps all Z levels followed by all XY levels (and
// the exact reverse schedule for synthesis).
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
template<bool Inverse, class T, class Emit>
inline void launch_xy(Read<T> source, dim3 n, Emit emit, cudaStream_t stream) {
    const unsigned columns = (n.x + 55) / 56, rows = (n.y + 7) / 8;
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

template<class T,bool Regular,bool SplitCoarse=false> inline void forward(const T* input,T* a,T* b,T* coefficients,
    dim3 full,int lxy,int lz,bool dyadic,cudaStream_t stream,bool fused_plane_z=false) {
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
                halo3d::forward<Z><<<grid,256,56*8*(Z+8)*sizeof(T),stream>>>(current,active.x,active.y,active.z,fine);
            } else if(l==0)halo3d::forward<Z><<<grid,256,56*8*(Z+8)*sizeof(T),stream>>>(current,active.x,active.y,active.z,emit);
            else forward_xyz<Z><<<grid,256,56*8*(Z+8)*sizeof(T),stream>>>(Read<T>{current,nullptr,full,dim3(0,0,0)},active,emit);
            current=next;active=shrink(active,3);
        }
    } else {
        if constexpr(std::is_same_v<T,float>) {
            if(fused_plane_z) {
                CDF97::d_reset<<<1,1,0,stream>>>();
                CDF97::dwt_launch_z_tiles<CDF97::DWT_Z_WIDE_BYTES>(input,a,full,uint8_t(lz),stream);
            }
        }
        // Persistent Z subbands live in a; two separate low-band workspaces
        // avoid any in-place halo reads/writes between CTAs.
        dim3 active=full;
        for(int l=0;l<lz && !(std::is_same_v<T,float> && fused_plane_z);++l) {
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

enum class CoefficientLayout { Contiguous, Compression, Decode };

template<CoefficientLayout Layout,class T,class Final> inline void inverse_layout(T* coefficients,T* a,T* b,dim3 full,
    int lxy,int lz,bool dyadic,Final final,cudaStream_t stream,bool fused_plane_z=false) {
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
        if(fused_plane_z) {
            if constexpr(std::is_same_v<T,float> && std::is_same_v<Final,CDF97::Halo3DSynthEmit<T,true>>) {
                CDF97::idwt_plane_z(zbase,b,full,lz,stream,final.original,final.bound,
                    final.count,final.indices,final.errors,final.capacity);
                return;
            } else if constexpr(std::is_same_v<T,float> && std::is_same_v<Final,Store<T>>) {
                CDF97::idwt_plane_z(zbase,final.output,full,lz,stream);
                return;
            }
            throw std::invalid_argument("Waltz: unsupported fused plane-Z output");
        }
        T* aux=lxy?coefficients:a;
        active=full;for(int l=0;l<lz;++l){sizes[l]=active;active=shrink(active,1);}
        previous=nullptr;
        for(int l=lz-1;l>=0;--l) {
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
    int lxy,int lz,bool dyadic,Final final,cudaStream_t stream,bool fused_plane_z=false) {
    inverse_layout<CoefficientLayout::Contiguous>(coefficients,a,b,full,
        lxy,lz,dyadic,final,stream,fused_plane_z);
}
} // namespace WALTZ::allhalo
