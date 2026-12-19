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

template <int Z, class T, class Emit>
__global__ void __launch_bounds__(448, 2)
    slide_f(const T *__restrict__ src, int nx, int ny, int nz, Emit emit, int) {
    const int count = 4;
    static_assert(Z >= 2 && Z <= 64 && Z % 2 == 0, "bounded even halo tile required");
    extern __shared__ __align__(16) unsigned char halo_storage[];
    T *sm = reinterpret_cast<T *>(halo_storage);
    constexpr int P = Z / 2 + 4, XY = 56 * 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int ix = int(blockIdx.x) * 56 + 2 * lane - 4, iy = int(blockIdx.y) * 8 - 4;
    const int zb = int(blockIdx.z) * Z * count - 4;
    const int x0 = mirror(ix, nx), x1 = mirror(ix + 1, nx);
    const size_t plane = size_t(nx) * ny;
    // Y and Z halo offsets are shared by all columns and warps in this CTA.
    __shared__ size_t row_offset[16], plane_offset[4 * Z + 8];
    if (threadIdx.x < 16) row_offset[threadIdx.x] = size_t(mirror(iy + int(threadIdx.x), ny)) * nx;
    if (threadIdx.x < count * Z + 8)
        plane_offset[threadIdx.x] = size_t(mirror(zb + int(threadIdx.x), nz)) * plane;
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
                    const Pair a = *reinterpret_cast<const Pair *>(src + zo + row_offset[2 * j] + ix);
                    const Pair b = *reinterpret_cast<const Pair *>(src + zo + row_offset[2 * j + 1] + ix);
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
            analysis_y(e0, o0);
            analysis_y(e1, o1);
#pragma unroll
            for (int j = 2; j < 6; ++j) {
                T ll = e0[j] * Constants<T>::K, hl = e1[j] * Constants<T>::K,
                  lh = o0[j] * (-Constants<T>::IK), hh = o1[j] * (-Constants<T>::IK);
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
            az(e, o);
#pragma unroll
            for (int j = 2; j < P - 2; ++j) {
                const int z = z0 + 2 * j;
                if (z < nz) emit(e[j], size_t(z / 2) * plane + out, ox, oy, z / 2);
                if (z + 1 < nz)
                    emit(o[j], size_t((nz + 1) / 2 + z / 2) * plane + out, ox, oy, (nz + 1) / 2 + z / 2);
            }
        }
    }
}
template <int Z, class T, class Emit, bool SingleFold = false>
__global__ void __launch_bounds__(512, 2)
    slide_i(const T *__restrict__ src, int nx, int ny, int nz, Emit emit, int count) {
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
                synthesis_x(el, ol);
                synthesis_x(eh, oh);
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
template<class T> struct Early {
    T o,d,g,b;
    template<int J>
    __device__ __forceinline__ void advance(T low,T high,T& a,T& odd,T& side) {
        using C=Constants<T>;
        T e=low*C::IK, on=high*(-C::K);
        T dn=madd(-C::D,(J==3?madd(-C::K,high,o):o+on),e);
        T gn=madd(-C::G,d+dn,o);
        T bn=madd(-C::B,g+gn,d);
        a=b; odd=madd(-C::A,b+bn,g);
        if constexpr(J==0) side=high;
        if constexpr(J==1) side=madd(-C::D,madd(-C::K,side,on),e);
        if constexpr(J==2) side=madd(-C::G,side+dn,o);
        if constexpr(J==3) {
            dn=madd(-C::D,o+on,e);
            gn=madd(-C::G,d+dn,o);
            bn=madd(-C::B,side+gn,d);
        }
        o=on;d=dn;g=gn;b=bn;
    }
};
// One warp per output z. Stage 8 fresh rows, compute X, then advance
// both interleaved Y columns. The two edge FMAs must remain distinct.
template<int Z,int R,class T,class Emit>
__global__ void __launch_bounds__(32*Z, 2) bridge(const T* __restrict__ src,int nx,int ny,int nz, Emit emit){
    constexpr int P=Z/2+4,ROW=64, SIZE=8*ROW;
    __shared__ T sm[SIZE*Z];
    __shared__ unsigned ys[8*(R+1)],zs[Z+8];
    const int t=threadIdx.x, w=t/32,lane=t&31;
    const int bx=blockIdx.x*56-4, by=blockIdx.y*8*R-4, bz=blockIdx.z*Z-4;
    const unsigned pitch=unsigned(nx)*ny;
    if(t<8*(R+1))ys[t]=unsigned(inverse_coeff<true>(by+t,ny))*nx;
    if(t<Z+8)zs[t]=unsigned(inverse_coeff<true>(bz+t,nz))*pitch;
    const int col=inverse_coeff<true>(bx+2*lane+((t>>5)&1),nx);
    const int ix=bx+lane*2, iz=bz+4+w;
    Early<T> even{}, odd{};
    #pragma unroll 1
    for(int r=0;r<=R;r++){
        if(r>1&&by+8*r-4>=ny)break;
        __syncthreads();
        #pragma unroll
        for(int s=t;s<SIZE;s+=32*Z){
        unsigned at=ys[r*8+(s>>6)]+col;
        T e[P],o[P];
        #pragma unroll
        for(int j=0;j<P;++j){
            e[j]=src[zs[2*j]+at];
            o[j]=src[zs[2*j+1]+at];
        }
        exact_sz(e,o);
        #pragma unroll
        for(int j=2;j<P-2;++j){
            sm[(2*j-4)*SIZE+s]=e[j];sm[(2*j-3)*SIZE+s]=o[j];
        }
        }
        __syncthreads();
        if(w<Z&&iz<nz){
            T u{},v{};
            auto pair = [&](auto jj) {
                constexpr int j=decltype(jj)::value;
                const int off=w*SIZE+2*j*ROW+lane;
                T e0=sm[off],e1=sm[off+32],h0=sm[off+ROW],h1=sm[off+ROW+32];
                synthesis_x(e0,e1); synthesis_x(h0,h1);
                T a,b,c,d;
                even.template advance<j>(e0,h0,a,b,u);
                odd.template advance<j>(e1,h1,c,d,v);
                const int y=by+8*r-4+2*j;
                if(r && lane>=2 && lane<30 && ix<nx){
                    const unsigned pos=unsigned(iz)*pitch+unsigned(y)*nx+ix;
                    if(y<ny){emit(a,pos);if(ix+1<nx)emit(c,pos+1);}
                    if(y+1<ny){emit(b,pos+nx);if(ix+1<nx)emit(d,pos+nx+1);}
                }
            };
            pair(std::integral_constant<int,0>{});pair(std::integral_constant<int,1>{});
            pair(std::integral_constant<int,2>{});pair(std::integral_constant<int,3>{});
        }
    }
}
}
