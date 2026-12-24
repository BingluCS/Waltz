#include "codec.hpp"
#include "format/Layout.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using namespace waltz_cpu_detail;
template<class T> struct C {
    static constexpr T A=T(-1.586134342059924),B=T(-0.052980118572961);
    static constexpr T G=T(0.882911075530934),D=T(0.443506852043971);
    static constexpr T K=T(1.1496043988602418),IK=T(1)/K;
};

unsigned low(unsigned n) { return (n+1)/2; }
int mirror(int p,int n) { if(n<=1)return 0;int r=p%(2*n-2);if(r<0)r+=2*n-2;return r<n?r:2*n-2-r; }
int coeff(int p,int n) { int r=mirror(p,n);return r/2+(r%2?int(low(n)):0); }
std::size_t at(const WaltzConfig& s,unsigned x,unsigned y,unsigned z) { return (std::size_t(z)*s.dimy+y)*s.dimx+x; }

template<class T> void ay(T* e,T* o,int p) {
    for(int j=0;j<p-1;++j)o[j]=std::fma(C<T>::A,e[j]+e[j+1],o[j]);
    for(int j=1;j<p-1;++j)e[j]=std::fma(C<T>::B,o[j-1]+o[j],e[j]);
    for(int j=1;j<p-2;++j)o[j]=std::fma(C<T>::G,e[j]+e[j+1],o[j]);
    for(int j=2;j<p-2;++j)e[j]=std::fma(C<T>::D,o[j-1]+o[j],e[j]);
}
template<class T> void az(T* e,T* o,int p) {
    ay(e,o,p);
    for(int j=2;j<p-2;++j) { e[j]*=C<T>::K;o[j]*=-C<T>::IK; }
}
template<class T> void sz(T* e,T* o,int p) {
    const T first=o[0],last=o[p-1];
    for(int j=0;j<p;++j) { e[j]*=C<T>::IK;o[j]*=-C<T>::K; }
    // Production CUDA13.1 default-fmad PTX contracts the one-use endpoints'
    // normalization with the subsequent sum; preserve that actual profile.
    for(int j=1;j<p;++j) {
        const T sum=j==1?std::fma(first,-C<T>::K,o[1]):
                    j==p-1?std::fma(last,-C<T>::K,o[p-2]):o[j-1]+o[j];
        e[j]=std::fma(-C<T>::D,sum,e[j]);
    }
    for(int j=1;j<p-1;++j)o[j]=std::fma(-C<T>::G,e[j]+e[j+1],o[j]);
    for(int j=2;j<p-1;++j)e[j]=std::fma(-C<T>::B,o[j-1]+o[j],e[j]);
    for(int j=2;j<p-2;++j)o[j]=std::fma(-C<T>::A,e[j]+e[j+1],o[j]);
}
template<class T> void ax(T* e,T* o) {
    for(int j=0;j<32;++j)o[j]=std::fma(C<T>::A,e[j]+e[j==31?j:j+1],o[j]);
    for(int j=0;j<32;++j)e[j]=std::fma(C<T>::B,o[j]+o[j?j-1:j],e[j]);
    for(int j=0;j<32;++j)o[j]=std::fma(C<T>::G,e[j]+e[j==31?j:j+1],o[j]);
    for(int j=0;j<32;++j)e[j]=std::fma(C<T>::D,o[j]+o[j?j-1:j],e[j]);
    for(int j=0;j<32;++j) { e[j]*=C<T>::K;o[j]*=-C<T>::IK; }
}
template<class T> void sx(T* e,T* o) {
    for(int j=0;j<32;++j) { e[j]*=C<T>::IK;o[j]*=-C<T>::K; }
    for(int j=0;j<32;++j)e[j]=std::fma(-C<T>::D,o[j]+o[j?j-1:j],e[j]);
    for(int j=0;j<32;++j)o[j]=std::fma(-C<T>::G,e[j]+e[j==31?j:j+1],o[j]);
    for(int j=0;j<32;++j)e[j]=std::fma(-C<T>::B,o[j]+o[j?j-1:j],e[j]);
    for(int j=0;j<32;++j)o[j]=std::fma(-C<T>::A,e[j]+e[j==31?j:j+1],o[j]);
}

// Independent per-axis oracle for both scalar and SIMD production builds.
// Work on a snapshot of each axis so a reflected read never sees a prior write.
template<class T, bool Inverse>
void reference_transform(T* data, T* original, const WaltzConfig& full, int lxy, int lz, bool dyadic) {
    constexpr int depth = std::is_same_v<T, float> ? 16 : 8;
    auto axis = [&](int a, int xy, int z, int tile) {
        int dims[] = {int(full.dimx), int(full.dimy), int(full.dimz)};
        for (int i = 0; i < xy; ++i) {
            dims[0] = low(dims[0]);
            dims[1] = low(dims[1]);
        }
        for (int i = 0; i < z; ++i) dims[2] = low(dims[2]);
        const size_t stride[] = {1, full.dimx, size_t(full.dimx) * full.dimy};
        const int n = dims[a], pairs = tile / 2 + 4;
        std::copy_n(data, full.num, original);
        dims[a] = 1;
        for (int k = 0; k < dims[2]; ++k)
            for (int j = 0; j < dims[1]; ++j)
                for (int i = 0; i < dims[0]; ++i) {
                    const size_t base = at(full, i, j, k);
                    for (int start = 0; start < n; start += tile) {
                        T even[32], odd[32];
                        for (int t = 0; t < pairs; ++t) {
                            const int x = start + 2*t - 4;
                            even[t] = original[base + stride[a] * (Inverse ? coeff(x,n) : mirror(x,n))];
                            odd[t] = original[base + stride[a] * (Inverse ? coeff(x+1,n) : mirror(x+1,n))];
                        }
                        if (a == 0) {
                            if constexpr (Inverse) sx(even, odd);
                            else ax(even, odd);
                        } else {
                            if constexpr (Inverse) sz(even, odd, pairs);
                            else az(even, odd, pairs);
                        }
                        for (int t = 0; t < tile && start+t < n; ++t) {
                            const int pos = Inverse ? start+t : coeff(start+t, n);
                            const int pair = 2 + t / 2;
                            data[base + pos * stride[a]] = (t & 1) ? odd[pair] : even[pair];
                        }
                    }
                }
    };
    if (!dyadic && !Inverse)
        for (int l = 0; l < lz; ++l) axis(2, 0, l, depth);
    for (int i = 0; i < lxy; ++i) {
        const int l = Inverse ? lxy - 1 - i : i, z = dyadic ? l : 0;
        if (dyadic && Inverse) axis(2, l, l, depth);
        axis(Inverse ? 0 : 1, l, z, Inverse ? 56 : 8);
        axis(Inverse ? 1 : 0, l, z, Inverse ? 8 : 56);
        if (dyadic && !Inverse) axis(2, l, l, depth / 2);
    }
    if (!dyadic && Inverse)
        for (int l = lz - 1; l >= 0; --l) axis(2, 0, l, depth);
}

// Direct CPU emulation of halo3d::{forward,inverse}, preserving its 3D
// coefficient gathers, 32-lane X shuffles, shared-memory layout, and actual
// GPU tile sizes. This is deliberately independent of the line decomposition
// in transform.cpp, and catches reflect-before-synthesis mistakes.
template<class T> void gpu_forward_level(std::vector<T>& data,const WaltzConfig& full, const WaltzConfig& n) {
    const int Z=std::is_same_v<T, float>?8:4,P=Z/2+4;
    const std::vector<T> src=data;
    std::vector<T> shared(std::size_t(Z+8)*448);
    for(unsigned bz=0;bz<n.dimz;bz+=Z)for(unsigned by=0;by<n.dimy;by+=8)for(unsigned bx=0;bx<n.dimx;bx+=56) {
        for(int k=0;k<Z+8;++k) {
            T ye[8][32],yo[8][32],ye1[8][32],yo1[8][32];
            for(int lane=0;lane<32;++lane) {
                const int x0=mirror(int(bx)+2*lane-4,n.dimx),x1=mirror(int(bx)+2*lane-3,n.dimx),z=mirror(int(bz)+k-4,n.dimz);
                T e0[8],o0[8],e1[8],o1[8];
                for(int j=0;j<8;++j) {
                    const int y0=mirror(int(by)+2*j-4,n.dimy),y1=mirror(int(by)+2*j-3,n.dimy);
                    e0[j]=src[at(full,x0,y0,z)];o0[j]=src[at(full,x0,y1,z)];
                    e1[j]=src[at(full,x1,y0,z)];o1[j]=src[at(full,x1,y1,z)];
                }
                ay(e0,o0,8);ay(e1,o1,8);
                for(int j=2;j<6;++j) {
                    ye[j][lane]=e0[j]*C<T>::K;ye1[j][lane]=e1[j]*C<T>::K;
                    yo[j][lane]=o0[j]*(-C<T>::IK);yo1[j][lane]=o1[j]*(-C<T>::IK);
                }
            }
            for(int j=2;j<6;++j) {
                ax(ye[j],ye1[j]);ax(yo[j],yo1[j]);
                for(int lane=2;lane<30;++lane) {
                    const std::size_t i=std::size_t(k)*448+(j-2)*56+lane-2;
                    shared[i]=ye[j][lane];shared[i+28]=ye1[j][lane];
                    shared[i+4*56]=yo[j][lane];shared[i+4*56+28]=yo1[j][lane];
                }
            }
        }
        for(int c=0;c<448;++c) {
            const int ry=c/56,rx=c%56,px=bx+2*(rx%28)+rx/28,py=by+2*(ry%4)+ry/4;
            if(px>=int(n.dimx)||py>=int(n.dimy))continue;
            const int x=px/2+(px%2?low(n.dimx):0),y=py/2+(py%2?low(n.dimy):0);
            T e[12],o[12];
            for(int j=0;j<P;++j) { e[j]=shared[2*j*448+c];o[j]=shared[(2*j+1)*448+c]; }
            az(e,o,P);
            for(int j=2;j<P-2;++j) {
                const int z=bz+2*j-4;
                if(z<int(n.dimz))data[at(full,x,y,z/2)]=e[j];
                if(z+1<int(n.dimz))data[at(full,x,y,low(n.dimz)+z/2)]=o[j];
            }
        }
    }
}

template<class T> void gpu_inverse_level(std::vector<T>& data,const WaltzConfig& full, const WaltzConfig& n,int Z) {
    const int P=Z/2+4;
    const std::vector<T> src=data;
    std::vector<T> shared(std::size_t(Z)*1024);
    for(unsigned bz=0;bz<n.dimz;bz+=Z)for(unsigned by=0;by<n.dimy;by+=8)for(unsigned bx=0;bx<n.dimx;bx+=56) {
        for(int c=0;c<1024;++c) {
            const int x=coeff(int(bx)+c%64-4,n.dimx),y=coeff(int(by)+c/64-4,n.dimy);
            T e[12],o[12];
            for(int j=0;j<P;++j) {
                e[j]=src[at(full,x,y,coeff(int(bz)+2*j-4,n.dimz))];
                o[j]=src[at(full,x,y,coeff(int(bz)+2*j-3,n.dimz))];
            }
            sz(e,o,P);
            for(int j=2;j<P-2;++j) { shared[(2*j-4)*1024+c]=e[j];shared[(2*j-3)*1024+c]=o[j]; }
        }
        for(int k=0;k<Z&&bz+k<n.dimz;++k) {
            T xy[16][64];
            for(int row=0;row<16;++row) {
                T e[32],o[32];
                for(int lane=0;lane<32;++lane) { e[lane]=shared[k*1024+row*64+2*lane];o[lane]=shared[k*1024+row*64+2*lane+1]; }
                sx(e,o);
                for(int lane=0;lane<32;++lane) { xy[row][2*lane]=e[lane];xy[row][2*lane+1]=o[lane]; }
            }
            for(int col=4;col<60&&int(bx)+col-4<int(n.dimx);++col) {
                T e[8],o[8];
                for(int j=0;j<8;++j) { e[j]=xy[2*j][col];o[j]=xy[2*j+1][col]; }
                sz(e,o,8);
                for(int j=2;j<6;++j) {
                    const unsigned y=by+2*j-4,x=bx+col-4;
                    if(y<n.dimy)data[at(full,x,y,bz+k)]=e[j];
                    if(y+1<n.dimy)data[at(full,x,y+1,bz+k)]=o[j];
                }
            }
        }
    }
}

template<class T> void equal(const std::vector<T>& a,const std::vector<T>& b,const char* label,const WaltzConfig& s,unsigned xy,unsigned z) {
    if(!std::memcmp(a.data(),b.data(),a.size()*sizeof(T)))return;
    for(std::size_t i=0;i<a.size();++i)if(std::memcmp(&a[i],&b[i],sizeof(T))) {
        std::fprintf(stderr,"%s f%u %ux%ux%u xy%u z%u mismatch[%zu]: %a != %a\n",label,unsigned(sizeof(T)*8),s.dimx,s.dimy,s.dimz,xy,z,i,double(a[i]),double(b[i]));
        throw std::runtime_error("transform bitwise comparison failed");
    }
}

template<class T> std::vector<T> samples(const WaltzConfig& s) {
    std::vector<T> result(s.num);std::uint32_t rng=727;
    for(auto& v:result) { rng=rng*1664525U+1013904223U;v=T(std::int32_t(rng))/T(1048576); }
    if(result.size()>7) { result[0]=T(0);result[1]=-T(0);result[2]=T(1);result[3]=T(-1); }
    return result;
}

template<class T> void test_type() {
    const WaltzConfig shapes[] = {
        {1,1,1}, {2,2,2}, {2,3,4}, {3,2,1}, {7,9,5}, {9,11,13}, {15,17,19},
        {16,8,8}, {8,16,9}, {17,5,33}, {57,9,17}, {65,17,19}, {11,13,257},
        {64,64,64}, {65,67,69}, {137,139,141}, {7,7}, {113,71}, {113,71,1}, {513,65,7},
        // Last X load at the edge of the halo, then odd and even low/high band lengths.
        {23,11}, {24,11}, {25,11}, {31,9,9}, {32,9,9}, {33,9,9},
        // Direct X band reads at narrow widths and across adjacent strips in Plane mode.
        {9,17}, {10,17}, {17,33}, {29,65,7}, {63,73,9}, {64,73,9}, {65,73,9},
        // Reuse Y state across strips, then restart at thread, Z and level boundaries.
        {47,257}, {48,256,3}, {49,257,17},
        // Full-width forward and inverse strips, with and without SIMD tails.
        {1024,17}, {1025,65}, {1025,33,9}, {1025,9,9}, {2049,9,9}, {1,1,257}, {33,33,257}
    };
    for (const WaltzConfig& s : shapes) {
        const auto original = samples<T>(s);
        std::vector<T> scratch(s.num), bands(s.num), actual(s.num);
        const unsigned xy = WALTZ::wavelet_levels(std::min(s.dimx, s.dimy));
        const unsigned z = WALTZ::wavelet_levels(s.dimz);
        const bool dyadic = xy == z;
        size_t stride;
        size_t bytes = transform_work_bytes<T>(s, dyadic, stride);
        T* work = static_cast<T*>(std::aligned_alloc(64, std::max<size_t>(bytes, 64)));
        if (!work) throw std::bad_alloc();

        // Exercise the production transform at every valid pyramid depth.
        // Without quantization, all Morton blocks must be treated as active.
        const uint32_t depth = WALTZ::morton_depth(s, dyadic, z);
        std::vector<uint8_t> active(((s.dimx + 15) / 16) * ((s.dimy + 15) / 16) *
                                    ((s.dimz + depth - 1) / depth), 1);
        for (unsigned l = 0; l <= std::max(xy, z); ++l) {
            const unsigned lxy = std::min(xy, l), lz = std::min(z, l);
            auto reference = original;
            reference_transform<T, false>(reference.data(), scratch.data(), s, lxy, lz, dyadic);
            if (s.ndims == 2) dwt2d(original.data(), actual.data(), bands.data(), s, lxy, work, stride);
            else dwt3d(original.data(), actual.data(), scratch.data(), bands.data(), s, lxy, lz, dyadic, work, stride);
            equal(reference, actual, "production forward", s, lxy, lz);
            reference_transform<T, true>(reference.data(), scratch.data(), s, lxy, lz, dyadic);
            const T* inverse = s.ndims == 2
                ? idwt2d(actual.data(), scratch.data(), bands.data(), active.data(), s, lxy, work, stride)
                : idwt3d(actual.data(), scratch.data(), bands.data(), active.data(), depth, s, lxy, lz, dyadic, work, stride);
            equal(reference, {inverse, inverse + s.num}, "production inverse", s, lxy, lz);
        }

        std::free(work);
        bytes = transform_work_bytes<T>(s, false, stride);
        work = static_cast<T*>(std::aligned_alloc(64, std::max<size_t>(bytes, 64)));
        if (!work) throw std::bad_alloc();

        // Compare Plane synthesis of arbitrary coefficients, including pure Z or XY.
        const unsigned schedules[][2] = {{0,0}, {0,3}, {2,0}, {1,2}, {3,1}, {5,5}, {xy,z}};
        for (const auto& schedule : schedules) {
            const unsigned lxy = std::min(schedule[0], xy), lz = std::min(schedule[1], z);
            auto reference = original;
            reference_transform<T, false>(reference.data(), scratch.data(), s, lxy, lz, false);
            if (s.ndims == 2) dwt2d(original.data(), actual.data(), bands.data(), s, lxy, work, stride);
            else dwt3d(original.data(), actual.data(), scratch.data(), bands.data(), s, lxy, lz, false, work, stride);
            equal(reference, actual, "production plane forward", s, lxy, lz);
            reference = original;
            std::copy(original.begin(), original.end(), actual.data());
            reference_transform<T, true>(reference.data(), scratch.data(), s, lxy, lz, false);
            const T* inverse = s.ndims == 2
                ? idwt2d(actual.data(), scratch.data(), bands.data(), active.data(), s, lxy, work, stride)
                : idwt3d(actual.data(), scratch.data(), bands.data(), active.data(), depth, s, lxy, lz, false, work, stride);
            equal(reference, {inverse, inverse + s.num}, "production plane inverse", s, lxy, lz);
        }

        std::free(work);

        // Stress reflection even after axes collapse to one sample. These
        // artificial depths are outside the codec's low-band storage contract.
        if (s.dimx > 65 || s.dimy > 17) continue;
        WaltzConfig sizes[6];
        sizes[0] = s;
        auto forward = original;
        for (unsigned l = 0; l < 5; ++l) {
            const WaltzConfig& n = sizes[l];
            sizes[l+1] = {low(n.dimx), low(n.dimy), low(n.dimz)};
            gpu_forward_level(forward, s, n);
            auto reference = original;
            reference_transform<T, false>(reference.data(), scratch.data(), s, l+1, l+1, true);
            equal(reference, forward, "GPU tiled forward", s, l+1, l+1);
            auto inverse = original;
            for (int j = int(l); j >= 0; --j)
                gpu_inverse_level(inverse, s, sizes[j], std::is_same_v<T, float> ? 16 : 8);
            reference = original;
            reference_transform<T, true>(reference.data(), scratch.data(), s, l+1, l+1, true);
            equal(reference, inverse, "GPU tiled inverse", s, l+1, l+1);
        }
    }
}

template<class T> void bench_type(const WaltzConfig& s,unsigned xy,unsigned z) {
    const size_t bytes = s.num * sizeof(T);
    const auto original = samples<T>(s);
    std::vector<T> data(s.num), scratch(s.num), bands(s.num);
    std::vector<uint8_t> active(((s.dimx + 15) / 16) * ((s.dimy + 15) / 16) * s.dimz, 1);
    size_t stride;
    const size_t work_bytes = transform_work_bytes<T>(s, xy == z, stride);
    T* work = static_cast<T*>(std::aligned_alloc(64, work_bytes));
    if (!work) throw std::bad_alloc();
    const T* result = data.data();
    constexpr unsigned repeats=5;
    for(bool inv:{false,true}) {
        double total=0;std::uint64_t hash=1469598103934665603ULL;
        for(unsigned run=0;run<=repeats;++run) {
            if (inv) std::memcpy(data.data(), original.data(), bytes);
            const auto begin=std::chrono::steady_clock::now();
            if (inv)
                result = s.ndims == 2
                    ? idwt2d(data.data(), scratch.data(), bands.data(), active.data(), s, xy, work, stride)
                    : idwt3d(data.data(), scratch.data(), bands.data(), active.data(), 1, s, xy, z, xy == z, work, stride);
            else if (s.ndims == 2)
                dwt2d(original.data(), data.data(), bands.data(), s, xy, work, stride);
            else
                dwt3d(original.data(), data.data(), scratch.data(), bands.data(), s, xy, z, xy == z, work, stride);
            const auto end=std::chrono::steady_clock::now();
            if(run)total+=std::chrono::duration<double>(end-begin).count();
        }
        const auto* p=reinterpret_cast<const unsigned char*>(result);
        for(std::size_t i=0;i<bytes;++i) { hash^=p[i];hash*=1099511628211ULL; }
        std::printf("RAW_BENCH f%zu %ux%ux%u %s ms=%.6f MiB_s=%.3f hash=%016llx\n",
                    sizeof(T)*8,s.dimx,s.dimy,s.dimz,inv?"inverse":"forward",total*1000/repeats,
                    double(bytes)*repeats/(1048576*total),static_cast<unsigned long long>(hash));
    }
    std::free(work);
}
} // namespace

int main(int argc,char** argv) {
    try {
        if(argc==2&&!std::strcmp(argv[1],"--bench")) {
            bench_type<float>({64,64,64},3,3);bench_type<double>({64,64,64},3,3);
            bench_type<float>({128,128,8},4,0);bench_type<double>({128,128,8},4,0);
            bench_type<float>({128,128,128},4,4);bench_type<double>({128,128,128},4,4);
            bench_type<float>({512,512,8},5,0);bench_type<double>({512,512,8},5,0);
            return 0;
        }
        test_type<float>();test_type<double>();
        std::puts("transform tests passed");
    } catch(const std::exception& e) { std::fprintf(stderr,"%s\n",e.what());return 1; }
}
