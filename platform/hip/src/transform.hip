#include "transformers/all_halo.cuh"
#include "quantize.cuh"
#include "pwe.cuh"

namespace WALTZ::allhalo {

template<class T, bool Regular>
void dwt(const T* input, T* a, T* b, T* coefficients, dim3 full,
         int lxy, int lz, bool dyadic, gpu::Stream stream) {
    // Dyadic transforms XYZ together. Plane finishes Z before the XY pyramid.
    const T* current=input;
    if(dyadic) {
        dim3 active=full;
        for(int l=0;l<lxy;++l) {
            T* next=(l&1)?b:a;
            constexpr int Z=sizeof(T)==4?8:4;
            const dim3 grid((active.x+55)/56,(active.y+7)/8,(active.z+Z-1)/Z);
            const auto emit=Quant<T,Regular>{next,full,active,true,l+1==lxy};
            if(l==0 && lxy>1) {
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

// The last level writes the output or checks it against the input for PWE.
template<CoefficientLayout Layout, class T, class Final>
void idwt(T* coefficients, T* a, T* b, dim3 full, int lxy, int lz,
          bool dyadic, Final final, gpu::Stream stream) {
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

template void dwt<float, true>(const float*, float*, float*, float*, dim3, int, int, bool, gpu::Stream);
template void dwt<float, false>(const float*, float*, float*, float*, dim3, int, int, bool, gpu::Stream);
template void idwt<CoefficientLayout::Compression>(float*, float*, float*, dim3, int, int, bool,
        native_repairs::Emit<float>, gpu::Stream);
template void idwt<CoefficientLayout::Decode>(float*, float*, float*, dim3, int, int, bool,
        Store<float>, gpu::Stream);

template void dwt<double, true>(const double*, double*, double*, double*, dim3, int, int, bool, gpu::Stream);
template void dwt<double, false>(const double*, double*, double*, double*, dim3, int, int, bool, gpu::Stream);
template void idwt<CoefficientLayout::Compression>(double*, double*, double*, dim3, int, int, bool,
        native_repairs::Emit<double>, gpu::Stream);
template void idwt<CoefficientLayout::Decode>(double*, double*, double*, dim3, int, int, bool,
        Store<double>, gpu::Stream);

} // namespace WALTZ::allhalo
