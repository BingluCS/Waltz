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

// The last level writes the output or checks it against the input for PWE.
template<CoefficientLayout Layout, class T, class Final>
void idwt(T* coefficients, T* a, T* b, dim3 full, int lxy, int lz,
          bool dyadic, Final final, gpu::Stream stream) {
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

#ifdef WALTZ_BUILD_TESTS
template void idwt<CoefficientLayout::Contiguous>(float*, float*, float*, dim3, int, int, bool,
        Store<float>, gpu::Stream);
template void idwt<CoefficientLayout::Contiguous>(double*, double*, double*, dim3, int, int, bool,
        Store<double>, gpu::Stream);
#endif

} // namespace WALTZ::allhalo
