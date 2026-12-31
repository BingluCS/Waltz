#include <stdexcept>
#include <vector>
#include <algorithm>
#include <cmath>
#include <iostream>
#include "codec.cuh"
#include "format/Layout.hpp"
#include <type_traits>
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
namespace waltz_test {
template <class T>
void forward_level(const T* input, T* output, dim3 dims, dim3 active, int axes);
} // namespace waltz_test

static int levels(int n){int l=0;while(n>8 && l<5){n=(n+1)/2;++l;}return l;}
template<class T>void line(std::vector<T>& v){
 const int ne=(v.size()+1)/2,no=v.size()/2;if(!no)return;
 std::vector<T> e(ne),o(no);
 for(int i=0;i<ne;++i)e[i]=v[2*i];for(int i=0;i<no;++i)o[i]=v[2*i+1];
 for(int i=0;i<no;++i)o[i]=std::fma(CDF97::alpha<T>,T(e[i]+e[std::min(i+1,ne-1)]),o[i]);
 for(int i=0;i<ne;++i)e[i]=std::fma(CDF97::beta<T>,T(o[std::max(i-1,0)]+o[std::min(i,no-1)]),e[i]);
 for(int i=0;i<no;++i)o[i]=std::fma(CDF97::gamma<T>,T(e[i]+e[std::min(i+1,ne-1)]),o[i]);
 for(int i=0;i<ne;++i)e[i]=std::fma(CDF97::delta<T>,T(o[std::max(i-1,0)]+o[std::min(i,no-1)]),e[i]);
 for(int i=0;i<ne;++i)v[i]=e[i]*CDF97::scale<T>;
 for(int i=0;i<no;++i)v[ne+i]=o[i]*(-CDF97::inv_scale<T>);
}
template<class T>void axis(std::vector<T>& data,dim3 full,dim3 n,int a){
 const auto idx=[&](int x,int y,int z){return (size_t(z)*full.y+y)*full.x+x;};
 const int length=a==0?n.x:a==1?n.y:n.z;
 std::vector<T> v(length);
 const int aa=a==0?n.y:n.x,bb=a==2?n.y:n.z;
 for(int j=0;j<bb;++j)for(int i=0;i<aa;++i){
  for(int k=0;k<length;++k)v[k]=data[a==0?idx(k,i,j):a==1?idx(i,k,j):idx(i,j,k)];
  line(v);
  for(int k=0;k<length;++k)data[a==0?idx(k,i,j):a==1?idx(i,k,j):idx(i,j,k)]=v[k];
 }
}
template<class T>void check(dim3 d,int ndims){
 using namespace WALTZ::allhalo;
 const size_t count=size_t(d.x)*d.y*d.z,bytes=count*sizeof(T);
 std::vector<T> input(count),cpu,gpu(count),back(count);
 for(size_t i=0;i<count;++i)input[i]=T(.5*std::sin(i*.071)+.3*std::cos(i*.013)+(i%37==0?2.0:0.0));
 cpu=input;T *a,*b,*work;ck(cudaMalloc(&a,bytes));ck(cudaMalloc(&b,bytes));ck(cudaMalloc(&work,bytes));
 ck(cudaMemcpy(a,input.data(),bytes,cudaMemcpyHostToDevice));
 const int lxy=levels(std::min(d.x,d.y)),lz=levels(d.z);const bool dyadic=lxy==lz;
 const auto step=[&](dim3 active,int axes){
  // Untimed reference fixture preserves every untouched high band explicitly.
  ck(cudaMemcpy(b,a,bytes,cudaMemcpyDeviceToDevice));
  waltz_test::forward_level(a, b, d, active, axes);
  if(axes==3){
   axis(cpu, d, active, 2);
   axis(cpu, d, active, 1);
   axis(cpu, d, active, 0);
  }else if(axes==2){
   axis(cpu,d,active,1);axis(cpu,d,active,0);
  }else{
   axis(cpu,d,active,2);
  }
  ck(cudaGetLastError());ck(cudaDeviceSynchronize());std::swap(a,b);
 };
 dim3 active=d;
 if(dyadic)for(int l=0;l<lxy;++l){step(active,3);active=shrink(active,3);}
 else{
  for(int l=0;l<lz;++l){step(active,1);active=shrink(active,1);}
  active=d;for(int l=0;l<lxy;++l){step(active,2);active=shrink(active,2);}
 }
 ck(cudaMemcpy(gpu.data(),a,bytes,cudaMemcpyDeviceToHost));
 double max_coeff=0,scale=0;
 for(size_t i=0;i<count;++i){max_coeff=std::max(max_coeff,std::abs(double(gpu[i])-double(cpu[i])));scale=std::max(scale,std::abs(double(cpu[i])));}
 const double tol=std::is_same_v<T, float>?2e-5:2e-13;
 if(max_coeff>tol*(1+scale))throw std::runtime_error("independent lifting coefficient mismatch");
 ck(cudaMemset(b,0xff,bytes));ck(cudaMemset(work,0xff,bytes));
 if (ndims == 2) {
   idwt2d<CoefficientLayout::Decode>(a, work, b, d, lxy, Store<T>{b}, nullptr, 1, nullptr);
 } else {
   // Match the decoder's separate coarse workspace for multilevel Dyadic data.
   if (dyadic && lxy > 1) {
     const dim3 low = shrink(d, 3);
     const size_t pitch = size_t(d.x) * sizeof(T);
     cudaMemcpy3DParms copy{};
     copy.srcPtr = make_cudaPitchedPtr(a, pitch, pitch, d.y);
     copy.dstPtr = make_cudaPitchedPtr(work, pitch, pitch, d.y);
     copy.extent = make_cudaExtent(size_t(low.x) * sizeof(T), low.y, low.z);
     copy.kind = cudaMemcpyDeviceToDevice;
     ck(cudaMemcpy3D(&copy));
   }
   idwt3d<CoefficientLayout::Decode>(a, work, b, d, lxy, lz, dyadic, Store<T>{b}, nullptr, 1, nullptr);
 }
 ck(cudaDeviceSynchronize());
 ck(cudaMemcpy(back.data(),b,bytes,cudaMemcpyDeviceToHost));double worst=0;
 for(size_t i=0;i<count;++i){if(!std::isfinite(back[i]))throw std::runtime_error("nonfinite inverse");worst=std::max(worst,std::abs(double(back[i])-double(input[i])));}
 if(worst>(std::is_same_v<T, float>?3e-5:3e-13))throw std::runtime_error("unquantized roundtrip mismatch");
 std::cout<<"PASS bytes="<<sizeof(T)<<" ndims="<<ndims<<" shape="<<d.x<<","<<d.y<<","<<d.z<<" levels="<<lxy<<","<<lz
  <<" coeff_error="<<max_coeff<<" roundtrip_error="<<worst<<"\n";
 ck(cudaFree(a));ck(cudaFree(b));ck(cudaFree(work));
}
int main()try{
 // A 2D image and a single-slice 3D volume have distinct entry points.
 for(dim3 d:{dim3(7,7,1),dim3(32,32,1),dim3(113,71,1)}) {
   check<float>(d,2);check<double>(d,2);
 }
 for(dim3 d:{dim3(12,12,12),dim3(24,24,24),dim3(48,48,48),dim3(96,96,96),dim3(192,192,192),
   dim3(9,9,9),dim3(16,16,16),dim3(65,65,65),dim3(65,67,33),dim3(128,128,9),
   dim3(17,19,129),dim3(1,1,32),dim3(32,32,1),dim3(7,7,1),dim3(113,71,1),dim3(7,7,7),dim3(1,17,65),
   dim3(33,35,98),dim3(33,35,100),dim3(2,2,32),dim3(17,19,8193),dim3(32,32,3)}) {
   check<float>(d,3);check<double>(d,3);
 }
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
