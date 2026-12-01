#include <arm_neon.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "ggml.h"
#include "ggml-cpu.h"
static inline float F16(uint16_t b){ union{_Float16 h;uint16_t u;} v; v.u=b; return (float)v.h; }
static float LiveDot(const uint16_t* x, const float* y, int64_t n) {
  float s=0; ggml_get_type_traits_cpu(GGML_TYPE_F16)->vec_dot((int)n,&s,0,x,0,(const float*)y,0,1); return s;
}
static float inner(float sumf,const float* xf,const float* yf,int m){
  int ii=0; const int np=m&~15; float32x4_t sum[4];
  for(auto&v:sum) v=vdupq_n_f32(0);
  for(;ii<np;ii+=16) for(int j=0;j<4;++j) sum[j]=vfmaq_f32(sum[j],vld1q_f32(xf+ii+j*4),vld1q_f32(yf+ii+j*4));
  float32x4_t s0=vaddq_f32(sum[0],sum[2]); float32x4_t s1=vaddq_f32(sum[1],sum[3]); s0=vaddq_f32(s0,s1);
  sumf+=vaddvq_f32(s0);
  for(int k=np;k<m;++k) sumf=std::fmaf(xf[k],yf[k],sumf);
  return sumf;
}
static float Twin(const uint16_t* x, const float* y, int64_t n){
  double sumf=0; int64_t i=0; float tx[64];
  for(;i+64<=n;i+=64){ for(int j=0;j<64;++j) tx[j]=F16(x[i+j]); sumf+=(double)inner(0.0f,tx,y+i,64); }
  if(i<n){ int nr=(int)(n-i); for(int j=0;j<nr;++j) tx[j]=F16(x[i+j]); sumf+=(double)inner(0.0f,tx,y+i,nr); }
  return (float)sumf;
}
int main(){
  ggml_cpu_init();
  FILE* f=fopen("/tmp/kolibri11-u3-oracle-tap/realrows.bin","rb");
  std::vector<uint16_t> x(128); std::vector<float> y(128);
  int bad=0;
  for(int r=0;r<288;++r){
    fread(x.data(),2,128,f); fread(y.data(),4,128,f);
    if(Twin(x.data(),y.data(),128)!=LiveDot(x.data(),y.data(),128)) ++bad;
  }
  printf("real rows: twin-vs-live mismatches=%d/288\n",bad);
  return 0;
}
