#include "vllm/model_executor/model_loader/gguf_reader.h"
#include "vllm/model_executor/model_loader/gguf_keep_quant.h"
#include "vt/quant.h"
#include "vt/cpu/cpu_quant_blocks.h"
#include "ggml.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>
extern "C" void quantize_row_q8_K(const float* src, void* dst, int64_t n);
// exact ref body, compiled HERE with our flags — comparison target
static void ref_local(const float* GGML_RESTRICT x, void* GGML_RESTRICT vy, int64_t k) {
  struct B { float d; int8_t qs[256]; int16_t bsums[16]; };
  B* y = (B*)vy;
  for (int64_t i=0;i<k/256;i++){
    float max=0, amax=0;
    for (int j=0;j<256;++j){ float ax=fabsf(x[j]); if(ax>amax){amax=ax;max=x[j];} }
    if(!amax){ y[i].d=0; memset(y[i].qs,0,256); memset(y[i].bsums,0,32); x+=256; continue; }
    const float iscale=-127.f/max;
    for (int j=0;j<256;++j){ int v; float fval=iscale*x[j]+12582912.f; memcpy(&v,&fval,4); v=(v&0x007fffff)-0x00400000; y[i].qs[j]=v<127?v:127; }
    for (int j=0;j<16;++j){ int sum=0; for(int ii=0;ii<16;++ii) sum+=y[i].qs[j*16+ii]; y[i].bsums[j]=sum; }
    y[i].d=1/iscale; x+=256;
  }
}
int main(int argc, char** argv) {
  // argv[2] = tap tag; read first record from tsv
  std::ifstream in(argv[2]);
  std::string line, cur; bool started=false; std::vector<float> x;
  while (std::getline(in, line)) {
    int f1=line.find('\t'); int f2=line.find('\t',f1+1); int f3=line.find('\t',f2+1); int f4=line.find('\t',f3+1);
    if (f4<0) continue;
    std::string rec=line.substr(0,f1), kind=line.substr(f1+1,f2-f1-1), tag=line.substr(f2+1,f3-f2-1);
    long long idx=std::atoll(line.substr(f3+1,f4-f3-1).c_str());
    if (kind!="op"||tag!=argv[3]) continue;
    if (cur!=rec||idx==0){ if(started) break; started=true; cur=rec; }
    x.push_back(std::atof(line.c_str()+f4+1));
  }
  int64_t K=(int64_t)x.size();
  std::vector<uint8_t> a(ggml_row_size(GGML_TYPE_Q8_K,K)), b(a.size());
  const auto& tr0 = vt::cpu::QuantTraits(vt::cpu::QuantTraits(vt::DType::kQ4_K).vec_dot_type);
  (void)tr0;
  quantize_row_q8_K(x.data(),a.data(),K);
  ref_local(x.data(),b.data(),K);
  int lm=0; for(size_t i=0;i<a.size();++i) if(a[i]!=b[i]) ++lm;
  std::printf("ref_local_vs_ggml=%d\n",lm);
  tr0.from_float(x.data(),b.data(),K);
  int mm=0; size_t first=(size_t)-1;
  for(size_t i=0;i<a.size();++i) if(a[i]!=b[i]) { ++mm; if(first==(size_t)-1){first=i; std::printf("first_diff idx=%zu a=%d b=%d\n", i,(int)a[i],(int)b[i]);} }
  // dump a mismatching 292-byte block fully for the first diff
  std::printf("K=%lld bytes=%zu act_mismatch_bytes=%d first=%zu\n",(long long)K,a.size(),mm,first);
  if(first!=(size_t)-1){
    size_t blk=first/292;
    for(size_t j=0;j<292;++j) if(a[blk*292+j]!=b[blk*292+j]) std::printf("  blk%zu off%zu a=%d b=%d\n",blk,j,(int)a[blk*292+j],(int)b[blk*292+j]);
  }
  {
    // local arithmetic diagnosis for the first differing quant
    const float* xf = x.data();
    // recompute block 0 max/iscale
    float max=0, amax=0;
    for (int j=0;j<256;++j){float ax=fabsf(xf[j]); if(ax>amax){amax=ax;max=xf[j];}}
    const float iscale=-127.f/max;
    std::printf("max=%.9g iscale=%.9g\n", (double)max,(double)iscale);
    int shown=0;
    for (int j=0;j<256 && shown<6;++j){
      float fval=iscale*xf[j];
      float v1=fval+12582912.f; int i1; memcpy(&i1,&v1,4);
      int ours=(i1 & 0x007fffff)-0x00400000;
      float v2; { float f=fabsf(xf[j]); (void)f; v2=iscale*xf[j]+12582912.f; }
      int i2; memcpy(&i2,&v2,4);
      int ref=(i2 & 0x007fffff)-0x00400000;
      if (ours!=ref){ std::printf("j=%d fval=%.9g v1=%.9g v2=%.9g ours=%d ref=%d\n",j,(double)fval,(double)v1,(double)v2,ours,ref); ++shown; }
    }
  }
  std::mt19937 rng(20261129); std::uniform_real_distribution<float> ud(-3,3);
  std::vector<float> r(K); for(auto&v:r) v=ud(rng);
  quantize_row_q8_K(r.data(),a.data(),K);
  tr0.from_float(r.data(),b.data(),K);
  mm=0; for(size_t i=0;i<a.size();++i) if(a[i]!=b[i]) ++mm;
  std::printf("random act_mismatch_bytes=%d\n",mm);
  return 0;
}
