// encode check: our codec over the sweep in encode_check.npy
#include <cstdint>
#include <cstdio>
#include <vector>
#include "vt/fp8_kv.h"
int main() {
  FILE* f = fopen("/tmp/w9s4-smoke/encode_check.bin", "rb");
  if (!f) return 1;
  fseek(f, 0, SEEK_END); long n = ftell(f) / 4 / 3; fseek(f, 0, SEEK_SET);
  int mismatch = 0; 
  for (long i = 0; i < n; ++i) {
    float v; uint32_t t, m;
    if (fread(&v, 4, 1, f) != 1) return 1;
    if (fread(&t, 4, 1, f) != 1) return 1;
    if (fread(&m, 4, 1, f) != 1) return 1;
    uint8_t ours = vt::F32ToF8E4M3(v);
    if (ours != (uint8_t)t || ours != (uint8_t)m) { ++mismatch; if (mismatch <= 5) printf("i=%ld v=%.9g ours=0x%02x torch=0x%02x ml=0x%02x\n", i, (double)v, ours, t, m); }
  }
  printf("our codec vs torch/ml_dtypes: %d mismatches of %ld\n", mismatch, n);
  return 0;
}
