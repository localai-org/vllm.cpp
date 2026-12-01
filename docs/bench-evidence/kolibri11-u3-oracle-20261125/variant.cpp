// Variant probe: which flash-core semantic reproduces the oracle's L0 prefill
// core (2-key pos1) and L2 decode (6-key) bit-exactly?
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "ggml.h"
#include "ggml-cpu.h"
extern "C" {} // traits pulled dynamically

static constexpr int kHd = 128, kH = 48, kKV = 4;
static inline uint16_t F32ToF16Bits(float f) {
  union { _Float16 h; uint16_t b; } u; u.h = (_Float16)f; return u.b;
}
static inline float F16BitsToF32(uint16_t b) {
  union { _Float16 h; uint16_t b; } u; u.b = b; return (float)u.h;
}
static float DotWiden(const uint16_t* x, const float* y, int64_t n) {
  double sumf = 0.0;
  int64_t i = 0;
  float tx[64];
  for (; i + 64 <= n; i += 64) {
    for (int j = 0; j < 64; ++j) tx[j] = F16BitsToF32(x[i + j]);
    float32x4_t sum[8];
    for (auto& v : sum) v = vdupq_n_f32(0.0f);
    for (int i0 = 0; i0 < 64; i0 += 32)
      for (int j = 0; j < 8; ++j) {
        const float32x4_t xv = vld1q_f32(tx + i0 + j * 4);
        const float32x4_t yv = vld1q_f32(y + i + i0 + j * 4);
        sum[j] = vfmaq_f32(sum[j], xv, yv);
      }
    for (int j = 0; j < 4; ++j) sum[j] = vaddq_f32(sum[j], sum[j + 4]);
    for (int j = 0; j < 2; ++j) sum[j] = vaddq_f32(sum[j], sum[j + 2]);
    sum[0] = vaddq_f32(sum[0], sum[1]);
    sumf += static_cast<double>(vaddvq_f32(sum[0]));
  }
  if (i < n) {
    const int nr = static_cast<int>(n - i);
    for (int j = 0; j < nr; ++j) tx[j] = F16BitsToF32(x[i + j]);
    const int full = nr & ~31;
    float32x4_t sum[8];
    for (auto& v : sum) v = vdupq_n_f32(0.0f);
    for (int i0 = 0; i0 < full; i0 += 32)
      for (int j = 0; j < 8; ++j) {
        const float32x4_t xv = vld1q_f32(tx + i0 + j * 4);
        const float32x4_t yv = vld1q_f32(y + i + i0 + j * 4);
        sum[j] = vfmaq_f32(sum[j], xv, yv);
      }
    for (int j = 0; j < 4; ++j) sum[j] = vaddq_f32(sum[j], sum[j + 4]);
    for (int j = 0; j < 2; ++j) sum[j] = vaddq_f32(sum[j], sum[j + 2]);
    sum[0] = vaddq_f32(sum[0], sum[1]);
    double d = static_cast<double>(vaddvq_f32(sum[0]));
    for (int j = full; j < nr; ++j) d += static_cast<double>(tx[j] * y[i + j]);
    sumf += d;
  }
  return static_cast<float>(sumf);
}
// plain f32 sequential dot widened (for comparison)
static float DotPlain(const uint16_t* x, const float* y, int64_t n) {
  double s = 0;
  for (int64_t i = 0; i < n; ++i) s += (double)F16BitsToF32(x[i]) * (double)y[i];
  return (float)s;
}

struct Arr { std::vector<float> v; };
static std::map<int, std::map<std::string, Arr>> g;
static void load(const char* path) {
  FILE* f = fopen(path, "r");
  if (!f) { perror(path); exit(1); }
  char line[512];
  while (fgets(line, sizeof(line), f)) {
    char* p = line;
    char* tok = strtok(p, "\t"); if (!tok) continue;
    int dec = atoi(tok);
    tok = strtok(nullptr, "\t");
    std::string tag = tok ? tok : "";
    tok = strtok(nullptr, "\t");
    std::string name = tok ? tok : "";
    tok = strtok(nullptr, "\t"); if (!tok) continue;
    long long idx = atoll(tok);
    tok = strtok(nullptr, "\t"); if (!tok) continue;
    float val = (float)atof(tok);
    bool engine = !name.empty() && tag == name;
    const std::string key = engine ? tag : (tag + "|" + name);
    auto& a = g[dec][key];
    if ((size_t)idx + 1 > a.v.size()) a.v.resize((size_t)idx + 1, 0.0f);
    a.v[(size_t)idx] = val;
  }
  fclose(f);
}

static ggml_vec_dot_t g_live_dot = nullptr;
static float LiveDot(const uint16_t* x, const float* y, int64_t n) {
  if (!g_live_dot) g_live_dot = ggml_get_type_traits_cpu(GGML_TYPE_F16)->vec_dot;
  float s = 0;
  g_live_dot((int)n, &s, 0, x, 0, (const float*)y, 0, 1);
  return s;
}
// mode 0: ggml online (expf, fma, 1/S)  1: exp2f  2: non-fused mad
// 3: plain dot  4: two-pass softmax  5: online but V mad BEFORE rescale? etc.
static void Emu(const std::vector<uint16_t>& kF16, const std::vector<float>& vF32,
                const std::vector<float>& q, const std::vector<float>& mask,
                std::vector<float>& out, int mode) {
  const float scale = 1.0f / sqrtf((float)kHd);
  const int n_kv = (int)mask.size();
  out.assign((size_t)kH * kHd, 0.0f);
  auto ex = [&](float x) { return mode == 1 ? exp2f(x * 1.4426950408889634f) : expf(x); };
  for (int h = 0; h < kH; ++h) {
    if (mode == 4) {
      // two-pass: max, exp, denom, weighted sum (ggml two-pass body order)
      float m = -INFINITY;
      std::vector<float> ps(n_kv, -INFINITY);
      for (int s = 0; s < n_kv; ++s) {
        if (mask[(size_t)s] == -INFINITY) continue;
        const size_t lin = ((size_t)s * kKV + (h / (kH / kKV))) * kHd;
        float sd = DotWiden(&kF16[lin], &q[(size_t)h * kHd], kHd) * scale;
        ps[(size_t)s] = sd;
        if (sd > m) m = sd;
      }
      float denom = 0;
      std::vector<float> w(n_kv, 0.0f);
      for (int s = 0; s < n_kv; ++s) {
        if (ps[(size_t)s] == -INFINITY) continue;
        w[(size_t)s] = ex(ps[(size_t)s] - m);
        denom += w[(size_t)s];
      }
      for (int e = 0; e < kHd; ++e) {
        float acc = 0;
        for (int s = 0; s < n_kv; ++s)
          if (ps[(size_t)s] != -INFINITY) {
            const size_t lin = ((size_t)s * kKV + (h / (kH / kKV))) * kHd;
            acc += vF32[lin + e] * w[(size_t)s];
          }
        out[(size_t)h * kHd + e] = acc / denom;
      }
      continue;
    }
    float M = -INFINITY, S = 0.0f;
    std::vector<float> acc(kHd, 0.0f);
    for (int s = 0; s < n_kv; ++s) {
      if (mask[(size_t)s] == -INFINITY) continue;
      const size_t lin = ((size_t)s * kKV + (h / (kH / kKV))) * kHd;
      float sd = (mode == 3 ? DotPlain : (mode == 5 ? LiveDot : DotWiden))(&kF16[lin], &q[(size_t)h * kHd], kHd) * scale;
      sd += mask[(size_t)s];
      float vs = 1.0f, ms = 1.0f;
      if (sd > M) {
        ms = ex(M - sd);
        M = sd;
        for (int e = 0; e < kHd; ++e) acc[(size_t)e] *= ms;
      } else {
        vs = ex(sd - M);
      }
      for (int e = 0; e < kHd; ++e) {
        if (mode == 2) acc[(size_t)e] += vF32[lin + e] * vs;
        else acc[(size_t)e] = std::fma(vF32[lin + e], vs, acc[(size_t)e]);
      }
      S = S * ms + vs;
    }
    const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
    for (int e = 0; e < kHd; ++e) out[(size_t)h * kHd + e] = acc[(size_t)e] * S_inv;
  }
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s <oracle.tsv> <ours.tsv>\n", argv[0]); return 2; }
  load(argv[1]);
  load(argv[2]);
  // case A: oracle L0 prefill pos1 (2 keys) — compare vs oracle op
  {
    auto& O = g[0];
    if (!O.count("op|Qcur_rope-0 (view) (permuted)")) { printf("case A: q tap missing, skip\n"); return 0; }
    int n_kv = 2;
    const size_t qn = (size_t)kH * kHd, kvn = (size_t)n_kv * kKV * kHd;
    std::vector<uint16_t> kF16(kvn);
    std::vector<float> vF32(kvn), q(qn);
    // K/V from the f32 Kcur_rope-0 / Vcur-0 taps, layout idx = e + (pos*kKV + kvh)*128
    for (int s = 0; s < n_kv; ++s)
      for (int h = 0; h < kKV; ++h)
        for (int e = 0; e < kHd; ++e) {
          size_t lin = ((size_t)s * kKV + h) * kHd + e;
          size_t ti  = (size_t)e + ((size_t)s * kKV + h) * kHd;
          kF16[lin] = F32ToF16Bits(O["op|Kcur_rope-0 (view)"].v[ti]);
          vF32[lin] = O["op|Vcur-0 (view)"].v[ti];
        }
    // Qcur_rope-0: idx = e + pos*128 + head*640
    for (int h = 0; h < kH; ++h)
      for (int e = 0; e < kHd; ++e)
        q[(size_t)h * kHd + e] = O["op|Qcur_rope-0 (view) (permuted)"].v[(size_t)e + (size_t)1 * kHd + (size_t)h * kHd * 5];
    fprintf(stderr, "caseA sizes: q=%zu kc=%zu vc=%zu op=%zu\n",
            O.count("op|Qcur_rope-0 (view) (permuted)") ? O.at("op|Qcur_rope-0 (view) (permuted)").v.size() : 0,
            O.count("Kcur_rope-0 (view)") ? O.at("op|Kcur_rope-0 (view)").v.size() : 0,
            O.count("Vcur-0 (view)") ? O.at("op|Vcur-0 (view)").v.size() : 0,
            O.count("kqv_out-0") ? O.at("op|kqv_out-0").v.size() : 0);
    fflush(stderr);
    std::vector<float> mask(n_kv, 0.0f);
    for (int mode = 0; mode <= 4; ++mode) {
      std::vector<float> out;
      fprintf(stderr,"mode %d pre\n",mode); fflush(stderr);
      Emu(kF16, vF32, q, mask, out, mode);
      fprintf(stderr,"mode %d post\n",mode); fflush(stderr);
      int nz = 0; double mx = 0; long long at = -1;
      // oracle op layout: e + h*128 + pos*6144 (pos-major last); pos1 slice
      for (int h = 0; h < kH; ++h)
        for (int e = 0; e < kHd; ++e) {
          size_t oi = (size_t)h * kHd + e + (size_t)1 * 6144;
          double d = fabs((double)out[(size_t)h * kHd + e] - (double)O["op|kqv_out-0"].v[oi]);
          if (d > 0) ++nz;
          if (d > mx) { mx = d; at = (long int)oi; }
        }
      printf("L0 pos1 mode %d: nonzero=%d maxabs=%.3g\n", mode, nz, mx);
    }
  }
  // case B: oracle L2 decode 1 (6 keys)
  {
    auto& O = g[1];
    int n_kv = 0;
    for (float m : O["mask|kqv_out-2"].v) if (std::isfinite(m)) ++n_kv;
    const size_t qn = (size_t)kH * kHd, kvn = (size_t)n_kv * kKV * kHd;
    std::vector<uint16_t> kF16(kvn);
    std::vector<float> vF32(kvn), q(qn);
    for (int s = 0; s < n_kv; ++s)
      for (int h = 0; h < kKV; ++h)
        for (int e = 0; e < kHd; ++e) {
          size_t lin = ((size_t)s * kKV + h) * kHd + e;
          kF16[lin] = F32ToF16Bits(O["kcache|kqv_out-2"].v[lin]);
          vF32[lin] = O["vcache|kqv_out-2"].v[lin];
        }
    for (int h = 0; h < kH; ++h)
      for (int e = 0; e < kHd; ++e) q[(size_t)h * kHd + e] = O["q|kqv_out-2"].v[(size_t)h * kHd + e];
    ggml_cpu_init();
  {
    int nd = 0; double mdot = 0;
    for (int h = 0; h < kH; ++h)
      for (int s = 0; s < n_kv; ++s) {
        size_t lin = ((size_t)s * kKV + (h / (kH / kKV))) * kHd;
        float a = DotWiden(&kF16[lin], &q[(size_t)h * kHd], kHd);
        float b = LiveDot(&kF16[lin], &q[(size_t)h * kHd], kHd);
        if (a != b) { ++nd; if (fabs((double)a - b) > mdot) mdot = fabs((double)a - b); }
      }
    printf("dot: live vs widen nkeys*heads=%d mismatches=%d maxabs=%.3g\n", kH * n_kv, nd, mdot);
    { FILE* f = fopen("/tmp/kolibri11-u3-oracle-tap/realrows.bin", "wb");
      for (int h = 0; h < kH; ++h)
        for (int s = 0; s < n_kv; ++s) {
          size_t lin = ((size_t)s * kKV + (h / (kH / kKV))) * kHd;
          fwrite(&kF16[lin], 2, kHd, f);
          fwrite(&q[(size_t)h * kHd], 4, kHd, f);
        }
      fclose(f); }
  }
  for (int mode = 0; mode <= 5; ++mode) {
      std::vector<float> out;
      Emu(kF16, vF32, q, O["mask|kqv_out-2"].v, out, mode);
      int nz = 0; double mx = 0;
      for (size_t i = 0; i < out.size(); ++i) {
        double d = fabs((double)out[i] - (double)O["op|kqv_out-2"].v[i]);
        if (d > 0) ++nz;
        if (d > mx) mx = d;
      }
      printf("L2 dec1 mode %d: nonzero=%d/%zu maxabs=%.3g\n", mode, nz, out.size(), mx);
    }
  }
  return 0;
}
