// DECODE FLASH-CHAIN COMPARATOR (2026-12-01, the U3 decisive step).
// Controlled-input comparison of the DECODE-time multi-key flash core at
// L2 (n_kv = 6, 7, 8), stage by stage, per the kolibri11-u3 PROCESS wave:
//   (a) the Q->K dot  (DotF16WidenF32GgmlNeon, proven bit-exact 57000/57000)
//   (b) the exponent variant (expf vs the exp2f(x*log2e) transform)
//   (c) the online-softmax M/S state update order
//   (d) the V mad (fused std::fma vs separate mul+add)
//   (e) the sink join (Kolibri-1.1 passes sinks=nullptr; checked for presence)
//   (f) the final 1/S scaling (divide vs multiply-by-reciprocal)
// Inputs: oracle cb_eval_dump6 TSV (u3dump/oracle-l2dec.tsv; kqv_out-2 flash
// srcs at decode 1..4) and our engine VT_KOLIBRI11_U3_DUMP TSV (our-l2dec.tsv;
// q3/kcache/vcache + kqv_pos0-2 at decode 2..4, ours offset +1).
// Verdicts: emu(oracle inputs) vs oracle output validates the emulation;
// input diffs oracle-vs-ours adjudicate our decode inputs at L2; emu(our
// inputs) vs our engine output adjudicates our kernel arithmetic.
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static constexpr int kHd = 128, kH = 48, kKV = 4;

static inline uint16_t F32ToF16Bits(float f) {
  union { _Float16 h; uint16_t b; } u;
  u.h = (_Float16)f;
  return u.b;
}
static inline float F16BitsToF32(uint16_t b) {
  union { _Float16 h; uint16_t b; } u;
  u.b = b;
  return (float)u.h;
}
// The production widened twin (DotF16WidenF32GgmlNeon), byte-for-byte the
// transcription validated 57000/57000 on the live library.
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

struct Arr { std::vector<float> v; bool present = false; };

enum ExpVar { EXP_F, EXP_2 };           // (b) expf vs exp2f(x*log2e)
enum MadVar { MAD_FMA, MAD_SEP };       // (d) fused vs separate
enum InvVar { INV_MUL, INV_DIV };       // (f) 1/S then mul vs direct divide

static void FlashEmu(const std::vector<uint16_t>& kF16,
                     const std::vector<float>& vF32,
                     const std::vector<float>& q,
                     const std::vector<float>& mask,
                     std::vector<float>& out,
                     std::vector<float>* s_out = nullptr,
                     ExpVar ev = EXP_F, MadVar mv = MAD_FMA, InvVar iv = INV_MUL) {
  const float scale = 1.0f / sqrtf((float)kHd);
  const int n_kv = (int)(mask.size());
  out.assign((size_t)kH * kHd, 0.0f);
  for (int h = 0; h < kH; ++h) {
    float M = -INFINITY, S = 0.0f;
    std::vector<float> acc(kHd, 0.0f);
    for (int s = 0; s < n_kv; ++s) {
      float m = mask[(size_t)s];
      if (m == -INFINITY) continue;
      const size_t lin = ((size_t)s * kKV + (h / (kH / kKV))) * kHd;
      float sd = DotWiden(&kF16[lin], &q[(size_t)h * kHd], kHd) * scale;
      sd += m;
      float vs = 1.0f, ms = 1.0f;
      if (sd > M) {
        ms = (ev == EXP_F) ? expf(M - sd) : exp2f((M - sd) * 1.4426950408889634f);
        M = sd;
        for (int e = 0; e < kHd; ++e) acc[(size_t)e] *= ms;
      } else {
        vs = (ev == EXP_F) ? expf(sd - M) : exp2f((sd - M) * 1.4426950408889634f);
      }
      for (int e = 0; e < kHd; ++e) {
        if (mv == MAD_FMA) {
          acc[(size_t)e] = std::fma(vF32[lin + e], vs, acc[(size_t)e]);
        } else {
          acc[(size_t)e] += vF32[lin + e] * vs;  // two roundings
        }
      }
      S = S * ms + vs;
      if (s_out) s_out->push_back(sd);
    }
    if (iv == INV_MUL) {
      const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
      for (int e = 0; e < kHd; ++e) out[(size_t)h * kHd + e] = acc[(size_t)e] * S_inv;
    } else {
      for (int e = 0; e < kHd; ++e) out[(size_t)h * kHd + e] = acc[(size_t)e] / S;
    }
  }
}

static double MaxDiff(const std::vector<float>& a, const std::vector<float>& b,
                      long long* at = nullptr) {
  double m = 0; long long am = -1;
  size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    double d = std::fabs((double)a[i] - (double)b[i]);
    if (d > m) { m = d; am = (long long)i; }
  }
  if (at) *at = am;
  return m;
}
static double RelRms(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0, den = 0;
  size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    double d = (double)a[i] - (double)b[i];
    num += d * d; den += (double)b[i] * (double)b[i];
  }
  return den > 0 ? std::sqrt(num / den) : 0.0;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s <oracle.tsv> <ours.tsv>\n", argv[0]); return 2; }
  std::map<int, std::map<std::string, Arr>> orc, our;
  auto load = [&](const char* path, auto& into) {
    FILE* f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    char line[512];
    while (fgets(line, sizeof(line), f)) {
      int dec; char tag[64], name[64]; long long idx; double val;
      char* p = line;
      char* tok = strtok(p, "\t"); if (!tok) continue;
      dec = atoi(tok);
      tok = strtok(nullptr, "\t"); if (!tok) continue;
      snprintf(tag, sizeof(tag), "%s", tok);
      tok = strtok(nullptr, "\t"); if (!tok) continue;
      snprintf(name, sizeof(name), "%s", tok);
      tok = strtok(nullptr, "\t"); if (!tok) continue;
      idx = atoll(tok);
      tok = strtok(nullptr, "\t"); if (!tok) continue;
      val = atof(tok);
      auto& a = into[dec][tag];
      if ((size_t)idx + 1 > a.v.size()) a.v.resize((size_t)idx + 1, 0.0f);
      a.v[(size_t)idx] = (float)val;
      a.present = true;
    }
    fclose(f);
  };
  load(argv[1], orc);
  load(argv[2], our);
  printf("oracle decodes:"); for (auto& [d, _] : orc) printf(" %d", d); printf("\n");
  printf("ours   decodes:"); for (auto& [d, _] : our) printf(" %d", d); printf("\n");
  for (int dec = 1; dec <= 4; ++dec) {
    if (!orc.count(dec)) continue;
    const int udec = dec + 1;  // ours 1 is the 5-token prefill
    if (!our.count(udec)) continue;
    auto& O = orc[dec]; auto& U = our[udec];
    const int n_kv = [&] {
      int c = 0;
      if (!O.count("mask")) return -1;
      for (float m : O["mask"].v) if (std::isfinite(m)) ++c;
      return c;
    }();
    printf("\n== oracle decode %d (ours %d) n_kv=%d mask_cells=%zu ==\n",
           dec, udec, n_kv, O.count("mask") ? O["mask"].v.size() : 0);
    if (O.count("sinks")) printf("oracle SINKS PRESENT (%zu cells)\n", O["sinks"].v.size());
    else printf("oracle sinks: absent (nullptr)\n");
    const size_t qn = (size_t)kH * kHd, kvn = (size_t)n_kv * kKV * kHd;
    if (!O.count("q") || !O.count("kcache") || !O.count("vcache") || !O.count("op")) {
      printf("oracle tags missing\n"); continue;
    }
    if (!U.count("q3") || !U.count("kcache") || !U.count("vcache")) {
      printf("our tags missing\n"); continue;
    }
    // ---- input adjudication oracle-vs-ours ----
    for (const char* tag : {"q", "kcache", "vcache"}) {
      const char* tagU = !strcmp(tag, "q") ? "q3" : tag;
      auto& ov = O[tag].v; auto& uv = U[tagU].v;
      long long at = -1;
      double md = MaxDiff(ov, uv, &at);
      printf("input %-6s n=%zu/%zu maxabs=%.3g at %lld (oracle %.9g ours %.9g)\n",
             tag, ov.size(), uv.size(), md, at,
             at >= 0 && (size_t)at < ov.size() ? (double)ov[(size_t)at] : 0.0,
             at >= 0 && (size_t)at < uv.size() ? (double)uv[(size_t)at] : 0.0);
    }
    // pack oracle inputs
    std::vector<float> qO(qn), vO(kvn), qU(qn), vU(kvn);
    std::vector<uint16_t> kO(kvn), kU(kvn);
    for (size_t i = 0; i < qn; ++i) { qO[i] = O["q"].v[i]; qU[i] = U["q3"].v[i]; }
    for (int s = 0; s < n_kv; ++s)
      for (int h = 0; h < kKV; ++h)
        for (int e = 0; e < kHd; ++e) {
          size_t lin = ((size_t)s * kKV + h) * kHd + e;
          kO[lin] = F32ToF16Bits(O["kcache"].v[lin]);  // exact round-trip of %.9g f16
          kU[lin] = F32ToF16Bits(U["kcache"].v[lin]);
          vO[lin] = O["vcache"].v[lin];
          vU[lin] = U["vcache"].v[lin];
        }
    // ---- (a) per-(head,key) dot diff oracle-inputs vs our-inputs ----
    {
      std::vector<float> sO, sU;
      std::vector<float> dummyO, dummyU;
      FlashEmu(kO, vO, qO, O["mask"].v, dummyO, &sO);
      FlashEmu(kU, vU, qU, O["mask"].v, dummyU, &sU);
      double md = 0; long long at = -1;
      size_t n = std::min(sO.size(), sU.size());
      for (size_t i = 0; i < n; ++i) {
        double d = std::fabs((double)sO[i] - (double)sU[i]);
        if (d > md) { md = d; at = (long long)i; }
      }
      int nh = 0;
      for (size_t i = 0; i < n; ++i)
        if (std::fabs((double)sO[i] - (double)sU[i]) > 1e-6) ++nh;
      printf("(a) scaled qk scores: n=%zu maxabs=%.3g at (head,key)=(%lld/%d,%lld) heads>1e-6=%d\n",
             n, md, at >= 0 ? at / n_kv : -1, n_kv, at >= 0 ? at % n_kv : -1, nh);
    }
    // ---- emu on oracle inputs vs oracle output (emulation validation) ----
    {
      std::vector<float> out;
      FlashEmu(kO, vO, qO, O["mask"].v, out);
      long long at; double md = MaxDiff(out, O["op"].v, &at);
      printf("emu(oracle in, faithful) vs oracle kqv: maxabs=%.3g relRMS=%.3g at %lld\n",
             md, RelRms(out, O["op"].v), at);
    }
    // ---- emu on OUR inputs vs oracle output (input adjudication) ----
    // ---- and vs OUR engine output (kernel adjudication) ----
    const std::string ourout = "kqv_pos0-2";
    bool have_out = U.count(ourout) && !U[ourout].v.empty();
    if (!have_out) printf("NOTE: %s missing from our dump\n", ourout.c_str());
    struct Var { const char* name; ExpVar e; MadVar m; InvVar i; };
    Var vars[] = {
        {"faithful(expf,fma,1/S-mul)", EXP_F, MAD_FMA, INV_MUL},
        {"(b) exp2f-log2e", EXP_2, MAD_FMA, INV_MUL},
        {"(d) separate V mad", EXP_F, MAD_SEP, INV_MUL},
        {"(f) direct /S", EXP_F, MAD_FMA, INV_DIV},
        {"(b+d+f) all alt", EXP_2, MAD_SEP, INV_DIV},
    };
    for (auto& v : vars) {
      std::vector<float> out;
      FlashEmu(kU, vU, qU, O["mask"].v, out, nullptr, v.e, v.m, v.i);
      double mdO = MaxDiff(out, O["op"].v);
      printf("emu(OUR in, %-28s) vs oracle kqv: maxabs=%.3g relRMS=%.3g",
             v.name, mdO, RelRms(out, O["op"].v));
      if (have_out) {
        double mdU = MaxDiff(out, U[ourout].v);
        printf("  | vs OUR core: maxabs=%.3g relRMS=%.3g", mdU, RelRms(out, U[ourout].v));
      }
      printf("\n");
    }
    if (have_out) {
      long long at; double md = MaxDiff(U[ourout].v, O["op"].v, &at);
      printf("OUR engine core vs oracle kqv: maxabs=%.3g relRMS=%.3g at %lld\n",
             md, RelRms(U[ourout].v, O["op"].v), at);
    }
  }
  return 0;
}
