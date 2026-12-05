// U3 repacked-gemv twin adjudicator (scratch, model-free).
//
// Three-way per-op comparison on OUR weights + the oracle's own live input row:
//   (a) our vec_dot twin        : vt::MatmulBT (MatmulBTQuant path) on stored blocks
//   (b) the oracle repacked gemv: tap-build repack + ggml_gemv_{q4_K,q6_K}_8x8_q8_K
//   (c) the oracle tap output   : cb-one2.tsv record (decode 0, pos 0)
//
// Repack predicate under adjudication (tap repack.cpp:4930-5122): on a
// NEON+i8mm host Q4_K/Q6_K weights with ne[1]%8==0 select the 8x8 kernels;
// single-row mul_mat (nrows<=3) goes through the gemv (forward_mul_mat_one_chunk).
#include "gguf_reader.h"
#include "gguf_keep_quant.h"
#include "gguf_dequant.h"
#include "qwen3_5_gguf_weights.h"
#include "vt/ops.h"
#include "dense_device_glue.h"
#include "vt/ops.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
void ggml_gemv_q4_K_8x8_q8_K(int n, float* s, size_t bs, const void* vx,
                             const void* vy, int nr, int nc);
void ggml_gemv_q6_K_8x8_q8_K(int n, float* s, size_t bs, const void* vx,
                             const void* vy, int nr, int nc);
void quantize_row_q8_K(const float* src, void* dst, int64_t n);
}

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();

namespace {

struct Rec { std::string tag; std::vector<float> v; };

// Robust reader: tab-delimited lines, 5 fields; field 3 is the tag (may
// contain spaces like "Kcur_nvfp4-4 (view)"). Each (record, tag) with idx 0
// opens a new record; records are never concatenated (the recorded hazard).
std::vector<Rec> LoadRecords(const std::string& path) {
  std::vector<Rec> out;
  std::ifstream in(path);
  std::string line;
  std::string cur_rec;
  Rec* cur = nullptr;
  while (std::getline(in, line)) {
    int f1 = line.find('\t');
    if (f1 < 0) continue;
    int f2 = line.find('\t', f1 + 1);
    int f3 = line.find('\t', f2 + 1);
    int f4 = line.find('\t', f3 + 1);
    if (f2 < 0 || f3 < 0 || f4 < 0) continue;
    std::string rec = line.substr(0, f1);
    std::string kind = line.substr(f1 + 1, f2 - f1 - 1);
    std::string tag = line.substr(f2 + 1, f3 - f2 - 1);
    long long idx = std::atoll(line.substr(f3 + 1, f4 - f3 - 1).c_str());
    double v = std::atof(line.c_str() + f4 + 1);
    if (kind != "op") continue;
    if (cur == nullptr || rec != cur_rec || idx == 0) {
      out.push_back({tag, {}});
      cur = &out.back();
      cur_rec = rec;
    }
    cur->v.push_back((float)v);
  }
  return out;
}

const Rec* First(const std::vector<Rec>& rs, const std::string& tag) {
  for (const auto& r : rs) if (r.tag == tag) return &r;
  std::fprintf(stderr, "missing tap %s\n", tag.c_str());
  return nullptr;
}


}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <gguf> <tap-tsv> <opname:K:N:ggmltype:intag:outtag>\n", argv[0]);
    return 2;
  }
  auto g = vllm::GgufFile::Open(argv[1]);
  auto recs = LoadRecords(argv[2]);
  std::fprintf(stderr, "records=%zu\n", recs.size());
  for (int a = 3; a < argc; ++a) {
    std::string spec = argv[a];
    // opname,K,N,ggmltype,intag,outtag
    int p1 = spec.find(','), p2 = spec.find(',', p1 + 1), p3 = spec.find(',', p2 + 1),
        p4 = spec.find(',', p3 + 1), p5 = spec.find(',', p4 + 1);
    std::string name = spec.substr(0, p1);
    int64_t K = std::atoll(spec.substr(p1 + 1, p2 - p1 - 1).c_str());
    int64_t N = std::atoll(spec.substr(p2 + 1, p3 - p2 - 1).c_str());
    int gtype = std::atoi(spec.substr(p3 + 1, p4 - p3 - 1).c_str());
    std::string intag = spec.substr(p4 + 1, p5 - p4 - 1);
    std::string outtag = spec.substr(p5 + 1);
    const auto& t = g.Get(name);
    // Reader shape orientation varies per tensor family; GGUF semantics fix
    // ne[0]=K, and OwnGgufQuantBlocks(t, N, K, ...) consumes (N, K) regardless.
    const bool shape_ok = t.shape.size() == 2 &&
        ((t.shape[0] == N && t.shape[1] == K) || (t.shape[0] == K && t.shape[1] == N));
    if (t.ggml_type != gtype || !shape_ok) {
      std::fprintf(stderr, "%s: shape/type mismatch type=%d sh0=%d sh1=%d\n", name.c_str(),
                   (int)t.ggml_type, (int)t.shape[0], (int)t.shape[1]);
      continue;
    }
    const Rec* xin = First(recs, intag);
    const Rec* want = First(recs, outtag);
    int cmp_n = N;
    if (!xin || !want || (int)xin->v.size() < K || (int)want->v.size() < 8) {
      std::fprintf(stderr, "%s: tap missing in=%zu out=%zu\n", name.c_str(),
                   xin ? xin->v.size() : 0u, want ? want->v.size() : 0u);
      continue;
    }
    if ((int)want->v.size() < cmp_n) cmp_n = (int)want->v.size();

    // (a) our vec_dot twin
    auto wq = vllm::OwnGgufQuantBlocks(t, N, K, 0, nullptr, false, false, false);
    vt::Queue q{vt::DeviceType::kCPU};
    std::vector<float> ours(N, 0.0F);
    vt::Tensor xt = vllm::dense_attn::MakeTensor(const_cast<float*>(xin->v.data()),
                                                 vt::DType::kF32, q.device, {1, K});
    vt::Tensor wt = vllm::dense_attn::MakeTensor(wq.bytes.data(), wq.dtype, q.device, {N, K});
    vt::Tensor ot = vllm::dense_attn::MakeTensor(ours.data(), vt::DType::kF32, q.device, {1, N});
    vt::MatmulBT(q, ot, xt, wt);

    // (b) oracle repacked gemv
    size_t nbytes = ggml_row_size((ggml_type)gtype, K) * (size_t)N;
    ggml_init_params gp{512 * 1024 * 1024, nullptr, true};
    ggml_context* ctx = ggml_init(gp);
    ggml_tensor* gt = ggml_new_tensor_2d(ctx, (ggml_type)gtype, K, N);
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_repack_buffer_type();
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, nbytes);
    gt->buffer = buf;
    gt->data = ggml_backend_buffer_get_base(buf);
    buf->iface.init_tensor(buf, gt);
    buf->iface.set_tensor(buf, gt, t.data, 0, nbytes);
    size_t q8n = ggml_row_size(GGML_TYPE_Q8_K, K);
    std::vector<uint8_t> act(q8n);
    quantize_row_q8_K(xin->v.data(), act.data(), K);
    std::vector<float> rep(N, 0.0F);
    if (gtype == 12) ggml_gemv_q4_K_8x8_q8_K((int)K, rep.data(), N, gt->data, act.data(), 1, (int)N);
    else ggml_gemv_q6_K_8x8_q8_K((int)K, rep.data(), N, gt->data, act.data(), 1, (int)N);

    double mx_o = 0, s_o = 0, mx_r = 0, s_r = 0, mx_or = 0;
    double rms = 0;
    for (int i = 0; i < cmp_n; ++i) {
      double w = want->v[i];
      double d1 = std::fabs((double)ours[i] - w);
      double d2 = std::fabs((double)rep[i] - w);
      double d3 = std::fabs((double)ours[i] - (double)rep[i]);
      mx_o = std::max(mx_o, d1); s_o += d1;
      mx_r = std::max(mx_r, d2); s_r += d2;
      mx_or = std::max(mx_or, d3);
      rms += w * w;
    }
    rms = std::sqrt(rms / cmp_n);
    std::printf("%s gtype=%d N=%d K=%d cmp_n=%d\n", name.c_str(), gtype, (int)N, (int)K, cmp_n);
    std::printf("  oracle_rms=%.6g\n", rms);
    std::printf("  ours-vs-oracle  max=%.6g mean=%.6g relRMS=%.3g\n", mx_o, s_o / cmp_n, s_o / cmp_n / (rms ? rms : 1));
    std::printf("  repack-vs-oracle max=%.6g mean=%.6g relRMS=%.3g\n", mx_r, s_r / cmp_n, s_r / cmp_n / (rms ? rms : 1));
    std::printf("  ours-vs-repack  max=%.6g\n", mx_or);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
  }
  return 0;
}
