// U3 Q4_K gemv-twin fixture writer (scratch). For each named op it emits
// cases: the LIVE oracle row (from the full-cap cb tap dump) plus seeded
// random rows, together with the tap build's repack+gemv output — the
// reference the tree's twin must match byte-for-byte.
#include "gguf_reader.h"
#include "gguf_keep_quant.h"
#include "qwen3_5_gguf_weights.h"
#include "vt/ops.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();
extern "C" {
void ggml_gemv_q4_K_8x8_q8_K(int n, float* s, size_t bs, const void* vx,
                             const void* vy, int nr, int nc);
void quantize_row_q8_K(const float* src, void* dst, int64_t n);
}

namespace {

struct Rec { std::string tag; std::vector<float> v; };

std::vector<Rec> LoadRecords(const std::string& path) {
  std::vector<Rec> out;
  std::ifstream in(path);
  std::string line, cur_rec;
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
  return nullptr;
}

void WriteF32(FILE* f, const std::vector<float>& v) {
  std::fwrite(v.data(), 4, v.size(), f);
}

}  // namespace

// usage: fixture_writer <gguf> <tap-tsv> <out.bin> name:K:N:intag nrandom
int main(int argc, char** argv) {
  if (argc < 6) return 2;
  auto g = vllm::GgufFile::Open(argv[1]);
  auto recs = LoadRecords(argv[2]);
  FILE* out = std::fopen(argv[3], "wb");
  const char* hdr = "VTU3Q4KFIX1";
  std::fwrite(hdr, 1, 11, out);
  uint32_t ncases_total = 0;
  long long cases_pos = -1;

  std::mt19937 rng(20261129);
  std::uniform_real_distribution<float> ud(-3.0f, 3.0f);

  std::vector<std::pair<std::string, uint32_t>> index;
  for (int a = 4; a < argc; ++a) {
    std::string spec = argv[a];
    int c1 = spec.find(','), c2 = spec.find(',', c1 + 1),
        c3 = spec.find(',', c2 + 1), c4 = spec.find(',', c3 + 1);
    std::string name = spec.substr(0, c1);
    int64_t K = std::atoll(spec.substr(c1 + 1, c2 - c1 - 1).c_str());
    int64_t N = std::atoll(spec.substr(c2 + 1, c3 - c2 - 1).c_str());
    std::string intag = spec.substr(c3 + 1, c4 - c3 - 1);
    int nrandom = std::atoi(spec.c_str() + c4 + 1);

    const auto& t = g.Get(name);
    if (t.ggml_type != 12) { std::fprintf(stderr, "%s not Q4_K\n", name.c_str()); return 1; }

    // repack with the tap build
    size_t nbytes = ggml_row_size(GGML_TYPE_Q4_K, K) * (size_t)N;
    ggml_init_params gp{512u * 1024 * 1024, nullptr, true};
    ggml_context* ctx = ggml_init(gp);
    ggml_tensor* gt = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_repack_buffer_type();
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, nbytes);
    gt->buffer = buf;
    gt->data = ggml_backend_buffer_get_base(buf);
    buf->iface.init_tensor(buf, gt);
    buf->iface.set_tensor(buf, gt, t.data, 0, nbytes);

    const Rec* live = First(recs, intag);
    if (!live || (int)live->v.size() < K) { std::fprintf(stderr, "no tap %s\n", intag.c_str()); return 1; }

    index.push_back({name + "|" + intag, 0});
    long long pos = std::ftell(out);
    uint32_t ncases = 0;
    for (int c = 0; c < nrandom + 1; ++c) {
      std::vector<float> x(K);
      if (c == 0) x = live->v;  // live row first
      else for (int64_t i = 0; i < K; ++i) x[i] = ud(rng);
      std::vector<uint8_t> act(ggml_row_size(GGML_TYPE_Q8_K, K));
      quantize_row_q8_K(x.data(), act.data(), K);
      std::vector<float> y(N, 0.0f);
      ggml_gemv_q4_K_8x8_q8_K((int)K, y.data(), N, gt->data, act.data(), 1, (int)N);
      // record: K, N, input, output
      int64_t kk = K, nn = N;
      std::fwrite(&kk, 8, 1, out);
      std::fwrite(&nn, 8, 1, out);
      WriteF32(out, x);
      WriteF32(out, y);
      ++ncases;
    }
    index.back().second = ncases;
    (void)pos;
    ncases_total += ncases;
    std::fprintf(stderr, "%s: %u cases (K=%lld N=%lld)\n", name.c_str(), ncases,
                 (long long)K, (long long)N);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
  }
  std::fclose(out);
  FILE* idx = std::fopen((std::string(argv[3]) + ".idx").c_str(), "w");
  for (auto& e : index) std::fprintf(idx, "%s %u\n", e.first.c_str(), e.second);
  std::fclose(idx);
  return 0;
}
