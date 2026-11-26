// Bit-exact quantized-dot reference: takes a dumped live f32 input and a
// GGUF tensor name, selects the weight BY NAME with OwnGgufQuantBlocks, and
// runs the tree's ggml-parity MatmulBT kernel. Adjudicates a live op's wiring
// without any model load or llama.cpp.
#include "vllm/model_executor/models/dense_device_glue.h"
#include "vllm/model_executor/model_loader/gguf_reader.h"
#include "vllm/model_executor/model_loader/gguf_keep_quant.h"
#include "vllm/model_executor/models/qwen3_5_gguf_weights.h"
#include "vt/ops.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

std::vector<float> LoadDump(const std::string& path, const std::string& tag, int n) {
  std::vector<float> out;
  std::ifstream in(path);
  std::string t;
  long long idx;
  float v;
  bool started = false;
  long long prev = -1;
  int records = 0;
  while (in >> t >> idx >> v) {
    if (t != tag) continue;
    if (!started || idx <= prev) {
      // A dump's indices restart at 0. Never concatenate records: a request
      // spanning them was the source of two false alarm findings.
      if (started) break;
      started = true;
      records++;
    }
    prev = idx;
    out.push_back(v);
    if ((int)out.size() >= n) break;
  }
  if ((int)out.size() < n) {
    std::fprintf(stderr, "LoadDump(%s): only %d of %d values in one record\\n",
                 tag.c_str(), (int)out.size(), n);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 8) {
    std::fprintf(stderr, "usage: %s <dump> <in-tag> <out-tag> <gguf> <weight-name> <K> <N> [out-elems]\n", argv[0]);
    return 2;
  }
  const std::string dump = argv[1], in_tag = argv[2], out_tag = argv[3];
  const int64_t K = std::atoll(argv[6]), N = std::atoll(argv[7]);
  const int out_elems = argc > 8 ? std::atoi(argv[8]) : (int)N;
  const auto xv = LoadDump(dump, in_tag, (int)K);
  const auto want = LoadDump(dump, out_tag, out_elems);
  if ((int)xv.size() < K || (int)want.size() < out_elems) {
    std::fprintf(stderr, "dump missing: in=%zu want=%zu\n", xv.size(), want.size());
    return 1;
  }
  auto g = vllm::GgufFile::Open(argv[4]);
  const auto& t = g.Get(argv[5]);
  auto wq = vllm::OwnGgufQuantBlocks(t, N, K, 0, nullptr, false, false, false);
  vt::Queue q{vt::DeviceType::kCPU};
  vt::Tensor xt = vllm::dense_attn::MakeTensor(
      const_cast<float*>(xv.data()), vt::DType::kF32, q.device,
      std::vector<int64_t>{1, K});
  std::vector<float> got(static_cast<size_t>(N), 0.0F);
  vt::Tensor wt = vllm::dense_attn::MakeTensor(wq.bytes.data(), wq.dtype,
                                               q.device, std::vector<int64_t>{N, K});
  vt::Tensor ot = vllm::dense_attn::MakeTensor(got.data(), vt::DType::kF32,
                                               q.device, std::vector<int64_t>{1, N});
  vt::MatmulBT(q, ot, xt, wt);
  double mx = 0, sum = 0;
  for (int i = 0; i < out_elems; ++i) {
    const double d = std::fabs((double)got[i] - (double)want[i]);
    if (d > mx) mx = d;
    sum += d;
  }
  std::printf("%s: N=%d n=%d max=%.9g mean=%.9g\n", argv[5], N, out_elems,
              mx, sum / out_elems);
  return 0;
}
