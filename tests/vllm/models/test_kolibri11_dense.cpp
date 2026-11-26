// Kolibri-1.1 U3: hermetic dense-prefix FFN gate (layer 0). Tensors are
// selected BY NAME from the pinned GGUF and the sequence is run through the
// ggml-parity MatmulBTQuant seam, compared against cb_eval taps at ULP.
#include "vllm/model_executor/models/dense_device_glue.h"
#include "vllm/model_executor/model_loader/gguf_reader.h"
#include "vllm/model_executor/model_loader/gguf_keep_quant.h"
#include "vllm/model_executor/models/qwen3_5_gguf_weights.h"
#include "vt/ops.h"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace {

std::map<std::string, std::vector<float>> LoadFixture() {
  std::map<std::string, std::vector<float>> out;
  const char* env = std::getenv("KOLIBRI11_DENSE_FIXTURE");
  const std::string path = env != nullptr && env[0] != '\0'
      ? std::string(env)
      : std::string(KOLIBRI11_SOURCE_DIR) +
        "/tests/fixtures/kolibri11-dense-ffn-oracle-f32.tsv";
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    std::string name; int idx; float val;
    if (ss >> name >> idx >> val) out[name].push_back(val);
  }
  return out;
}

void CheckTap(const std::map<std::string, std::vector<float>>& fx,
              const std::string& name, const float* got, int count) {
  const auto it = fx.find(name);
  REQUIRE(it != fx.end());
  const int n = std::min<int>(count, static_cast<int>(it->second.size()));
  for (int i = 0; i < n; ++i) {
    CAPTURE(name); CAPTURE(i);
    CHECK(std::fabs(got[i] - it->second[static_cast<size_t>(i)]) <= 2e-5F);
  }
}

}  // namespace

TEST_CASE("kolibri11_u3: hermetic dense prefix matches the oracle taps") {
  const char* env = std::getenv("KOLIBRI11_GGUF");
  const std::string model = env != nullptr && env[0] != '\0'
      ? std::string(env)
      : "/mnt/models/Aleph-Alpha/Kolibri-1.1-GGUF/Kolibri-1.1-Q4_K_M.gguf";
  if (!fs::exists(model)) { MESSAGE("SKIP: " << model); return; }
  const auto fx = LoadFixture();
  const auto in = fx.find("ffn_norm_full-0");
  REQUIRE(in != fx.end());
  REQUIRE(in->second.size() == 2560);
  const int64_t H = 2560, I = 3584;

  auto g = vllm::GgufFile::Open(model);
  vt::Queue q{vt::DeviceType::kCPU};
  vt::Tensor xt = vllm::dense_attn::MakeTensor(
      const_cast<float*>(in->second.data()), vt::DType::kF32, q.device, {1, H});

  auto project = [&](const char* name, int64_t rows, int64_t cols) {
    const auto& t = g.Get(name);
    auto wq = vllm::OwnGgufQuantBlocks(t, rows, cols, 0, nullptr, false, false, false);
    std::vector<float> out(static_cast<size_t>(rows), 0.0F);
    vt::Tensor wt = vllm::dense_attn::MakeTensor(wq.bytes.data(), wq.dtype,
                                                 q.device, std::vector<int64_t>{rows, cols});
    vt::Tensor ot = vllm::dense_attn::MakeTensor(out.data(), vt::DType::kF32,
                                                 q.device, std::vector<int64_t>{1, rows});
    vt::MatmulBT(q, ot, xt, wt);
    return out;
  };

  auto gate = project("blk.0.ffn_gate.weight", I, H);
  auto up = project("blk.0.ffn_up.weight", I, H);
  CheckTap(fx, "ffn_gate-0", gate.data(), static_cast<int>(gate.size()));
  CheckTap(fx, "ffn_up-0", up.data(), static_cast<int>(up.size()));
  std::vector<float> swiglu(static_cast<size_t>(I));
  for (size_t i = 0; i < swiglu.size(); ++i)
    swiglu[i] = (gate[i] / (1.0F + std::exp(-gate[i]))) * up[i];
  CheckTap(fx, "ffn_swiglu-0", swiglu.data(), static_cast<int>(swiglu.size()));

  const auto& dt = g.Get("blk.0.ffn_down.weight");
  auto dwq = vllm::OwnGgufQuantBlocks(dt, H, I, 0, nullptr, false, false, false);
  std::vector<float> out(static_cast<size_t>(H), 0.0F);
  vt::Tensor dwt = vllm::dense_attn::MakeTensor(dwq.bytes.data(), dwq.dtype,
                                                q.device, std::vector<int64_t>{H, I});
  vt::Tensor st = vllm::dense_attn::MakeTensor(swiglu.data(), vt::DType::kF32,
                                               q.device, std::vector<int64_t>{1, I});
  vt::Tensor ot = vllm::dense_attn::MakeTensor(out.data(), vt::DType::kF32,
                                               q.device, std::vector<int64_t>{1, H});
  vt::MatmulBT(q, ot, st, dwt);
  CheckTap(fx, "ffn_out-0", out.data(), static_cast<int>(out.size()));
}
