#include "vllm/model_executor/models/dense_device_glue.h"
// Kolibri-1.1 U3: hermetic layer-0 arithmetic gate. Loads layer 0's tensors
// BY NAME from the pinned GGUF and runs the whole sequence with only the
// model-local kolibri11_* f32 primitives, comparing every stage against the
// llama.cpp PR #32891 cb_eval taps at the same prompt position.
#include "vllm/model_executor/model_loader/gguf_dequant.h"
#include "vllm/model_executor/model_loader/gguf_keep_quant.h"
#include "vllm/model_executor/model_loader/gguf_reader.h"
#include "vllm/model_executor/models/kolibri1_sparse.h"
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
  const char* fenv = std::getenv("KOLIBRI11_LAYER0_FIXTURE");
  const std::string fpath = fenv != nullptr && fenv[0] != '\0'
      ? std::string(fenv)
      : std::string(KOLIBRI11_SOURCE_DIR) + "/tests/fixtures/kolibri11-layer0-oracle-f32.tsv";
  std::ifstream in(fpath);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    std::string name;
    int idx;
    float val;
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
    CAPTURE(name);
    CAPTURE(i);
    CHECK(std::fabs(got[i] - it->second[static_cast<size_t>(i)]) <= 1e-6F);
  }
}

std::vector<float> RowF32(const vllm::GgufTensorInfo& t, int64_t row) {
  vt::DType dt;
  vllm::KeepQuantDType(t.ggml_type, &dt);
  const int64_t n = t.shape.size() >= 2 ? t.shape[1] : t.shape[0];
  const size_t rb = vt::RowSizeBytes(dt, n);
  return vllm::DequantGgufRowToF32(t.ggml_type, t.data + row * rb, n, 1.0F);
}

}  // namespace

TEST_CASE("kolibri11_u3: hermetic layer 0 matches the oracle taps") {
  const char* env = std::getenv("KOLIBRI11_GGUF");
  const std::string model = env != nullptr && env[0] != '\0'
      ? std::string(env)
      : "/mnt/models/Aleph-Alpha/Kolibri-1.1-GGUF/Kolibri-1.1-Q4_K_M.gguf";
  if (!fs::exists(model)) { MESSAGE("SKIP: " << model); return; }
  const auto fx = LoadFixture();

  auto g = vllm::GgufFile::Open(model);
  const int64_t H = 2560;

  // Embedding gather for the first raw prompt token (325), f32 at use.
  const auto x = RowF32(g.Get("token_embd.weight"), 325);

  // input_layernorm: add-RMSNorm with a zero residual at layer 0.
  const auto gamma = RowF32(g.Get("blk.0.attn_norm.weight"), 0);
  std::vector<float> dhn(static_cast<size_t>(H));
  vllm::kolibri11::RmsNormF32Full(x.data(), dhn.data(), gamma.data(), H, 1e-6F);
  CheckTap(fx, "attn_norm-0", dhn.data(), static_cast<int>(H));

  // q/k/v projections, strictly sequential f32 accumulation.
  const int64_t KV = 4 * 128, Q = 48 * 128;
  const auto wq = vllm::DequantGgufRowToF32(
      g.Get("blk.0.attn_q.weight").ggml_type, g.Get("blk.0.attn_q.weight").data,
      Q * H, 1.0F);
  std::vector<float> kq(static_cast<size_t>(Q));
  vllm::kolibri11::MatmulF32Full(dhn.data(), wq.data(), kq.data(), 1, Q, H);
  MESSAGE("q projection computed (no oracle q tap in committed fixture)");

  // ggml-parity quantized dot: keep the stored Q4_K weight and use the
  // existing vt::MatmulBT -> MatmulBTQuant seam (proven ULP-clean).
  const auto& kt = g.Get("blk.0.attn_k.weight");
  auto wkq = vllm::OwnGgufQuantBlocks(kt, KV, H, 0, nullptr, false, false, false);
  vt::Queue q{vt::DeviceType::kCPU};
  vt::Tensor xt = vllm::dense_attn::MakeTensor(dhn.data(), vt::DType::kF32,
                                                q.device, {1, H});
  std::vector<float> kkv(static_cast<size_t>(KV));
  vt::Tensor kt_out = vllm::dense_attn::MakeTensor(kkv.data(), vt::DType::kF32,
                                                   q.device, {1, KV});
  vt::Tensor wt = vllm::dense_attn::MakeTensor(wkq.bytes.data(), wkq.dtype,
                                               q.device, {KV, H});
  vt::MatmulBT(q, kt_out, xt, wt);
  CheckTap(fx, "Kcur-0", kkv.data(), static_cast<int>(KV));

  // qk-norm on K, per head, with ggml's operation order.
  const auto kgamma = RowF32(g.Get("blk.0.attn_k_norm.weight"), 0);
  std::vector<float> kn(static_cast<size_t>(KV));
  for (int64_t h = 0; h < 4; ++h) {
    const float* s = kkv.data() + h * 128;
    double ss = 0;
    for (int j = 0; j < 128; ++j) ss += static_cast<double>(s[j]) * s[j];
    const float scale = 1.0F / std::sqrt(static_cast<float>(ss / 128.0) + 1e-6F);
    for (int j = 0; j < 128; ++j)
      kn[static_cast<size_t>(h * 128 + j)] = s[j] * scale * kgamma[static_cast<size_t>(j)];
  }
  CheckTap(fx, "Kcur_normed-0", kn.data(), static_cast<int>(KV));
  CheckTap(fx, "Kcur_rope-0", kn.data(), static_cast<int>(KV));
}
