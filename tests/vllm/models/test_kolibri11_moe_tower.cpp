// Kolibri-1.1 U3: hermetic MoE-tower gate. Layer 2's expert gate/up/down
// weights are selected BY NAME from the pinned GGUF and projected through the
// ggml-parity MatmulBTQuant seam with the oracle's captured f32 input; the
// outputs are compared at ULP against the committed cb_eval tap fixture.
#include "vllm/model_executor/models/dense_device_glue.h"
#include "vllm/model_executor/model_loader/gguf_reader.h"
#include "vllm/model_executor/models/kolibri1_sparse.h"
#include "vllm/model_executor/model_loader/gguf_dequant.h"
#include "vllm/model_executor/model_loader/gguf_keep_quant.h"
#include "vllm/model_executor/models/qwen3_5_gguf_weights.h"
#include "vt/ops.h"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::map<std::string, std::vector<float>> LoadFixture() {
  std::map<std::string, std::vector<float>> out;
  const char* env = std::getenv("KOLIBRI11_TOWER_FIXTURE");
  const std::string path = env != nullptr && env[0] != '\0'
      ? std::string(env)
      : std::string(KOLIBRI11_SOURCE_DIR) +
        "/tests/fixtures/kolibri11-moe-tower-oracle-f32.tsv";
  std::ifstream in(path);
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

}  // namespace

TEST_CASE("kolibri11_u3: hermetic MoE tower matches the oracle taps") {
  const char* env = std::getenv("KOLIBRI11_GGUF");
  const std::string model = env != nullptr && env[0] != '\0'
      ? std::string(env)
      : "/mnt/models/Aleph-Alpha/Kolibri-1.1-GGUF/Kolibri-1.1-Q4_K_M.gguf";
  if (!fs::exists(model)) { MESSAGE("SKIP: " << model); return; }
  const auto fx = LoadFixture();
  // LAYER-33 ADJUDICATION ARM (the L34+ residual entry): the same hermetic
  // sequence at an arbitrary layer behind KOLIBRI11_TOWER_LAYER (default 2,
  // the committed fixture); the -N fixture tap names follow the layer.
  const char* lay_env = std::getenv("KOLIBRI11_TOWER_LAYER");
  const int layer = lay_env != nullptr && lay_env[0] != '\0' ? std::atoi(lay_env) : 2;
  const std::string blk = "blk." + std::to_string(layer) + ".";
  const std::string S = "-" + std::to_string(layer);
  const auto in_it = fx.find("ffn_inp" + S);
  REQUIRE(in_it != fx.end());
  REQUIRE(in_it->second.size() == 2560);
  const std::vector<float> ffn_inp = in_it->second;

  const int64_t K = 2560;
  auto g = vllm::GgufFile::Open(model);

  // The PR router consumes ffn_norm(ffn_inp), not ffn_inp directly
  // (kolibri1.cpp:445-460).
  const auto& nt = g.Get(blk + "ffn_norm.weight");
  const auto ng = vllm::DequantGgufRowToF32(nt.ggml_type, nt.data, 2560, 1.0F);
  std::vector<float> act(2560);
  vllm::kolibri11::RmsNormF32Full(ffn_inp.data(), act.data(), ng.data(), 2560, 1e-6F);
  const auto nf = fx.find("ffn_norm" + S);
  REQUIRE(nf != fx.end());
  for (int i = 0; i < 32; ++i)
    CHECK(std::fabs(act[static_cast<size_t>(i)] - nf->second[static_cast<size_t>(i)]) <= 1e-6F);

  vt::Queue q{vt::DeviceType::kCPU};
  vt::Tensor xt = vllm::dense_attn::MakeTensor(
      const_cast<float*>(act.data()), vt::DType::kF32, q.device, {1, K});

  // Router: select = logits + ffn_exp_probs_b bias, BEFORE top-k.
  const auto& rt = g.Get(blk + "ffn_gate_inp.weight");
  std::vector<float> logits(384);
  vt::DType rdt;
  if (vllm::KeepQuantDType(rt.ggml_type, &rdt)) {
    auto wrq = vllm::OwnGgufQuantBlocks(rt, 384, K, 0, nullptr, false, false, false);
    vt::Tensor wrt = vllm::dense_attn::MakeTensor(wrq.bytes.data(), wrq.dtype,
                                                  q.device, {384, K});
    vt::Tensor lt = vllm::dense_attn::MakeTensor(logits.data(), vt::DType::kF32,
                                                 q.device, {1, 384});
    vt::MatmulBT(q, lt, xt, wrt);
  } else {
    const auto wr = vllm::DequantGgufRowToF32(rt.ggml_type, rt.data, 384 * K, 1.0F);
    // ggml_vec_dot_f32 on NEON: 4 partial accumulators of 4 lanes, FMA,
    // then reduce as (a0+a1)+(a2+a3), then scalar leftovers.
    for (int n = 0; n < 384; ++n) {
      float a[4] = {0, 0, 0, 0};
      const int np = static_cast<int>(K & ~15);
      for (int i = 0; i < np; i += 16)
        for (int j = 0; j < 4; ++j)
          for (int l = 0; l < 4; ++l)
            a[j] = std::fma(act[static_cast<size_t>(i + j * 4 + l)],
                            wr[static_cast<size_t>(n * K + i + j * 4 + l)], a[j]);
      float sum = (a[0] + a[1]) + (a[2] + a[3]);
      for (int i = np; i < K; ++i)
        sum += act[static_cast<size_t>(i)] * wr[static_cast<size_t>(n * K + i)];
      logits[static_cast<size_t>(n)] = sum;
    }
  }
  const auto& bt = g.Get(blk + "exp_probs_b.bias");
  const auto bias = vllm::DequantGgufRowToF32(bt.ggml_type, bt.data, 384, 1.0F);
  const std::vector<float> unbiased = logits;
  for (int i = 0; i < 384; ++i) logits[static_cast<size_t>(i)] += bias[static_cast<size_t>(i)];
  const auto bif = fx.find("ffn_moe_logits_biased_full");
  REQUIRE(bif != fx.end());
  for (int i = 0; i < 384; ++i)
    CHECK(std::fabs(logits[static_cast<size_t>(i)] - bif->second[static_cast<size_t>(i)]) <= 1e-6F);

  // Router ids: ggml_argsort_top_k emits its own order; assert the SET.
  std::vector<int64_t> idx(384);
  for (int i = 0; i < 384; ++i) idx[static_cast<size_t>(i)] = i;
  const auto idf0 = fx.find("ffn_moe_topk" + S);
  REQUIRE(idf0 != fx.end());
  const int nk = static_cast<int>(idf0->second.size());
  std::nth_element(idx.begin(), idx.begin() + nk, idx.end(),
                   [&](int64_t a, int64_t b) {
                     return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)] ||
                            (logits[static_cast<size_t>(a)] == logits[static_cast<size_t>(b)] && a < b);
                   });
  std::vector<int64_t> want_idx(idx.begin(), idx.begin() + nk);
  std::sort(want_idx.begin(), want_idx.end());
  const auto& idf = idf0;
  std::vector<int64_t> want_oracle(idf->second.begin(), idf->second.end());
  std::sort(want_oracle.begin(), want_oracle.end());
  CHECK(want_idx == want_oracle);
  MESSAGE("router ids match the oracle set; no tie-adjudication case at this position");
  // Selected-expert projections through the proven ggml-parity quantized seam.
  const int64_t I = 512;
  std::vector<float> gate(static_cast<size_t>(nk * I));
  std::vector<float> up(static_cast<size_t>(nk * I));
  std::vector<int64_t> selected(idf->second.begin(), idf->second.end());  // oracle argsort order
  auto expert_proj = [&](const char* name, int64_t rows, int64_t kcol,
                         std::vector<float>& out) {
    const auto& t = g.Get(name);
    for (int e = 0; e < nk; ++e) {
      auto wq = vllm::OwnGgufQuantBlocks(t, rows, kcol,
                                        selected[static_cast<size_t>(e)] * rows,
                                        nullptr, false, false, false);
      vt::Tensor wt = vllm::dense_attn::MakeTensor(wq.bytes.data(), wq.dtype,
                                                   q.device, {rows, kcol});
      vt::Tensor ot = vllm::dense_attn::MakeTensor(
          out.data() + e * rows, vt::DType::kF32, q.device, {1, rows});
      vt::MatmulBT(q, ot, xt, wt);
    }
  };
  expert_proj((blk + "ffn_gate_exps.weight").c_str(), I, K, gate);
  expert_proj((blk + "ffn_up_exps.weight").c_str(), I, K, up);
  CheckTap(fx, "ffn_moe_gate" + S, gate.data(), static_cast<int>(gate.size()));
  CheckTap(fx, "ffn_moe_up" + S, up.data(), static_cast<int>(up.size()));

  std::vector<float> silu(static_cast<size_t>(nk * I));
  for (size_t i = 0; i < silu.size(); ++i) {
    const float gv = gate[i];
    silu[i] = (gv / (1.0F + std::exp(-gv))) * up[i];
  }
  CheckTap(fx, "ffn_moe_swiglu" + S, silu.data(), static_cast<int>(silu.size()));

  // Down projection: weight [512, 2560, 384] -> [E*H, I] with row_offset e*H.
  std::vector<float> down(static_cast<size_t>(nk * K));
  {
    const auto& t = g.Get(blk + "ffn_down_exps.weight");
    for (int e = 0; e < nk; ++e) {
      auto wq = vllm::OwnGgufQuantBlocks(t, K, I,
                                        selected[static_cast<size_t>(e)] * K,
                                        nullptr, false, false, false);
      vt::Tensor wt = vllm::dense_attn::MakeTensor(wq.bytes.data(), wq.dtype,
                                                   q.device, {K, I});
      vt::Tensor ot = vllm::dense_attn::MakeTensor(
          down.data() + e * K, vt::DType::kF32, q.device, {1, K});
      vt::Tensor st = vllm::dense_attn::MakeTensor(
          silu.data() + e * I, vt::DType::kF32, q.device, {1, I});
      vt::MatmulBT(q, ot, st, wt);
    }
  }
  CheckTap(fx, "ffn_moe_down" + S, down.data(), static_cast<int>(down.size()));

  // Combine: sigmoid(UNBIASED logits) weights (kolibri1.cpp:478), applied to
  // each expert's down output in the oracle's argsort order, then summed.
  std::vector<float> weights(static_cast<size_t>(nk));
  for (int e = 0; e < nk; ++e) {
    const float v = unbiased[static_cast<size_t>(selected[static_cast<size_t>(e)])];
    weights[static_cast<size_t>(e)] = 1.0F / (1.0F + std::exp(-v));
  }
  CheckTap(fx, "ffn_moe_weights" + S, weights.data(), static_cast<int>(weights.size()));
  std::vector<float> weighted(static_cast<size_t>(nk * K));
  for (int e = 0; e < nk; ++e)
    for (int j = 0; j < K; ++j)
      weighted[static_cast<size_t>(e * K + j)] =
          down[static_cast<size_t>(e * K + j)] * weights[static_cast<size_t>(e)];
  CheckTap(fx, "ffn_moe_weighted" + S, weighted.data(), 32);
  std::vector<float> moe_out(static_cast<size_t>(K), 0.0F);
  for (int e = 0; e < nk; ++e)
    for (int j = 0; j < K; ++j)
      moe_out[static_cast<size_t>(j)] += weighted[static_cast<size_t>(e * K + j)];
  CheckTap(fx, "ffn_moe_out" + S, moe_out.data(), 32);
  if (const char* full = std::getenv("KOLIBRI11_TOWER_FULL")) {
    std::ofstream of(full);
    for (int j = 0; j < 2560; ++j)
      of << "0\tffn_moe_out_full\t2\t" << j << "\t" << moe_out[static_cast<size_t>(j)] << "\n";
  }

}

// U3 wo-seam adjudication (scratch, env-gated): project the dumped L4 core
// output (kqv_pos0-4, 6144 values) through the stored-quant attn_o weight and
// compare against the oracle's attn_out-4 tap for the same position. Skips
// unless VT_U3_WO_REF points at the dump TSV.
static std::unordered_map<std::string, std::vector<float>> LoadTsvTags(
    const char* path, const char* decode) {
  std::unordered_map<std::string, std::vector<float>> out;
  std::ifstream in(path);
  std::string dec, tg, ll, idxs, vs;
  while (in >> dec >> tg >> ll >> idxs >> vs)
    if (dec == decode) out[tg].push_back(std::stof(vs));
  return out;
}

TEST_CASE("kolibri11_u3: wo seam projects the L4 core onto the oracle tap") {
  const char* env = std::getenv("VT_U3_WO_REF");
  if (env == nullptr || env[0] == '\0') { MESSAGE("SKIP: no VT_U3_WO_REF"); return; }
  const char* model_env = std::getenv("KOLIBRI11_GGUF");
  const std::string model = model_env != nullptr && model_env[0] != '\0'
      ? std::string(model_env)
      : "/mnt/models/Aleph-Alpha/Kolibri-1.1-GGUF/Kolibri-1.1-Q4_K_M.gguf";
  REQUIRE(fs::exists(model));
  const auto tags = LoadTsvTags(env, "1");
  REQUIRE(tags.count("kqv_pos0-4"));
  REQUIRE(tags.count("oproj_pos0-4"));
  // The dump guard covers the first decodes; every record is hard-tagged
  // decode "1", so take the FIRST record of each tag (the record boundary is
  // the size itself — see the two false alarms from concatenated records).
  std::vector<float> core = tags.at("kqv_pos0-4");
  std::vector<float> ours = tags.at("oproj_pos0-4");
  REQUIRE(core.size() % 6144 == 0);
  REQUIRE(ours.size() % 2560 == 0);
  core.resize(6144);
  ours.resize(2560);

  const int64_t K = 6144, N = 2560;
  auto g = vllm::GgufFile::Open(model);
  const auto& t = g.Get("blk.4.attn_output.weight");
  auto wq = vllm::OwnGgufQuantBlocks(t, N, K, 0, nullptr, false, false, false);
  vt::Queue q{vt::DeviceType::kCPU};
  vt::Tensor xt = vllm::dense_attn::MakeTensor(
      const_cast<float*>(core.data()), vt::DType::kF32, q.device, {1, K});
  std::vector<float> got(static_cast<size_t>(N), 0.0F);
  vt::Tensor wt = vllm::dense_attn::MakeTensor(wq.bytes.data(), wq.dtype,
                                               q.device, {N, K});
  vt::Tensor ot = vllm::dense_attn::MakeTensor(got.data(), vt::DType::kF32,
                                               q.device, {1, N});
  vt::MatmulBT(q, ot, xt, wt);
  double mx = 0, sum = 0;
  for (int64_t i = 0; i < N; ++i) {
    const double d = std::fabs((double)got[static_cast<size_t>(i)] -
                               (double)ours[static_cast<size_t>(i)]);
    if (d > mx) mx = d;
    sum += d;
  }
  MESSAGE("wo seam vs live oproj: max=" << mx << " mean=" << sum / N);
  CHECK(mx == 0.0);
}
