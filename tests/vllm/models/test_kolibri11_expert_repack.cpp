// Kolibri-1.1 U3: the routed-expert repacked slices — the mul_mat_id arm.
//
// The pinned oracle (llama.cpp 5f4d22289) repacks the 3D expert towers too
// (the repack predicate keys on ne[1] % 8 == 0, repack.cpp:5011-5017) and its
// mul_mat_id computes ONE ggml_gemv_{q4_K,q6_K}_8x8_q8_K per (weight row,
// routed slot) over the repacked bytes with the fused q8_K activation
// quantizer (ggml-cpu.c mul_mat_id_one_chunk; the tiled takeover is
// quant-src0-only and returns false on aarch64). Our unrepacked expert slices
// rode the plain vec_dot class and diverged at 1-ULP on ~85% of the routed
// output at the final prompt position (L2/L3 moe_routed vs ffn_moe_out), the
// raw:Translate j=0 seed. The loader now builds the SAME second-copy repacked
// slice as OwnProjection (OwnExpertQuant), so LinearBT's per-slot M=1 calls
// dispatch through vt::cpu::QuantRepackMatmul — the class the oracle runs.
//
// Model-level bitwise proof (oracle pf04_t4 taps, raw:Translate, final
// prompt position): before the fix moe_routed DIFF 2173/2560 and the probe
// flipped at j=0 (got 14984, want 5438); after, moe_routed/ffn_x/moe_shared
// are EXACT at L2/L3, the residual stream is EXACT through all 50 layers,
// and the probe reproduces the goldens.
#include "vllm/model_executor/model_loader/gguf_reader.h"
#include "vllm/model_executor/models/dense_device_glue.h"
#include "vllm/model_executor/models/kolibri1_gguf_weights.h"
#include "vt/ops.h"
#include "vt/quant.h"

#include <doctest/doctest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

// Deterministic pseudo-random f32 row, contraction-free enough for a class
// discriminator (the assertion is bit inequality, not a target value).
std::vector<float> DeterministicRow(int64_t k, uint32_t seed) {
  std::vector<float> row(static_cast<size_t>(k));
  uint32_t s = seed;
  for (int64_t i = 0; i < k; ++i) {
    s = s * 1664525u + 1013904223u;
    row[static_cast<size_t>(i)] =
        static_cast<float>(static_cast<double>(s >> 8) / 16777216.0 - 0.5) *
        0.25F;
  }
  return row;
}

}  // namespace

TEST_CASE("kolibri11_u3: routed-expert slices carry the repacked mul_mat_id arm") {
  const bool kq_on = std::getenv("VT_CPU_QUANT_REPACK_KQ") != nullptr &&
                     std::getenv("VT_CPU_QUANT_REPACK_KQ")[0] == '1';
  const char* env = std::getenv("KOLIBRI11_GGUF");
  const std::string model = env != nullptr && env[0] != '\0'
      ? std::string(env)
      : "/mnt/models/Aleph-Alpha/Kolibri-1.1-GGUF/Kolibri-1.1-Q4_K_M.gguf";
  if (!fs::exists(model)) {
    MESSAGE("SKIP: " << model);
    return;
  }
  auto g = vllm::GgufFile::Open(model);
  // Layer 2: the first MoE layer (the measured seed layer).
  const vllm::Kolibri1ExpertWeights ex =
      vllm::Kolibri11ExpertQuantForTest(g, 2, /*expert=*/0, /*inter=*/512,
                                        /*hidden=*/2560);
  if (!kq_on) {
    // DEFAULT PATH IS BYTE-NEUTRAL: the knob off means no repacked copy is
    // built anywhere, exactly the pre-arm loader.
    CHECK(ex.gate_proj.rep.Empty());
    CHECK(ex.up_proj.rep.Empty());
    CHECK(ex.down_proj.rep.Empty());
    MESSAGE("VT_CPU_QUANT_REPACK_KQ unset: byte-neutrality leg only");
    return;
  }
  if (!vt::cpu::QuantRepackEligible(vt::DType::kQ4_K, 8, 256)) {
    MESSAGE("SKIP: i8mm repack tier not live on this host");
    return;
  }
  REQUIRE_FALSE(ex.gate_proj.rep.Empty());
  REQUIRE_FALSE(ex.up_proj.rep.Empty());
  REQUIRE_FALSE(ex.down_proj.rep.Empty());
  CHECK(ex.gate_proj.rep.dtype == ex.gate_proj.bf16.dtype);
  CHECK(ex.up_proj.rep.dtype == ex.up_proj.bf16.dtype);
  CHECK(ex.down_proj.rep.dtype == ex.down_proj.bf16.dtype);

  // The repack is a byte permutation of the SAME stored blocks: same size,
  // different bytes (the plain copy stays for the vec_dot fallback).
  const auto& gp = ex.gate_proj;
  REQUIRE(gp.rep.bytes.size() == gp.bf16.bytes.size());
  CHECK(std::memcmp(gp.rep.bytes.data(), gp.bf16.bytes.data(),
                    gp.bf16.bytes.size()) != 0);
  const auto& dp = ex.down_proj;
  REQUIRE(dp.rep.bytes.size() == dp.bf16.bytes.size());
  CHECK(std::memcmp(dp.rep.bytes.data(), dp.bf16.bytes.data(),
                    dp.bf16.bytes.size()) != 0);

  // CLASS DISCRIMINATOR: the repacked gemv and the plain vec_dot must differ
  // somewhere on a real activation row — the fp-order difference this arm
  // exists to remove. (Only the discriminator direction is pinned; the
  // bit-exactness vs the oracle is the fixture gate's job,
  // tests/vt/test_quant_repack_q4k_gemv.cpp, and the model-level ladder.)
  vt::Queue q{vt::DeviceType::kCPU};
  const std::vector<float> x = DeterministicRow(2560, 0x5eed0002u);
  vt::Tensor xt = vllm::dense_attn::MakeTensor(
      const_cast<float*>(x.data()), vt::DType::kF32, q.device, {1, 2560});

  vt::Tensor wr = vllm::dense_attn::MakeTensor(
      const_cast<uint8_t*>(gp.rep.bytes.data()), gp.rep.dtype, q.device,
      {512, 2560});
  wr.repacked = true;
  std::vector<float> got_rep(static_cast<size_t>(512), 0.0F);
  vt::Tensor orep = vllm::dense_attn::MakeTensor(
      got_rep.data(), vt::DType::kF32, q.device, {1, 512});
  vt::cpu::QuantRepackMatmul(orep, xt, wr);

  vt::Tensor wp = vllm::dense_attn::MakeTensor(
      const_cast<uint8_t*>(gp.bf16.bytes.data()), gp.bf16.dtype, q.device,
      {512, 2560});
  std::vector<float> got_plain(static_cast<size_t>(512), 0.0F);
  vt::Tensor oplain = vllm::dense_attn::MakeTensor(
      got_plain.data(), vt::DType::kF32, q.device, {1, 512});
  vt::MatmulBT(q, oplain, xt, wp);

  int diff = 0;
  for (int64_t i = 0; i < 512; ++i)
    if (std::memcmp(&got_rep[static_cast<size_t>(i)],
                    &got_plain[static_cast<size_t>(i)], 4) != 0)
      ++diff;
  CHECK(diff > 0);
  MESSAGE("repacked-vs-plain class discriminator: " << diff << "/512 bits differ");
}
