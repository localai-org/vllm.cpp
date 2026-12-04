// vllm.cpp ORIGINAL — the `kolibri1` GGUF weights loader. See the header and
// .agents/specs/kolibri1-gguf-arch.md.
//
// The load expands every k-quant to bf16 and fills the SAME Kolibri1Weights
// the safetensors loader (kolibri1_weights.cpp) produces, so the production
// forward (kolibri1_forward.cpp LinearBT / LinearBTRaw) is unchanged and the
// bf16 arm of Kolibri1Projection is the arm every projection lands in. GGUF
// ne order is reversed by the reader into torch row-major [out, in]
// (gguf_reader.cpp:515-519), which is exactly the MatmulBT orientation
// LinearBTRaw consumes — every 2-D weight is a verbatim dequant + copy, with
// no transpose anywhere in this file.
#include "vllm/model_executor/models/kolibri1_gguf_weights.h"
#include "vllm/model_executor/model_loader/gguf_keep_quant.h"
#include "vllm/model_executor/models/qwen3_5_gguf_weights.h"
#include "vt/quant.h"

#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "vllm/model_executor/model_loader/gguf_dequant.h"
#include "vt/dtype.h"

namespace vllm {
namespace {

bool g_u3_keep_quant = false;

int64_t ShapeNumel(const std::vector<int64_t>& shape) {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

bool HasTensor(const GgufFile& g, const std::string& name) {
  for (const GgufTensorInfo& t : g.Tensors()) {
    if (t.name == name) return true;
  }
  return false;
}

// MakeOwned for a BLOCK-QUANT dtype: SizeOf has no per-element value, so the
// byte count comes from the row size. (KOLIBRI11-U3 repacked-gemv twin.)
OwnedTensor MakeOwnedBytes(vt::DType dt, const std::vector<int64_t>& shape,
                           size_t nbytes) {
  OwnedTensor o;
  o.dtype = dt;
  o.rank = static_cast<int>(shape.size());
  VT_CHECK(o.rank <= vt::kMaxRank, "kolibri1 gguf: rank exceeds kMaxRank");
  for (int i = 0; i < o.rank; ++i) o.shape[i] = shape[i];
  o.bytes.resize(nbytes);
  return o;
}

OwnedTensor MakeOwned(vt::DType dt, const std::vector<int64_t>& shape) {
  OwnedTensor o;
  o.dtype = dt;
  o.rank = static_cast<int>(shape.size());
  VT_CHECK(o.rank <= vt::kMaxRank, "kolibri1 gguf: rank exceeds kMaxRank");
  int64_t n = 1;
  for (int i = 0; i < o.rank; ++i) {
    o.shape[i] = shape[i];
    n *= shape[i];
  }
  o.bytes.resize(static_cast<size_t>(n) * vt::SizeOf(dt));
  return o;
}

// Dequant a whole tensor to bf16, then own the bytes under `shape`.
OwnedTensor OwnBf16(const GgufFile& g, const std::string& name,
                    const std::vector<int64_t>& shape) {
  const GgufTensorInfo& t = g.Get(name);
  std::vector<uint16_t> dq =
      DequantGgufRowToBf16(t.ggml_type, t.data, ShapeNumel(t.shape), 1.0F);
  VT_CHECK(ShapeNumel(shape) == static_cast<int64_t>(dq.size()),
           "kolibri1 gguf: element-count mismatch for " + name);
  OwnedTensor o = MakeOwned(vt::DType::kBF16, shape);
  std::memcpy(o.bytes.data(), dq.data(), dq.size() * sizeof(uint16_t));
  return o;
}

// `rows` rows of `cols` elements starting at row `row_offset` of an ALREADY
// DEQUANTIZED stacked 3-D tensor — how one expert is cut out of
// ffn_{gate,up,down}_exps. The tower is dequantized ONCE per layer (below);
// slicing per expert out of a fresh dequant would re-run the whole-tower
// decode 384 times per layer, which is the shape of defect that turns a
// two-minute load into a two-hour one.
OwnedTensor OwnBf16RowSlice(const std::vector<uint16_t>& dq,
                            const GgufTensorInfo& t,
                            int64_t rows, int64_t cols, int64_t row_offset) {
  const int64_t total_rows = t.shape[0] * t.shape[1];  // [E, out] flattened
  VT_CHECK(t.shape.size() == 3 && t.shape[2] == cols,
           "kolibri1 gguf: " + t.name + " is not the stacked expert tower");
  VT_CHECK(row_offset >= 0 && row_offset + rows <= total_rows,
           "kolibri1 gguf: row slice out of range for " + t.name);
  OwnedTensor o = MakeOwned(vt::DType::kBF16, {rows, cols});
  std::memcpy(o.bytes.data(),
              dq.data() + static_cast<size_t>(row_offset) *
                              static_cast<size_t>(cols),
              static_cast<size_t>(rows) * static_cast<size_t>(cols) *
                  sizeof(uint16_t));
  return o;
}

// An RMS-norm gamma. The GGUF container stores every norm gamma as F32
// (verified by direct header parse of the pinned Kolibri-1.1-Q4_K_M.gguf:
// attn_norm / post_attention_norm / ffn_norm / post_ffw_norm / output_norm /
// attn_q_norm / attn_k_norm are all GGML_TYPE_F32), and the pinned oracle
// (llama.cpp PR #32891) keeps them F32 in memory and feeds them to an f32
// rms_norm. Downcasting to bf16 here rounded the residual stream's scale
// vector by up to 2^-8 relative, a divergence the oracle does not have. Keep
// the STORED type verbatim. The safetensors arm ships its gammas as BF16
// directly (verified in the Kolibri-1 shard headers), so that arm's loaders
// are untouched and each arm mirrors its own oracle's dtype policy.
OwnedTensor OwnNormF32(const GgufFile& g, const std::string& name,
                       int64_t dim) {
  const GgufTensorInfo& t = g.Get(name);
  VT_CHECK(t.ggml_type == 0,  // GGML_TYPE_F32
           "kolibri1 gguf: " + name + " is not F32");
  VT_CHECK(t.shape.size() == 1 && t.shape[0] == dim,
           "kolibri1 gguf: " + name + " is not [" + std::to_string(dim) + "]");
  OwnedTensor o = MakeOwned(vt::DType::kF32, {dim});
  std::memcpy(o.bytes.data(), t.data, static_cast<size_t>(dim) * sizeof(float));
  return o;
}

// One linear projection into the bf16 arm. `out` x `in` must equal the file's
// row-major shape, so a wrong geometry is a loud failure at the load.
Kolibri1Projection OwnProjectionBf16(const GgufFile& g, const std::string& name,
                                     int64_t out, int64_t in) {
  const GgufTensorInfo& t = g.Get(name);
  VT_CHECK(t.shape.size() == 2 && t.shape[0] == out && t.shape[1] == in,
           "kolibri1 gguf: " + name + " is [" +
               std::to_string(t.shape.empty() ? -1 : t.shape[0]) + ", " +
               std::to_string(t.shape.size() < 2 ? -1 : t.shape[1]) +
               "], expected [" + std::to_string(out) + ", " +
               std::to_string(in) + "]");
  Kolibri1Projection p;
  p.bf16 = OwnBf16(g, name, t.shape);
  return p;
}

// Kolibri-1.1 U3: keep a block-quantized matmul weight in its stored type so
// vt::MatmulBT routes it to MatmulBTQuant (ggml-parity quantized dots). The
// oracle's graph uses that arithmetic; a bf16 master copy cannot mirror it.
// Non-quant tensors keep the historical bf16 path byte-identical.
bool KeepQuantProjection(const GgufTensorInfo& t) {
  vt::DType dt;
  return vllm::KeepQuantDType(t.ggml_type, &dt) && vt::cpu::HasQuantDotKernel(dt);
}

Kolibri1Projection OwnProjection(const GgufFile& g, const std::string& name,
                                 int64_t out, int64_t in) {
  const GgufTensorInfo& t = g.Get(name);
  if (g_u3_keep_quant && KeepQuantProjection(t)) {
    Kolibri1Projection p;
    p.bf16 = vllm::OwnGgufQuantBlocks(t, out, in, 0, nullptr, false, false,
                                      false);
    // KOLIBRI11-U3 repacked k-quant copy (QUANT-GGUF-CIQ-GEMM shared seam):
    // the pinned oracle repacks every Q4_K AND Q6_K weight with ne[1] % 8 == 0
    // on a NEON+i8mm host (ggml-cpu/repack.cpp:5011-5017/:5052-5059) and runs
    // rows <= 3 through the 8x8 gemv, rows > 3 through the i8mm 4-row gemm —
    // bit-exact vs its own taps, while our ggml_vec_dot twins differ at
    // f32-rounding level (3.5e-3 relRMS on blk.4.attn_output, the first
    // token-diverging op). Eligibility and the repack itself are the SHARED
    // seam's vt::cpu::QuantRepackEligible / QuantRepackWeight behind
    // VT_CPU_QUANT_REPACK_KQ=1 (the model-local twin transcription was
    // superseded and deleted); the PLAIN blocks in `bf16` keep serving every
    // path that does not set the repacked flag (expert slices, mul_mat_id) and
    // the vec_dot fallback. Non-eligible shapes carry no copy.
    vt::DType wdt;
    if (vllm::KeepQuantDType(t.ggml_type, &wdt) &&
        vt::cpu::QuantRepackEligible(wdt, out, in)) {
      p.rep = MakeOwnedBytes(wdt, {out, in}, vt::RowSizeBytes(wdt, in) * out);
      std::memcpy(p.rep.bytes.data(), p.bf16.bytes.data(),
                  p.bf16.bytes.size());
      vt::cpu::QuantRepackWeight(wdt, p.rep.bytes.data(), out, in);
    }
    return p;
  }
  return OwnProjectionBf16(g, name, out, in);
}

Kolibri1ExpertWeights OwnExpert(const std::vector<uint16_t>& gate_dq,
                                const std::vector<uint16_t>& up_dq,
                                const std::vector<uint16_t>& down_dq,
                                const GgufTensorInfo& gate,
                                const GgufTensorInfo& up,
                                const GgufTensorInfo& down, int64_t e,
                                int64_t inter, int64_t hidden) {
  Kolibri1ExpertWeights x;
  x.gate_proj.bf16 = OwnBf16RowSlice(gate_dq, gate, inter, hidden, e * inter);
  x.up_proj.bf16 = OwnBf16RowSlice(up_dq, up, inter, hidden, e * inter);
  x.down_proj.bf16 = OwnBf16RowSlice(down_dq, down, hidden, inter, e * hidden);
  return x;
}

Kolibri1ExpertWeights OwnExpertQuant(const GgufTensorInfo& gate,
                                     const GgufTensorInfo& up,
                                     const GgufTensorInfo& down, int64_t e,
                                     int64_t inter, int64_t hidden) {
  // Kolibri-1.1 U3: keep the expert's slice of the stacked tower in its
  // STORED quant type (the same OwnGgufQuantBlocks row_offset cut the
  // hermetic tower gate proves against the oracle taps,
  // tests/vllm/models/test_kolibri11_moe_tower.cpp). The eager bf16 masters
  // the 1.0 path builds cannot mirror the oracle's quantized dots, and they
  // double the tower's resident bytes.
  Kolibri1ExpertWeights x;
  x.gate_proj.bf16 = vllm::OwnGgufQuantBlocks(gate, inter, hidden,
                                              e * inter, nullptr, false, false,
                                              false);
  x.up_proj.bf16 = vllm::OwnGgufQuantBlocks(up, inter, hidden, e * inter,
                                            nullptr, false, false, false);
  x.down_proj.bf16 = vllm::OwnGgufQuantBlocks(down, hidden, inter, e * hidden,
                                              nullptr, false, false, false);
  // KOLIBRI11-U3 repacked expert slices (the owed mul_mat_id arm, measured
  // 2026-12-03): the pinned oracle REPACKS the 3D expert towers too — the
  // repack predicate keys on ne[1] % 8 == 0 (repack.cpp:5011-5017, NEON +
  // matmul_int8) — and its mul_mat_id runs ONE ggml_gemv_{q4_K,q6_K}_8x8_q8_K
  // per (weight row, routed slot) over the repacked bytes with the fused
  // q8_K activation quantizer (ggml-cpu.c mul_mat_id_one_chunk; the tiled
  // takeover is quant-src0-only and returns false on aarch64, so the grouped
  // call is per-row gemv, NOT a third fp order). Our unrepacked slices rode
  // the plain vec_dot_q4_K_q6_K class and diverged at 1-ULP on ~85% of the
  // routed output at the final prompt position (L2/L3 moe_routed vs
  // ffn_moe_out, the raw:Translate j=0 seed). Each slice carries the SAME
  // second-copy design as OwnProjection; the shared seam's
  // QuantRepackMatmul dispatch (rows <= 3 gemv) then reproduces the oracle's
  // per-slot class bit-for-bit.
  const auto repack_slice = [&](const GgufTensorInfo& t, const OwnedTensor& plain,
                                OwnedTensor& rep, int64_t out, int64_t in) {
    vt::DType wdt;
    if (plain.Empty() || !vllm::KeepQuantDType(t.ggml_type, &wdt) ||
        !vt::cpu::QuantRepackEligible(wdt, out, in)) {
      return;
    }
    rep = MakeOwnedBytes(wdt, {out, in}, vt::RowSizeBytes(wdt, in) * out);
    std::memcpy(rep.bytes.data(), plain.bytes.data(), plain.bytes.size());
    vt::cpu::QuantRepackWeight(wdt, rep.bytes.data(), out, in);
  };
  repack_slice(gate, x.gate_proj.bf16, x.gate_proj.rep, inter, hidden);
  repack_slice(up, x.up_proj.bf16, x.up_proj.rep, inter, hidden);
  repack_slice(down, x.down_proj.bf16, x.down_proj.rep, hidden, inter);
  return x;
}

// The router gate read verbatim in its stored dtype. The oracle's graph runs
// the F32 router with an f32 dot (kolibri1.cpp:460-479); a bf16 master
// cannot mirror it.
OwnedTensor OwnVerbatim(const GgufFile& g, const std::string& name,
                        vt::DType dt, std::vector<int64_t> shape) {
  const GgufTensorInfo& t = g.Get(name);
  OwnedTensor o = MakeOwned(dt, shape);
  std::memcpy(o.bytes.data(), t.data, ShapeNumel(shape) * vt::SizeOf(dt));
  return o;
}

std::string Blk(int64_t il, const char* suffix) {
  return "blk." + std::to_string(il) + "." + suffix;
}

// Small KV readers, the qwen4_exp_gguf_weights.cpp shape.
int64_t KvInt(const GgufValue& v, const std::string& key) {
  switch (v.TypeId()) {
    case kGgufU8: return std::get<uint8_t>(v.v);
    case kGgufI8: return std::get<int8_t>(v.v);
    case kGgufU16: return std::get<uint16_t>(v.v);
    case kGgufI16: return std::get<int16_t>(v.v);
    case kGgufU32: return std::get<uint32_t>(v.v);
    case kGgufI32: return std::get<int32_t>(v.v);
    case kGgufU64: return static_cast<int64_t>(std::get<uint64_t>(v.v));
    case kGgufI64: return std::get<int64_t>(v.v);
    case kGgufBool: return std::get<bool>(v.v) ? 1 : 0;
    default:
      throw std::runtime_error("kolibri1 gguf: key " + key +
                               " is not an integer");
  }
}

double KvFloat(const GgufValue& v, const std::string& key) {
  if (v.TypeId() == kGgufF32) return std::get<float>(v.v);
  if (v.TypeId() == kGgufF64) return std::get<double>(v.v);
  return static_cast<double>(KvInt(v, key));
}

int64_t ReqInt(const GgufFile& g, const std::string& key) {
  const GgufValue* v = g.FindKv(key);
  VT_CHECK(v != nullptr, "kolibri1 gguf: missing metadata key " + key);
  return KvInt(*v, key);
}

int64_t OptInt(const GgufFile& g, const std::string& key, int64_t fallback) {
  const GgufValue* v = g.FindKv(key);
  return v == nullptr ? fallback : KvInt(*v, key);
}

double ReqFloat(const GgufFile& g, const std::string& key) {
  const GgufValue* v = g.FindKv(key);
  VT_CHECK(v != nullptr, "kolibri1 gguf: missing metadata key " + key);
  return KvFloat(*v, key);
}

}  // namespace

bool IsKolibri1Gguf(const GgufFile& gguf) {
  const GgufValue* v = gguf.FindKv("general.architecture");
  return v != nullptr && v->TypeId() == kGgufString &&
         std::get<std::string>(v->v) == kKolibri1GgufArch;
}

// U1 trap guard (ISSUE-LOCAL-01M84HPYRT3BNNF61BKGNRQ740). llama.cpp's
// Kolibri-1.1 converter writes general.architecture = "kolibri1" for 1.1
// files, so the arch string alone cannot distinguish them. These KVs are
// carried by 1.1 and absent from 1.0; a 1.0 arm that reads only kolibri1 KVs
// would silently claim the file. Refuse by name before any other metadata is
// read, so the message is deterministic even on a file missing 1.0 KVs.
void RefuseKolibri11MarkerKvs(const GgufFile& gguf) {
  static constexpr const char* kMarkers[] = {
      "kolibri1.attention.indexer.top_k",
      "kolibri1.attention.indexer.types",
      "kolibri1.attention.kv_source_map",
      "kolibri1.attention.indexer.candidate_block_size",
      "kolibri1.attention.indexer.candidate_top_k_blocks",
      "kolibri1.leading_dense_block_count",
  };
  for (const char* key : kMarkers) {
    if (gguf.FindKv(key) != nullptr) {
      throw std::runtime_error(
          std::string("kolibri1 gguf: metadata key '") + key +
          "' belongs to Kolibri-1.1; kolibri1_1 support is missing "
          "(row MODEL-TEXT-kolibri-1-1-kolibri1-1-for-causal-lm)");
    }
  }
}

std::vector<Kolibri1Tensor> EnumerateKolibri1GgufTensors(
    const Kolibri1Params& p) {
  std::vector<Kolibri1Tensor> out;
  out.reserve(static_cast<size_t>(3 + p.num_hidden_layers * 11));
  out.push_back({"token_embd.weight", "embedding"});
  out.push_back({"output.weight", "lm_head"});
  out.push_back({"output_norm.weight", "final_norm"});
  for (int64_t l = 0; l < p.num_hidden_layers; ++l) {
    out.push_back({Blk(l, "attn_norm.weight"), "layer"});
    out.push_back({Blk(l, "post_attention_norm.weight"), "layer"});
    out.push_back({Blk(l, "ffn_norm.weight"), "layer"});
    out.push_back({Blk(l, "post_ffw_norm.weight"), "layer"});
    out.push_back({Blk(l, "attn_q_norm.weight"), "layer"});
    // Kolibri-1.1: shared-KV layers carry only wq; the converter drops
    // k/v/k_norm. Dense-prefix layers replace the expert tower with one FFN.
    const bool shared_kv = p.KvSourceLayer(l) != l;
    if (!shared_kv) out.push_back({Blk(l, "attn_k_norm.weight"), "layer"});
    out.push_back({Blk(l, "attn_q.weight"), "layer"});
    if (!shared_kv) out.push_back({Blk(l, "attn_k.weight"), "layer"});
    if (!shared_kv) out.push_back({Blk(l, "attn_v.weight"), "layer"});
    out.push_back({Blk(l, "attn_output.weight"), "layer"});
    if (p.IsDenseLayer(l)) {
      out.push_back({Blk(l, "ffn_gate.weight"), "layer"});
      out.push_back({Blk(l, "ffn_up.weight"), "layer"});
      out.push_back({Blk(l, "ffn_down.weight"), "layer"});
    } else {
      out.push_back({Blk(l, "ffn_gate_inp.weight"), "layer"});
      out.push_back({Blk(l, "exp_probs_b.bias"), "layer"});
      out.push_back({Blk(l, "ffn_gate_exps.weight"), "layer"});
      out.push_back({Blk(l, "ffn_up_exps.weight"), "layer"});
      out.push_back({Blk(l, "ffn_down_exps.weight"), "layer"});
      out.push_back({Blk(l, "ffn_gate_shexp.weight"), "layer"});
      out.push_back({Blk(l, "ffn_up_shexp.weight"), "layer"});
      out.push_back({Blk(l, "ffn_down_shexp.weight"), "layer"});
    }
  }
  return out;
}

// Kolibri-1.1 U3: read an integer/bool array KV into int64 values. Absent =>
// empty (the 1.0 path stays byte-identical).
std::vector<int64_t> OptIntArray(const GgufFile& g, const std::string& key) {
  std::vector<int64_t> out;
  const GgufValue* v = g.FindKv(key);
  if (v == nullptr) return out;
  VT_CHECK(v->TypeId() == kGgufArray, "kolibri1 gguf: " + key + " must be an array");
  for (const GgufValue& e : std::get<GgufArray>(v->v).elems)
    out.push_back(KvInt(e, key));
  return out;
}

HfConfig Kolibri1HfConfigFromGguf(const GgufFile& gguf) {
  VT_CHECK(IsKolibri1Gguf(gguf),
           "kolibri1 gguf: general.architecture must be '" +
               std::string(kKolibri1GgufArch) + "'");
  const bool is_11 = gguf.FindKv("kolibri1.attention.indexer.top_k") != nullptr;
  if (!is_11) RefuseKolibri11MarkerKvs(gguf);
  const std::string p = "kolibri1.";

  HfConfig c;
  c.model_type = "kolibri1";
  c.architectures = {"Kolibri1ForCausalLM"};
  c.hidden_size = ReqInt(gguf, p + "embedding_length");
  c.num_hidden_layers = ReqInt(gguf, p + "block_count");
  c.num_attention_heads = ReqInt(gguf, p + "attention.head_count");
  c.num_key_value_heads =
      ReqInt(gguf, p + "attention.head_count_kv");
  c.vocab_size = gguf.Get("token_embd.weight").shape[0];
  // The serving seam derives max_model_len from this (model_loader.cpp
  // ResolveMaxModelLen); leaving it 0 segfaults the engine's first
  // add_request (ISSUE-LOCAL-01M66NS2QCG5C0JN8Y88SQDPD3). Same key the flint
  // GGUF mapping reads (flint_gguf_weights.cpp).
  c.max_position_embeddings = OptInt(gguf, p + "context_length", 0);

  // --- architecture-specific numbers, under HF's OWN key names -------------
  // ParseKolibri1Params reads `raw`; the names are the checkpoint's
  // config.json spellings (read 2026-10-03), NOT names invented here.
  nlohmann::json raw = nlohmann::json::object();
  raw["model_type"] = c.model_type;
  raw["architectures"] = c.architectures;
  raw["head_dim"] = ReqInt(gguf, p + "attention.key_length");
  raw["sliding_window"] = ReqInt(gguf, p + "attention.sliding_window");
  raw["use_sliding_window"] = true;
  raw["rope_theta"] = ReqFloat(gguf, p + "rope.freq_base");
  raw["rms_norm_eps"] =
      ReqFloat(gguf, p + "attention.layer_norm_rms_epsilon");
  raw["num_experts"] = ReqInt(gguf, p + "expert_count");
  raw["num_experts_per_tok"] = ReqInt(gguf, p + "expert_used_count");
  raw["moe_intermediate_size"] =
      ReqInt(gguf, p + "expert_feed_forward_length");
  raw["shared_expert_intermediate_size"] =
      ReqInt(gguf, p + "expert_shared_feed_forward_length");
  // `expert_weights_norm` false is the no-renormalisation contract the parser
  // already requires (norm_topk_prob=false). The layer schedule comes off the
  // file's own sliding_window_pattern array; `true` is a sliding layer,
  // corroborated field-for-field against the safetensors config.json's
  // layer_types on the real checkpoint (2026-10-23).
  raw["norm_topk_prob"] = ReqInt(gguf, p + "expert_weights_norm") != 0;
  raw["hidden_act"] = "silu";
  raw["tie_word_embeddings"] = !HasTensor(gguf, "output.weight");
  // ROUTE A (commit 39dadc637): `expert_gating_func` (= 5 on the published
  // file, outside every upstream enum) is deliberately NOT read. The
  // kolibri1 routing is fixed by the model — sigmoid, raw unscaled top-k
  // weights, per kolibri1.py:126-142; mistral.rs's build_kolibri1 never
  // reads the key either. The token gate adjudicates the interpretation.

  const GgufValue* pat = gguf.FindKv(p + "attention.sliding_window_pattern");
  VT_CHECK(pat != nullptr && pat->TypeId() == kGgufArray,
           "kolibri1 gguf: missing attention.sliding_window_pattern — the "
           "hybrid RNoPE layer schedule cannot be derived");
  const GgufArray& arr = std::get<GgufArray>(pat->v);
  VT_CHECK(static_cast<int64_t>(arr.elems.size()) == c.num_hidden_layers,
           "kolibri1 gguf: sliding_window_pattern length must equal "
           "block_count");
  const std::vector<int64_t> indexer_types =
      is_11 ? OptIntArray(gguf, p + "attention.indexer.types")
            : std::vector<int64_t>{};
  nlohmann::json layer_types = nlohmann::json::array();
  nlohmann::json index_layers = nlohmann::json::array();
  for (int64_t i = 0; i < c.num_hidden_layers; ++i) {
    const bool indexed = i < static_cast<int64_t>(indexer_types.size()) &&
                         indexer_types[static_cast<size_t>(i)] != 0;
    if (indexed) {
      layer_types.push_back("indexed_attention");
      index_layers.push_back(i);
    } else {
      layer_types.push_back(KvInt(arr.elems[static_cast<size_t>(i)],
                                  "sliding_window_pattern") != 0
                                ? "sliding_attention"
                                : "full_attention");
    }
  }
  raw["layer_types"] = std::move(layer_types);

  if (is_11) {
    raw["index_layers"] = std::move(index_layers);
    raw["kv_source_layers"] = OptIntArray(gguf, p + "attention.kv_source_map");
    raw["indexer_top_k"] = ReqInt(gguf, p + "attention.indexer.top_k");
    raw["indexer_candidate_block_size"] =
        ReqInt(gguf, p + "attention.indexer.candidate_block_size");
    raw["indexer_candidate_top_k_blocks"] =
        ReqInt(gguf, p + "attention.indexer.candidate_top_k_blocks");
    raw["indexer_types"] = indexer_types;
    const int64_t dense = ReqInt(gguf, p + "leading_dense_block_count");
    raw["leading_dense_block_count"] = dense;
    nlohmann::json mlp_only = nlohmann::json::array();
    for (int64_t i = 0; i < dense; ++i) mlp_only.push_back(i);
    raw["mlp_only_layers"] = std::move(mlp_only);
    raw["mlp_only_intermediate_size"] = ReqInt(gguf, p + "feed_forward_length");
    raw["kv_cache_qat"] = true;
  }

  c.raw = std::move(raw);
  return c;
}

Kolibri1ExpertWeights Kolibri11ExpertQuantForTest(const GgufFile& gguf,
                                                  int64_t layer, int64_t expert,
                                                  int64_t inter, int64_t hidden) {
  // Same shapes/names as the loader's keep-quant path (LoadKolibri1FromGguf).
  const GgufTensorInfo& gate = gguf.Get(Blk(layer, "ffn_gate_exps.weight"));
  const GgufTensorInfo& up = gguf.Get(Blk(layer, "ffn_up_exps.weight"));
  const GgufTensorInfo& down = gguf.Get(Blk(layer, "ffn_down_exps.weight"));
  return OwnExpertQuant(gate, up, down, expert, inter, hidden);
}

Kolibri1Weights LoadKolibri1FromGguf(const GgufFile& gguf,
                                     const HfConfig& config) {
  VT_CHECK(IsKolibri1Gguf(gguf),
           "kolibri1 gguf: general.architecture must be '" +
               std::string(kKolibri1GgufArch) + "'");
  const Kolibri1Params p = ParseKolibri1Params(config);
  g_u3_keep_quant = p.indexer_top_k > 0;

  // STRUCTURAL accounting, one direction loud and one loud here: a tensor the
  // loaders ask for and the file lacks refuses at `GgufFile::Get` by name; a
  // tensor the file carries and nothing reads refuses below.
  const std::vector<Kolibri1Tensor> expected = EnumerateKolibri1GgufTensors(p);
  std::set<std::string> present;
  for (const GgufTensorInfo& info : gguf.Tensors()) present.insert(info.name);
  std::vector<std::string> unaccounted;
  for (const std::string& n : present) {
    bool found = false;
    for (const Kolibri1Tensor& t : expected) found = found || t.name == n;
    if (!found) unaccounted.push_back(n);
  }
  VT_CHECK(unaccounted.empty(),
           "kolibri1 gguf: unaccounted tensor(s), first: " +
               (unaccounted.empty() ? std::string("(none)")
                                    : unaccounted.front()));

  const int64_t h = p.hidden_size;
  const int64_t v = p.vocab_size;
  const int64_t kv = p.num_key_value_heads * p.head_dim;
  const int64_t q = p.num_attention_heads * p.head_dim;
  const int64_t inter = p.moe_intermediate_size;

  Kolibri1Weights w;
  w.params = p;

  if (g_u3_keep_quant) {
    // Mirrors the llama.cpp PR #32891 f32 graph: the quant gather decodes
    // each embedding row to f32 at use, no bf16 master copy.
    const GgufTensorInfo& et = gguf.Get("token_embd.weight");
    w.embed_tokens = vllm::OwnGgufQuantBlocks(
        et, v, h, 0, nullptr, false, false, false,
        GgufTensorRole::kEmbeddingTable);
  } else {
    w.embed_tokens = OwnBf16(gguf, "token_embd.weight", {v, h});
  }
  // Tie is read off the file (llama.cpp's writer omits output.weight exactly
  // when the head is tied); the parser refuses a tied head on this
  // architecture, so an omitting file fails there with its own message.
  if (HasTensor(gguf, "output.weight")) {
    w.lm_head = OwnBf16(gguf, "output.weight", {v, h});
    // KOLIBRI11-U3 FINALE: the stored-type Q6_K head + repacked copy for 1.1.
    // The oracle's head dot is mul_mat(Q6_K, f32 result_norm) — the engine
    // must run the same class, not a bf16 dequantized master (PROCESS
    // 2026-12-04: the dec26/step25 adjudication reproduced the oracle's
    // result_output exactly through mul_mat over the tapped result_norm).
    if (g_u3_keep_quant) {
      w.lm_head_q = OwnProjection(gguf, "output.weight", v, h);
    }
  }
  w.final_norm = OwnNormF32(gguf, "output_norm.weight", h);

  w.layers.resize(static_cast<size_t>(p.num_hidden_layers));
  for (int64_t l = 0; l < p.num_hidden_layers; ++l) {
    Kolibri1LayerWeights& lw = w.layers[static_cast<size_t>(l)];
    lw.is_sliding = p.IsSlidingLayer(l);
    lw.is_dense = p.IsDenseLayer(l);
    lw.shares_kv = p.KvSourceLayer(l) != l;
    lw.input_layernorm = OwnNormF32(gguf, Blk(l, "attn_norm.weight"), h);
    // The sandwich's four gammas under the converter's own names: attn_norm ->
    // input_layernorm, post_attention_norm -> post_attn_norm, ffn_norm ->
    // post_attention_layernorm (the residual-carrying norm before the MoE),
    // post_ffw_norm -> post_ffn_norm. Read off the file's own blk.0 tensor
    // table (2026-10-23), not from the issue's summary.
    lw.post_attn_norm =
        OwnNormF32(gguf, Blk(l, "post_attention_norm.weight"), h);
    lw.post_attention_layernorm = OwnNormF32(gguf, Blk(l, "ffn_norm.weight"), h);
    lw.post_ffn_norm = OwnNormF32(gguf, Blk(l, "post_ffw_norm.weight"), h);

    lw.attn.q_proj = OwnProjection(gguf, Blk(l, "attn_q.weight"), q, h);
    if (!lw.shares_kv) {
      lw.attn.k_proj = OwnProjection(gguf, Blk(l, "attn_k.weight"), kv, h);
      lw.attn.v_proj = OwnProjection(gguf, Blk(l, "attn_v.weight"), kv, h);
      lw.attn.k_norm = OwnNormF32(gguf, Blk(l, "attn_k_norm.weight"),
                                   p.head_dim);
    }
    lw.attn.o_proj =
        OwnProjection(gguf, Blk(l, "attn_output.weight"), h, q);
    lw.attn.q_norm = OwnNormF32(gguf, Blk(l, "attn_q_norm.weight"),
                                 p.head_dim);

    if (lw.is_dense) {
      // Kolibri-1.1 dense prefix: one FFN, no expert tower. The U3
      // keep-quant path stores the projections in their stored quant type
      // (OwnProjection), the same treatment the attention projections get;
      // DenseBlockF32 runs the f32 interior on them.
      const std::string dg = Blk(l, "ffn_gate.weight");
      const std::string du = Blk(l, "ffn_up.weight");
      const std::string dd = Blk(l, "ffn_down.weight");
      if (g_u3_keep_quant) {
        lw.dense_gate = OwnProjection(gguf, dg, gguf.Get(dg).shape[0],
                                      gguf.Get(dg).shape[1]);
        lw.dense_up = OwnProjection(gguf, du, gguf.Get(du).shape[0],
                                    gguf.Get(du).shape[1]);
        lw.dense_down = OwnProjection(gguf, dd, gguf.Get(dd).shape[0],
                                      gguf.Get(dd).shape[1]);
      } else {
        lw.dense_gate.bf16 = OwnBf16(gguf, dg, gguf.Get(dg).shape);
        lw.dense_up.bf16 = OwnBf16(gguf, du, gguf.Get(du).shape);
        lw.dense_down.bf16 = OwnBf16(gguf, dd, gguf.Get(dd).shape);
      }
    } else {
    // Router gate [num_experts, hidden]: the U3 keep-quant path reads the
    // stored F32 bytes verbatim (OwnVerbatim), because the oracle's router
    // dot is f32 (kolibri1.cpp:460-479) and MoeBlockF32 reproduces it.
    lw.moe.router_gate =
        g_u3_keep_quant
            ? OwnVerbatim(gguf, Blk(l, "ffn_gate_inp.weight"), vt::DType::kF32,
                          {p.num_experts, h})
            : OwnBf16(gguf, Blk(l, "ffn_gate_inp.weight"),
                      {p.num_experts, h});
    // e_score_correction_bias stays F32 — the same widening the safetensors
    // loader does (kolibri1_weights.cpp), already at its resident dtype here.
    {
      const GgufTensorInfo& t = gguf.Get(Blk(l, "exp_probs_b.bias"));
      VT_CHECK(t.ggml_type == 0 && t.shape.size() == 1 &&
                   t.shape[0] == p.num_experts,
               "kolibri1 gguf: exp_probs_b.bias is not F32 [num_experts]");
      lw.moe.e_score_correction_bias =
          MakeOwned(vt::DType::kF32, {p.num_experts});
      std::memcpy(lw.moe.e_score_correction_bias.bytes.data(), t.data,
                  static_cast<size_t>(p.num_experts) * sizeof(float));
    }

    // Dequantize each stacked tower ONCE for the layer, then cut the 384
    // experts out of the resident decode (see OwnBf16RowSlice). The U3
    // keep-quant path skips the eager dequant entirely: every expert stays
    // a stored-quant slice (OwnExpertQuant) that routes to MatmulBTQuant.
    const GgufTensorInfo& gate = gguf.Get(Blk(l, "ffn_gate_exps.weight"));
    const GgufTensorInfo& up = gguf.Get(Blk(l, "ffn_up_exps.weight"));
    const GgufTensorInfo& down = gguf.Get(Blk(l, "ffn_down_exps.weight"));
    lw.moe.experts.resize(static_cast<size_t>(p.num_experts));
    if (g_u3_keep_quant) {
      for (int64_t e = 0; e < p.num_experts; ++e) {
        lw.moe.experts[static_cast<size_t>(e)] =
            OwnExpertQuant(gate, up, down, e, inter, h);
      }
    } else {
    std::vector<uint16_t> gate_dq = DequantGgufRowToBf16(
        gate.ggml_type, gate.data,
        gate.shape[0] * gate.shape[1] * gate.shape[2], 1.0F);
    std::vector<uint16_t> up_dq = DequantGgufRowToBf16(
        up.ggml_type, up.data, up.shape[0] * up.shape[1] * up.shape[2], 1.0F);
    std::vector<uint16_t> down_dq = DequantGgufRowToBf16(
        down.ggml_type, down.data,
        down.shape[0] * down.shape[1] * down.shape[2], 1.0F);
    for (int64_t e = 0; e < p.num_experts; ++e) {
      lw.moe.experts[static_cast<size_t>(e)] =
          OwnExpert(gate_dq, up_dq, down_dq, gate, up, down, e, inter, h);
    }
    }
    // The shared expert gets the same keep-quant treatment as the routed
    // ones (OwnProjection is the keep-quant-aware loader).
    lw.moe.shared_experts.gate_proj =
        OwnProjection(gguf, Blk(l, "ffn_gate_shexp.weight"), inter, h);
    lw.moe.shared_experts.up_proj =
        OwnProjection(gguf, Blk(l, "ffn_up_shexp.weight"), inter, h);
    lw.moe.shared_experts.down_proj =
        OwnProjection(gguf, Blk(l, "ffn_down_shexp.weight"), h, inter);
    }
  }
  return w;
}

}  // namespace vllm
