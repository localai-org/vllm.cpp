// Kolibri-1 — CPU forward pass (MODEL-TEXT-kolibri-1 W2).
//
// Implements the hybrid forward the oracle pins in
// `aleph_alpha_inference/kolibri1.py` (pinned 049a6a7bd240):
//   - Sandwich (post-norm) decoder layer (kolibri1.py:236-253):
//     input_layernorm -> attention -> post_attn_norm -> residual add via
//     post_attention_layernorm -> MoE -> post_ffn_norm -> residual. The
//     residual stream accumulates the POST-NORMED attention output and the
//     post-ffn output, exactly as vLLM's residual-carrying RMSNorm contract
//     rounds it.
//   - Attention (kolibri1.py:39-123): GQA 48/4, per-head qk-norm BEFORE RoPE
//     (:107-118), scale head_dim**-0.5 (:100), full rotary on the SLIDING
//     layers (:91-95) and NO positional encoding at all on the full-attention
//     layers — RNoPE, :81-83. Sliding window 513 per-layer (:85-106).
//   - MoE (kolibri1.py:126-207): fp32 router logits, top-6 selected on
//     `logits + e_score_correction_bias`, weights = SIGMOID of the UNBIASED
//     logits, norm_topk_prob=false means NO renormalisation, plus one UNGATED
//     shared expert always added (:146-188).
//   - Untied lm_head; final norm carries the residual.
//
// CPU path only (the row's scope): the queue must be the CPU device; a GPU
// queue is refused by name — the GPU arm is a separate owed row.
//
// FP8 DISPOSITION (spec risk R1, owed record): the W1 loader stores fp8-block
// bytes RAW beside the f32 `weight_scale_inv` grid. This forward DEQUANTS EACH
// BLOCK WEIGHT TO BF16 on first use (scratch dequant, per call) and runs plain
// bf16 GEMMs — dequant-at-load semantics, the minimum-complete arm. A CPU
// fp8-block GEMM arm would avoid the 2x transient and is recorded as owed.
// Dequant is the standard w = fp8(w) * scale_inv[n/block_n, k/block_k] grid.

#include "vllm/model_executor/models/kolibri1_forward.h"
#include "vllm/model_executor/models/kolibri1_sparse.h"  // U3 sparse helpers

#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <memory>
#include <string>
#include <vector>

#include "vllm/model_executor/models/dense_attn_block.h"  // StepInputs, KvSlice
#include "vllm/model_executor/models/dense_device_glue.h"  // Dev, DBuf, ResidentWeight
#include "vllm/model_executor/models/kolibri1_fp8_dequant.h"
#include "vllm/model_executor/models/kolibri1_dequant_cache.h"
#include "vllm/model_executor/models/kolibri1_bfdot_gemv.h"
#include "vllm/model_executor/models/kolibri1_shared.h"  // the routing + step inputs, shared with the TT row
#include "vllm/model_executor/models/kv_cache_route.h"     // WriteKvCache
#include "vllm/model_executor/models/host_parallel.h"  // the ONE pool (#1664)
#include "vt/ops.h"
#include "vt/quant.h"

// SCRATCH DEBUG (layer-1 moe localization): the CPU arm's last router logits,
// read by the TT arm's RouteDump for the direct per-expert diff.
std::vector<float> g_kolibri1_dbg_route_logits;
int64_t g_kolibri1_dbg_route_layer = -1;
std::vector<uint16_t> g_kolibri1_dbg_dhn;
int64_t g_kolibri1_dbg_dhn_layer = -1;

namespace vllm {

// Kolibri-1.1 shared-KV resolution. A consumer layer (kv_source_layers[l] != l)
// carries no k/v projection and must READ the source layer's cache entry: the
// oracle's build_attn_sparse reads the donor's K/V cells, and the engine's
// legacy per-layer buffer layout otherwise hands the consumer its own
// never-written buffer — the exactly-zero attn_out defect (V read 0, mask
// healthy) captured red-first in test_kolibri11_kv_source.cpp. With the
// by-name channel the source's LAYER NAME resolves the entry; without it the
// positional index is the source layer itself. 1.0 (empty map) is the
// identity: every layer reads its own entry, byte-identical.
int64_t Kolibri1KvEntryForLayer(const MultiKvCacheIndex* multi_kv,
                                int64_t attn_kv_size,
                                const std::vector<int64_t>& kv_source_layers,
                                int64_t l) {
  int64_t entry = l;
  if (l >= 0 && l < static_cast<int64_t>(kv_source_layers.size()))
    entry = kv_source_layers[static_cast<size_t>(l)];
  if (entry < 0) entry = l;
  VT_CHECK(entry >= 0 && entry < attn_kv_size,
           "kolibri1: KV cache missing for layer " + std::to_string(l) +
               " (source layer " + std::to_string(entry) + ")");
  if (multi_kv != nullptr) {
    const std::string name =
        "model.layers." + std::to_string(entry) + ".self_attn";
    const int64_t idx = multi_kv->Find(name);
    VT_CHECK(idx >= 0 && idx < attn_kv_size,
             "kolibri1: KV cache not found for layer " + name);
    return idx;
  }
  return entry;
}

bool Kolibri1GgmlFlashOrderArm() {
  const char* e = std::getenv("VT_KOLIBRI11_U3_FLASH_ORDER");
  return e == nullptr || e[0] == '\0' || std::strcmp(e, "0") != 0;
}

using dense_attn::DBuf;
using dense_attn::Dev;
using dense_attn::MakeTensor;
using dense_attn::Reshape;
using dense_attn::ResidentWeight;
using vt::DType;
using vt::Tensor;

// SCRATCH DEBUG (root-cause the host-free decode corruption): per-stage
// activation checksums mirroring the TT arm's dump (same tags, same env), so
// the TT stage outputs diff against the CPU reference stage by stage.
// At vllm scope (not in the anonymous namespaces below) so the F32-buffer
// regression test can call it (ISSUE-LOCAL-01M8K5E8SE3M2BT5AR70D290Q5).
bool StageDumpOn() {
  static const bool on = std::getenv("VT_KOLIBRI1_TT_STAGE_DUMP") != nullptr;
  return on;
}

// The download buffer is sized from the DTYPE, not a hard-coded 2 bytes per
// element, and the decode branches on `t.dtype`. The earlier n*2 allocation
// let DBuf::Download write n*4 F32 bytes into it (heap overflow, observed as
// a double-free abort) and decoded the checksum as bf16 pairs, so every F32
// stage checksum was garbage (ISSUE-LOCAL-01M8K5E8SE3M2BT5AR70D290Q5).
void StageDump(const char* tag, int64_t layer, DBuf& buf, Dev d) {
  if (!StageDumpOn()) return;
  const Tensor& t = buf.t();
  const int64_t n = t.shape[0] * t.shape[1];
  const size_t esz = vt::SizeOf(t.dtype);
  std::vector<uint8_t> tmp(static_cast<size_t>(n) * esz);
  buf.Download(d, tmp.data());
  auto val_bf16 = [](uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  double sum = 0, sq = 0;
  float mx = 0;
  float first[4] = {0, 0, 0, 0};
  uint32_t hash = 2166136261u;
  if (t.dtype == DType::kBF16) {
    const auto* bf = reinterpret_cast<const uint16_t*>(tmp.data());
    for (int64_t i = 0; i < n; ++i) {
      const float v = val_bf16(bf[i]);
      sum += v;
      sq += static_cast<double>(v) * v;
      if (std::fabs(v) > mx) mx = std::fabs(v);
      hash = (hash ^ bf[i]) * 16777619u;
    }
    for (int i = 0; i < 4; ++i) first[i] = val_bf16(bf[i]);
  } else {
    const auto* fp = reinterpret_cast<const float*>(tmp.data());
    uint32_t bits;
    for (int64_t i = 0; i < n; ++i) {
      const float v = fp[i];
      sum += v;
      sq += static_cast<double>(v) * v;
      if (std::fabs(v) > mx) mx = std::fabs(v);
      std::memcpy(&bits, &v, 4);
      hash = (hash ^ (bits & 0xffffu)) * 16777619u;
    }
    for (int i = 0; i < 4; ++i) first[i] = fp[i];
  }
  std::fprintf(stderr,
               "[STAGE][CPU] L%lld %s sum=%.6f sq=%.6e hash=%08x max=%.6f "
               "first=[%.6f %.6f %.6f %.6f]\n",
               static_cast<long long>(layer), tag, sum, sq, hash, mx, first[0],
               first[1], first[2], first[3]);
}

namespace {

constexpr const char* kGpuRefusal =
    "Kolibri1ForCausalLM: the Kolibri-1 forward is implemented on the CPU "
    "path only in this row. Row MODEL-TEXT-kolibri-1, spec "
    ".agents/specs/kolibri-1-cpu.md — the GPU (CUDA/Tenstorrent) arm is a "
    "separate owed row.";

int64_t CDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// ── Stage profiler (VT_KOLIBRI1_PROFILE=1; off by default, zero cost) ───────
// Wall-clock attribution for the CPU-profile evidence note. Accumulators are
// touched only from the serial caller thread, so plain statics suffice.
namespace prof {

std::map<std::string, double>& Acc() {
  static std::map<std::string, double> m;
  return m;
}
double Now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
// ── THE SPEC-VERIFY CLASS PIN (ISSUE-LOCAL-01M5H6AE8666C5SPQ3GGCMTB1M) ──────
// Greedy spec decode is EXACTNESS-PRESERVING only when the verify forward
// computes every draft position in the SAME compute class plain greedy decode
// uses at that position. Decode is t == 1, where the bf16-dot arms below
// engage; a verify step forwards its 1+k query rows in ONE t > 1 call, and a
// t-gated arm verified every position in the f32-widen class instead — the
// verify then accepted drafts plain greedy would have rejected and the spec-ON
// chain diverged from the spec-OFF chain. The runner declares a uniform
// verify step (`uniform_query_len == 1 + k`) and the registry passes it down
// here; for the duration of that ONE forward the class gates below treat
// every row the way the t == 1 decode call is treated. Prefill and plain
// decode keep their recorded numerics byte-for-byte: this flag moves NO
// recorded chain, it only removes the decode-vs-verify class split.
namespace {

// See the comment above.
thread_local bool g_verify_rows = false;

}  // namespace

bool VerifyRowsActive() { return g_verify_rows; }

// RAII guard for the verify-step scope. The forward is synchronous host code
// on the engine's queue, so the guard brackets exactly one call.
class VerifyRowsScope {
 public:
  explicit VerifyRowsScope(bool on) : prev_(g_verify_rows) {
    g_verify_rows = on;
  }
  ~VerifyRowsScope() { g_verify_rows = prev_; }
  VerifyRowsScope(const VerifyRowsScope&) = delete;
  VerifyRowsScope& operator=(const VerifyRowsScope&) = delete;

 private:
  bool prev_;
};

bool On() {
  static const bool on = std::getenv("VT_KOLIBRI1_PROFILE") != nullptr;
  return on;
}
struct Scope {
  const char* k;
  double t0;
  explicit Scope(const char* key) : k(key), t0(Now()) {}
  ~Scope() {
    if (On()) Acc()[k] += Now() - t0;
  }
};
void Report(int64_t calls) {
  std::fprintf(stderr, "[kolibri1-profile] after %lld forwards:\n",
               static_cast<long long>(calls));
  for (const auto& [k, v] : Acc())
    std::fprintf(stderr, "[kolibri1-profile]   %-20s %10.2f s\n", k.c_str(), v);
  const auto& c = kolibri1_dequant_cache::Counters();
  const auto& cache = kolibri1_dequant_cache::ProcessCache();
  std::fprintf(stderr,
               "[kolibri1-profile]   dequant_cache hits=%llu misses=%llu "
               "evictions=%llu decode_calls=%llu alloc_failures=%llu "
               "budget_mib=%llu budget_source_mib=%llu budget_start_mib=%llu "
               "budget_plan_mib=%llu enabled=%d\n",
               static_cast<unsigned long long>(c.hits),
               static_cast<unsigned long long>(c.misses),
               static_cast<unsigned long long>(c.evictions),
               static_cast<unsigned long long>(c.decode_calls),
               static_cast<unsigned long long>(c.alloc_failures),
               static_cast<unsigned long long>(cache.budget_bytes() >> 20),
               static_cast<unsigned long long>(cache.budget_source_bytes() >>
                                              20),
               static_cast<unsigned long long>(cache.budget_start_bytes() >>
                                              20),
               static_cast<unsigned long long>(cache.budget_plan_bytes() >> 20),
               cache.enabled() ? 1 : 0);
}

}  // namespace prof

// ── SCRATCH GEMV-site profiler (VT_GEMV_PROF; row/kolibri-gemv-overhead) ────
// Not for landing. Per-GEMV-site attribution: calls, elements, total wall in
// MatmulBT, and (from the pool counters in cpu_threadpool.cpp) the busy compute
// inside the kick vs the dispatch+sync remainder.
namespace gemvprof {

struct Rec {
  uint64_t calls = 0, elems = 0, wall_ns = 0, pool_ns = 0, busy_ns = 0, kicks = 0;
};
std::map<std::string, Rec>& Map() {
  static std::map<std::string, Rec> m;
  return m;
}
bool On() { static const bool on = std::getenv("VT_GEMV_PROF") != nullptr; return on; }
uint64_t NowNs() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count());
}
struct Call {  // wraps ONE MatmulBT; destructs right after it returns
  const char* site;
  uint64_t elems, t0;
  vt::cpu::GemvProfSnap s0;
  Call(const char* s, uint64_t e)
      : site(s), elems(e), t0(NowNs()), s0(vt::cpu::GemvProfTake()) {}
  ~Call() {
    if (!On()) return;
    auto s1 = vt::cpu::GemvProfTake();
    Rec& r = Map()[site];
    r.calls++;
    r.elems += elems;
    r.wall_ns += NowNs() - t0;
    r.pool_ns += s1.pool_ns - s0.pool_ns;
    r.busy_ns += s1.busy_ns - s0.busy_ns;
    r.kicks += s1.kicks - s0.kicks;
  }
};
void Reset() { Map().clear(); vt::cpu::GemvProfReset(); }
void Report() {
  std::fprintf(stderr,
               "[gemvprof] %-12s %8s %14s %10s %10s %10s %8s\n", "site",
               "calls", "Melem", "wall-ms", "busy-ms", "disp-ms", "kicks");
  uint64_t c = 0, e = 0, w = 0, b = 0, k = 0;
  for (const auto& [s, r] : Map()) {
    uint64_t disp = r.pool_ns > r.busy_ns ? r.pool_ns - r.busy_ns : 0;
    std::fprintf(stderr,
                 "[gemvprof] %-12s %8llu %14.2f %10.2f %10.2f %10.2f %8llu\n",
                 s.c_str(), (unsigned long long)r.calls, r.elems / 1e6,
                 r.wall_ns / 1e6, r.busy_ns / 1e6, disp / 1e6,
                 (unsigned long long)r.kicks);
    c += r.calls; e += r.elems; w += r.wall_ns; b += r.busy_ns;
    k += r.kicks;
    uint64_t d = r.pool_ns > r.busy_ns ? r.pool_ns - r.busy_ns : 0;
    (void)d;
  }
  uint64_t disp = w > b ? w - b : 0;
  std::fprintf(stderr,
               "[gemvprof] %-12s %8llu %14.2f %10.2f %10.2f %10.2f %8llu\n",
               "TOTAL", (unsigned long long)c, e / 1e6, w / 1e6, b / 1e6,
               disp / 1e6, (unsigned long long)k);
  std::fprintf(stderr,
               "[gemvprof] Gelem/s: wall=%.2f busy=%.2f\n",
               e / (double)w, b ? e / (double)b : 0.0);
}
void ExitReport() { std::fprintf(stderr, "[gemvprof] ---- atexit ----\n"); Report(); }
bool RegisterExit() {
  if (On()) std::atexit(ExitReport);
  return On();
}

}  // namespace gemvprof

// ── FP8 block dequant (R1 disposition: dequant-to-bf16 scratch) ─────────────
// w[n, k] = fp8_e4m3(packed[n, k]) * scale_inv[n / block_n, k / block_k].
// Dequant happens in f32 per element and rounds ONCE to bf16 on store — the
// same single-rounding the loader's converting-copy semantics use.
DBuf DequantFp8Block(Dev d, const Fp8BlockWeight& w) {
  VT_CHECK(w.n > 0 && w.k > 0 && w.block_n > 0 && w.block_k > 0,
           "kolibri1 forward: degenerate fp8 block weight");
  const int64_t scale_cols = CDiv(w.k, w.block_k);
  const int64_t scale_rows = CDiv(w.n, w.block_n);
  VT_CHECK(static_cast<int64_t>(w.scale.bytes.size()) ==
               scale_rows * scale_cols * 4,
           "kolibri1 forward: fp8 scale grid is not f32 [cdiv(n,bn), "
           "cdiv(k,bk)]");
  VT_CHECK(static_cast<int64_t>(w.packed.bytes.size()) == w.n * w.k,
           "kolibri1 forward: fp8 packed bytes are not [n, k]");
  DBuf out(d, DType::kBF16, {w.n, w.k});
  prof::Scope prof("dequant_fp8_block");
  const auto* src = w.packed.bytes.data();
  const auto* sc = reinterpret_cast<const float*>(w.scale.bytes.data());
  auto* dst = reinterpret_cast<uint16_t*>(out.ptr());
  // THREADED over output rows through the ONE pool (host_parallel.h): the
  // loop is elementwise and partitions OUTPUT elements only, so the result is
  // bit-identical to the serial loop BY CONSTRUCTION (the pool determinism
  // contract). The row is the unit of work, never a K-chunk, so no
  // accumulation order moves. This dequant is the profiled #1 stage: the
  // fp8-block arm re-dequants every used weight PER CALL (~1.4 G elements per
  // decode step), all serial before this.
  host_parallel::ForOutputRows(
      w.n, w.k, [&](int64_t n0, int64_t n1) {
        // The NEON decode (aarch64) / scalar fallback body lives in
        // kolibri1_fp8_dequant.h, bit-identical to this file's previous
        // scalar loop elementwise (the bitwise doctest pins all 256 e4m3
        // bytes x the scale grid).
        kolibri1_fp8::DequantRowsBf16(src, sc, scale_cols, n0, n1, w.k,
                                      w.block_n, w.block_k, dst);
      });
  return out;
}

// KOLIBRI11-U3 repack dispatch (QUANT-GGUF-CIQ-GEMM shared seam): eligible
// Q4_K/Q6_K projections the loader repacked under the oracle's own predicate
// (vt::cpu::QuantRepackEligible, VT_CPU_QUANT_REPACK_KQ=1;
// kolibri1_gguf_weights.cpp) run ALL row counts through the seam's
// vt::cpu::QuantRepackMatmul — rows <= 3 the dotprod gemv, rows > 3 the i8mm
// 4-row gemm with leftover rows on the gemv, exactly the pinned oracle's
// forward_mul_mat dispatch. This replaces the model-local gemv twin
// (superseded by the seam commit; the twin transcription was deleted).
// Bit-proof: tests/vt/test_quant_repack_q4k_gemv.cpp (0 mismatches vs the
// oracle taps, routed through the shared seam) and the seam's own
// tests/vt/test_quant_repack_kq_repack.cpp (393/393).

// One linear projection out[T, N] = x[T, K] @ W[N, K]^T (MatmulBT; the loader
// stores every projection in the raw [N, K] on-disk orientation). The bf16
// arm (the router gate) and the fp8-block arm (everything else) resolve here.
DBuf LinearBTRaw(Dev d, const Tensor& x, const OwnedTensor& wt_raw, int64_t t,
                 DType out_dtype = DType::kBF16,
                 const char* gsite = "other_bf16") {
  prof::Scope prof("linear_gemm");
  Tensor wt = ResidentWeight(d, wt_raw);
  DBuf out(d, out_dtype, {t, wt.shape[0]});
  gemvprof::Call gc(gsite, static_cast<uint64_t>(t) * wt.shape[0] * wt.shape[1]);
  // BFDOT f32-out arm (same knob as the fp8-block arm below): covers the
  // ROUTER GATE, the one bf16-native LinearBTRaw projection the t==1 LinearBT
  // hook cannot reach. Rounding-policy change, identical to the arm's
  // documented envelope; measured, not hidden. EVERY t (not decode-only): the
  // spec-verify step forwards its 1+k rows in one call, and a class that
  // depends on the batch shape breaks greedy spec decode's exactness
  // preservation (ISSUE-LOCAL-01M5H6AE8666C5SPQ3GGCMTB1M) — `GemvF32OutRows`
  // keeps every row on the identical per-row instruction sequence.
  if ((t == 1 || prof::VerifyRowsActive()) && out_dtype == DType::kF32 &&
   wt.dtype == DType::kBF16 && kolibri1_bfdot_gemv::Bf16DotActive() &&
   x.stride[0] == wt.shape[1]) {
 kolibri1_bfdot_gemv::GemvF32OutRows(
     static_cast<const uint16_t*>(wt.data),
     static_cast<const uint16_t*>(x.data),
     static_cast<float*>(out.ptr()), t, wt.shape[0], wt.shape[1]);
 return out;
  }
  vt::MatmulBT(d.q, out.t(), x, wt);
  return out;
}

// One MatmulBT weight, resolved the way LinearBT resolves it (bf16 arm
// resident; fp8 block arm through the dequant cache lease or the threaded
// decode — the same ownership comment as LinearBT's applies: the lease/buffer
// must outlive every GEMV that reads wt).
struct ResolvedBT {
  Tensor wt;
  DBuf wt_buf;
  kolibri1_dequant_cache::Lease dequant_lease;
  // KOLIBRI11-U3: the oracle-class repacked k-quant copy (QUANT-GGUF-CIQ-GEMM
  // shared seam; kolibri1_gguf_weights.cpp OwnProjection, repacked by
  // vt::cpu::QuantRepackWeight). Non-empty routes EVERY row count through
  // vt::cpu::QuantRepackMatmul with `rep.repacked` set (the flag is what
  // MatmulBTQuant keys on); expert tower slices carry the copy too (the
  // mul_mat_id arm, OwnExpertQuant — the oracle's grouped call is per-row
  // gemv on this pin, so per-slot M=1 calls reproduce it bit-for-bit).
  Tensor rep;
  bool has_rep = false;
};

ResolvedBT ResolveBTWithCache(Dev d, const Kolibri1Projection& w,
                               kolibri1_dequant_cache::Cache& cache) {
  ResolvedBT r;
  r.has_rep = !w.rep.Empty();
  if (w.IsBf16()) {
    // THE PLAIN BF16 ARM: the weight is already bf16 on disk, so there is
    // nothing to dequant and the dequant cache does NOT engage — no entry,
    // no lease, no decoded bytes. The resident bytes ride the SAME compute
    // class as the fp8 arm's decoded bytes (the bf16-dot class, see
    // LinearBT).
    r.wt = ResidentWeight(d, w.bf16);
    if (r.has_rep) {
      r.rep = ResidentWeight(d, w.rep);
      r.rep.repacked = true;
    }
    return r;
  }
  if (cache.enabled()) {
    prof::Scope prof("dequant_fp8_block");  // cache lookups + cold decodes
    r.dequant_lease = cache.GetOrDequant(w.fp8_block);
  }
  if (r.dequant_lease) {
    r.wt = dense_attn::MakeTensor(const_cast<uint16_t*>(r.dequant_lease.data()),
                                  DType::kBF16, d.q.device,
                                  {w.fp8_block.n, w.fp8_block.k});
    return r;
  }
  // THE FALLBACK: the cache is disabled, or it could not hold its bytes (an
  // allocation failure: it degraded itself and handed back an EMPTY lease).
  // The UNCACHED path below runs instead: the same decode, the same bytes,
  // without the residency. A cache that cannot get memory must not take the
  // forward down with it.
  r.wt_buf = DequantFp8Block(d, w.fp8_block);
  r.wt = r.wt_buf.t();
  return r;
}

// The production resolve: the process-wide dequant cache.
ResolvedBT ResolveBT(Dev d, const Kolibri1Projection& w) {
  return ResolveBTWithCache(d, w, kolibri1_dequant_cache::ProcessCache());
}

// ── The compute-class recorder ──────────────────────────────────────────────
//
// The ONE RULE lives in `SelectKolibri1ComputeClass` below, with the other
// public entry points of this file. It is a pure function of the site's
// facts, so the gate can assert the SELECTION directly: on a host where the
// two classes produce the same bits, no number can see a class change at all.
namespace {

// The recorder. OFF by default: the decode path pays one branch per linear
// call. The forward is single-threaded at this level (the pool is used INSIDE
// the kernels), so the map needs no lock.
bool g_record_classes = false;
std::map<std::string, Kolibri1ClassRecord> g_class_records;

// The recording is ON when the caller asked for it. The PRODUCTION switch is
// the row's own profile instrument (`VT_KOLIBRI1_PROFILE=1`): the forward
// turns the recording on once per forward when it is on, and the profile
// report prints the class table. So the recorder is a PRODUCTION instrument
// and not a driver that only the test turns on.
bool RecordClasses() { return g_record_classes; }

}  // namespace

// ONE compute class, shared by the fp8 arm and the plain bf16 arm.
//
// The class is a property of the WEIGHT'S BYTES and of the HARDWARE: the fp8
// arm's DECODED bytes and the bf16 arm's on-disk bytes are the same kind of
// bytes (bf16), and the row requires the same class to multiply them (spec
// .agents/specs/kolibri1-bf16-arm.md). So the rule is ONE rule, and both
// arms read it:
//
//   bf16-dot class  <=>  the weight is bf16-resident
//                   &&  the decode shape is t == 1
//                   &&  the output is bf16
//                   &&  DetectArmBf16() proved FEAT_BF16 (Bf16DotActive)
//                   &&  the dequant cache is enabled
//
// and the f32-widen vt::MatmulBT is the fallback tier (x86, a non-bf16
// aarch64 host, or the VT_CPU_KOLIBRI_BF16_DOT=0 escape hatch). The arm
// feeds the bf16 bytes STRAIGHT into vbfdotq_f32 (bf16 in, f32 accumulate),
// the class the primary oracle uses (BFMMLA).
//
// THE LAST CONJUNCT is the fp8 arm's recorded residency precondition: the
// bf16-dot GEMV is the arm that multiplies the WARM bf16 bytes, and the
// dequant cache is what makes the fp8 arm's bytes warm (its budget is
// derived from the host's memory report, so the row's numerics are already
// host-dependent — docs/ENVIRONMENT.md). The PLAIN BF16 ARM HAS NO CACHE OF
// ITS OWN: there is nothing to decode, so the cache never holds or serves a
// single one of its bytes (the resolve returns the resident tensor and no
// lease). The conjunct is the ROW's rule, read by both arms, so the two
// arms can never diverge on the same site: the same bytes always ride the
// same class.
DBuf LinearBT(Dev d, const Tensor& x, const Kolibri1Projection& w,              int64_t t, DType out_dtype = DType::kBF16,
              const char* gsite = "other") {
  // The dequant cache (ISSUE-LOCAL-01M4BEH8ZH59TF9E0A7YRNTJJ2 re-land, with
  // the 2026-10-08 review repair ISSUE-LOCAL-01M4CVDDHAFD7R1QCK9F493SWZ).
  // The cache is the fp8 decode path when enabled; the decoded block comes
  // back as a LEASE that co-owns the bytes, so the lease is held across the
  // GEMM below and released only after MatmulBT returns — the raw pointer
  // the cache returned before was unprotected the moment GetOrDequant
  // returned (a concurrent caller could evict and reuse the bytes mid-GEMM,
  // maint-bot P1b on PR #3414). The entries OWN their bytes (independent
  // allocations, never pool blocks — that ownership defect was v1's
  // corruption). The cache is ON by DEFAULT (2026-10-20) with a budget
  // derived from the host's available memory; `VT_KOLIBRI1_DEQUANT_CACHE_MB=0`
  // disables it and keeps the original threaded pool decode, byte-for-byte.
  // The PLAIN BF16 ARM never reaches the cache: there is nothing to decode.
  prof::Scope prof("linear_gemm");
  ResolvedBT r = ResolveBT(d, w);
  // The site's facts, and the class the ONE rule selects from them. The
  // resolved weight is bf16 in BOTH arms (the fp8 arm's decoded bytes, the
  // bf16 arm's on-disk bytes), so the rule reads the bytes and not the arm.
  const Kolibri1ClassFacts facts{
      /*weight_is_bf16=*/r.wt.dtype == DType::kBF16,
      t,
      out_dtype,
      kolibri1_bfdot_gemv::Bf16DotActive(),
      kolibri1_dequant_cache::ProcessCache().enabled(),
      /*verify_rows=*/prof::VerifyRowsActive()};
  const Kolibri1ComputeClass compute_class = SelectKolibri1ComputeClass(facts);
  if (RecordClasses()) {
    Kolibri1ClassRecord& record = g_class_records[gsite];
    if (record.calls == 0) record.facts = facts;
    record.calls++;
    if (compute_class == Kolibri1ComputeClass::kBf16Dot)
      record.bf16_dot_calls++;
  }
  // BFDOT bf16 GEMV arm, DEFAULT on a FEAT_BF16 host (Bf16DotActive:
  // feature-gated; VT_CPU_KOLIBRI_BF16_DOT=0 forces the f32 tier; the
  // legacy VT_CPU_KOLIBRI_BFDOT_GEMV=1 opt-in keeps refusing by name).
  // The resolved tensor is ALREADY bf16 [n, k] row-major in BOTH arms (the
  // dequant cache decode rounds to bf16 on store, and the bf16 arm's bytes
  // are bf16 on disk), so the arm feeds those bytes straight into
  // vbfdotq_f32 (bf16 in, f32 accumulate) through `GemvRows`. This is a
  // rounding-policy change versus the f32 widen+fma MatmulBT below — the
  // chain WILL move under the knob; measured, not hidden. The class and the
  // row-count tier both come from THE ONE RULE above (the selector reads
  // `verify_rows` beside `t`): THE ROW-COUNT TIER IS THE EXACTNESS CONTRACT
  // (ISSUE-LOCAL-01M5H6AE8666C5SPQ3GGCMTB1M) — the ngram spec-verify step
  // forwards its 1+k query rows in ONE t>1 call, and a t==1-only arm
  // verified every draft position in the f32-widen class while plain greedy
  // decode sampled the same position in the bf16-dot class — so the verify
  // accepted drafts plain greedy would have rejected and greedy spec decode
  // stopped being exactness-preserving. `GemvRows` keeps every row on the
  // IDENTICAL per-row instruction sequence the t==1 call runs, so row i of
  // a t-row call is bit-identical to the t==1 call on row i. Covers every
  // projection that resolves here in BOTH arms: attention q/k/v/o and the
  // routed-expert gate/up/down. The router gate (the bf16-native
  // LinearBTRaw projection) and the lm_head keep their own f32-out arms
  // below — they were never fp8 warm-cache tensors.
  if (compute_class == Kolibri1ComputeClass::kBf16Dot &&
      // GemvRows reads a contiguous [t, k] activation row block; a
      // row-strided activation keeps the f32-widen MatmulBT below.
      x.stride[0] == r.wt.shape[1]) {
    // The arm's own scope, named apart from the function-scope
    // profiler above: a same-named local here HIDES that local, which is
    // MSVC C4456 and a build failure under the windows-msvc /WX lane.
    // Same key, same scope boundaries, same accumulated time.
    prof::Scope bfdot_prof("linear_gemm");
    DBuf out(d, out_dtype, {t, r.wt.shape[0]});
    kolibri1_bfdot_gemv::GemvRows(
        static_cast<const uint16_t*>(r.wt.data),
        static_cast<const uint16_t*>(x.data),
        static_cast<uint16_t*>(out.ptr()), t, r.wt.shape[0], r.wt.shape[1]);
    return out;
  }
  DBuf out(d, out_dtype, {t, r.wt.shape[0]});
  gemvprof::Call gc(gsite, static_cast<uint64_t>(t) * r.wt.shape[0] *
                               r.wt.shape[1]);
  if (r.has_rep) {
    vt::cpu::QuantRepackMatmul(out.t(), x, r.rep);
    return out;
  }
  vt::MatmulBT(d.q, out.t(), x, r.wt);
  return out;
}

// SwiGLU expert MLP: silu(x @ gate^T) * (x @ up^T), then down. The shared
bool BatchGemvOn();  // defined with the attention block; the A/B knob

// expert uses this (the routed experts ride the batched path in MoeBlock).
// With the batching knob on, gate+up share ONE dispatch (stage (b) sweep);
// same rows, same kernel — bit-identical.
DBuf ExpertMlp(Dev d, const Kolibri1ExpertWeights& e, const Tensor& x,
               int64_t t, int64_t inter, const char* gsite = "expert") {
  std::string sg = std::string(gsite) + "_gate", su = std::string(gsite) + "_up",
              sd = std::string(gsite) + "_down";
  if (BatchGemvOn()) {
    std::vector<ResolvedBT> wg, wu;
    wg.push_back(ResolveBT(d, e.gate_proj));
    wu.push_back(ResolveBT(d, e.up_proj));
    DBuf g(d, DType::kBF16, {t, inter});
    DBuf u(d, DType::kBF16, {t, inter});
    Tensor gt = g.t(), ut = u.t(), xx = x;
    std::vector<vt::MatmulBTJob> jobs{{&gt, &xx, &wg[0].wt},
                                      {&ut, &xx, &wu[0].wt}};
    gemvprof::Call gc(sg.c_str(), static_cast<uint64_t>(t) * inter *
                                      wg[0].wt.shape[1] * 2);
    vt::MatmulBTBatch(d.q, jobs.data(), static_cast<int64_t>(jobs.size()));
    DBuf a(d, DType::kBF16, {t, inter});
    prof::Scope prof_silu("moe_silu_mul");
    vt::MoeSiluMul(d.q, a.t(), g.t(), u.t());
    return LinearBT(d, a.t(), e.down_proj, t, DType::kBF16, sd.c_str());
  }
  DBuf g = LinearBT(d, x, e.gate_proj, t, DType::kBF16, sg.c_str());  // [t, I]
  DBuf u = LinearBT(d, x, e.up_proj, t, DType::kBF16, su.c_str());    // [t, I]
  DBuf a(d, DType::kBF16, {t, inter});
  prof::Scope prof_silu("moe_silu_mul");
  vt::MoeSiluMul(d.q, a.t(), g.t(), u.t());
  return LinearBT(d, a.t(), e.down_proj, t, DType::kBF16, sd.c_str());  // [t, H]
}

// ── Router: sigmoid-logit-add (kolibri1.py:126-142) ─────────────────────────
// The routing math lives in kolibri1_shared.h (a PURE RELOCATION out of this
// TU, shared verbatim with the Tenstorrent B2b-i device forward); the CPU
// row's op sequence is byte-identical to the pre-extraction form.

// ── Attention block (kolibri1.py:39-123) ────────────────────────────────────
// Same-binary A/B knob for the dispatch batching (stage (a) routed experts,
// stage (b) attention q/k/v). Default ON; =0 restores the per-call structure.
bool BatchGemvOn() {
  static const bool on = [] {
    const char* ev = std::getenv("VT_KOLIBRI1_BATCH_GEMV");
    return ev == nullptr || ev[0] != '0';
  }();
  return on;
}

// The batched q/k/v projection's output width for one projection.
int64_t BTOutN(const Kolibri1Projection& w) {
  return w.IsBf16() ? w.bf16.shape[0] : w.fp8_block.n;
}


// U3 numeric audit: dump full f32 tensor values for layers 0 and 4 at the
// decode that produces the first divergent token. Env-gated; no cost off.
int64_t g_u3_decode = 0;
int64_t g_u3_layer = -1;
// Adjudication layer selector: the stage-proof dumps below are hard-wired to
// the first indexed layer (4) by default; VT_KOLIBRI11_U3_LAYER retargets
// them (e.g. 24, the first diverging layer of the full-chain mirror).
int64_t U3DbgLayer() {
  static const int64_t l = [] {
    const char* ev = std::getenv("VT_KOLIBRI11_U3_LAYER");
    return ev != nullptr ? std::atoll(ev) : int64_t{4};
  }();
  return l;
}
// The dump-layer SET for the decode adjudication dumps. VT_KOLIBRI11_U3_LAYERS
// is a comma list; the default is exactly the historical set {0, U3DbgLayer()}
// (={0,4}), so every existing dump run is unchanged. The L0-L2 decode
// comparison against the oracle write-time flash taps runs with =0,1,2.
bool U3DumpLayerOn(int64_t layer) {
  static const std::vector<int64_t> layers = [] {
    std::vector<int64_t> v;
    const char* ev = std::getenv("VT_KOLIBRI11_U3_LAYERS");
    if (ev != nullptr && ev[0] != '\0') {
      const std::string s(ev);
      size_t pos = 0;
      while (pos < s.size()) {
        size_t next = s.find(',', pos);
        if (next == std::string::npos) next = s.size();
        v.push_back(std::atoll(s.substr(pos, next - pos).c_str()));
        pos = next + 1;
      }
    } else {
      v.push_back(0);
      v.push_back(U3DbgLayer());
    }
    return v;
  }();
  for (int64_t l : layers)
    if (l == layer) return true;
  return false;
}
void U3Tag(char* buf, size_t n, const char* base, int64_t layer) {
  std::snprintf(buf, n, "%s-%lld", base, static_cast<long long>(layer));
}
// Decode-step ceiling for the audit dumps (default 10, the historical bound;
// VT_KOLIBRI11_U3_DEC_CAP retargets it for deep-step tie-cascade bisection).
int64_t U3DecCap(int64_t dflt) {
  static const int64_t cap = [] {
    const char* ev = std::getenv("VT_KOLIBRI11_U3_DEC_CAP");
    return ev != nullptr && ev[0] != '\0' ? std::atoll(ev) : int64_t{-1};
  }();
  return cap < 0 ? dflt : cap;
}
void U3Dump(const char* tag, int64_t layer, const Tensor& t, int64_t count) {
  if (std::getenv("VT_KOLIBRI11_U3_DUMP") == nullptr || g_u3_decode > U3DecCap(10)) return;
  static FILE* f = [] {
    const char* p = std::getenv("VT_KOLIBRI11_U3_DUMP");
    return p != nullptr ? std::fopen(p, "a") : nullptr;
  }();
  if (f == nullptr || count <= 0) return;
  static const int64_t cap = [] {
    const char* ev = std::getenv("VT_KOLIBRI11_U3_DUMP_CAP");
    return ev != nullptr && ev[0] != '\0' ? std::atoll(ev) : int64_t{4096};
  }();
  for (int64_t i = 0; i < count && i < cap; ++i) {
    float v;
    char bits[16]; bits[0] = 0;
    if (t.dtype == DType::kF32) {
      std::memcpy(&v, static_cast<const char*>(t.data) + i * 4, sizeof(v));
      uint32_t u32;
      std::memcpy(&u32, &v, sizeof(u32));
      std::snprintf(bits, sizeof(bits), "%08x", u32);
    } else if (t.dtype == DType::kBF16) {
      const uint16_t raw = static_cast<const uint16_t*>(t.data)[i];
      const uint32_t u = static_cast<uint32_t>(raw) << 16;
      std::memcpy(&v, &u, sizeof(v));
      std::snprintf(bits, sizeof(bits), "%04x", raw);
    } else if (t.dtype == DType::kF16) {
      const uint16_t raw = static_cast<const uint16_t*>(t.data)[i];
      v = vt::F16ToF32(raw);
      std::snprintf(bits, sizeof(bits), "%04x", raw);
    } else {
      return;
    }
    std::fprintf(f, "%lld\t%s\tL%lld\t%lld\t%.9g\t%s\n", static_cast<long long>(g_u3_decode), tag,
                 static_cast<long long>(layer), static_cast<long long>(i),
                 static_cast<double>(v), bits);
  }
  std::fflush(f);
}

}  // namespace
// vllm scope: this primitive is exported for the red-first arithmetic test
// (test_kolibri11_addnorm_f32); the anonymous namespace resumes right after.
// Mirrors the llama.cpp PR #32891 f32 graph: fused add-RMSNorm computed
// with model-local f32 arithmetic and ggml's scale order. ggml normalizes
// PER ROW (per token), so the reduction is over hidden_size, not t*hidden.
void Kolibri11AddRmsNormF32(const Tensor& x, const Tensor& gamma, Tensor& res,
                            Tensor& out, float eps, bool add_to_res) {
  const int64_t H = x.shape[1];
  const int64_t rows = x.shape[0];
  for (int64_t r = 0; r < rows; ++r) {
    std::vector<float> xv(static_cast<size_t>(H)), gv(static_cast<size_t>(H));
    const size_t base = static_cast<size_t>(r * H);
    for (int64_t i = 0; i < H; ++i)
      xv[static_cast<size_t>(i)] = x.dtype == DType::kF32
          ? static_cast<const float*>(x.data)[base + i]
          : vt::BF16ToF32(static_cast<const uint16_t*>(x.data)[base + i]);
    for (int64_t i = 0; i < H; ++i)
      gv[static_cast<size_t>(i)] = gamma.dtype == DType::kF32
          ? static_cast<const float*>(gamma.data)[i]
          : vt::BF16ToF32(static_cast<const uint16_t*>(gamma.data)[i]);
    std::vector<float> rv(static_cast<size_t>(H));
    for (int64_t i = 0; i < H; ++i) {
      const float b = res.dtype == DType::kF32
          ? static_cast<const float*>(res.data)[base + i]
          : vt::BF16ToF32(static_cast<const uint16_t*>(res.data)[base + i]);
      rv[static_cast<size_t>(i)] = add_to_res ? b + xv[static_cast<size_t>(i)] : xv[static_cast<size_t>(i)];
    }
    // ggml accumulates the F32-ROUNDED square into the double sum
    // (ops.cpp rms_norm_f32: `sum += (ggml_float)(x[i00] * x[i00])` — the
    // product is an f32 multiply; the exact double product accumulates
    // different 1-ULP ties, the 2026-12-01 L0-pos0 norm class).
    double ss = 0;
    for (float v : rv) {
      const float sq = v * v;
      ss += static_cast<double>(sq);
    }
    const float scale = 1.0F / std::sqrt(static_cast<float>(ss / static_cast<double>(H)) + eps);
    for (int64_t i = 0; i < H; ++i) {
      const float y = rv[static_cast<size_t>(i)] * scale * gv[static_cast<size_t>(i)];
      if (out.dtype == DType::kF32) static_cast<float*>(out.data)[base + i] = y;
      else static_cast<uint16_t*>(out.data)[base + i] = vt::F32ToBF16(y);
      if (res.dtype == DType::kF32) static_cast<float*>(res.data)[base + i] = rv[static_cast<size_t>(i)];
      else static_cast<uint16_t*>(res.data)[base + i] = vt::F32ToBF16(rv[static_cast<size_t>(i)]);
    }
  }
}

// ggml-parity NEOX RoPE for the 1.1 f32 attention path. The shared vt rope
// derives each pair's theta in double (`std::pow(base, -2i/rot)`, then cos in
// double); the pinned oracle's rope builds the theta CACHE in f32 with a
// sequential chain (`theta = pos; theta *= powf(base, -2/n_dims)` once per
// pair, ops.cpp:6231-6242 @ 5f4d22289) and reads cosf/sinf of the f32 value; the rotation contracts to fmaf(-y,s,x*c) / fmaf(x,s,y*c).
// The two disagree by 1-2 ULP on roped dims — the adjudicated dec2 seed
// (2026-12-02 bitwise taps). Same pairing: (i, i+rot/2) per head, rotation
// `x*c - y*s` / `x*s + y*c` in f32.
void Kolibri11GgmlRopeNeoxF32(Tensor& q, Tensor& k, const Tensor& positions,
                              double theta, int rot) {
  const int64_t t = q.shape[0], hq = q.shape[1], hk = k.shape[1], d = q.shape[2];
  const float theta_scale = std::pow(static_cast<float>(theta), -2.0F / static_cast<float>(rot));
  const int half = rot / 2;
  VT_CHECK(half <= 64 && q.dtype == DType::kF32 && k.dtype == DType::kF32,
           "kolibri11 ggml rope: f32 [t,h,d] tensors with rot <= 128 required");
  for (int64_t i = 0; i < t; ++i) {
    const int64_t p = positions.Ptr<int32_t>()[i];
    float cache_c[64], cache_s[64];
    float th = static_cast<float>(p);
    for (int e = 0; e < half; ++e) {
      cache_c[e] = std::cos(th);
      cache_s[e] = std::sin(th);
      th *= theta_scale;
    }
    for (int64_t h = 0; h < hq; ++h) {
      const int64_t off = (i * hq + h) * d;
      auto* qp = static_cast<float*>(q.data);
      for (int e = 0; e < half; ++e) {
        const float x = qp[off + e], y = qp[off + e + half];
        // the pinned gcc build contracts `x*c - y*s` to fmaf(-y, s, x*c)
        // (adjudicated bitwise at the 2026-12-02 taps: dim0 = 3bcea7b4)
        qp[off + e] = std::fma(-y, cache_s[e], x * cache_c[e]);
        qp[off + e + half] = std::fma(x, cache_s[e], y * cache_c[e]);
      }
    }
    for (int64_t h = 0; h < hk; ++h) {
      const int64_t off = (i * hk + h) * d;
      auto* kp = static_cast<float*>(k.data);
      for (int e = 0; e < half; ++e) {
        const float x = kp[off + e], y = kp[off + e + half];
        kp[off + e] = std::fma(-y, cache_s[e], x * cache_c[e]);
        kp[off + e + half] = std::fma(x, cache_s[e], y * cache_c[e]);
      }
    }
  }
}

// ggml-parity per-head RMS norm for the 1.1 f32 qk-norm. The shared
// vt::RmsNorm accumulates the variance sum in f32; ggml's rms_norm_f32
// accumulates the f32-ROUNDED square into a double (ops.cpp @ 5f4d22289:
// `sum += (ggml_float)(x[i00]*x[i00])`, scale = 1/sqrtf(mean+eps), order
// (x*scale)*w) — a 1-ULP class difference on head rows, the same class the
// add-norm fix removed (2026-12-01). The bitwise taps adjudicated a 1-ULP
// engine-vs-oracle difference on q head 1 (2026-12-02).
void Kolibri11HeadRmsNormGgmlF32(Tensor& q, const Tensor& gamma, float eps) {
  const int64_t rows = q.rank >= 3 ? q.shape[0] * q.shape[1] : q.shape[0];
  const int64_t h = q.shape[q.rank - 1];
  VT_CHECK(q.dtype == DType::kF32 && h <= 256,
           "kolibri11 head norm: f32 rows with h <= 256 required");
  auto* qp = static_cast<float*>(q.data);
  std::vector<float> wf(static_cast<size_t>(h));
  for (int64_t i = 0; i < h; ++i)
    wf[static_cast<size_t>(i)] = gamma.dtype == DType::kF32
        ? static_cast<const float*>(gamma.data)[i]
        : vt::BF16ToF32(static_cast<const uint16_t*>(gamma.data)[i]);
  for (int64_t r = 0; r < rows; ++r) {
    const int64_t off = r * h;
    double ss = 0;
    for (int64_t i = 0; i < h; ++i) {
      const float sq = qp[off + i] * qp[off + i];
      ss += static_cast<double>(sq);
    }
    const float mean = static_cast<float>(ss / static_cast<double>(h));
    const float scale = 1.0F / std::sqrt(mean + eps);
    for (int64_t i = 0; i < h; ++i) qp[off + i] = qp[off + i] * scale * wf[static_cast<size_t>(i)];
  }
}

namespace {
// Round a K/V tensor to NVFP4-representable values in place on CPU. The 1.1
// f32 arm mirrors the llama.cpp PR #32891 f32 graph feeding round_nvfp4; the
// 1.0 arm's K/V is bf16, so it widens to f32, rounds, and narrows back (every
// rounded value is E2M1 * an E4M3 scale, exact in bf16).
void RoundKvNvfp4(const Tensor& t, int64_t n) {
  if (t.dtype == DType::kF32) {
    auto* p = t.Ptr<float>();
    vllm::kolibri11::RoundNvfp4(p, p, n);
    return;
  }
  VT_CHECK(t.dtype == DType::kBF16,
           "kolibri1: KV rounding needs an f32 or bf16 tensor");
  auto* p = t.Ptr<uint16_t>();
  std::vector<float> f(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) f[static_cast<size_t>(i)] = vt::BF16ToF32(p[i]);
  vllm::kolibri11::RoundNvfp4(f.data(), f.data(), n);
  for (int64_t i = 0; i < n; ++i) p[i] = vt::F32ToBF16(f[static_cast<size_t>(i)]);
}

// Kolibri-1.1 U3: build the kept-token mask for one indexed layer from the
// rounded routing keys in the cache. CPU-only; the forward still refuses a 1.1
// model until the token gate window opens, so this path is staged wiring.
// Returns a row-major [t, n_kv] f32 mask (0 kept, -inf dropped).
std::vector<float> Kolibri11SparseMask(const Tensor& k_cache, const Tensor& q3,
                                       const Tensor& positions,
                                       const int32_t* seq_lens, int64_t t,
                                       const Kolibri1Params& p, int64_t layer) {
  using namespace vllm::kolibri11;
  const int64_t hq = p.num_attention_heads;
  const int64_t hkv = p.num_key_value_heads;
  const int64_t dh = p.head_dim;
  const int64_t n_route = hq / hkv;
  const int64_t n_kv = seq_lens != nullptr ? seq_lens[0] : 0;
  if (n_kv <= 0) return {};
  const int64_t bs = k_cache.shape[1];
  const int64_t kc_blk = k_cache.stride[0], kc_pg = k_cache.stride[1],
                kc_hd = k_cache.stride[2];
  VT_CHECK(k_cache.dtype == DType::kBF16 || k_cache.dtype == DType::kF16,
           "kolibri1: U3 sparse mask requires a bf16 or F16 K cache");

  // Routing key: first KV head of every cached position, rounded to NVFP4.
  std::vector<float> k_route(static_cast<size_t>(n_kv * dh));
  const auto* kb = static_cast<const uint16_t*>(k_cache.data);
  const bool k_f16 = k_cache.dtype == DType::kF16;
  for (int64_t s = 0; s < n_kv; ++s) {
    const int64_t base = (s / bs) * kc_blk + (s % bs) * kc_pg;
    for (int64_t e = 0; e < dh; ++e) {
      const uint16_t bits = kb[base + kc_hd + e];
      k_route[static_cast<size_t>(s * dh + e)] =
          k_f16 ? vt::F16ToF32(bits) : vt::BF16ToF32(bits);
    }
  }
  // NO re-round here: the cache already holds the NVFP4-rounded keys
  // (kolibri1.cpp:342-343), exact in F16/bf16, and re-rounding rounded
  // values is the identity (each group's rounded amax is exactly 6*scale).
  // Dropped only to match the oracle's read-verbatim form.

  // Routing queries: first n_route heads of every query token, rounded.
  // q3 carries the f32-attention arm's boundary dtype: f32 there, bf16 on the
  // default arm. The oracle rounds q_route straight off the f32 q_cur
  // (kolibri1.cpp:345-346), so the f32 arm must widen nothing; the bf16 arm
  // widens at read. Reading an f32 tensor as bf16 pairs was a live defect:
  // the mask computed from garbage scores on the f32 arm.
  std::vector<float> q_route(static_cast<size_t>(t * n_route * dh));
  const bool q_f32 = q3.dtype == DType::kF32;
  VT_CHECK(q_f32 || q3.dtype == DType::kBF16,
           "kolibri1: U3 sparse mask requires a bf16 or f32 q tensor");
  const auto* qb = static_cast<const uint16_t*>(q3.data);
  const auto* qf = static_cast<const float*>(q3.data);
  const int64_t qh_stride = q3.stride[1], q_stride = q3.stride[0];
  for (int64_t i = 0; i < t; ++i)
    for (int64_t h = 0; h < n_route; ++h)
      for (int64_t e = 0; e < dh; ++e) {
        float f;
        if (q_f32) {
          f = qf[i * q_stride + h * qh_stride + e];
        } else {
          const uint32_t u =
              static_cast<uint32_t>(qb[i * q_stride + h * qh_stride + e]) << 16;
          std::memcpy(&f, &u, sizeof(f));
        }
        q_route[static_cast<size_t>((i * n_route + h) * dh + e)] = f;
      }
  RoundNvfp4(q_route.data(), q_route.data(), t * n_route * dh);
  if (std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr && U3DumpLayerOn(layer) &&
      g_u3_decode <= U3DecCap(10)) {
    // Adjudication: the ROUNDED routing queries, so route_score can be
    // recomputed from our own inputs hermetically.
    std::FILE* rf = std::fopen(std::getenv("VT_KOLIBRI11_U3_DUMP"), "a");
    if (rf != nullptr) {
      for (int64_t qi = 0; qi < t * n_route * dh; ++qi)
        std::fprintf(rf, "%lld\tq_route-%lld\tL%lld\t%lld\t%.9g\n",
                     static_cast<long long>(g_u3_decode),
                     static_cast<long long>(layer),
                     static_cast<long long>(layer),
                     static_cast<long long>(qi),
                     static_cast<double>(q_route[static_cast<size_t>(qi)]));
      for (int64_t s2 = 0; s2 < n_kv; ++s2)
        for (int64_t ed = 0; ed < dh; ++ed)
          std::fprintf(rf, "%lld\tk_route-%lld\tL%lld\t%lld\t%.9g\n",
                       static_cast<long long>(g_u3_decode),
                       static_cast<long long>(layer),
                       static_cast<long long>(layer),
                       static_cast<long long>(s2 * dh + ed),
                       static_cast<double>(k_route[static_cast<size_t>(s2 * dh + ed)]));
      std::fclose(rf);
    }
  }

  std::vector<float> score(static_cast<size_t>(t * n_kv));
  IndexerScores(q_route.data(), k_route.data(), t, n_route, dh, n_kv, score.data());
  // Oracle cb tap route_score-<il> (kolibri1.cpp:388-389), one row per
  // token: the hermetic bit-proof input for the indexed-attention stage.
  // Same TSV schema as U3Dump, written directly (this helper has no Dev).
  if (std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr && g_u3_decode <= U3DecCap(10)) {
    static FILE* sf = [] {
      const char* ev = std::getenv("VT_KOLIBRI11_U3_DUMP");
      return ev != nullptr ? std::fopen(ev, "a") : nullptr;
    }();
    if (sf != nullptr) {
      for (int64_t i = 0; i < t; ++i)
        for (int64_t s2 = 0; s2 < n_kv && s2 < 4096; ++s2)
          std::fprintf(sf, "%lld\troute_score-%lld\tL%lld\t%lld\t%.9g\n",
                       static_cast<long long>(g_u3_decode),
                       static_cast<long long>(layer),
                       static_cast<long long>(layer),
                       static_cast<long long>(i * n_kv + s2),
                       static_cast<double>(score[static_cast<size_t>(i * n_kv + s2)]));
      std::fflush(sf);
    }
  }
  const int64_t topk = std::min<int64_t>(kSparseTopK, n_kv);
  const auto* pos = positions.Ptr<int32_t>();
  std::vector<float> mask(static_cast<size_t>(t * n_kv),
                          -std::numeric_limits<float>::infinity());
  for (int64_t i = 0; i < t; ++i) {
    const int64_t pos_i = pos[i];
    // The oracle passes cand=[sink, p-recent] into the indexer, so
    // non-candidate scores are -inf BEFORE top-k. Filtering after top-k
    // would keep fewer than 2048 candidates and change the attention.
    float* row_s = score.data() + i * n_kv;
    for (int64_t s = 0; s < n_kv; ++s)
      if (s < kSparseSink || s > pos_i - kSparseRecent)
        row_s[s] = -std::numeric_limits<float>::infinity();
    const auto idx = TopKIndices(row_s, n_kv, topk);
    if (std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr && U3DumpLayerOn(layer) &&
        g_u3_decode <= U3DecCap(10)) {
      std::FILE* tf = std::fopen(std::getenv("VT_KOLIBRI11_U3_DUMP"), "a");
      if (tf != nullptr) {
        for (size_t j = 0; j < idx.size(); ++j)
          std::fprintf(tf, "%lld\troute_top_k-%lld\tL%lld\t%lld\t%lld\n",
                       static_cast<long long>(g_u3_decode),
                       static_cast<long long>(layer),
                       static_cast<long long>(layer), static_cast<long long>(j),
                       static_cast<long long>(idx[j]));
        std::fclose(tf);
      }
    }
    std::vector<int64_t> selected(idx.begin(), idx.end());
    BuildSparseMaskRow(mask.data() + i * n_kv, n_kv, pos_i, selected);
  }
  if (std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr && U3DumpLayerOn(layer) &&
      g_u3_decode <= U3DecCap(10)) {
    std::FILE* df = std::fopen(std::getenv("VT_KOLIBRI11_U3_DUMP"), "a");
    if (df != nullptr) {
      for (int64_t i = 0; i < t; ++i)
        for (int64_t s2 = 0; s2 < n_kv; ++s2)
          std::fprintf(df, "%lld\tsparse_mask-%lld\tL%lld\t%lld\t%.9g\n",
                       static_cast<long long>(g_u3_decode),
                       static_cast<long long>(layer),
                       static_cast<long long>(layer),
                       static_cast<long long>(i * n_kv + s2),
                       static_cast<double>(mask[static_cast<size_t>(i * n_kv + s2)]));
      std::fclose(df);
    }
  }
  return mask;
}

DBuf AttentionBlock(Dev d, const Kolibri1AttnWeights& w, const Kolibri1Params& p,
                    bool is_sliding, bool is_indexed, bool shares_kv,
                    int64_t layer, const Tensor& dhn, const Tensor& positions,
                    const dense_attn::StepInputs& si, const PagedKvCache& kv,
                    int64_t t, DType attn_out_dt = DType::kBF16) {
  const int64_t hq = p.num_attention_heads;
  const int64_t hkv = p.num_key_value_heads;
  const int64_t dh = p.head_dim;
  const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dh)));
  static const bool u3_all_layers = [] {
    const char* ev = std::getenv("VT_KOLIBRI11_U3_ALL");
    return ev != nullptr && ev[0] != '0';
  }();
  if (U3DumpLayerOn(layer) || u3_all_layers) {
    char an_tag[64];
    U3Tag(an_tag, sizeof(an_tag), "attn_norm", layer);
    U3Dump(an_tag, layer, dhn, dhn.shape[0] * dhn.shape[1]);
  }

  // q/k/v projections (separate linears upstream, :64-79). Stage (b) of the
  // GEMV-overhead restructure: one vt::MatmulBTBatch dispatch instead of
  // three (the k/v matvecs were the two smallest kicks/layer). Same resolved
  // weights, same rows, same MatmulOneChunk kernel — bit-identical; the knob
  // restores the three per-call projections.
  // Kolibri-1.1 U3 mirrors the llama.cpp PR #32891 f32 graph: the projection
  // activations stay f32 and the keep-quant weights route to MatmulBTQuant.
  const bool f32_attn = p.indexer_top_k > 0;
  DBuf dhn_f32(d, DType::kF32, {t, p.hidden_size});
  if (f32_attn && dhn.dtype != DType::kF32)
    vt::CastF32(d.q, dhn_f32.t(), dhn);
  const Tensor& proj_in = f32_attn ? (dhn.dtype == DType::kF32 ? dhn : dhn_f32.t()) : dhn;
  const DType attn_dt = f32_attn ? DType::kF32 : DType::kBF16;
  DBuf q(d, attn_dt, {t, BTOutN(w.q_proj)});
  DBuf k(d, attn_dt, {t, BTOutN(w.k_proj)});
  DBuf v(d, attn_dt, {t, BTOutN(w.v_proj)});
  if (!BatchGemvOn() || f32_attn) {
    q = LinearBT(d, proj_in, w.q_proj, t, attn_dt, "attn_q");
    // Shared-KV layers carry no k/v projection; their K/V comes from the
    // source layer in the shared KV-cache group.
    if (!shares_kv) {
      k = LinearBT(d, proj_in, w.k_proj, t, attn_dt, "attn_k");
      v = LinearBT(d, proj_in, w.v_proj, t, attn_dt, "attn_v");
    }
  } else {
    std::vector<ResolvedBT> wq, wk, wv;
    wq.push_back(ResolveBT(d, w.q_proj));
    Tensor qt = q.t(), kt = k.t(), vt_t = v.t(), x = dhn;
    std::vector<vt::MatmulBTJob> jobs{{&qt, &x, &wq[0].wt}};
    uint64_t elems = static_cast<uint64_t>(t) * BTOutN(w.q_proj) *
                     BTOutN(w.q_proj);
    if (!shares_kv) {
      // A shared-KV layer has no k/v weights and no k/v jobs.
      wk.push_back(ResolveBT(d, w.k_proj));
      wv.push_back(ResolveBT(d, w.v_proj));
      jobs.push_back({&kt, &x, &wk[0].wt});
      jobs.push_back({&vt_t, &x, &wv[0].wt});
      elems = static_cast<uint64_t>(t) *
              (BTOutN(w.q_proj) + BTOutN(w.k_proj) + BTOutN(w.v_proj)) *
              BTOutN(w.q_proj);
    }
    gemvprof::Call gc("attn_qkv", elems);
    vt::MatmulBTBatch(d.q, jobs.data(), static_cast<int64_t>(jobs.size()));
  }

  // BITWISE SEED TAP (U3 wave 2026-12-02): the q/k/v projection OUTPUTS, raw
  // bits, so the dec2-input chain bisection can compare the projection stage
  // bit-for-bit against the oracle write-time taps (Qcur-0/Kcur-0/Vcur-0).
  if (std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr && U3DumpLayerOn(layer)) {
    U3Dump("q_proj_out", layer, q.t(), t * hq * dh);
    if (!shares_kv) {
      U3Dump("k_proj_out", layer, k.t(), t * hkv * dh);
      U3Dump("v_proj_out", layer, v.t(), t * hkv * dh);
    }
  }

  // Per-head qk-norm BEFORE RoPE (:107-118): RMSNorm(head_dim) per head.
  // Reshape [T, H*Dh] -> [T*H, Dh] and run the shared RmsNorm with the
  // per-head gamma — every head shares one gamma vector.
  Tensor q3 = Reshape(q.t(), {t, hq, dh});
  Tensor k3 = Reshape(k.t(), {t, hkv, dh});
  Tensor v3 = shares_kv ? Tensor{} : Reshape(v.t(), {t, hkv, dh});
  // qn/kn OWN the storage q3/k3 are re-pointed at below: RoPE (:260) and the
  // KV-cache write both read it, so the DBufs must live in THIS scope, not
  // the inner one. A DBuf destroyed at a closing brace returns its block to
  // the DevicePool — freed outright under VT_POOL_BYPASS=1 — while later ops
  // still read it (ASan/TSan heap-use-after-free,
  // ISSUE-LOCAL-01M4FK2A9T7BPB0KHPAA8TN1VA). The house pattern for exactly
  // this norm-then-use structure is kimi_linear_device.cpp:708-717, which
  // declares its qn/kn in the enclosing scope.
  DBuf qn(d, attn_dt, {t * hq, dh});
  DBuf kn(d, attn_dt, {t * hkv, dh});
  {
    Tensor qh = Reshape(q.t(), {t * hq, dh});
    Tensor qw = ResidentWeight(d, w.q_norm);
    prof::Scope prof("norms");
    if (f32_attn) {
      // 1.1 f32 mirror: ggml-parity per-head reduction (see the primitive
      // comment); vt::RmsNorm's f32 sum is a 1-ULP class off ggml's double
      // sum of f32-rounded squares. q.t()/k.t() are f32 on this arm; the
      // norm runs in place on the qn/kn buffers q3/k3 re-point at.
      std::memcpy(qn.t().data, q.t().data,
                  static_cast<size_t>(t * hq * dh) * sizeof(float));
      Kolibri11HeadRmsNormGgmlF32(qn.t(), qw, static_cast<float>(p.rms_norm_eps));
      q3 = Reshape(qn.t(), {t, hq, dh});
      if (!shares_kv) {
        Tensor kw = ResidentWeight(d, w.k_norm);
        std::memcpy(kn.t().data, k.t().data,
                    static_cast<size_t>(t * hkv * dh) * sizeof(float));
        Kolibri11HeadRmsNormGgmlF32(kn.t(), kw, static_cast<float>(p.rms_norm_eps));
        k3 = Reshape(kn.t(), {t, hkv, dh});
      }
    } else {
      vt::RmsNorm(d.q, qn.t(), qh, qw, vt::RmsNormArgs{static_cast<float>(p.rms_norm_eps), false});
      q3 = Reshape(qn.t(), {t, hq, dh});
      if (!shares_kv) {
        Tensor kh = Reshape(k.t(), {t * hkv, dh});
        Tensor kw = ResidentWeight(d, w.k_norm);
        vt::RmsNorm(d.q, kn.t(), kh, kw, vt::RmsNormArgs{static_cast<float>(p.rms_norm_eps), false});
        k3 = Reshape(kn.t(), {t, hkv, dh});
      }
    }
  }

  // BITWISE SEED TAP: post-qk-norm (pre-rope) q/k, raw bits.
  // Dumped BEFORE the rope: rope writes q3/k3 in place into this same
  // storage, so a later dump would read half-roped data (2026-12-02 alias
  // lesson). Note the oracle-side write-time dump of the same stage is
  // unreliable beyond the first head or two (its fused RMS_NORM+MUL node
  // dump reads partially aliased memory there), so the norm-stage comparison
  // anchors on head 0.
  if (std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr && U3DumpLayerOn(layer)) {
    U3Dump("q_qknorm", layer, qn.t(), t * hq * dh);
    if (!shares_kv) U3Dump("k_qknorm", layer, kn.t(), t * hkv * dh);
  }

  // RNoPE (:81-95): RoPE on the SLIDING layers only; full-attention layers
  // carry NO positional encoding. Full rotary: rotary_dim == head_dim.
  if (is_sliding) {
    prof::Scope prof("attn_rope");
    if (f32_attn) {
      // 1.1 f32 mirror: ggml-parity theta chain (see the primitive comment).
      Kolibri11GgmlRopeNeoxF32(q3, k3, positions, p.rope_theta, static_cast<int>(dh));
    } else {
      vt::RopeArgs ra{};
      ra.base = static_cast<float>(p.rope_theta);
      ra.rotary_dim = static_cast<int>(dh);
      ra.is_neox_style = true;
      vt::RopeNeox(d.q, q3, k3, positions, ra);
    }
  }
  // BITWISE SEED TAP: post-rope q/k (identical to q_qknorm/k_qknorm on a
  // non-sliding layer — the dump proves which case L0 takes).
  if (std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr && U3DumpLayerOn(layer)) {
    U3Dump("q_rope", layer, q3, t * hq * dh);
    if (!shares_kv) U3Dump("k_rope", layer, k3, t * hkv * dh);
    U3Dump("proj_in", layer, proj_in, t * p.hidden_size);
  }

  // KV cache write + paged attention. Sliding layers cap the window at 513
  // (:85-106): AttentionWindow{left = W-1, right = 0} is the causal decoder
  // window of W tokens (the mimo-v2 house convention).
  Tensor k_cache = dense_attn::KvSlice(kv, d.q.device, 0);
  Tensor v_cache = dense_attn::KvSlice(kv, d.q.device, 1);
  // The attention-core buffer carries the arm's boundary dtype: bf16 by
  // default (byte-identical), f32 in the L0-f32 arm — the oracle's kqv_out
  // is f32, and a bf16 buffer here re-narrows the F16 cache read onto the
  // bf16 grid, which is exactly the residual the F16 cache was added to
  // remove (l0-f32-residual-20261129.txt).
  DBuf attn(d, attn_out_dt, {t, hq, dh});
  {
    prof::Scope prof("attn_core");
    vt::PagedAttentionArgs pa{};
    pa.scale = scale;
    pa.causal = true;
    // Kolibri parity requires the oracle's flash form (ggml CPU
    // flash_attn_ext, GGML_PREC_F32, F16 K/V — llama-graph.cpp:3173-3340,
    // ops.cpp:8858-9076 @ 5f4d22289), not the default two-pass body; one
    // call site below covers both the dense and the indexed legs.
    pa.ggml_flash_order = Kolibri1GgmlFlashOrderArm();
    if (is_sliding) {
      pa.window_size = vt::AttentionWindow{
          static_cast<int32_t>(p.sliding_window - 1), 0};
    } else {
      pa.window_size = std::nullopt;  // full attention, RNoPE or not
    }
    dense_attn::ApplyKvCacheQuant(pa, kv);
    if (!shares_kv) {
      if (is_indexed) {
        if (layer == 4) U3Dump("pre_Kcur_nvfp4-4", layer, k3, t * hkv * dh);
        // The cache holds NVFP4-rounded K/V on sparse layers (oracle
        // build_attn_sparse: round before cpy_k/cpy_v).
        RoundKvNvfp4(k3, t * hkv * dh);
        RoundKvNvfp4(v3, t * hkv * dh);
        char pk_tag[64];
        U3Tag(pk_tag, sizeof(pk_tag), "post_Kcur_nvfp4", layer);
        U3Dump(pk_tag, layer, k3, t * hkv * dh);
      }
      // The paged cache holds the resolved KV dtype: bf16 by default (NVFP4
      // values are exact in bf16), F16 when the VT_KV_CACHE_F16 arm is
      // selected — mirroring llama-context.cpp:4441-4442, whose flash kernel
      // reads F16-rounded K/V (W1 Inkling pattern, e8e8b3d3b). The F16
      // narrowing is F32ToF16 round-to-nearest-even off the f32 K/V, the
      // same round the oracle's F16 cache write does.
      const DType cache_dt = k_cache.dtype;
      VT_CHECK(cache_dt == DType::kBF16 || cache_dt == DType::kF16,
               "kolibri1: unsupported KV-cache dtype for the write path");
      DBuf k3c(d, cache_dt, {t, hkv, dh});
      DBuf v3c(d, cache_dt, {t, hkv, dh});
      // vt::CastBf16 narrows an f32 source only; the 1.0 arm's qk-norm
      // already yields bf16, so widen explicitly before the narrowing cast.
      DBuf k3f(d, DType::kF32, {t, hkv, dh});
      DBuf v3f(d, DType::kF32, {t, hkv, dh});
      Tensor k3s = k3, v3s = v3;
      if (k3.dtype != DType::kF32) { vt::CastF32(d.q, k3f.t(), k3); k3s = k3f.t(); }
      if (v3.dtype != DType::kF32) { vt::CastF32(d.q, v3f.t(), v3); v3s = v3f.t(); }
      if (cache_dt == DType::kF16) {
        vt::CastF16(d.q, k3c.t(), k3s);
        vt::CastF16(d.q, v3c.t(), v3s);
      } else {
        vt::CastBf16(d.q, k3c.t(), k3s);
        vt::CastBf16(d.q, v3c.t(), v3s);
      }
      dense_attn::WriteKvCache(d.q, kv, k3c.t(), v3c.t(), k_cache, v_cache,
                               si.slot_mapping.t());
      if (U3DumpLayerOn(layer) && std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr) {
        // Adjudication: the cache-write payload (t x hkv x dh) so the
        // attention read can be checked against the write.
        std::FILE* df = std::fopen(std::getenv("VT_KOLIBRI11_U3_DUMP"), "a");
        const int64_t kv_n = t * hkv * dh;
        if (df != nullptr) {
          char kv_tag[64];
          U3Tag(kv_tag, sizeof(kv_tag), "kvwrite_v", layer);
          U3Tag(kv_tag, sizeof(kv_tag), "kvwrite_k", layer);
          for (int64_t i = 0; i < kv_n; ++i) {
            const float kv_val = v3c.t().dtype == DType::kF16
                ? vt::F16ToF32(static_cast<const uint16_t*>(v3c.ptr())[i])
                : vt::BF16ToF32(static_cast<const uint16_t*>(v3c.ptr())[i]);
            std::fprintf(df, "%lld\t%s\tL%lld\t%lld\t%.9g\t%04x\n",
                         static_cast<long long>(g_u3_decode), kv_tag,
                         static_cast<long long>(layer), (long long)i,
                         (double)kv_val, static_cast<const uint16_t*>(v3c.ptr())[i]);
          }
          U3Tag(kv_tag, sizeof(kv_tag), "kvwrite_k", layer);
          for (int64_t i = 0; i < kv_n; ++i) {
            const float kv_val = k3c.t().dtype == DType::kF16
                ? vt::F16ToF32(static_cast<const uint16_t*>(k3c.ptr())[i])
                : vt::BF16ToF32(static_cast<const uint16_t*>(k3c.ptr())[i]);
            std::fprintf(df, "%lld\t%s\tL%lld\t%lld\t%.9g\t%04x\n",
                         static_cast<long long>(g_u3_decode), kv_tag,
                         static_cast<long long>(layer), (long long)i,
                         (double)kv_val, static_cast<const uint16_t*>(k3c.ptr())[i]);
          }
          // Pre-cast f32 K/V (the round-to-cache-dtype INPUT), raw f32 bits.
          U3Tag(kv_tag, sizeof(kv_tag), "kvpre_k", layer);
          U3Dump(kv_tag, layer, k3, kv_n);
          U3Tag(kv_tag, sizeof(kv_tag), "kvpre_v", layer);
          U3Dump(kv_tag, layer, v3, kv_n);
          std::fclose(df);
        }
      }
      if (U3DumpLayerOn(layer) && g_u3_decode >= 1 && g_u3_decode <= 5 &&
          std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr) {
        // DECODE-INPUT ADJUDICATION (2026-11-30): the widened-dot engine
        // regression points at OUR decode-path attention inputs (>= 3 keys).
        // Dump, at L0 for decode steps 1-2, everything the flash kernel
        // reads: the rope'd Q, the FULL cache contents the kernel sees
        // (n_kv rows, all KV heads), and the query positions — byte-level
        // comparanda for the oracle's kqv_out-0 src dumps at the same
        // decode positions (cb_eval_dump4).
        const int64_t n_kv = si.seq_lens.t().Ptr<int32_t>()[0];
        const int32_t* bt = si.block_table.t().Ptr<int32_t>();
        const int64_t kcs0 = k_cache.stride[0], kcs1 = k_cache.stride[1],
                      kcs2 = k_cache.stride[2];
        const int64_t vcs0 = v_cache.stride[0], vcs1 = v_cache.stride[1],
                      vcs2 = v_cache.stride[2];
        const auto* kb2 = static_cast<const uint16_t*>(k_cache.data);
        const auto* vb2 = static_cast<const uint16_t*>(v_cache.data);
        const bool kf16 = k_cache.dtype == DType::kF16;
        const bool vf16 = v_cache.dtype == DType::kF16;
        const auto widen = [](bool f16, uint16_t bits) {
          return f16 ? vt::F16ToF32(bits) : vt::BF16ToF32(bits);
        };
        std::FILE* cf = std::fopen(std::getenv("VT_KOLIBRI11_U3_DUMP"), "a");
        if (cf != nullptr) {
          for (int64_t s = 0; s < n_kv; ++s) {
            const int64_t page_k = bt[s / k_cache.shape[1]];
            const int64_t page_v = bt[s / v_cache.shape[1]];
            const int64_t kbase = page_k * kcs0 + (s % k_cache.shape[1]) * kcs1;
            const int64_t vbase = page_v * vcs0 + (s % v_cache.shape[1]) * vcs1;
            for (int64_t hh = 0; hh < hkv; ++hh)
              for (int64_t e = 0; e < dh; ++e) {
                const int64_t lin = (s * hkv + hh) * dh + e;
                const uint16_t kraw = kb2[kbase + hh * kcs2 + e];
                const uint16_t vraw = vb2[vbase + hh * vcs2 + e];
                std::fprintf(cf, "%lld\tkcache\tL%lld\t%lld\t%.9g\t%04x\n",
                             static_cast<long long>(g_u3_decode),
                             static_cast<long long>(layer),
                             static_cast<long long>(lin),
                             static_cast<double>(widen(kf16, kraw)), kraw);
                std::fprintf(cf, "%lld\tvcache\tL%lld\t%lld\t%.9g\t%04x\n",
                             static_cast<long long>(g_u3_decode),
                             static_cast<long long>(layer),
                             static_cast<long long>(lin),
                             static_cast<double>(widen(vf16, vraw)), vraw);
              }
          }
          std::fclose(cf);
        }
        std::FILE* qf2 = std::fopen(std::getenv("VT_KOLIBRI11_U3_DUMP"), "a");
        if (qf2 != nullptr) {
          for (int64_t i = 0; i < t; ++i)
            std::fprintf(qf2, "%lld\tpositions\tL%lld\t%lld\t%d\n",
                         static_cast<long long>(g_u3_decode),
                         static_cast<long long>(layer),
                         static_cast<long long>(i),
                         positions.Ptr<int32_t>()[i]);
          const bool q3f32 = q3.dtype == DType::kF32;
          for (int64_t i = 0; i < t * hq * dh; ++i) {
            float qv;
            char qbits[16];
            if (q3f32) {
              std::memcpy(&qv, static_cast<const char*>(q3.data) + i * 4, sizeof(qv));
              uint32_t qbits32;
              std::memcpy(&qbits32, &qv, sizeof(qbits32));
              std::snprintf(qbits, sizeof(qbits), "%08x", qbits32);
            } else {
              const uint16_t raw = static_cast<const uint16_t*>(q3.data)[i];
              qv = vt::BF16ToF32(raw);
              std::snprintf(qbits, sizeof(qbits), "%04x", raw);
            }
            std::fprintf(qf2, "%lld\tq3\tL%lld\t%lld\t%.9g\t%s\n",
                         static_cast<long long>(g_u3_decode),
                         static_cast<long long>(layer),
                         static_cast<long long>(i), static_cast<double>(qv), qbits);
          }
          std::fclose(qf2);
        }
      }
    }
    // U3 sparse path: the kept-token mask is computed from the ROUNDED keys
    // in the cache and carried into the CPU paged kernel. The whole 1.1
    // forward is still refused by name at the registry boundary until the
    // token gate window opens; this is staged wiring, not a live path.
    std::vector<float> sparse_mask;
    if (is_indexed) {
      sparse_mask = Kolibri11SparseMask(k_cache, q3, positions,
                                        si.seq_lens.t().Ptr<int32_t>(), t, p,
                                        layer);
      if (!sparse_mask.empty()) {
        pa.sparse_keep_mask = sparse_mask.data();
        pa.sparse_mask_n_kv = si.seq_lens.t().Ptr<int32_t>()[0];
      }
    }
    vt::PagedAttention(d.q, attn.t(), q3, k_cache, v_cache,
                       si.block_table.t(), si.seq_lens.t(),
                       si.query_start_loc.t(), pa);
    // U3 stage probe (VT_KOLIBRI11_U3_PROBE=path): ONE compact line per
    // (decode, layer) naming the discriminator axes for the exactly-zero
    // attn_out_pre_norm layers — mask kept-cell count on row 0, the absolute
    // query position, seq_lens[0], the V cell the kernel reads at pos 0 via
    // the block table, the query magnitude, and the attention-core output
    // magnitude. kept=0 names an all-masked row; v0=0 names an unwritten
    // cache; both healthy means the defect is downstream of this call.
    if (std::getenv("VT_KOLIBRI11_U3_PROBE") != nullptr) {
      std::FILE* pf = std::fopen(std::getenv("VT_KOLIBRI11_U3_PROBE"), "a");
      if (pf != nullptr) {
        int64_t kept = -1;
        const int64_t n_kv = si.seq_lens.t().Ptr<int32_t>()[0];
        if (!sparse_mask.empty()) {
          kept = 0;
          for (int64_t s2 = 0; s2 < n_kv; ++s2)
            if (sparse_mask[static_cast<size_t>(s2)] >= 0.0F) ++kept;
        }
        float v0 = 0.0F;
        const int32_t page = si.block_table.t().Ptr<int32_t>()[0];
        const int64_t voff = page * v_cache.stride[0];
        const auto* v_cell = static_cast<const uint16_t*>(v_cache.data);
        if (v_cache.dtype == DType::kF16)
          v0 = vt::F16ToF32(v_cell[voff + v_cache.stride[2]]);
        else if (v_cache.dtype == DType::kBF16)
          v0 = vt::BF16ToF32(v_cell[voff + v_cache.stride[2]]);
        double qsum = 0.0, asum = 0.0;
        const int64_t probe_qn = q3.shape[0] * q3.shape[1] * q3.shape[2];
        const bool qf32 = q3.dtype == DType::kF32;
        for (int64_t i = 0; i < probe_qn; ++i) {
          const float qv = qf32
              ? static_cast<const float*>(q3.data)[i]
              : vt::BF16ToF32(static_cast<const uint16_t*>(q3.data)[i]);
          qsum += static_cast<double>(std::fabs(qv));
        }
        const int64_t an =
            attn.t().shape[0] * attn.t().shape[1] * attn.t().shape[2];
        const bool af32 = attn.t().dtype == DType::kF32;
        for (int64_t i = 0; i < an; ++i) {
          const float av = af32
              ? static_cast<const float*>(attn.t().data)[i]
              : vt::BF16ToF32(static_cast<const uint16_t*>(attn.t().data)[i]);
          asum += static_cast<double>(std::fabs(av));
        }
        std::fprintf(pf,
                     "probe\td%d\tL%lld\tnkv=%lld\tpos=%lld\tkept=%lld\t"
                     "v0=%.6g\tqsum=%.6g\tasum=%.6g\n",
                     static_cast<int>(g_u3_decode),
                     static_cast<long long>(layer),
                     static_cast<long long>(n_kv),
                     static_cast<long long>(positions.Ptr<int32_t>()[0]),
                     static_cast<long long>(kept), static_cast<double>(v0),
                     qsum, asum);
        std::fclose(pf);
      }
    }
    if (U3DumpLayerOn(layer)) {
      char ao_tag[64];
      U3Tag(ao_tag, sizeof(ao_tag), "attn_out_pre_norm_core", layer);
      U3Dump(ao_tag, layer, attn.t(), t * hq * dh);
    }
  }

  if (U3DumpLayerOn(layer)) {
    // U3 adjudication dump, pos 0 only, uncapped: the core output feeding
    // o_proj and the post-o_proj output, so the wo seam is comparable
    // against the oracle's kqv_out-<L> / attn_out-<L> taps.
    // ISSUE-LOCAL-01M8M0RE7GRR7ETYFX6J9X68NS: the env guard is REQUIRED —
    // fopen(getenv(nullptr)) is fopen(NULL) and fprintf(NULL, ...) crashes
    // in __vfprintf_internal; every layer-4 forward without the dump env
    // segfaulted (the raw probe and the golden gate reproduced it on
    // pristine 6332be865).
    const int64_t n6 = t * hq * dh;  // all query rows, pos-major (t, hq*dh)
    const char* u3_dump_env = std::getenv("VT_KOLIBRI11_U3_DUMP");
    std::FILE* df = u3_dump_env != nullptr ? std::fopen(u3_dump_env, "a") : nullptr;
    if (df != nullptr) {
      char kq_tag[64];
      U3Tag(kq_tag, sizeof(kq_tag), "kqv_pos0", layer);
      for (int64_t i = 0; i < n6; ++i) {
        const float kv_val = attn.t().dtype == DType::kF32
                    ? static_cast<const float*>(attn.ptr())[i]
                    : vt::BF16ToF32(static_cast<const uint16_t*>(attn.ptr())[i]);
        std::fprintf(df, "%lld\t%s\tL%lld\t%lld\t%.9g\n", static_cast<long long>(g_u3_decode), kq_tag,
                     static_cast<long long>(layer), (long long)i, (double)kv_val);
      }
      std::fclose(df);
    }
  }
  Tensor o_in = Reshape(attn.t(), {t, hq * dh});
  if (std::getenv("VT_KOLIBRI1_TT_STAGE_DUMP") != nullptr &&
      attn.t().dtype == DType::kBF16) {
    std::vector<uint8_t> tmp(static_cast<size_t>(t) * hq * dh * 2);
    attn.Download(d, tmp.data());
    const auto* bf = reinterpret_cast<const uint16_t*>(tmp.data());
    double s = 0;
    auto val = [](uint16_t bits) {
      uint32_t u = static_cast<uint32_t>(bits) << 16;
      float f;
      std::memcpy(&f, &u, 4);
      return f;
    };
    const int64_t n = t * hq * dh;
    for (int64_t i = 0; i < n; ++i) s += val(bf[i]);
    std::fprintf(stderr, "[STAGE][CPU] pa_out sum=%.6f first=%.6f\n", s, val(bf[0]));
  }
  // The U3 f32-residual arm asks for an f32 attention output (the oracle's
  // attn_out leg is f32); the bf16 arm keeps the model-dtype boundary.
  DBuf o = LinearBT(d, o_in, w.o_proj, t, attn_out_dt, "attn_o");  // [T, H]
  if (U3DumpLayerOn(layer)) {
    // Same ISSUE-LOCAL-01M8M0RE7GRR7ETYFX6J9X68NS guard as the kqv dump above.
    const char* oproj_env = std::getenv("VT_KOLIBRI11_U3_DUMP");
    std::FILE* df = oproj_env != nullptr ? std::fopen(oproj_env, "a") : nullptr;
    if (df != nullptr) {
      char op_tag[64];
      U3Tag(op_tag, sizeof(op_tag), "oproj_pos0", layer);
      const int64_t on = t * p.hidden_size;  // all query rows, pos-major
      for (int64_t i = 0; i < on; ++i) {
        const float oproj_val = o.t().dtype == DType::kF32
                    ? static_cast<const float*>(o.ptr())[i]
                    : vt::BF16ToF32(static_cast<const uint16_t*>(o.ptr())[i]);
        std::fprintf(df, "%lld\t%s\tL%lld\t%lld\t%.9g\n", static_cast<long long>(g_u3_decode), op_tag,
                     static_cast<long long>(layer), (long long)i, (double)oproj_val);
      }
      std::fclose(df);
    }
  }
  return o;
}

// Kolibri-1.1 dense-prefix FFN (mlp_only_layers): one unsplit gate/up/down,
// SiLU-and-mul, in place of the MoE tower. The GGUF names ffn_gate/up/down.
DBuf DenseBlock(Dev d, const Kolibri1LayerWeights& lw, const Tensor& x,
                int64_t t) {
  DBuf g = LinearBT(d, x, lw.dense_gate, t, DType::kBF16, "dense_gate");
  DBuf u = LinearBT(d, x, lw.dense_up, t, DType::kBF16, "dense_up");
  DBuf a(d, DType::kBF16, {t, BTOutN(lw.dense_up)});
  vt::MoeSiluMul(d.q, a.t(), g.t(), u.t());
  return LinearBT(d, a.t(), lw.dense_down, t, DType::kBF16, "dense_down");
}

// f32 SiLU-and-mul, the oracle's op on the f32 stream (the hermetic dense
// and tower gates prove the exact form: x/(1+e^-x) * y, kolibri1.cpp:497-540).
//
// The expf seed (2026-12-03 MoE-tower wave): the pinned oracle computes silu
// through ggml's VECTORIZED expf — ggml_v_expf(float32x4_t), the Arm
// optimized-computing polynomial at ggml-cpu/vec.h:1184-1222 @ 5f4d22289 —
// NOT libm expf. The two disagree at 1-ULP class on ~12% of inputs; the
// oracle's ggml_vec_swiglu_f32 then multiplies silu(x)*g per element
// (vec.cpp:500-536). A naive std::exp form leaves a 439/3584 1-ULP band on
// the L0 dense swiglu at decode j0 (and 574/2560 on ffn_out), exactly the
// sub-ULP seed the tap-free logits instrument traced to the tower. The
// scalar transcription below is lane-wise identical to the NEON kernel
// (every operation a single f32 op, explicit fmaf where the NEON uses
// vfma/vfms); bitwise 0/3584 vs the oracle decode tap and 0/3584 vs the
// chunk-1 prefill tap (u3dump evidence 2026-12-03).
static float Kolibri11GgmlVExpfF32(float x) {
  const float r = 0x1.8p23f;
  const float z = fmaf(x, 0x1.715476p+0f, r);
  const float n = z - r;
  const float b = fmaf(-n, 0x1.7f7d1cp-20f, fmaf(-n, 0x1.62e4p-1f, x));
  uint32_t zu;
  std::memcpy(&zu, &z, 4);
  const uint32_t e = zu << 23;
  float k;
  {
    const uint32_t kb = e + 0x3f800000u;
    std::memcpy(&k, &kb, 4);
  }
  const bool c = std::fabs(n) > 126.0f;
  const float u = b * b;
  const float inner1 = fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f);
  const float inner2 = fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f);
  const float mid = fmaf(inner2, u, inner1);
  const float j = fmaf(mid, u, 0x1.ffffecp-1f * b);
  if (!c) return fmaf(k, j, k);
  const uint32_t d = (n <= 0.0f ? 0x82000000u : 0u);
  float s1;
  {
    const uint32_t sb = d + 0x7f000000u;
    std::memcpy(&s1, &sb, 4);
  }
  float s2;
  {
    const uint32_t s2b = e - d;
    std::memcpy(&s2, &s2b, 4);
  }
  if (std::fabs(n) > 192.0f) return s1 * s1;
  if (c) return fmaf(s2, j, s2) * s1;
  return fmaf(k, k, j);
}

void SiluMulF32(const float* g, const float* u, float* a, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    const float v = g[i];
    a[i] = (v / (1.0F + Kolibri11GgmlVExpfF32(-v))) * u[i];
  }
}


// Kolibri-1.1 U3 dense prefix, the f32-graph mirror: f32 activations over
// the STORED quantized gate/up/down through vt::MatmulBTQuant, f32 SiLU-mul,
// bf16 out so the residual stream is untouched.
DBuf DenseBlockF32(Dev d, const Kolibri1LayerWeights& lw, const Tensor& x,
                   int64_t t, bool f32_out = false) {
  DBuf x32(d, DType::kF32, {t, x.shape[1]});
  const Tensor& xin = x.dtype == DType::kF32
      ? x
      : (vt::CastF32(d.q, x32.t(), x), x32.t());
  // Dump-gated: the U3Dump writes below only fire with VT_KOLIBRI11_U3_DUMP
  // set, so the Downloads here must not run without it either.
  const bool u3_dense_dump = U3DumpLayerOn(g_u3_layer) &&
                             std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr;
  const int64_t ng = t * BTOutN(lw.dense_gate);
  const int64_t nd = t * BTOutN(lw.dense_down);
  static std::vector<float> cg, cu, ca, co;
  DBuf g = LinearBT(d, xin, lw.dense_gate, t, DType::kF32, "dense_gate");
  if (u3_dense_dump) { cg.resize(static_cast<size_t>(ng)); g.Download(d, cg.data()); }
  DBuf u = LinearBT(d, xin, lw.dense_up, t, DType::kF32, "dense_up");
  if (u3_dense_dump) { cu.resize(static_cast<size_t>(ng)); u.Download(d, cu.data()); }
  DBuf a(d, DType::kF32, {t, BTOutN(lw.dense_up)});
  SiluMulF32(static_cast<const float*>(g.ptr()),
             static_cast<const float*>(u.ptr()),
             static_cast<float*>(a.ptr()), t * BTOutN(lw.dense_up));
  if (u3_dense_dump) { ca.resize(static_cast<size_t>(ng));
    std::memcpy(ca.data(), a.ptr(), static_cast<size_t>(ng) * 4); }
  DBuf o = LinearBT(d, a.t(), lw.dense_down, t, DType::kF32, "dense_down");
  if (u3_dense_dump) { co.resize(static_cast<size_t>(nd)); o.Download(d, co.data()); }
  if (u3_dense_dump) {
    Tensor gt = dense_attn::MakeTensor(cg.data(), DType::kF32, d.q.device, {t, BTOutN(lw.dense_gate)});
    U3Dump("dense_gate", g_u3_layer, gt, ng);
    Tensor ut = dense_attn::MakeTensor(cu.data(), DType::kF32, d.q.device, {t, BTOutN(lw.dense_up)});
    U3Dump("dense_up", g_u3_layer, ut, ng);
    Tensor at = dense_attn::MakeTensor(ca.data(), DType::kF32, d.q.device, {t, BTOutN(lw.dense_up)});
    U3Dump("dense_swiglu", g_u3_layer, at, ng);
    Tensor ot = dense_attn::MakeTensor(co.data(), DType::kF32, d.q.device, {t, BTOutN(lw.dense_down)});
    U3Dump("dense_out", g_u3_layer, ot, nd);
  }
  if (f32_out) return o;  // the f32-residual arm keeps the oracle's f32 leg
  DBuf out(d, DType::kBF16, {t, BTOutN(lw.dense_down)});
  vt::CastBf16(d.q, out.t(), o.t());
  return out;
}

// ── MoE block (kolibri1.py:126-207) ─────────────────────────────────────────

// SCRATCH DEBUG (layer-1 moe localization, defined after StageDump below;
// forward-declared here because MoeBlock calls it):
void RouteDump(int64_t layer, const std::vector<float>& logits,
               const Kolibri1HostRouting& route, int64_t t, int64_t e,
               int64_t top_k);

DBuf MoeBlock(Dev d, const Kolibri1MoeWeights& w, const Kolibri1Params& p,
              const Tensor& dhn, int64_t t, int64_t layer) {
  const int64_t h = p.hidden_size;
  const int64_t e = p.num_experts;
  const int64_t top_k = p.num_experts_per_tok;
  const int64_t inter = p.moe_intermediate_size;

  // Router logits, f32 (:171-177).
  DBuf dlog = LinearBTRaw(d, dhn, w.router_gate, t, DType::kF32, "router");
  std::vector<float> logits(static_cast<size_t>(t * e));
  {
    prof::Scope prof("moe_d2h");
    dlog.Download(d, logits.data());
  }
  std::vector<float> bias(static_cast<size_t>(e));
  {
    prof::Scope prof("moe_d2h");
    Tensor bt = ResidentWeight(d, w.e_score_correction_bias, {e});
    vt::Backend& be = vt::GetBackend(d.q.device.type);
    be.Copy(d.q, bias.data(), bt.data, static_cast<size_t>(e) * sizeof(float));
    be.Synchronize(d.q);
  }

  if (std::getenv("VT_KOLIBRI1_TT_STAGE_DUMP") != nullptr) {
    static std::set<int64_t> seen;
    if (!seen.count(layer)) {
      seen.insert(layer);
      Tensor bt3 = ResidentWeight(d, w.router_gate, {e, h});
      const auto* bf3 = reinterpret_cast<const uint16_t*>(bt3.data);
      uint32_t hh = 2166136261u;
      double ss = 0;
      for (int64_t i = 0; i < e * h; ++i) {
        hh = (hh ^ bf3[i]) * 16777619u;
        uint32_t u = static_cast<uint32_t>(bf3[i]) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        ss += f;
      }
      std::fprintf(stderr, "[STAGE][CPU] router_gate hash=%08x sum=%.4f\n",
                   hh, ss);
      // Host reference logits from the same dhn + router_gate bytes.
      const int64_t hk2 = w.router_gate.shape[1];
      std::vector<uint8_t> xb(static_cast<size_t>(t) * hk2 * 2);
      std::memcpy(xb.data(), dhn.data, xb.size());
      const auto* xb16 = reinterpret_cast<const uint16_t*>(xb.data());
      std::vector<float> href(static_cast<size_t>(t) * e, 0.f);
      for (int64_t n0 = 0; n0 < e; ++n0) {
        const auto* wr =
            reinterpret_cast<const uint16_t*>(bt3.data) +
            static_cast<size_t>(n0) * hk2;
        for (int64_t i = 0; i < t; ++i) {
          double acc = 0;
          for (int64_t k = 0; k < hk2; ++k) {
            auto dec = [](uint16_t b) {
              uint32_t u = static_cast<uint32_t>(b) << 16;
              float f;
              std::memcpy(&f, &u, 4);
              return static_cast<double>(f);
            };
            acc += dec(wr[k]) * dec(xb16[static_cast<size_t>(i) * hk2 + k]);
          }
          href[static_cast<size_t>(i) * e + n0] = static_cast<float>(acc);
        }
      }
      double madd = 0, mlog = 0;
      for (size_t k = 0; k < href.size(); ++k) {
        madd = std::max(madd, std::fabs(static_cast<double>(href[k]) -
                                        static_cast<double>(logits[k])));
        mlog = std::max(
            mlog,
            std::fabs(static_cast<double>(href[k]) -
                      static_cast<double>(g_kolibri1_dbg_route_logits.empty()
                                              ? 0.f
                                              : href[k])));
      }
      std::fprintf(stderr, "[STAGE][CPU] router_href maxdiff_dev=%.6f\n",
                   madd);
    }
  }
  Kolibri1HostRouting route;
  {
    prof::Scope prof("moe_topk");
    route = SigmoidLogitAddRouting(logits, bias, t, e, top_k);
  }
  RouteDump(layer, logits, route, t, e, top_k);

  DBuf dtw(d, DType::kF32, {t, top_k},
           const_cast<float*>(route.weights.data()));
  DBuf dtid(d, DType::kI32, {t, top_k},
            const_cast<int32_t*>(route.ids.data()));
  // Shared expert: UNGATED, always added (:146-188).
  DBuf shared = ExpertMlp(d, w.shared_experts, dhn, t,
                          p.shared_expert_intermediate_size, "shared");
  StageDump("moe_shared", layer, shared, d);

  // Routed experts: the CPU-reference per-expert gather/scatter loop (the
  // mimo-v2 MoeBlock pattern), restructured for dispatch batching
  // (row MODEL-TEXT-kolibri-1, stage (a) of the GEMV-overhead restructure).
  // The gather order, the per-expert token/slot mapping, the per-row GEMV
  // math (same MatmulOneChunk kernel, same sequential-over-K accumulation)
  // and the scatter are EXACTLY the per-expert loop's; the only change is
  // which pool dispatch carries the rows: all active experts' gate+up GEMVs
  // ride ONE vt::MatmulBTBatch, the down GEMVs another (2 kicks/layer
  // instead of 18). BIT-IDENTICAL by construction; gated byte-for-byte by
  // tests/vt/test_ops_matmul_batch.cpp.
  prof::Scope prof_glue("moe_glue");
  // Same-binary A/B for the dispatch batching (see BatchGemvOn). OFF restores
  // the per-expert loop byte-for-byte.
  const bool kBatchGemv = BatchGemvOn();
  DBuf expert_out(d, DType::kBF16, {t, top_k, h});
  expert_out.Zero(d);
  if (!kBatchGemv) {
    // The CPU-reference per-expert gather/scatter loop (the mimo-v2 MoeBlock
    // pattern), unchanged.
    for (int64_t ex = 0; ex < e; ++ex) {
      std::vector<int32_t> token_rows;
      std::vector<int32_t> slot_rows;
      for (int64_t i = 0; i < t; ++i) {
        for (int64_t kk = 0; kk < top_k; ++kk) {
          const int64_t idx = i * top_k + kk;
          if (route.ids[static_cast<size_t>(idx)] == static_cast<int32_t>(ex)) {
            token_rows.push_back(static_cast<int32_t>(i));
            slot_rows.push_back(static_cast<int32_t>(idx));
            break;
          }
        }
      }
      if (token_rows.empty()) continue;
      const int64_t ne = static_cast<int64_t>(token_rows.size());
      DBuf gathered(d, DType::kBF16, {ne, h});
      {
        const size_t rb = static_cast<size_t>(h) * vt::SizeOf(DType::kBF16);
        auto* dp = static_cast<char*>(gathered.ptr());
        prof::Scope prof_gather("moe_gather");  // the row-wise gather Copy below
        const auto* sp = static_cast<const char*>(dhn.data);
        for (size_t s = 0; s < token_rows.size(); ++s)
          d.b.Copy(d.q, dp + s * rb,
                   sp + static_cast<size_t>(token_rows[s]) * rb, rb);
      }
      DBuf o = ExpertMlp(d, w.experts[static_cast<size_t>(ex)], gathered.t(),
                         ne, inter, "routed");
      prof::Scope prof_scatter("moe_scatter");
      for (int64_t i = 0; i < ne; ++i) {
        d.b.Copy(d.q,
                 static_cast<char*>(expert_out.ptr()) +
                     static_cast<size_t>(slot_rows[static_cast<size_t>(i)]) *
                         static_cast<size_t>(h) * vt::SizeOf(DType::kBF16),
                 static_cast<const char*>(o.ptr()) +
                     static_cast<size_t>(i) * static_cast<size_t>(h) *
                         vt::SizeOf(DType::kBF16),
                 static_cast<size_t>(h) * vt::SizeOf(DType::kBF16));
      }
    }
  } else {
  // Routed experts: the CPU-reference per-expert gather/scatter loop (the
  // mimo-v2 MoeBlock pattern), restructured for dispatch batching
  // (row MODEL-TEXT-kolibri-1, stage (a) of the GEMV-overhead restructure).
  // The gather order, the per-expert token/slot mapping, the per-row GEMV
  // math (same MatmulOneChunk kernel, same sequential-over-K accumulation)
  // and the scatter are EXACTLY the per-expert loop's; the only change is
  // which pool dispatch carries the rows: all active experts' gate+up GEMVs
  // ride ONE vt::MatmulBTBatch, the down GEMVs another (2 kicks/layer
  // instead of 18). BIT-IDENTICAL by construction; gated byte-for-byte by
  // tests/vt/test_ops_matmul_batch.cpp.
  struct RoutedRun {
    int64_t ex;
    std::vector<int32_t> token_rows;
    std::vector<int32_t> slot_rows;
    int64_t row0;  // this run's rows inside the batched gather/act/out buffers
  };
  std::vector<RoutedRun> runs;
  int64_t total_rows = 0;
  for (int64_t ex = 0; ex < e; ++ex) {
    RoutedRun run;
    run.ex = ex;
    for (int64_t i = 0; i < t; ++i) {
      for (int64_t kk = 0; kk < top_k; ++kk) {
        const int64_t idx = i * top_k + kk;
        if (route.ids[static_cast<size_t>(idx)] == static_cast<int32_t>(ex)) {
          run.token_rows.push_back(static_cast<int32_t>(i));
          run.slot_rows.push_back(static_cast<int32_t>(idx));
          break;
        }
      }
    }
    if (run.token_rows.empty()) continue;
    run.row0 = total_rows;
    total_rows += static_cast<int64_t>(run.token_rows.size());
    runs.push_back(std::move(run));
  }
  if (!runs.empty()) {
    // A rank-2 row slice [nrows, cols] of `src` starting at `row0`. Views
    // only — the underlying DBuf owns the bytes and outlives the batch call.
    auto rows_view = [](const Tensor& src, int64_t row0, int64_t nrows) {
      Tensor v = src;
      v.rank = 2;
      v.shape[0] = nrows;
      v.shape[1] = src.shape[1];
      v.stride[0] = src.stride[0];
      v.stride[1] = src.stride[1];
      v.data = static_cast<char*>(v.data) +
               row0 * src.stride[0] * vt::SizeOf(src.dtype);
      return v;
    };

    DBuf gathered(d, DType::kBF16, {total_rows, h});
    for (const RoutedRun& run : runs) {
      const size_t rb = static_cast<size_t>(h) * vt::SizeOf(DType::kBF16);
      auto* dp = static_cast<char*>(gathered.ptr()) +
                 static_cast<size_t>(run.row0) * rb;
      const auto* sp = static_cast<const char*>(dhn.data);
      for (size_t s = 0; s < run.token_rows.size(); ++s)
        d.b.Copy(d.q, dp + s * rb,
                 sp + static_cast<size_t>(run.token_rows[s]) * rb, rb);
    }

    // Resolve every active expert's weights BEFORE the first batch call: the
    // dequant-cache leases must outlive both dispatches.
    std::vector<ResolvedBT> wg, wu, wd;
    wg.reserve(runs.size());
    wu.reserve(runs.size());
    wd.reserve(runs.size());
    for (const RoutedRun& run : runs) {
      const Kolibri1ExpertWeights& exw = w.experts[static_cast<size_t>(run.ex)];
      wg.push_back(ResolveBT(d, exw.gate_proj));
      wu.push_back(ResolveBT(d, exw.up_proj));
      wd.push_back(ResolveBT(d, exw.down_proj));
    }

    DBuf gout(d, DType::kBF16, {total_rows, inter});
    DBuf uout(d, DType::kBF16, {total_rows, inter});
    {
      std::vector<Tensor> ag, au, og, ou;
      ag.reserve(runs.size());
      au.reserve(runs.size());
      og.reserve(runs.size());
      ou.reserve(runs.size());
      std::vector<vt::MatmulBTJob> jobs;
      jobs.reserve(runs.size() * 2);
      uint64_t elems = 0;
      for (size_t i = 0; i < runs.size(); ++i) {
        const int64_t ne =
            static_cast<int64_t>(runs[i].token_rows.size());
        ag.push_back(rows_view(gathered.t(), runs[i].row0, ne));
        au.push_back(rows_view(gathered.t(), runs[i].row0, ne));
        og.push_back(rows_view(gout.t(), runs[i].row0, ne));
        ou.push_back(rows_view(uout.t(), runs[i].row0, ne));
        jobs.push_back({&og.back(), &ag.back(), &wg[i].wt});
        jobs.push_back({&ou.back(), &au.back(), &wu[i].wt});
        elems += static_cast<uint64_t>(ne) * inter * h;
      }
      gemvprof::Call gc("routed_gate", elems);  // gate+up share the dispatch
      vt::MatmulBTBatch(d.q, jobs.data(), static_cast<int64_t>(jobs.size()));
    }

    // silu(x @ gate^T) * (x @ up^T) per expert run — the same MoeSiluMul on
    // the same operand rows as the per-expert loop, one call per run.
    DBuf act(d, DType::kBF16, {total_rows, inter});
    for (RoutedRun& run : runs) {
      const int64_t ne = static_cast<int64_t>(run.token_rows.size());
      Tensor ag = rows_view(gout.t(), run.row0, ne);
      Tensor au = rows_view(uout.t(), run.row0, ne);
      Tensor aa = rows_view(act.t(), run.row0, ne);
      prof::Scope prof_silu("moe_silu_mul");
      vt::MoeSiluMul(d.q, aa, ag, au);
    }

    DBuf dout(d, DType::kBF16, {total_rows, h});
    {
      std::vector<Tensor> aa, od;
      aa.reserve(runs.size());
      od.reserve(runs.size());
      std::vector<vt::MatmulBTJob> jobs;
      jobs.reserve(runs.size());
      uint64_t elems = 0;
      for (size_t i = 0; i < runs.size(); ++i) {
        const int64_t ne =
            static_cast<int64_t>(runs[i].token_rows.size());
        aa.push_back(rows_view(act.t(), runs[i].row0, ne));
        od.push_back(rows_view(dout.t(), runs[i].row0, ne));
        jobs.push_back({&od.back(), &aa.back(), &wd[i].wt});
        elems += static_cast<uint64_t>(ne) * inter * h;
      }
      gemvprof::Call gc("routed_down", elems);
      vt::MatmulBTBatch(d.q, jobs.data(), static_cast<int64_t>(jobs.size()));
    }

    // Scatter each run's rows to their (token, top-k) slots — unchanged.
    for (const RoutedRun& run : runs) {
      prof::Scope prof_scatter("moe_scatter");
      for (int64_t i = 0; i < static_cast<int64_t>(run.slot_rows.size()); ++i) {
        d.b.Copy(d.q,
                 static_cast<char*>(expert_out.ptr()) +
                     static_cast<size_t>(run.slot_rows[static_cast<size_t>(i)]) *
                         static_cast<size_t>(h) * vt::SizeOf(DType::kBF16),
                 static_cast<const char*>(dout.ptr()) +
                     static_cast<size_t>(run.row0 + i) *
                         static_cast<size_t>(h) * vt::SizeOf(DType::kBF16),
                 static_cast<size_t>(h) * vt::SizeOf(DType::kBF16));
      }
    }
  }
  }  // kBatchGemv batched path

  // Weighted combine + the always-added shared term. routed_scale 1.0: the
  // router weights ARE the mixture weights (no renormalisation, no scaling).
  DBuf out(d, DType::kBF16, {t, h});
  Tensor shared_t = shared.t();
  prof::Scope prof_combine("moe_combine");
  vt::MoeCombine(d.q, out.t(), expert_out.t(), dtw.t(), &shared_t,
                 /*routed_scale=*/1.0f);
  return out;
}

// Kolibri-1.1 U3 MoE, the f32-graph mirror of the pinned oracle
// (llama.cpp 5f4d22289 kolibri1.cpp:440-540). The routed and shared experts
// project through vt::MatmulBTQuant on the STORED quantized towers — the
// seam tests/vllm/models/test_kolibri11_moe_tower.cpp proves at ULP against
// the oracle taps; the router dot, bias add, sigmoid gating, SiLU-mul and
// the weighted combine run in f32 with the oracle's own accumulation order.
// In and out stay bf16 so the residual stream is untouched; when the Owed
// loader-side dequant-at-use fix replaces the weight source, only the
// loader's residency changes — this seam stays.
DBuf MoeBlockF32(Dev d, const Kolibri1MoeWeights& w, const Kolibri1Params& p,
                 const Tensor& dhn, int64_t t, int64_t layer,
                 bool u3_f32_out = false) {
  const int64_t h = p.hidden_size;
  const int64_t e = p.num_experts;
  const int64_t top_k = p.num_experts_per_tok;
  const int64_t inter = p.moe_intermediate_size;
  const int64_t sinter = p.shared_expert_intermediate_size;

  // f32 activation copy: bf16 values are f32-exact, so the cast is lossless.
  // When dhn is ALREADY f32 (the full-f32 residual arm) x32 is never filled,
  // so the projections must read dhn — reading the empty x32 left the whole
  // expert tower computing on uninitialized pool memory (the f32-chain
  // divergence this lane chased: logits fine, experts ~1000x small).
  DBuf x32(d, DType::kF32, dhn.dtype == DType::kF32 ? std::vector<int64_t>{}
                                                    : std::vector<int64_t>{t, h});
  const Tensor& xf = dhn.dtype == DType::kF32 ? dhn : [&] {
    vt::CastF32(d.q, x32.t(), dhn);
    return x32.t();
  }();

  // Router logits: the stored F32 gate with the ggml_vec_dot_f32 accumulation
  // order (ggml/src/ggml-cpu/vec.cpp:8-129 at 5f4d22289, non-SVE NEON arm:
  // STEP16/EPR4/ARR4 four lane-wise vector accumulators with vfma, pairwise
  // reduce sum0+=sum2/sum1+=sum3/sum0+=sum1, vaddvq_f32, then the f32 tail
  // vec.cpp:125-127). ONE ARM for every t: the pinned build undefines
  // GGML_USE_LLAMAFILE because __ARM_FEATURE_MATMUL_INT8 is on
  // (ggml-cpu.c:47-48), so llamafile_sgemm/tinyBLAS is never compiled into
  // the mul_mat dispatch and the decode vec_dot form covers prefill too
  // (live probes: ggml_cpu_has_llamafile()==0 on both pinned builds;
  // /tmp/kolibri11-u3-oracle-tap/router_prefill_ab.cpp: live mul_mat ==
  // vec_dot transcription 8064/8064 at t=1..6, tinyBLAS transcription
  // 563/8064). The previous four-scalar-accumulator form here mixed each
  // group's four lanes into one accumulator — 185/200 mismatches vs the live
  // symbol on adversarial inputs (router_dot_ab.cpp).
  Tensor rt = ResidentWeight(d, w.router_gate, {e, h});
  const auto* rw = static_cast<const float*>(rt.data);
  const auto* xh = static_cast<const float*>(xf.data);
  std::vector<float> logits(static_cast<size_t>(t) * e);
  for (int64_t i = 0; i < t; ++i) {
    const float* xr = xh + i * h;
    for (int64_t n = 0; n < e; ++n)
      logits[static_cast<size_t>(i) * e + n] =
          Kolibri11RouterDotGgmlF32(xr, rw + n * h, h);
  }
  std::vector<float> bias(static_cast<size_t>(e));
  {
    prof::Scope prof("moe_d2h");
    Tensor bt = ResidentWeight(d, w.e_score_correction_bias, {e});
    vt::Backend& be = vt::GetBackend(d.q.device.type);
    be.Copy(d.q, bias.data(), bt.data, static_cast<size_t>(e) * sizeof(float));
    be.Synchronize(d.q);
  }
  Kolibri1HostRouting route;
  {
    prof::Scope prof("moe_topk");
    route = SigmoidLogitAddRouting(logits, bias, t, e, top_k);
  }
  RouteDump(layer, logits, route, t, e, top_k);

  // Shared expert: UNGATED, always added (kolibri1.cpp:494-509). f32
  // interior over the stored-quant shared projections.
  DBuf sg =
      LinearBT(d, xf, w.shared_experts.gate_proj, t, DType::kF32,
               "moe_shared_gate");
  DBuf su =
      LinearBT(d, xf, w.shared_experts.up_proj, t, DType::kF32,
               "moe_shared_up");
  DBuf sa(d, DType::kF32, {t, sinter});
  SiluMulF32(static_cast<const float*>(sg.ptr()),
             static_cast<const float*>(su.ptr()),
             static_cast<float*>(sa.ptr()), t * sinter);
  DBuf sdown =
      LinearBT(d, sa.t(), w.shared_experts.down_proj, t, DType::kF32,
               "moe_shared_down");

  // Routed experts: one selected expert at a time, in the routing's own
  // descending-score order (the oracle's raw argsort order the hermetic
  // gate pins), each projection through MatmulBTQuant with f32 activations.
  DBuf out32(d, DType::kF32, {t, h});
  out32.Zero(d);
  // SCRATCH AUDIT TAP (VT_KOLIBRI11_U3_DUMP): the routed-only sum, so the
  // oracle's ffn_moe_out-2 (routed, pre-shared) is comparable directly.
  const bool u3_audit = std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr;
  DBuf routed32(d, DType::kF32, u3_audit ? std::vector<int64_t>{t, h}
                                         : std::vector<int64_t>{});
  if (u3_audit) routed32.Zero(d);
  auto row_view = [](const Tensor& src, int64_t row) {
    Tensor v = src;
    v.shape[0] = 1;
    v.data = static_cast<char*>(v.data) +
             row * v.stride[0] * vt::SizeOf(src.dtype);
    return v;
  };
  for (int64_t i = 0; i < t; ++i) {
    for (int64_t kk = 0; kk < top_k; ++kk) {
      const size_t slot = static_cast<size_t>(i * top_k + kk);
      const int64_t id = route.ids[slot];
      const float weight = route.weights[slot];
      const Kolibri1ExpertWeights& ex = w.experts[static_cast<size_t>(id)];
      DBuf g = LinearBT(d, row_view(xf, i), ex.gate_proj, 1, DType::kF32,
                        "routed_gate");
      DBuf u = LinearBT(d, row_view(xf, i), ex.up_proj, 1, DType::kF32,
                        "routed_up");
      DBuf a(d, DType::kF32, {1, inter});
      SiluMulF32(static_cast<const float*>(g.ptr()),
                 static_cast<const float*>(u.ptr()),
                 static_cast<float*>(a.ptr()), inter);
      DBuf dwn = LinearBT(d, a.t(), ex.down_proj, 1, DType::kF32,
                          "routed_down");
      const auto* dr = static_cast<const float*>(dwn.ptr());
      // PER-SLOT ROUTED DUMP (the kolibri11-u3 L49 finale bisect): gate/up/
      // swiglu/down per routed slot, idx = slot*inter + row, so the oracle's
      // ffn_moe_gate/up/swiglu/down/weighted-<L> taps (storage idx =
      // slot*ne0 + row) compare bitwise per stage. Write-time style, the
      // dump env + dec cap gate the same audit family.
      if (u3_audit && U3DumpLayerOn(layer) && g_u3_decode >= 1 &&
          g_u3_decode <= U3DecCap(10)) {
        auto slot_tensor = [&](const DBuf& b, int64_t n) {
          return dense_attn::MakeTensor(const_cast<void*>(b.ptr()),
                                        DType::kF32, d.q.device, {1, n});
        };
        char stag[64], rtag[128];
        std::snprintf(stag, sizeof(stag), "routed_gate_s%zu", slot);
        U3Tag(rtag, sizeof(rtag), stag, layer);
        U3Dump(rtag, layer, slot_tensor(g, inter), inter);
        std::snprintf(stag, sizeof(stag), "routed_up_s%zu", slot);
        U3Tag(rtag, sizeof(rtag), stag, layer);
        U3Dump(rtag, layer, slot_tensor(u, inter), inter);
        std::snprintf(stag, sizeof(stag), "routed_swiglu_s%zu", slot);
        U3Tag(rtag, sizeof(rtag), stag, layer);
        U3Dump(rtag, layer, slot_tensor(a, inter), inter);
        std::snprintf(stag, sizeof(stag), "routed_down_s%zu", slot);
        U3Tag(rtag, sizeof(rtag), stag, layer);
        U3Dump(rtag, layer, slot_tensor(dwn, inter), inter);
        std::snprintf(stag, sizeof(stag), "routed_weight_s%zu", slot);
        U3Tag(rtag, sizeof(rtag), stag, layer);
        Tensor wt = dense_attn::MakeTensor(const_cast<float*>(&weight),
                                           DType::kF32, d.q.device, {1, 1});
        U3Dump(stag, layer, wt, 1);
        std::snprintf(stag, sizeof(stag), "routed_id_s%zu", slot);
        U3Tag(rtag, sizeof(rtag), stag, layer);
        float idf = static_cast<float>(id);
        Tensor it = dense_attn::MakeTensor(&idf, DType::kF32, d.q.device,
                                           {1, 1});
        U3Dump(rtag, layer, it, 1);
      }
      auto* orow = static_cast<float*>(out32.ptr()) + i * h;
      auto* rrow = u3_audit ? static_cast<float*>(routed32.ptr()) + i * h
                            : nullptr;
      for (int64_t j = 0; j < h; ++j) {
        orow[j] += weight * dr[j];
        if (rrow != nullptr) rrow[j] += weight * dr[j];
      }
    }
    // The shared term joins AFTER the routed sum (kolibri1.cpp:510-520).
    const auto* sr = static_cast<const float*>(sdown.ptr()) + i * h;
    auto* orow = static_cast<float*>(out32.ptr()) + i * h;
    for (int64_t j = 0; j < h; ++j) orow[j] += sr[j];
  }

  if (layer == 2 || U3DumpLayerOn(layer)) {
    // NOTE: read AFTER the router dot — a tap read straight after CastF32
    // races the pool thread and has already produced one false finding here
    // (PROCESS 2026-11-26). The dot's host read is the sync point.
    // CHANNEL SEMANTICS (2026-12-03 router-wave adjudication, PROCESS):
    // moe_ffn_inp is an ALIASED decode channel — its dump contradicts both
    // the moe_logits channel and the bitwise-exact moe_shared result, so it
    // is VOID for per-element mismatch claims; only exact matches through it
    // count. On the oracle side ffn_inp is the MoE INPUT (= moe_logits.in),
    // NOT the post-norm output, and the oracle attn_norm taps are fused
    // RmsNorm+MUL nodes whose OUT aliases their IN. Use moe_logits and
    // moe_shared (both validated) for any MoE-stage comparison.
    char mtag[64];
    U3Tag(mtag, sizeof(mtag), "moe_ffn_inp", layer);
    U3Dump(mtag, layer, xf, t * h);
    Tensor lt = dense_attn::MakeTensor(logits.data(), DType::kF32, d.q.device,
                                       {t, e});
    U3Tag(mtag, sizeof(mtag), "moe_logits", layer);
    U3Dump(mtag, layer, lt, t * e);
    if (u3_audit) {
      U3Tag(mtag, sizeof(mtag), "moe_routed", layer);
      U3Dump(mtag, layer, routed32.t(), t * h);
    }
    U3Tag(mtag, sizeof(mtag), "moe_shared", layer);
    U3Dump(mtag, layer, sdown.t(), t * h);
    U3Tag(mtag, sizeof(mtag), "moe_out32", layer);
    U3Dump(mtag, layer, out32.t(), t * h);
  }

  if (u3_f32_out) return out32;  // the f32-residual arm keeps the f32 leg
  DBuf out(d, DType::kBF16, {t, h});
  vt::CastBf16(d.q, out.t(), out32.t());
  return out;
}

// SCRATCH DEBUG (layer-1 moe localization, same env as StageDump): the
// router's raw logits, top-k selection and weights per token — the
// discrete-selection leg of the OFF-vs-CPU stage diff.
void RouteDump(int64_t layer, const std::vector<float>& logits,
               const Kolibri1HostRouting& route, int64_t t, int64_t e,
               int64_t top_k) {
  if (std::getenv("VT_KOLIBRI1_TT_STAGE_DUMP") == nullptr) return;
  for (int64_t i = 0; i < t; ++i) {
    double ls = 0;
    for (int64_t j = 0; j < e; ++j)
      ls += logits[static_cast<size_t>(i * e + j)];
    std::string ids, ws;
    for (int64_t k = 0; k < top_k; ++k) {
      const size_t idx = static_cast<size_t>(i * top_k + k);
      ids += (k ? "," : "") + std::to_string(route.ids[idx]);
      ws += (k ? "," : "") +
            [](float v) {
              char b[32];
              std::snprintf(b, sizeof b, "%.6f", v);
              return std::string(b);
            }(route.weights[idx]);
    }
    std::fprintf(stderr,
                 "[STAGE][CPU] L%lld route tok=%lld logit_sum=%.6f ids=[%s] "
                 "w=[%s]\n",
                 static_cast<long long>(layer), static_cast<long long>(i), ls,
                 ids.c_str(), ws.c_str());
  }
  g_kolibri1_dbg_route_logits = logits;
  g_kolibri1_dbg_route_layer = layer;
}

// SCRATCH MEASUREMENT INSTRUMENT (the f32-residual A/B; NOT for main).
// VT_KOLIBRI1_LAYER_DUMP=<file>: per-layer TSV of the four quantities the
// mistral.rs collaboration compares elementwise:
//   attn_out_pre_norm (the attention output, before the post-norm),
//   attn_post_norm, ffn_post_norm, and l_out (the residual stream at the end
//   of the block = res + moe_n), for positions {0, 5}, as
//   layer<TAB>quantity<TAB>position<TAB>hidden_index<TAB>value.
static void LayerDumpAll(Dev d, int64_t layer, DBuf& attn, DBuf& attn_n,
                         DBuf& moe_n, DBuf& res, DBuf& dh2, DBuf& moe,
                         int64_t t, int64_t h, const Tensor& emb) {
  const char* path = std::getenv("VT_KOLIBRI1_LAYER_DUMP");
  if (path == nullptr || path[0] == '\0') return;
  const size_t n = static_cast<size_t>(t) * static_cast<size_t>(h);
  auto widen = [](uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  auto read = [&](DBuf& buf, std::vector<float>& out) {
    const DType dt = buf.t().dtype;
    std::vector<uint8_t> tmp(n * vt::SizeOf(dt));
    buf.Download(d, tmp.data());
    out.resize(n);
    if (dt == DType::kBF16) {
      const auto* bf = reinterpret_cast<const uint16_t*>(tmp.data());
      for (size_t i = 0; i < n; ++i) out[i] = widen(bf[i]);
    } else {
      const auto* fp = reinterpret_cast<const float*>(tmp.data());
      for (size_t i = 0; i < n; ++i) out[i] = fp[i];
    }
  };
  std::vector<float> a, an, mn, r, d2, mo, e;
  read(attn, a);
  read(attn_n, an);
  read(moe_n, mn);
  read(res, r);
  read(dh2, d2);
  read(moe, mo);
  if (emb.dtype == DType::kF32 || emb.dtype == DType::kBF16) {
    const size_t en = static_cast<size_t>(t) * static_cast<size_t>(h);
    e.resize(en);
    for (size_t i = 0; i < en; ++i) {
      if (emb.dtype == DType::kF32) {
        e[i] = static_cast<const float*>(emb.data)[i];
      } else {
        e[i] = widen(static_cast<const uint16_t*>(emb.data)[i]);
      }
    }
  }
  static FILE* out = nullptr;
  static std::string open_path;
  if (out == nullptr || open_path != path) {
    if (out != nullptr) std::fclose(out);
    open_path = path;
    out = std::fopen(path, "w");
    VT_CHECK(out != nullptr,
             std::string("VT_KOLIBRI1_LAYER_DUMP: cannot open ") + path);
  }
  const int64_t ps[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  for (int pi = 0; pi < 2; ++pi) {
    const int64_t pos = ps[pi];
    if (pos >= t) continue;
    const size_t off = static_cast<size_t>(pos) * static_cast<size_t>(h);
    for (int64_t i = 0; i < h; ++i) {
      const size_t k = off + static_cast<size_t>(i);
      std::fprintf(out, "%lld\tattn_out_pre_norm\t%lld\t%lld\t%.9g\n",
                   (long long)layer, (long long)pos, (long long)i,
                   (double)a[k]);
      std::fprintf(out, "%lld\tattn_post_norm\t%lld\t%lld\t%.9g\n",
                   (long long)layer, (long long)pos, (long long)i,
                   (double)an[k]);
      std::fprintf(out, "%lld\tffn_post_norm\t%lld\t%lld\t%.9g\n",
                   (long long)layer, (long long)pos, (long long)i,
                   (double)mn[k]);
      std::fprintf(out, "%lld\tffn_inp\t%lld\t%lld\t%.9g\n",
                   (long long)layer, (long long)pos, (long long)i,
                   (double)d2[k]);
      std::fprintf(out, "%lld\tffn_moe_out\t%lld\t%lld\t%.9g\n",
                   (long long)layer, (long long)pos, (long long)i,
                   (double)mo[k]);
      if (layer == 0)
        std::fprintf(out, "%lld\temb\t%lld\t%lld\t%.9g\n",
                     (long long)layer, (long long)pos, (long long)i,
                     (double)e[k]);
      std::fprintf(out, "%lld\tl_out\t%lld\t%lld\t%.9g\n",
                   (long long)layer, (long long)pos, (long long)i,
                   (double)(r[k] + mn[k]));
    }
  }
  std::fflush(out);
}






}  // namespace

// Exported for the red-first test test_kolibri11_silu_ggml (vllm scope, like
// Kolibri11AddRmsNormF32 above).
void Kolibri11SiluMulGgmlF32(const float* g, const float* u, float* a,
                             int64_t n) {
  SiluMulF32(g, u, a, n);
}
float Kolibri11GgmlVExpfExportedF32(float x) { return Kolibri11GgmlVExpfF32(x); }
float Kolibri11SiluMulOneF32(float g) { return g / (1.0F + Kolibri11GgmlVExpfF32(-g)); }
// Exported for the red-first test test_kolibri11_router_dot_ggml: the MoE
// router dot mirrors ggml_vec_dot_f32 (non-SVE NEON, vec.cpp:8-129 at
// 5f4d22289). Every f32 op is a single op; the four vector-accumulator
// lanes and the pairwise reduce keep ggml's exact association, the leftover
// tail stays f32 (vec.cpp:125-127 — sumf is float in the SIMD path, not
// ggml_float).
float Kolibri11RouterDotGgmlF32(const float* x, const float* w, int64_t n) {
  float s[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                   {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const int64_t np = n & ~int64_t{15};
  for (int64_t k = 0; k < np; k += 16) {
    for (int j = 0; j < 4; ++j) {
      for (int l = 0; l < 4; ++l) {
        s[j][l] = std::fma(x[k + j * 4 + l], w[k + j * 4 + l], s[j][l]);
      }
    }
  }
  float L[4];
  for (int l = 0; l < 4; ++l) L[l] = (s[0][l] + s[2][l]) + (s[1][l] + s[3][l]);
  float sumf = (L[0] + L[1]) + (L[2] + L[3]);
  for (int64_t k = np; k < n; ++k) sumf += x[k] * w[k];
  return sumf;
}
// THE ONE COMPUTE-CLASS RULE (spec .agents/specs/kolibri1-bf16-arm.md §2).
// The class a site's bytes ride is the bf16-dot class iff EVERY conjunct
// holds:
//
//   * the RESOLVED weight is bf16-resident (the fp8 arm's DECODED bytes and
//     the plain bf16 arm's on-disk bytes are both bf16),
//   * the decode shape (t == 1),
//   * the output is bf16,
//   * the host proved FEAT_BF16 (the bf16-dot kernel exists), and
//   * the dequant cache is enabled (the fp8 arm's residency precondition; the
//     plain bf16 arm has no cache of its own and reads the SAME rule).
//
// It is a PURE function of those facts, so the gate can assert the SELECTION
// directly: on a host where the two classes produce the same bits, no number
// can see a class change at all.
Kolibri1ComputeClass SelectKolibri1ComputeClass(
    const Kolibri1ClassFacts& facts) {
  if (facts.weight_is_bf16 && facts.out_dtype == DType::kBF16 &&
      facts.bf16dot_available && facts.cache_enabled &&
      (facts.t == 1 || facts.verify_rows)) {
    return Kolibri1ComputeClass::kBf16Dot;
  }
  return Kolibri1ComputeClass::kF32Widen;
}

void SetKolibri1ComputeClassRecording(bool on) { g_record_classes = on; }
void ResetKolibri1ComputeClassRecords() { g_class_records.clear(); }
const std::map<std::string, Kolibri1ClassRecord>&
Kolibri1ComputeClassRecords() {
  return g_class_records;
}

// The class table, printed by the row's profile report (the PRODUCTION
// consumer of the recorder: `VT_KOLIBRI1_PROFILE=1` turns the recording on
// and this prints it). One line per site: the linear calls at that site and
// the calls that selected the bf16-dot class.
void ReportKolibri1ComputeClasses() {
  for (const auto& [site, record] : Kolibri1ComputeClassRecords()) {
    std::fprintf(stderr,
                 "[kolibri1-class] %-16s %8llu calls %8llu bf16-dot\n",
                 site.c_str(), static_cast<unsigned long long>(record.calls),
                 static_cast<unsigned long long>(record.bf16_dot_calls));
  }
}

DBuf DequantFp8BlockUncached(Dev d, const Fp8BlockWeight& w) {
  return DequantFp8Block(d, w);
}

ResolvedFp8Projection ResolveFp8Projection(Dev d, const Fp8BlockWeight& w,
                                          kolibri1_dequant_cache::Cache& cache) {
  Kolibri1Projection proj;
  proj.fp8_block = w;
  ResolvedBT r = ResolveBTWithCache(d, proj, cache);
  ResolvedFp8Projection out;
  out.cached = static_cast<bool>(r.dequant_lease);
  out.wt = r.wt;
  out.buf = std::move(r.wt_buf);
  return out;
}

ForwardLogits ForwardKolibri1Forward(
    const std::vector<int32_t>& token_ids, const std::vector<int32_t>& positions,
    const v1::CommonAttentionMetadata& attn_meta,
    const std::vector<PagedKvCache>& attn_kv, const Kolibri1Weights& weights,
    const MultiKvCacheIndex* multi_kv, vt::Queue& queue,
    const std::vector<int32_t>& logits_indices, bool spec_verify_rows) {
  VT_CHECK(queue.device.type == vt::DeviceType::kCPU, kGpuRefusal);
  // THE SPEC-VERIFY CLASS PIN (see VerifyRowsActive above): one uniform
  // verify step, every row in the decode class.
  const prof::VerifyRowsScope verify_scope{spec_verify_rows};
  if (std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr) ++g_u3_decode;
  const Kolibri1Params& p = weights.params;
  Dev d{vt::GetBackend(queue.device.type), queue};
  const int64_t t = static_cast<int64_t>(token_ids.size());
  const int64_t h = p.hidden_size;
  const int64_t vocab = p.vocab_size;

  VT_CHECK(t > 0, "kolibri1: empty token batch");
  // The row's PROFILE instrument turns the class recording on (once per
  // forward, not per linear call), so the class table the profile report
  // prints is a production reading of the compute-class rule and not a
  // test-only seam.
  if (prof::On()) SetKolibri1ComputeClassRecording(true);
  VT_CHECK(static_cast<int64_t>(positions.size()) == t,
           "kolibri1: positions size mismatch");
  VT_CHECK(static_cast<int64_t>(attn_meta.slot_mapping.size()) == t,
           "kolibri1: slot_mapping size mismatch");
  const double prof_t0 = prof::Now();

  // Embedding (bf16 table, [vocab, H] raw orientation).
  const bool f32_embed = p.indexer_top_k > 0 && weights.embed_tokens.dtype != DType::kBF16;
  DBuf hidden_buf(d, f32_embed ? DType::kF32 : DType::kBF16, {t, h});
  {
    DBuf ids(d, DType::kI32, {t}, const_cast<int32_t*>(token_ids.data()));
    Tensor tab = ResidentWeight(d, weights.embed_tokens, {vocab, h});
    vt::Embedding(d.q, hidden_buf.t(), tab, ids.t());
  }
  StageDump("emb", -2, hidden_buf, d);
  if (std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr && g_u3_decode <= U3DecCap(10))
    U3Dump("embed-0", -2, hidden_buf.t(), hidden_buf.t().shape[0] * hidden_buf.t().shape[1]);
  Tensor hidden = hidden_buf.t();
  // SCRATCH MEASUREMENT ARM (the f32-residual A/B; NOT for main):
  // VT_KOLIBRI1_F32_RESIDUAL=1 keeps the residual stream in f32 (the dtype
  // llama.cpp and the HF reference keep it in) instead of the model dtype.
  const bool f32_residual = [] {
    const char* v = std::getenv("VT_KOLIBRI1_F32_RESIDUAL");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
  }();
  // U3 f32-residual arm, L0-FIRST step-wise (VT_KOLIBRI11_U3_F32_LAYERS=N):
  // the leading N layers run the whole residual chain in f32 — embedding,
  // add-norms, attention output, dense FFN / MoE leg, post-norms — mirroring
  // the oracle's f32 graph, and the chain is then cast back to the model
  // dtype so layers N.. keep their recorded numerics byte-for-byte.
  const int64_t u3_f32_layers = [] {
    const char* v = std::getenv("VT_KOLIBRI11_U3_F32_LAYERS");
    return v != nullptr && v[0] != '\0' ? std::atoll(v) : int64_t{0};
  }();
  DBuf res(d, (f32_residual || u3_f32_layers > 0) ? DType::kF32 : DType::kBF16,
           {t, h});
  res.Zero(d);

  const float eps = static_cast<float>(p.rms_norm_eps);
  std::shared_ptr<void> hidden_hold;

  for (int64_t l = 0; l < p.num_hidden_layers; ++l) {
    const Kolibri1LayerWeights& lw = weights.layers[static_cast<size_t>(l)];

    const PagedKvCache* kv_ptr = nullptr;
    const int64_t kv_entry =
        Kolibri1KvEntryForLayer(multi_kv, static_cast<int64_t>(attn_kv.size()),
                                p.kv_source_layers, l);
    kv_ptr = &attn_kv[static_cast<size_t>(kv_entry)];

    dense_attn::StepInputs si = Kolibri1BuildStepInputs(d, attn_meta, positions);
    const bool lf32 = u3_f32_layers > 0 && l < u3_f32_layers;

    // input_layernorm + residual (the vLLM fused add-norm contract).
    DBuf dhn(d, f32_embed ? DType::kF32 : DType::kBF16, {t, h});
    Tensor w_in = ResidentWeight(d, lw.input_layernorm, {h});
    if (StageDumpOn() && l == 0) {
      // SCRATCH: the gamma bytes as the device arm would see them (bf16).
      double s = 0;
      auto val = [](uint16_t bits) {
        uint32_t u = static_cast<uint32_t>(bits) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
      };
      std::vector<uint16_t> bf(static_cast<size_t>(h));
      if (w_in.dtype == vt::DType::kBF16) {
        const auto* p16 = static_cast<const uint16_t*>(w_in.data);
        for (int64_t i = 0; i < h; ++i) bf[static_cast<size_t>(i)] = p16[i];
      } else {
        const auto* pf = static_cast<const float*>(w_in.data);
        for (int64_t i = 0; i < h; ++i) {
          float v = pf[i];
          std::memcpy(&bf[static_cast<size_t>(i)], &v, 2);  // low bits (trunc)
        }
      }
      for (int64_t i = 0; i < h; ++i) s += val(bf[static_cast<size_t>(i)]);
      std::fprintf(stderr, "[STAGE][CPU] gam sum=%.6f first=[%.6f %.6f %.6f %.6f]\n",
                   s, val(bf[0]), val(bf[1]), val(bf[2]), val(bf[3]));
    }
    Tensor dhn_t = dhn.t();
    Tensor res_t = res.t();
    if (f32_embed) {
      g_u3_layer = l;
      Kolibri11AddRmsNormF32(hidden, w_in, res_t, dhn_t, eps, true);
    } else if (f32_embed) {
      Kolibri11AddRmsNormF32(hidden, w_in, res_t, dhn_t, eps, true);
    } else if (dense_attn::FusedChainAdoptEnabled()) {
      prof::Scope prof("norms");
      vt::FusedChain(d.q, dhn_t, hidden, w_in, &res_t,
                     vt::kFusedAddRmsNormStd, eps);
    } else {
      prof::Scope prof("norms");
      vt::RmsNorm(d.q, dhn_t, hidden, w_in,
                  vt::RmsNormArgs{eps, false}, &res_t);
    }

    // Attention -> post_attn_norm (no residual).
    StageDump("dhn", l, dhn, d);
    if (l == 0 && std::getenv("VT_KOLIBRI1_TT_STAGE_DUMP") != nullptr) {
      const int64_t hn = dhn.t().shape[0] * dhn.t().shape[1];
      g_kolibri1_dbg_dhn.assign(
          reinterpret_cast<const uint16_t*>(dhn.t().data),
          reinterpret_cast<const uint16_t*>(dhn.t().data) + hn);
      g_kolibri1_dbg_dhn_layer = l;
    }
    DBuf attn = AttentionBlock(d, lw.attn, p, lw.is_sliding, p.IsSparseLayer(l),
                               lw.shares_kv, l, dhn.t(), si.positions.t(), si,
                               *kv_ptr, t,
                               lf32 ? DType::kF32 : DType::kBF16);
    StageDump("attn", l, attn, d);
    if (l == 0) U3Dump("attn_oproj-0", l, attn.t(), t * h);
    DBuf attn_n(d, lf32 ? DType::kF32 : DType::kBF16, {t, h});
    Tensor w_pa = ResidentWeight(d, lw.post_attn_norm, {h});
    if (f32_embed) {
      // no residual add: reuse the local norm on a zero scratch residual.
      DBuf zero(d, DType::kF32, {t, h});
      zero.Zero(d);
      Kolibri11AddRmsNormF32(attn.t(), w_pa, zero.t(), attn_n.t(), eps, false);
    } else {
      prof::Scope prof("norms");
      vt::RmsNorm(d.q, attn_n.t(), attn.t(), w_pa, vt::RmsNormArgs{eps, false});
    }
    StageDump("attn_n", l, attn_n, d);
    // SCRATCH BISECTION DUMP: the post-attention norm output = the oracle's
    // attn_post_norm-<L> tap.
    if (U3DumpLayerOn(l)) { char ap_tag[64]; U3Tag(ap_tag, sizeof(ap_tag), "attn_post", l); U3Dump(ap_tag, l, attn_n.t(), t * h); }

    // post_attention_layernorm carries the residual: residual += the
    // POST-NORMED attention output (kolibri1.py:250).
    // The f32 arm uses the model-local add-norm on f32 buffers:
    // dh2 = norm(attn_n + res), res = attn_n + res = the oracle's ffn_inp,
    // so dh2 IS the oracle's ffn_norm tap.
    DBuf dh2(d, lf32 ? DType::kF32 : DType::kBF16, {t, h});
    Tensor w_pal = ResidentWeight(d, lw.post_attention_layernorm, {h});
    Tensor dh2_t = dh2.t();
    res_t = res.t();
    if (lf32) {
      Kolibri11AddRmsNormF32(attn_n.t(), w_pal, res_t, dh2_t, eps, true);
    } else if (dense_attn::FusedChainAdoptEnabled()) {
      prof::Scope prof("norms");
      vt::FusedChain(d.q, dh2_t, attn_n.t(), w_pal, &res_t,
                     vt::kFusedAddRmsNormStd, eps);
    } else {
      prof::Scope prof("norms");
      vt::RmsNorm(d.q, dh2_t, attn_n.t(), w_pal, vt::RmsNormArgs{eps, false},
                  &res_t);
    }
    StageDump("dh2", l, dh2, d);
    if (l == 0) U3Dump("ffn_norm-0", l, dh2.t(), t * h);
    // SCRATCH BISECTION DUMP: the residual AFTER the attention add = the
    // oracle's ffn_inp-<L> tap (the x the ffn norm consumes).
    if (U3DumpLayerOn(l)) { char fx_tag[64]; U3Tag(fx_tag, sizeof(fx_tag), "ffn_x", l); U3Dump(fx_tag, l, res.t(), t * h); }

    // Kolibri-1.1 dense prefix replaces the MoE tower on mlp_only_layers.
    // The U3 f32-graph mirror (indexer_top_k > 0) routes both arms through
    // the f32-interior, bf16-interfaced blocks; 1.0 keeps its path.
    const bool u3_f32_moe = p.indexer_top_k > 0;
    DBuf moe =
        lw.is_dense ? (u3_f32_moe ? DenseBlockF32(d, lw, dh2.t(), t, lf32)
                                  : DenseBlock(d, lw, dh2.t(), t))
                    : (u3_f32_moe ? MoeBlockF32(d, lw.moe, p, dh2.t(), t, l, lf32)
                                  : MoeBlock(d, lw.moe, p, dh2.t(), t, l));
    StageDump("moe", l, moe, d);
    DBuf moe_n(d, lf32 ? DType::kF32 : DType::kBF16, {t, h});
    Tensor w_pf = ResidentWeight(d, lw.post_ffn_norm, {h});
    if (lf32) {
      // No residual add on this leg; a zero scratch absorbs the primitive's
      // res write (res must keep ffn_inp for the final norm).
      DBuf zero(d, DType::kF32, {t, h});
      zero.Zero(d);
      Tensor mz = zero.t();
      Tensor mn_t = moe_n.t();
      Kolibri11AddRmsNormF32(moe.t(), w_pf, mz, mn_t, eps, false);
    } else {
      prof::Scope prof("norms");
      vt::RmsNorm(d.q, moe_n.t(), moe.t(), w_pf, vt::RmsNormArgs{eps, false});
    }
    StageDump("moe_n", l, moe_n, d);

    if (lf32 && l + 1 == u3_f32_layers &&
        !(p.indexer_top_k > 0 && u3_f32_layers >= p.num_hidden_layers)) {
      // The f32 prefix ends here: cast the residual stream and the hidden
      // state back to the model dtype so layers N.. reproduce the recorded
      // bf16-arm numerics exactly. KOLIBRI11-U3 FINALE: on 1.1 with the WHOLE
      // network f32 the cast is skipped — the oracle's final stage consumes
      // the UNROUNDED f32 residual + the f32 post-FFW-normed MoE output, and
      // rounding either operand to bf16 before the final norm broke the
      // bitwise parity (PROCESS 2026-12-04: bf16(res) changed the dec26
      // result_norm bits; the f32 operands reproduce it 2560/2560).
      DBuf res_bf(d, DType::kBF16, {t, h});
      vt::CastBf16(d.q, res_bf.t(), res.t());
      res = std::move(res_bf);
      DBuf hid_bf(d, DType::kBF16, {t, h});
      vt::CastBf16(d.q, hid_bf.t(), hidden);
      auto* hh = new DBuf(std::move(hid_bf));
      hidden = hh->t();
      hidden_hold = std::shared_ptr<void>(hh, [](void* q) {
        delete static_cast<DBuf*>(q);
      });
    }
    // SCRATCH MEASUREMENT INSTRUMENT (the f32-residual A/B; NOT for main).
    LayerDumpAll(d, l, attn, attn_n, moe_n, res, dh2, moe, t, h, hidden_buf.t());

    auto* held = new DBuf(std::move(moe_n));
    hidden = held->t();
    hidden_hold = std::shared_ptr<void>(held, [](void* q) {
      delete static_cast<DBuf*>(q);
    });
  }

  // Final norm carries the residual (Qwen3MoeModel.norm(hidden, residual)).
  // KOLIBRI11-U3 FINALE (PROCESS 2026-12-04, bitwise 2560/2560 at
  // dec26/step25): on the 1.1 f32 arm the oracle's final stage is
  // rms_norm_f32(inpL) * output_norm with inpL = f32(post-FFW-normed MoE)
  // + f32 residual, result_norm F32, so dnorm stays kF32 and the norm runs
  // through the proven model-local ggml-form primitive.
  const bool finale_f32 =
      p.indexer_top_k > 0 && u3_f32_layers >= p.num_hidden_layers;
  DBuf dnorm(d, finale_f32 ? DType::kF32 : DType::kBF16, {t, h});
  Tensor w_fn = ResidentWeight(d, weights.final_norm, {h});
  Tensor dnorm_t = dnorm.t();
  Tensor res_t = res.t();
  // SYNC-HARDENED PRE-COMPUTE INPUT DUMP: the previous wave's fn_in dump sat
  // AFTER the fused call and read a MUTATED buffer (the fused chain uses the
  // norm input as scratch), so that channel was VOID (PROCESS 2026-12-04).
  // fn_in and fn_res are the exact bits the norm consumes; they are dumped
  // BEFORE the fused add-rmsnorm mutates them. fn_out stays after.
  if (std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr && g_u3_decode >= 1 &&
      g_u3_decode <= U3DecCap(8)) {
    U3Dump("fn_in", 49, hidden, t * h);
    U3Dump("fn_res", 49, res_t, t * h);
  }
  if (finale_f32) {
    // The model-local primitive IS the adjudicated oracle form: rv = res+x
    // (f32 add), double sum of f32-rounded squares, scale =
    // 1/sqrtf(f32(mean)+eps), y = (rv*scale)*gamma — the same sequence the
    // offline adjudication reproduced bitwise against the pinned oracle's
    // result_norm tap at dec26/step25.
    prof::Scope prof("norms");
    Kolibri11AddRmsNormF32(hidden, w_fn, res_t, dnorm_t, eps, true);
  } else if (dense_attn::FusedChainAdoptEnabled()) {
    prof::Scope prof("norms");
    vt::FusedChain(d.q, dnorm_t, hidden, w_fn, &res_t,
                   vt::kFusedAddRmsNormStd, eps);
  } else {
    prof::Scope prof("norms");
    vt::RmsNorm(d.q, dnorm_t, hidden, w_fn, vt::RmsNormArgs{eps, false},
                &res_t);
  }
  // FINAL-NORM-INPUT TAG (the kolibri11-u3 L49/finale bisect; PROCESS
  // 2026-12-03 finding 2): the engine had no dump for the final norm's
  // input. fn_in is the norm input (= L49's post-norm-add output),
  // fn_res the residual operand, fn_out the normed sum — write-time style,
  // same non-perturbing dump family as the layer tags.
  if (std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr && g_u3_decode >= 1 &&
      g_u3_decode <= U3DecCap(8)) {
    U3Dump("fn_out", 49, dnorm_t, t * h);
  }

  // logits_indices gather, then the UNTIED lm_head.
  const bool do_gather = !logits_indices.empty() &&
                         static_cast<int64_t>(logits_indices.size()) < t;
  const int64_t n_idx = static_cast<int64_t>(logits_indices.size());
  DBuf dgather(d, finale_f32 ? DType::kF32 : DType::kBF16,
               {do_gather ? n_idx : int64_t{0}, h});
  Tensor src = dnorm.t();
  if (do_gather) {
    const size_t rb = static_cast<size_t>(h) *
                      vt::SizeOf(finale_f32 ? DType::kF32 : DType::kBF16);
    auto* dp = static_cast<char*>(dgather.ptr());
    const auto* sp = static_cast<const char*>(dnorm.t().data);
    for (size_t s = 0; s < logits_indices.size(); ++s)
      d.b.Copy(d.q, dp + s * rb,
               sp + static_cast<size_t>(logits_indices[s]) * rb, rb);
    src = dgather.t();
  }
  const int64_t n_out = do_gather ? n_idx : t;

  // FINALE ADJUDICATION DUMP: the true LM-head src bits, read AFTER the
  // final-norm compute (this buffer is what the head consumes; fn_out above
  // proved NOT to carry these values at dec26 — PROCESS 2026-12-04).
  if (std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr && g_u3_decode >= 1 &&
      g_u3_decode <= U3DecCap(8)) {
    U3Dump("head_src", 49, src, std::min<int64_t>(n_out, 1) * h);
    U3Dump("head_resdt", 49, res_t, std::min<int64_t>(n_out, 1) * h);
  }
  Tensor lm = ResidentWeight(d, weights.lm_head, {vocab, h});
  DBuf logits(d, DType::kF32, {n_out, vocab});
  if (weights.lm_head_q.bf16.Empty() == false) {
    // KOLIBRI11-U3 FINALE: the head runs in the oracle's own class —
    // mul_mat(Q6_K stored blocks (+ repacked copy), f32 result_norm) —
    // through the existing LinearBT / vt::cpu::QuantRepackMatmul seam that
    // is already proven bitwise against the pinned oracle's quantized dots.
    prof::Scope prof("lm_head");
    gemvprof::Call gc("lm_head", static_cast<uint64_t>(n_out) * vocab * h);
    DBuf lg = LinearBT(d, src, weights.lm_head_q, n_out, DType::kF32,
                       "lm_head");
    size_t bytes = static_cast<size_t>(n_out) * vocab * sizeof(float);
    std::memcpy(logits.ptr(), lg.t().data, bytes);
  } else {
    prof::Scope prof("lm_head");
    gemvprof::Call gc("lm_head", static_cast<uint64_t>(n_out) * vocab * h);
 // BFDOT f32-out arm, same knob as the LinearBT/LinearBTRaw arms: the
 // lm_head weight is bf16 [vocab, H] row-major (the untied head, never an
 // fp8 warm-cache tensor), the one remaining linear outside the LinearBT
 // hook's coverage. Same rounding-policy envelope; measured, not hidden.
 // EVERY row count, not n_out == 1 only: the exactness contract
 // (ISSUE-LOCAL-01M5H6AE8666C5SPQ3GGCMTB1M) — the spec-verify step gathers
 // its 1+k logits rows into ONE lm_head call, and a row-count-gated class
 // verified every draft position in the f32-widen class while plain greedy
 // decode sampled it in the bf16-dot class. `GemvF32OutRows` keeps every
 // row on the t == 1 call's identical per-row instruction sequence.
 if ((n_out == 1 || prof::VerifyRowsActive()) && lm.dtype == DType::kBF16 &&
     kolibri1_bfdot_gemv::Bf16DotActive() &&
     src.stride[0] == h) {
   kolibri1_bfdot_gemv::GemvF32OutRows(
       static_cast<const uint16_t*>(lm.data),
       static_cast<const uint16_t*>(src.data),
       static_cast<float*>(logits.ptr()), n_out, vocab, h);
 } else {
   vt::MatmulBT(d.q, logits.t(), src, lm);
  }
    }
  if (std::getenv("VT_KOLIBRI11_U3_DUMP") != nullptr && g_u3_decode >= 1 &&
      g_u3_decode <= U3DecCap(8) && n_out >= 1) {
    std::vector<float> lv(static_cast<size_t>(n_out) * vocab);
    {
      prof::Scope prof("u3_logits_dump");
      logits.Download(d, lv.data());
    }
    {
      std::FILE* lf = std::fopen(std::getenv("VT_KOLIBRI11_U3_DUMP"), "a");
      if (lf != nullptr) {
        static const int64_t lcap = [] {
          const char* ev = std::getenv("VT_KOLIBRI11_U3_DUMP_CAP");
          return ev != nullptr && ev[0] != '\0' ? std::atoll(ev) : int64_t{4096};
        }();
        const float* row = lv.data() + static_cast<size_t>(n_out - 1) * vocab;
        for (int64_t i = 0; i < vocab && i < lcap; ++i)
          std::fprintf(lf, "%lld\tlogits\tL-1\t%lld\t%.9g\n",
                       static_cast<long long>(g_u3_decode),
                       static_cast<long long>(i), static_cast<double>(row[i]));
        std::fclose(lf);
      }
    }
  }

  ForwardLogits fl;
  fl.rows = n_out;
  fl.vocab = vocab;
  fl.device_tensor = logits.t();
  fl.device_storage = logits.ReleaseShared();
  if (gemvprof::On()) {
    static bool exit_registered = gemvprof::RegisterExit();
    (void)exit_registered;
    if (t > 1) {
      gemvprof::Reset();  // drop the prefill; count decode steps only
    } else {
      static int64_t steps = 0;
      if (++steps % 16 == 0) {
        std::fprintf(stderr, "[gemvprof] ---- window after %lld decode steps "
                             "(cumulative since last reset) ----\n",
                     static_cast<long long>(steps));
        gemvprof::Report();
        gemvprof::Reset();
      }
    }
  }
  if (prof::On()) {
    prof::Acc()["total_forward"] += prof::Now() - prof_t0;
    static int64_t calls = 0;
    if (++calls % 10 == 0) {
      // The class table beside the profile's own: which compute class each
      // linear site selected, per arm. The window is then dropped, so the
      // table is the last ten forwards' (the gemvprof window's own shape).
      ReportKolibri1ComputeClasses();
      ResetKolibri1ComputeClassRecords();
      prof::Report(calls);
    }
  }
  return fl;
}

}  // namespace vllm
