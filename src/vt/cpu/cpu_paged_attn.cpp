// Ported from: vllm/v1/attention/backends/flash_attn.py @ e24d1b24
//   (FlashAttentionImpl.forward SEMANTICS: causal/non-causal GQA softmax over
//    the paged K/V, optional bottom-right-aligned window_size, softmax_scale =
//    self.scale, cu_seqlens_q = query_start_loc, seqused_k = seq_lens,
//    block_table = block_table_tensor). The cache READ is the NHD
//    layout FlashAttentionBackend::get_kv_cache_shape allocates
//    (num_blocks, 2, block_size, num_kv_heads, head_size), indexed by TENSOR
//    STRIDES — NOT cpu_attn.py's HND arithmetic (see the M1.6 Task-3 layout trap).
//
// Correctness-grade CPU reference: a clear per-(request, token, q-head) loop with
// a two-pass max-subtracted f32 softmax — algebraically identical to the dense
// M0.9 AttentionKernel, so on a single contiguous sequence the two agree. The
// current step's K/V are assumed already written into the cache
// (vt::ReshapeAndCache), so the read is entirely from the paged blocks.
#include <algorithm>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "cpu_matmul_elem.h"
#include "cpu_threadpool.h"
#include "vt/dtype.h"
#include "vt/ops.h"

// PERF-CPU-ATTN-BFDOT (DRAFT, FMA-contract branch): native bf16 K-dot arm.
// The kernel and its knob live in cpu_paged_attn_bfdot_arm.cpp (+bf16 TU);
// non-Arm or no-bf16 builds link the stubs. RESTORED OPT-IN (row
// FIX-PAGED-REGRESSION): Usable() is feature-gated AND requires an explicit
// VT_CPU_PAGED_ATTN_BFDOT=1 — the kolibri1-bf16-dot-cpu default flip moved
// the shared paged kernel onto a pair-dot DAG that is not bit-exact with the
// pre-batch order (bisect: 3c4925def, ruled by b42c8f787). kolibri1's own
// GEMV/forward bf16-dot arms keep their separate VT_CPU_KOLIBRI_BF16_DOT
// ruling. This arm changes the reduction DAG (bf16 PAIR dots + no query
// widen), so it is a THIRD mode measured beside the scalar and widen+vfma
// NEON arms — never a silent replacement: the scalar-vs-NEON bit-identity the
// FMA-contract draft rests on is untouched.
namespace vt::cpu {
bool PagedAttnBfDotUsable();
float PagedAttnKDotBfDot(const uint16_t* q, const uint16_t* k, int64_t d);
}  // namespace vt::cpu

namespace vt::cpu {
// The ggml-flash-order arm's F16 K vec-dot twin: ggml_vec_dot_f16_f32's live
// NEON order (see the definition below the kernel namespace). NOTE
// (kolibri11-u3 2026-11-30): ggml's CPU flash_attn_ext never calls
// ggml_vec_dot_f16 for F16 K — the CPU type-traits table dispatches F16 K
// through vec_dot_type GGML_TYPE_F32 and ggml_vec_dot_f16_f32
// (ggml-cpu/ggml-cpu.c:225-230 @ 5f4d22289), so Q stays F32 (the
// q_to_vec_dot conversion is the identity) and the dot widens K to F32 and
// accumulates in F32. Bit-exactness against the LIVE pinned libggml-cpu was
// established per-element (57000/57000 rows over d in
// {1,7,15,16,17,31,33,48,63,64,65,80,96,128,129,192,200,256,513}); the first
// widened transcription (GGML_F32 STEP 32 / ARR 8) was NOT bit-exact — the
// active NEON block is STEP 16 / EPR 4 / ARR 4 (simd-mappings.h:358-360), and
// GCC vectorized the f32 leftovers loop with reassociation (4-lane fmul,
// sum+v0, v1+sum, v2+sum, sum+v3; remainder via fused fmadd), all verified
// against the disassembly of the pinned build.
float DotF16WidenF32GgmlNeon(const uint16_t* x, const float* y, int64_t d);
}  // namespace vt::cpu

namespace vt::cpu {
namespace {

// PERF-CPU-ATTN-DTYPE. The inner loops below used to call a per-ELEMENT
// `LoadF32(tensor, offset)` dtype switch — a branch on a value that is constant
// for the whole tensor, taken once per element, inside the K/V reduction. That
// is the same defect the elementwise GEMM already removed (see the
// MatmulOneChunk header, cpu_ops.cpp:98-107), so this mirrors that shape rather
// than inventing a new one:
//   1. the QUERY row is widened to f32 ONCE per token with the shared
//      `WidenRowToF32` (cpu_matmul_elem.h:110), documented bit-identical to a
//      per-element LoadF32, and reused by every q-head and every key; and
//   2. the K/V cache dtype is resolved ONCE per kernel invocation into a TYPED
//      element accessor, exactly as the GEMM resolves the weight dtype once per
//      chunk into a typed micro-kernel.
// Nothing about the arithmetic moves: the same f32 products accumulate over the
// same indices in the same strictly sequential order, so this is bit-identical
// by construction (asserted against a captured pre-change reference in
// tests/vt/test_ops_paged_attn_dtype.cpp).

// The element encodings a paged K/V cache may carry, resolved once per call.
// kFp8 is the KV-FP8 W1 path: 1-byte fp8 pages dequantized by k_scale/v_scale.
enum class KvKind { kF32, kF16, kBF16, kFp8 };

// One K/V element, with the dtype decision already made at COMPILE time. The
// f32/f16/bf16 arms are literally the old switch arms (same `Ptr<T>()[off]`,
// same F16ToF32/BF16ToF32) and the fp8 arm is the old `LoadKvFp8E4M3` branch,
// so every arm returns the identical float the per-element form returned.
template <KvKind kKind>
inline float KvElem(const void* base, int64_t off, float scale) {
  if constexpr (kKind == KvKind::kF32) {
    (void)scale;
    return static_cast<const float*>(base)[off];
  } else if constexpr (kKind == KvKind::kF16) {
    (void)scale;
    return F16ToF32(static_cast<const uint16_t*>(base)[off]);
  } else if constexpr (kKind == KvKind::kBF16) {
    (void)scale;
    return BF16ToF32(static_cast<const uint16_t*>(base)[off]);
  } else {
    return vt::LoadKvFp8E4M3(static_cast<const uint8_t*>(base)[off], scale);
  }
}

// KvKind of a non-fp8 cache. Same supported set — and same failure message — as
// the per-element switch it replaces; only the moment the branch is taken moves.
KvKind KvKindOf(DType dt) {
  switch (dt) {
    case DType::kF32: return KvKind::kF32;
    case DType::kF16: return KvKind::kF16;
    case DType::kBF16: return KvKind::kBF16;
    default: VT_CHECK(false, "paged_attention LoadF32: unsupported dtype"); return KvKind::kF32;
  }
}

// The output counterpart of `WidenRowToF32`: narrow `n` f32 accumulators into
// `t`'s storage dtype with ONE branch for the row instead of one per element.
// Same supported set, same rounding (`F32ToBF16`), same message as the
// per-element StoreF32 it replaces.
void StoreRowF32(const Tensor& t, int64_t elem_offset, int64_t n, const float* src) {
  switch (t.dtype) {
    case DType::kF32: {
      float* dst = t.Ptr<float>() + elem_offset;
      for (int64_t i = 0; i < n; ++i) dst[i] = src[i];
      break;
    }
    case DType::kBF16: {
      uint16_t* dst = t.Ptr<uint16_t>() + elem_offset;
      for (int64_t i = 0; i < n; ++i) dst[i] = F32ToBF16(src[i]);
      break;
    }
    default: VT_CHECK(false, "paged_attention StoreF32: unsupported dtype");
  }
}

// ---------------------------------------------------------------------------
// PERF-CPU-ATTN-NEON. The K dot-product and the V accumulation below run the
// SAME math as the scalar reference, one float32x4 at a time, aarch64 only
// (default on; `VT_CPU_PAGED_ATTN_NEON=0` rolls back to the scalar body, the
// reference and the non-aarch64 path). Two consequences the scalar body does
// not have:
//   1. The K reduction order changes (four interleaved lanes summed by
//      vaddvq_f32 instead of a strictly sequential f32 chain), so the NEON path
//      is NOT bit-identical to the scalar one. It is adjudicated by the model
//      gates, not by a memcmp: the unit sweep bounds the score/output drift
//      (tests/vt/test_ops_paged_attn_neon.cpp) and the kolibri battery —
//      including the W3 near-tie ARGMAX chain — is the contract. The V
//      accumulation, by contrast, is BIT-IDENTICAL to the scalar reference:
//      both walk ascending j per output element, so the lane uses vmul + vadd
//      and never a fused multiply-add (2026-12-08: the fusion drifted the V
//      output by up to 6.3e-5 relative, and together with the 4-lane K
//      reduction it flipped Flint keep-quant tokens).
//   2. Every width the vector path serves must be a multiple of the 4-lane
//      group in BOTH d (K/Q width) and d_v (V width); anything else, and any
//      non-aarch64 build, falls back to the untouched scalar body below.
// The element encodings are decoded with the same helpers the scalar arm uses
// (F16ToF32 / BF16ToF32 / LoadKvFp8E4M3), four elements at a time; the bf16
// lane widens by a 16-bit shift into the high half, exactly BitsToF32 does.
// ---------------------------------------------------------------------------
// ROLLED BACK to the pre-batch arithmetic order (ISSUE-LOCAL-01M61X3Q5N51S2AGHB5N8SS3HH):
// the 2cd6b8a14 draft FMA-contracted the scalar body (4-lane pairwise dot, fused V
// accumulate), which changed the summation order and broke BOTH the hoisted dtype
// dispatch bit-identity contract (test_ops_paged_attn_dtype) and the glm4-moe-lite
// strict goldens (test_glm4_moe_lite_paged_engine). The pre-batch sequential body is
// the default again; an explicit `=1` opts into the draft FMA arm for the perf hunt.
bool PagedAttnScalarFmaActive() {
  const char* e = std::getenv("VT_CPU_PAGED_ATTN_SCALAR_FMA");
  return e != nullptr && e[0] == '1';
}

#if defined(__aarch64__)
bool PagedAttnNeonActive() {
  // ROLLED BACK to opt-in (ISSUE-LOCAL-01M4J4QNTE166QFG5MN7V3H4DG): under
  // thread contention (host load ~18) the lane serves a DEGENERATE chain
  // (prefill anchor 33382, not 101807) while the scalar path on the same
  // host, same 32 threads, is correct — a load-dependent race in the lane's
  // parallel dispatch that quiet-host gates (W3 900/900) never see. The
  // scalar body is the default again; an explicit `=1` opts into the lane
  // for the race hunt. `=0` keeps working.
  const char* e = std::getenv("VT_CPU_PAGED_ATTN_NEON");
  return e != nullptr && e[0] == '1';
}

// Four consecutive K/V elements as an f32 vector, the vector counterpart of
// KvElem. Same scales, same converters, four lanes.
template <KvKind kKind>
inline float32x4_t KvElem4(const void* base, int64_t off, float scale) {
  if constexpr (kKind == KvKind::kF32) {
    (void)scale;
    return vld1q_f32(static_cast<const float*>(base) + off);
  } else if constexpr (kKind == KvKind::kF16) {
    (void)scale;
    return vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t*>(base) + off));
  } else if constexpr (kKind == KvKind::kBF16) {
    (void)scale;
    uint16x4_t u = vld1_u16(static_cast<const uint16_t*>(base) + off);
    return vreinterpretq_f32_u32(vshll_n_u16(u, 16));
  } else {
    float tmp[4];
    for (int i = 0; i < 4; ++i)
      tmp[i] = vt::LoadKvFp8E4M3(static_cast<const uint8_t*>(base)[off + i], scale);
    return vld1q_f32(tmp);
  }
}
#endif  // __aarch64__


// Paged causal GQA attention. For request r, query token at global index t and
// local index `local`, the absolute position is p = context + local where
// context = seq_lens[r] - query_len_r. Keys 0..p (causal) are intersected with
// [p-left,p+right] for local attention, then gathered from the paged cache:
// position j lives in block_table[r, j/block_size], offset j%block_size, at
// [block, offset, kv_head, :] — read via cache strides.
void PagedAttentionKernel(Queue&, Tensor& out, const Tensor& query, const Tensor& k_cache,
                          const Tensor& v_cache, const Tensor& block_table,
                          const Tensor& seq_lens, const Tensor& query_start_loc,
                          const PagedAttentionArgs& args) {
  const int64_t num_reqs = seq_lens.shape[0];
  const int64_t total_q = query.shape[0];
  const int64_t hq = query.shape[1], d = query.shape[2];
  // MiMoV2: V head dim can differ from K head dim (v_head_dim=128 vs
  // head_dim=192). d == K head dim (QK dot-product width); d_v is the V
  // accumulation width, read from v_cache.shape[3].
  const int64_t d_v = v_cache.shape[3];
  const int64_t block_size = k_cache.shape[1];
  const int64_t num_kv_heads = k_cache.shape[2];
  const int64_t qpk = hq / num_kv_heads;  // q-heads per kv-head (GQA ratio)
  const float scale = args.scale;
  // Attention logit soft-cap (vLLM Attention(logits_soft_cap=...), gemma2.py:202):
  // score' = cap * tanh(score / cap). 0.0 (default) leaves the plain scaled dot.
  const float softcap = args.logits_soft_cap;
  const int64_t window_left =
      args.window_size.has_value() ? args.window_size->left : -1;
  const int64_t window_right =
      args.window_size.has_value() ? args.window_size->right : -1;

  // MiMoV2: attention sink bias. A per-q-head scalar that joins the softmax
  // denominator and contributes NO value — expressed by seeding the running
  // max at the sink and the running denominator at exp(0)=1. Absent
  // (attn_sink == nullptr, every caller before MiMoV2) the seeds stay -inf
  // and 0, so the loop, the reduction ORDER and the output are
  // bit-identical to the pre-sink kernel.
  const float* sink_p =
      args.attn_sink != nullptr ? args.attn_sink->Ptr<float>() : nullptr;
  // Kolibri-1.1 U3 optional kept-token mask. Absent, `keep` is the constant
  // true and every loop below is byte-identical to the pre-U3 kernel.
  const float* keep_p = args.sparse_keep_mask;
  const int64_t keep_n = args.sparse_mask_n_kv;
  if (keep_p != nullptr)
    VT_CHECK(keep_n > 0,
             "paged_attention: sparse_mask_n_kv must be positive when a kept-token mask is set");
  const auto keep = [keep_p, keep_n](int64_t t, int64_t j) {
    return keep_p == nullptr || keep_p[t * keep_n + j] >= 0.0f;
  };

  const int32_t* qsl = query_start_loc.Ptr<int32_t>();
  const int32_t* slens = seq_lens.Ptr<int32_t>();
  const int32_t* btab = block_table.Ptr<int32_t>();
  const int64_t bt_row = block_table.stride[0], bt_col = block_table.stride[1];
  // THE BLOCK TABLE HAS TO REACH THE LAST POSITION `seq_lens` DECLARES, and
  // nothing checked that it did (#1394). The j loop below reads
  // `btab[r * bt_row + (j / block_size) * bt_col]` for every j < seq_lens[r], so
  // a table with fewer columns than `ceil(seq_lens[r] / block_size)` is read past
  // its own last element. That read is SILENT: it lands inside whatever the
  // scratch pool put next to the table, and then either attends to the WRONG page
  // or dies, depending on what those bytes decode to.
  // `tests/vllm/models/test_qwen3_5_decode_graph_seam.cpp` supplied exactly that.
  // At `origin/main` it SIGSEGVs deterministically in one measured build (exit
  // 139, three runs of three) and reads green in another, which is the shape of
  // the hazard: the read is out of bounds unconditionally, and whether it faults
  // is the allocator's business rather than the caller's. One compare per
  // request, outside the token loop, turns it into a refusal that names the
  // caller's mistake instead.
  const int64_t bt_cols = block_table.rank >= 2 ? block_table.shape[1] : 0;
  for (int64_t r = 0; r < num_reqs; ++r) {
    // Only the requests the token loop actually visits. A padded or inert row
    // carries no query tokens, so its `seq_lens` entry is never read, and
    // refusing on one would reject a batch the kernel handles correctly today.
    if (qsl[r + 1] - qsl[r] <= 0) continue;
    const int64_t need = (slens[r] + block_size - 1) / block_size;
    VT_CHECK(need <= bt_cols,
             "paged_attention: the block table is shorter than the sequence it "
             "must address (a request needs more logical blocks than the table "
             "has columns)");
  }
  // Cache strides (unbind-slice aware): block / page(offset) / head / elem.
  const int64_t kc_blk = k_cache.stride[0], kc_pg = k_cache.stride[1], kc_hd = k_cache.stride[2];
  const int64_t vc_blk = v_cache.stride[0], vc_pg = v_cache.stride[1], vc_hd = v_cache.stride[2];

  // fp8 KV read (KV-FP8 W1): when the cache is fp8 (kv_cache_dtype != kAuto) the
  // pages are 1-byte fp8 (kI8) and each read is DEQUANTIZED as Dequant(fp8) *
  // k_scale|v_scale before the f32 softmax (scaled_vec_conversion<float,uint8_t>,
  // quant_utils.cuh:302-308). kAuto keeps the float path byte-identical.
  const bool kv_fp8 = args.kv_cache_dtype != vt::Fp8KVCacheDataType::kAuto;
  const float k_scale = args.k_scale;
  const float v_scale = args.v_scale;
  // Resolved ONCE per invocation, replacing both the per-element `kv_fp8 ? ...`
  // branch and the per-element dtype switch underneath it. ONE kind covers both
  // caches because `vt::PagedAttention` already requires it: k_cache and v_cache
  // must share one float dtype (ops.cpp:3043-3045), and the fp8 path requires
  // both to be kI8 (ops.cpp:3050-3051).
  const void* k_base = k_cache.data;
  const void* v_base = v_cache.data;
  const KvKind kv_kind = kv_fp8 ? KvKind::kFp8 : KvKindOf(k_cache.dtype);
  // Query rows are widened with the shared `WidenRowToF32`; its byte cursor and
  // element size are the flat element indexing the per-element load did. An f32
  // query is already its own widened form — `WidenRowToF32` would `memcpy` it
  // onto itself — so that case reads the tensor in place and copies nothing.
  const uint8_t* q_bytes = static_cast<const uint8_t*>(query.data);
  const size_t q_esize = SizeOf(query.dtype);
  const float* q_f32 = query.dtype == DType::kF32 ? query.Ptr<float>() : nullptr;

  // Flatten the (request, local-token) nest into the global query-token index so
  // the work is one embarrassingly-parallel axis: at c1 prefill num_reqs==1, so
  // the request loop alone is serial (kPagedAttention profiled at 10% of prefill,
  // single-threaded). Precompute each token's absolute position p, its request's
  // seqlen, and its request row (for the block table) once on the caller — cheap
  // O(total_q) — then chunk the token rows across the pool. Each output row
  // out[(t*hq+h)*d] is produced by exactly one thread with the same per-element
  // math and j-reduction order as the serial code: bit-identical by construction.
  std::vector<int32_t> tok_pos(static_cast<size_t>(total_q));
  std::vector<int32_t> tok_slen(static_cast<size_t>(total_q));
  std::vector<int32_t> tok_req(static_cast<size_t>(total_q));
  for (int64_t r = 0; r < num_reqs; ++r) {
    const int64_t q0 = qsl[r], q1 = qsl[r + 1];
    const int64_t query_len = q1 - q0;
    if (query_len <= 0) continue;
    const int64_t seqlen = slens[r];
    const int64_t context = seqlen - query_len;  // past positions before this chunk
    for (int64_t local = 0; local < query_len; ++local) {
      tok_pos[static_cast<size_t>(q0 + local)] = static_cast<int32_t>(context + local);
      tok_slen[static_cast<size_t>(q0 + local)] = static_cast<int32_t>(seqlen);
      tok_req[static_cast<size_t>(q0 + local)] = static_cast<int32_t>(r);
    }
  }

  // NEON lane, resolved ONCE per invocation. Opt-in again (the default-on
  // flip raced under load; ISSUE-LOCAL-01M4J4QNTE166QFG5MN7V3H4DG): an
  // explicit `=1` selects the lane, anything else runs the scalar body.
  // The scalar body below stays the reference and the non-aarch64 path.
using vt::cpu::PagedAttnBfDotUsable;
using vt::cpu::PagedAttnKDotBfDot;
#if defined(__aarch64__)
  const bool neon_knob = PagedAttnNeonActive();
  // BFDOT is a sub-mode OF the NEON lane: it serves only bf16 keys with a
  // bf16 query row (the kernel consumes bf16 PAIRS, so there is no widen
  // step to reuse) at x8 widths. Resolved once per call.
  // RESTORED OPT-IN (row FIX-PAGED-REGRESSION): the BFDOT K-dot serves only
  // after an explicit VT_CPU_PAGED_ATTN_BFDOT=1 (bisect: the 3c4925def arm
  // plus the default dispatch moved the shared paged kernel off the
  // pre-batch order; ruled by b42c8f787). The lane body engages when EITHER
  // the NEON knob opts in OR the BFDOT arm is opted in and eligible at an
  // x8 width; a bf16 shape the BFDOT arm cannot serve (d % 8 != 0) keeps
  // the scalar body — the knob never widens past the arm's own eligibility.
  const bool bfdot_requested =
      PagedAttnBfDotUsable() && kv_kind == KvKind::kBF16 &&
      query.dtype == DType::kBF16 && d % 8 == 0;
  const bool neon_active = neon_knob || bfdot_requested;
#else
  const bool neon_active = false;
  (void)neon_active;
#endif
  // The draft FMA scalar body (2cd6b8a14): opt-in, it is NOT bit-identical to the
  // pre-batch sequential order the reference and the strict goldens license.
  const bool scalar_fma = PagedAttnScalarFmaActive();

  // The work decomposition: one unit per (query token, q head). The token-only
  // split (`ParallelForRows` over total_q) left batch-1 decode — the serving
  // regime — entirely on ONE thread: one token row means one unit, and the
  // 32 heads x window keys x head dim of that row ran serially while the pool
  // idled (row FLINT-SLIDING-ATTN: the sliding phase grew 0.263 ms per extra
  // key, 16t and 1t indistinguishable). Splitting on (token, head) gives the
  // pool hq units per token; every unit still walks its keys in the SAME
  // jmin..jmax order with the same per-element math, so each output row is
  // computed by exactly one thread exactly as the serial code computed it —
  // bit-identical by construction (the parallel axis crosses heads, never a
  // head's key loop).
  auto run = [&](auto kv_tag) {
    ParallelForRows(CurrentThreadpool(), total_q * hq, [&](int64_t u0, int64_t u1) {
      std::vector<float> probs;
      // FLINT-SLIDING-PAGESCAN (M-A hoist): this unit's resolved page ids for
      // the window slice (jmin..jmax), filled once per unit below.
      std::vector<int64_t> pages;
      std::vector<float> acc(static_cast<size_t>(d_v));
      // This unit's (token, head) query row, widened once per unit. Sized d —
      // the QK dot width — because only this head's slice of the token row is
      // read. Unused (and unsized) when the query is already f32.
      std::vector<float> qrow;
      if (q_f32 == nullptr) qrow.resize(static_cast<size_t>(d));
      for (int64_t u = u0; u < u1; ++u) {
        const int64_t t = u / hq;
        const int64_t h = u - t * hq;
        const int64_t r = tok_req[static_cast<size_t>(t)];
        const int64_t p = tok_pos[static_cast<size_t>(t)];  // absolute position
        const int64_t seqlen = tok_slen[static_cast<size_t>(t)];
        const int64_t jmin = window_left >= 0 ? std::max<int64_t>(0, p - window_left) : 0;
        int64_t jmax = args.causal ? p : seqlen - 1;
        if (window_right >= 0) jmax = std::min(jmax, p + window_right);
        jmax = std::min(jmax, seqlen - 1);
        if (jmax < jmin) continue;
        probs.assign(static_cast<size_t>(jmax - jmin + 1), 0.0f);
        // FLINT-SLIDING-PAGESCAN (M-A hoist): resolve this unit's page-table
        // slice ONCE per unit instead of once per key per pass. The scalar
        // body below walks jmin..jmax page-major — j still visits EXACTLY the
        // same ascending order with the same per-element math, so every block
        // id, offset, and floating result is unchanged (bit-identical); only
        // the per-key `btab[r * bt_row + (j / block_size) * bt_col]` lookup
        // and its div/mod leave the inner loop. The window spans
        // (jmax - jmin) / block_size + 1 pages at most.
        const int64_t page0 = jmin / block_size;
        const int64_t page1 = jmax / block_size;
        pages.resize(static_cast<size_t>(page1 - page0 + 1));
        for (int64_t pb = page0; pb <= page1; ++pb)
          pages[static_cast<size_t>(pb - page0)] =
              btab[r * bt_row + pb * bt_col];
        const int64_t g = h / qpk;
        const int64_t qoff = (t * hq + h) * d_v;
        const float* q;
        if (q_f32 != nullptr) {
          q = q_f32 + (t * hq + h) * d;
        } else {
          WidenRowToF32(query.dtype,
                        q_bytes + static_cast<size_t>((t * hq + h) * d) * q_esize, d,
                        qrow.data());
          q = qrow.data();
        }
        if (args.ggml_flash_order) {
          // ADDITIVE ggml-flash-order arm (KERNEL-ATTN-PAGED, issue
          // ISSUE-LOCAL-01M8MYQZRAX0KV2SV497RT2MRR): the accumulation order of
          // ggml CPU flash_attn_ext (GGML_PREC_F32), transcribed from
          // ggml_compute_forward_flash_attn_ext_f16_one_chunk
          // (ggml-cpu/ops.cpp:8858-9076 @ 5f4d22289). The walk stays the same
          // ascending paged jmin..jmax (ggml's F16 mask row is exactly the
          // window the walk visits; a masked cell is one it never reads, the
          // `mv == -INFINITY` skip at :8981-8984). Per ggml:
          //   - Q is converted to the K vec-dot type BEFORE the dot
          //     (:8933-8934,8972) — for F16 K the query rounds onto the F16
          //     grid, a rounding the two-pass body never applies;
          //   - the scale folds per ggml's setup (:8915-8925): sc = scale,
          //     scale/cap when a softcap is set, then cap*tanhf(s) (:8998-9000)
          //     — NOT the two-pass body's cap*tanh(s/cap) after scaling;
          //   - the softmax is ONLINE per key (:9004-9034): M/S running state,
          //     ms = expf(Mold-M) rescales VKQ on a new maximum, vs =
          //     expf(s-M) widens the V term, S = S*ms + vs — no two-pass
          //     max pass, no normalized probabilities;
          //   - V is widened to f32 and mad-ed into the f32 VKQ accumulator
          //     (:9024-9032) — via the typed KvElem read, so every cache
          //     dtype the kernel serves keeps its read semantics;
          //   - the per-head sink joins AFTER the key loop (:9038-9053);
          //   - the final scale is 1/S (:9064-9065).
          // The scalar f32 sequential accumulation is the NEON widened-lane
          // order (each product in f32, summed in sequence); the arm is
          // opt-in, default-off, and the two-pass body below is untouched.
          // ggml never rounds Q for F16 K: the CPU traits give F16 K a
          // vec_dot_type of F32 (ggml-cpu/ggml-cpu.c:225-230), so q_to_vec_dot
          // is the identity and the dot widens K to F32 against raw Q (the
          // 2026-11-30 correction; an F16-grid Q rounding is the retired
          // defect).
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
          const bool k_is_f16 = kv_kind == KvKind::kF16;
#endif
          float M = -std::numeric_limits<float>::infinity();
          float S = 0.0f;
          for (int64_t e = 0; e < d_v; ++e) acc[static_cast<size_t>(e)] = 0.0f;
          const float sc = softcap != 0.0f ? scale / softcap : scale;
          for (int64_t j = jmin; j <= jmax;) {
            // Page-major walk, the same ascending key order the scalar body
            // uses (the pages slice was resolved above).
            const int64_t pb = j / block_size;
            const int64_t blk = pages[static_cast<size_t>(pb - page0)];
            const int64_t kpage = blk * kc_blk + g * kc_hd;
            const int64_t vpage = blk * vc_blk + g * vc_hd;
            const int64_t page_end = std::min(jmax, (pb + 1) * block_size - 1);
            for (; j <= page_end; ++j) {
              const int64_t off = j - pb * block_size;
              const int64_t kbase = kpage + off * kc_pg;
              float dot = 0.0f;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
              if (k_is_f16) {
                dot = DotF16WidenF32GgmlNeon(
                    static_cast<const uint16_t*>(k_base) + kbase, q, d);
              } else
#endif
              {
                for (int64_t e = 0; e < d; ++e) {
                  const float kv =
                      KvElem<decltype(kv_tag)::value>(k_base, kbase + e, k_scale);
                  dot += kv * q[static_cast<size_t>(e)];
                }
              }
              float s = dot * sc;
              if (softcap != 0.0f) s = softcap * std::tanh(s);
              const float Mold = M;
              float ms = 1.0f, vs = 1.0f;
              const int64_t vbase = vpage + off * vc_pg;
              if (s > M) {
                M = s;
                ms = std::exp(Mold - M);
                for (int64_t e = 0; e < d_v; ++e)
                  acc[static_cast<size_t>(e)] *= ms;
              } else {
                vs = std::exp(s - M);
              }
              for (int64_t e = 0; e < d_v; ++e)
                // ggml_vec_mad_f16_f32 on NEON is a WIDENED FUSED mad
                // (vec.h:467-474, vfmaq_f32 lanes) — one rounding; the
                // tree's -ffp-contract=off would otherwise split the
                // multiply and the add. std::fma mirrors the fused lane.
                acc[static_cast<size_t>(e)] =
                    std::fma(KvElem<decltype(kv_tag)::value>(v_base, vbase + e,
                                                             v_scale),
                             vs, acc[static_cast<size_t>(e)]);
              // ops.cpp:9039 @ 5f4d22289 is S = S*ms + vs; the PINNED gcc
              // build (default -ffp-contract=fast) contracts it to one fmaf.
              // The tree builds -ffp-contract=off, so the form must be
              // explicit (the 2026-12-02 fattn trace pins it: identical s,
              // ms, vs; S 3f8bf95b contracted vs 3f8bf95c two-rounding).
              S = std::fma(S, ms, vs);
            }
          }
          // The ggml sink block, AFTER the key loop (:9038-9053): a new sink
          // maximum rescales VKQ by expf(M-s), otherwise the sink joins at
          // expf(s-M). The two-pass body seeds the max AT the sink instead —
          // the arm keeps ggml's order faithfully.
          if (sink_p != nullptr) {
            const float s = sink_p[static_cast<size_t>(h)];
            float ms = 1.0f, vs = 1.0f;
            if (s > M) {
              ms = std::exp(M - s);
              M = s;
              for (int64_t e = 0; e < d_v; ++e)
                acc[static_cast<size_t>(e)] *= ms;
            } else {
              vs = std::exp(s - M);
            }
            S = std::fma(S, ms, vs);  // contracted per the pinned build
          }
          const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
          for (int64_t e = 0; e < d_v; ++e) acc[static_cast<size_t>(e)] *= S_inv;
          StoreRowF32(out, qoff, d_v, acc.data());
          continue;
        }
          // Pass 1: scores + running max.
          // SEEDED BY THE PER-Q-HEAD ATTENTION SINK when one is present.
          // A sink is one extra logit that joins the DENOMINATOR and
          // contributes NO value — expressed by starting the running max at
          // the sink and the running denominator at exp(0)=1. Absent
          // (sink_p == nullptr, every caller before MiMoV2) the seeds stay
          // -inf and 0, so the loop and output are bit-identical to the
          // pre-sink kernel.
          float m = sink_p != nullptr ? sink_p[h] : -std::numeric_limits<float>::infinity();
#if defined(__aarch64__)
          if (neon_active && d % 4 == 0 && d_v % 4 == 0) {
            // The NEON lane: same scores, same masking, same softmax passes.
            // Only the K reduction and the V accumulation run four lanes wide.
            // The BFDOT arm (VT_CPU_PAGED_ATTN_BFDOT=1) replaces ONLY the K
            // dot — 8 bf16 products per vbfdotq, native pair-dot over the
            // UNWIDENED bf16 query; the V accumulation stays on the widen+
            // vfma path below (no f32-accumulator BFMLA form matches the
            // scalar fma DAG). It changes the DAG by design; the lane is
            // already not bit-identical to the scalar body, and the BFDOT
            // run is adjudicated by its own unit gate + the bench chain.
            const bool bfdot_k = bfdot_requested;
            const uint16_t* q_bf =
                bfdot_k ? reinterpret_cast<const uint16_t*>(
                              q_bytes + static_cast<size_t>(t * hq * d) * q_esize) +
                              h * d
                        : nullptr;
            for (int64_t j = jmin; j <= jmax; ++j) {
              const int64_t blk = btab[r * bt_row + (j / block_size) * bt_col];
              const int64_t off = j % block_size;
              const int64_t kbase = blk * kc_blk + off * kc_pg + g * kc_hd;
              float dot = 0.0f;
              if (bfdot_k) {
                dot = PagedAttnKDotBfDot(q_bf, reinterpret_cast<const uint16_t*>(k_base) + kbase, d);
              } else {
              // BIT-IDENTICAL to the scalar chain: the product is computed
              // four-wide, then the four lanes join one at a time in element
              // order. A 4-lane accumulator reduced by vaddvq is faster but
              // changes the rounding order, and the Flint logits amplify that
              // drift into hard token flips (measured 2026-12-08).
              for (int64_t e = 0; e < d; e += 4) {
                const float32x4_t prod =
                    vmulq_f32(vld1q_f32(q + e),
                              KvElem4<decltype(kv_tag)::value>(k_base, kbase + e, k_scale));
                dot += vgetq_lane_f32(prod, 0);
                dot += vgetq_lane_f32(prod, 1);
                dot += vgetq_lane_f32(prod, 2);
                dot += vgetq_lane_f32(prod, 3);
              }
              }
              dot *= scale;
              if (softcap > 0.0f) dot = softcap * std::tanh(dot / softcap);
              if (!keep(t, j)) dot = -std::numeric_limits<float>::infinity();
              probs[static_cast<size_t>(j - jmin)] = dot;
              if (dot > m) m = dot;
            }
            // The exp(sink - m) sink seed; see the scalar pass 2 below for
            // why it is not exp(0).
            float denom = sink_p != nullptr ? std::exp(sink_p[h] - m) : 0.0f;
            for (int64_t j = jmin; j <= jmax; ++j) {
              const float e = std::exp(probs[static_cast<size_t>(j - jmin)] - m);
              probs[static_cast<size_t>(j - jmin)] = e;
              denom += e;
            }
            const float inv = 1.0f / denom;
            for (int64_t e = 0; e < d_v; ++e) acc[static_cast<size_t>(e)] = 0.0f;
            for (int64_t j = jmin; j <= jmax; ++j) {
              const float pw = probs[static_cast<size_t>(j - jmin)] * inv;
              const int64_t blk = btab[r * bt_row + (j / block_size) * bt_col];
              const int64_t off = j % block_size;
              const int64_t vbase = blk * vc_blk + off * vc_pg + g * vc_hd;
              const float32x4_t pwv = vdupq_n_f32(pw);
              for (int64_t e = 0; e < d_v; e += 4) {
                float32x4_t a = vld1q_f32(acc.data() + e);
                // NON-FUSED on purpose. The scalar reference rounds the
                // product and then the sum, and this loop visits e and j in
                // exactly its order, so vmul + vadd is BIT-IDENTICAL to it.
                // vfmaq rounds once and drifts (measured up to 6.3e-5 relative
                // on the V output, where the K-dot drifts by a few ulp).
                const float32x4_t vv =
                    KvElem4<decltype(kv_tag)::value>(v_base, vbase + e, v_scale);
                a = vaddq_f32(a, vmulq_f32(pwv, vv));
                vst1q_f32(acc.data() + e, a);
              }
            }
            StoreRowF32(out, qoff, d_v, acc.data());
          } else
#endif
          {
          for (int64_t j = jmin; j <= jmax;) {
            // FLINT-SLIDING-PAGESCAN (M-A hoist): page-major walk. Same
            // ascending key order and per-element math as the per-key body
            // it replaces; the block id and the page base leave the key loop.
            const int64_t pb = j / block_size;
            const int64_t blk = pages[static_cast<size_t>(pb - page0)];
            const int64_t kpage = blk * kc_blk + g * kc_hd;
            const int64_t page_end = std::min(jmax, (pb + 1) * block_size - 1);
            for (; j <= page_end; ++j) {
              const int64_t off = j - pb * block_size;
              const int64_t kbase = kpage + off * kc_pg;
            float dot = 0.0f;
            if (scalar_fma && d % 4 == 0) {
              float lane[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              for (int64_t e = 0; e < d; e += 4)
                for (int l = 0; l < 4; ++l)
                  lane[l] = std::fma(
                      q[e + l],
                      KvElem<decltype(kv_tag)::value>(k_base, kbase + e + l, k_scale),
                      lane[l]);
              dot = (lane[0] + lane[1]) + (lane[2] + lane[3]);
            } else {
              // The pre-batch body: plain sequential dot, the reference order.
              for (int64_t e = 0; e < d; ++e)
                dot += q[e] *
                       KvElem<decltype(kv_tag)::value>(k_base, kbase + e, k_scale);
            }
            dot *= scale;
            if (softcap > 0.0f) dot = softcap * std::tanh(dot / softcap);
            if (!keep(t, j)) dot = -std::numeric_limits<float>::infinity();
            probs[static_cast<size_t>(j - jmin)] = dot;
            if (dot > m) m = dot;
            }
          }
          // Pass 2: exp + denominator. The sink's own contribution is
          // exp(sink - m), NOT exp(0): m starts AT the sink but pass 1 then
          // grows it past the sink whenever any score is larger, and an
          // un-rescaled exp(0) seed silently turns the sink into exp(m - m)
          // -- a LARGER term than the sink deserves, which shrinks every
          // value weight (observed on Flint, whose per-head sinks are small:
          // the attention output off by ~6%, the model logits off by ~2).
          // Seeding at exp(sink - m_final) is bit-identical to the old seed
          // whenever the sink IS the max (exp(0) == 1.0f, the MiMoV2
          // large-sink regime this kernel was written for) and correct
          // everywhere else. The online-softmax arms (`cpu_mla_attn.cpp`,
          // `cuda_mla_attn.cu`) rescale their seed as m grows and never had
          // the defect.
          float denom = sink_p != nullptr ? std::exp(sink_p[h] - m) : 0.0f;
          for (int64_t j = jmin; j <= jmax; ++j) {
            const float e = std::exp(probs[static_cast<size_t>(j - jmin)] - m);
            probs[static_cast<size_t>(j - jmin)] = e;
            denom += e;
          }
          const float inv = 1.0f / denom;  // every valid decoder/encoder window has >= 1 key
          // Pass 3: weighted sum of V (f32 accumulation), stored at out's dtype.
          for (int64_t e = 0; e < d_v; ++e) acc[static_cast<size_t>(e)] = 0.0f;
          for (int64_t j = jmin; j <= jmax;) {
            // FLINT-SLIDING-PAGESCAN (M-A hoist): page-major walk, same
            // ascending key order; the block id and the page base leave the
            // key loop. The pages slice is the ONE pass-1 computed above.
            const int64_t pb = j / block_size;
            const int64_t blk = pages[static_cast<size_t>(pb - page0)];
            const int64_t vpage = blk * vc_blk + g * vc_hd;
            const int64_t page_end = std::min(jmax, (pb + 1) * block_size - 1);
            for (; j <= page_end; ++j) {
              const int64_t off = j - pb * block_size;
              const int64_t vbase = vpage + off * vc_pg;
            const float pw = probs[static_cast<size_t>(j - jmin)] * inv;
            for (int64_t e = 0; e < d_v; ++e)
              if (scalar_fma)
                acc[static_cast<size_t>(e)] = std::fma(
                    pw, KvElem<decltype(kv_tag)::value>(v_base, vbase + e, v_scale),
                    acc[static_cast<size_t>(e)]);
              else
                acc[static_cast<size_t>(e)] +=
                    pw * KvElem<decltype(kv_tag)::value>(v_base, vbase + e, v_scale);
            }
          }
          StoreRowF32(out, qoff, d_v, acc.data());
          }
        }
    });
  };

  // ONE 4-way switch for the whole call, instead of a branch per element.
#define VT_KV_KIND_CASE(kind)                                \
  case KvKind::kind:                                         \
    run(std::integral_constant<KvKind, KvKind::kind>{});     \
    break
  switch (kv_kind) {
    VT_KV_KIND_CASE(kF32);
    VT_KV_KIND_CASE(kF16);
    VT_KV_KIND_CASE(kBF16);
    VT_KV_KIND_CASE(kFp8);
  }
#undef VT_KV_KIND_CASE
}

}  // namespace

// KERNEL-ATTN-PAGED consumer adjudication (kolibri11-u3, corrected 2026-11-30):
// the F16 K vec-dot of ggml's CPU flash_attn_ext is ggml_vec_dot_f16_f32
// (ggml-cpu/ggml-cpu.c:225-230 @ 5f4d22289: vec_dot_type GGML_TYPE_F32, Q is
// never rounded), whose body (ggml-cpu/vec.cpp:432-455) widens F16 chunks of
// 64 into a stack buffer and calls ggml_vec_dot_f32 per chunk into a DOUBLE
// sumf. ggml_vec_dot_f32 on the fp16 NEON block is GGML_F32_STEP 16 / EPR 4 /
// ARR 4 (simd-mappings.h:358-360): four float32x4 vfmaq_f32 accumulators per
// 16-element block, the GGML_F32x4_REDUCE tree (offset 2, 1) and one
// vaddvq_f32 per np run, then the leftovers loop — which GCC vectorized in
// the pinned build with reassociation: 4-lane fmul, sum+v0, v1+sum, v2+sum,
// sum+v3, remainder via fused fmadd (verified against the disassembly of the
// pinned libggml-cpu). The twin is bit-exact to the LIVE library over
// 57000/57000 rows across d in {1..513}; the earlier ggml_vec_dot_f16
// transcription (f16 accumulators, Q rounded to the F16 grid) and the first
// STEP 32 / ARR 8 widened transcription were each NOT bit-exact.
// Compiled per-file without f32 contraction where the tail must split; the
// fused remainder below uses an explicit fmaf, and no other expression here
// relies on contraction.
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
namespace {
// ggml_vec_dot_f32's body (STEP 16 / EPR 4 / ARR 4 + the GCC leftovers order).
float VecDotF32GgmlNeon(int n, const float* x, const float* y) {
  float sumf = 0.0f;
  int i = 0;
  const int np = n & ~15;  // GGML_F32_STEP = 16
  float32x4_t sum[4];
  for (auto& v : sum) v = vdupq_n_f32(0.0f);
  for (; i < np; i += 16) {
    for (int j = 0; j < 4; ++j) {
      sum[j] = vfmaq_f32(sum[j], vld1q_f32(x + i + j * 4),
                         vld1q_f32(y + i + j * 4));
    }
  }
  // GGML_F32x4_REDUCE with GGML_F32_ARR 4: offset 2, 1, then the widen.
  float32x4_t s = vaddq_f32(sum[0], sum[2]);
  const float32x4_t s2 = vaddq_f32(sum[1], sum[3]);
  s = vaddq_f32(s, s2);
  sumf += vaddvq_f32(s);
  // Leftovers, in the pinned build's GCC-vectorized order.
  const int nr = n - np;
  const int grouped = nr & ~3;
  for (int k = 0; k < grouped; k += 4) {
    const float32x4_t v = vmulq_f32(vld1q_f32(x + i + k), vld1q_f32(y + i + k));
    const float l0 = vgetq_lane_f32(v, 0);
    const float l1 = vgetq_lane_f32(v, 1);
    const float l2 = vgetq_lane_f32(v, 2);
    const float l3 = vgetq_lane_f32(v, 3);
    sumf = sumf + l0;
    sumf = l1 + sumf;
    sumf = l2 + sumf;
    sumf = sumf + l3;
  }
  for (int k = grouped; k < nr; ++k) sumf = std::fmaf(x[i + k], y[i + k], sumf);
  return sumf;
}
}  // namespace

float DotF16WidenF32GgmlNeon(const uint16_t* x, const float* y, int64_t n) {
  double sumf = 0.0;
  int64_t i = 0;
  float tx[64];
  for (; i + 64 <= n; i += 64) {
    // ggml_vec_dot_f16_f32 widens 64-element chunks of K to F32 (the
    // GGML_CPU_FP16_TO_FP32 conversion) and runs ggml_vec_dot_f32 per chunk.
    for (int j = 0; j < 64; ++j) tx[j] = vt::F16ToF32(x[i + j]);
    sumf += static_cast<double>(VecDotF32GgmlNeon(64, tx, y + i));
  }
  if (i < n) {
    const int nr = static_cast<int>(n - i);
    for (int j = 0; j < nr; ++j) tx[j] = vt::F16ToF32(x[i + j]);
    sumf += static_cast<double>(VecDotF32GgmlNeon(nr, tx, y + i));
  }
  return static_cast<float>(sumf);
}
#endif  // __ARM_NEON && __ARM_FEATURE_FP16_VECTOR_ARITHMETIC

namespace {

struct Registrar {
  Registrar() {
    RegisterOp(OpId::kPagedAttention, DeviceType::kCPU,
               reinterpret_cast<void*>(static_cast<PagedAttentionFn>(&PagedAttentionKernel)));
  }
} registrar;

}  // namespace
}  // namespace vt::cpu
