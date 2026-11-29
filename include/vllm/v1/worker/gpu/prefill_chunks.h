// ENG-CHUNKED-PREFILL: the engine-level prefill chunking seam.
//
// Spec: `.agents/specs/chunked-prefill.md` (amended 2026-11-29). The pinned
// mechanism is llama.cpp `abca6920035ed77c1d80eaf23d066e9d3a7c5b23`'s SERVER
// prompt-fill checkpoint policy — `tools/server/server-context.cpp`
// `pre_decode()`, the `checkpoint_offsets[] = {4 + n_ubatch, 4}` early break
// of the fill loop (upstream PR #20288), NOT `llama-batch.cpp` splitting
// (with `n_rs_seq == 0` the fill is greedy; one ubatch per server batch).
//
// The rule, transcribed from the pinned source (server-context.cpp:4479-4495
// @ abca69200): while filling a server batch up to `n_batch` tokens, AFTER
// each pushed token break early when
//
//     task->n_tokens() == slot.prompt.n_tokens() + min(n_batch, offset)
//
// for any offset in `{4 + n_ubatch, 4}` — the server intentionally stops the
// batch 4 (or 4 + n_ubatch) tokens before the prompt end so a context
// checkpoint can be created. `do_checkpoint` gates the whole block:
// `n_ctx_checkpoints > 0` AND the task is a COMPLETION AND the memory shape
// admits checkpoints AND no mtmd chunk intervened. In this seam the knob is
// the gate: `prefill_ubatch == 0` (the default) leaves `do_checkpoint == false`
// and the whole scheduled range is ONE chunk — byte-identical to today.
//
// Mapping to our engine: the server batch (fill cap `n_batch`) is the
// SCHEDULER step's scheduled token range, so `n_batch` maps to the per-step
// token budget (`--max-num-batched-tokens`), which caps the range exactly as
// the server's fill cap does; `n_ubatch` maps to `EngineParams::prefill_ubatch`
// (the knob this row adds). A whole-prompt single-request prefill step with
// `T` scheduled tokens therefore splits exactly as a server task of `T`
// prompt tokens does at `-b budget -ub knob`.
#ifndef VLLM_V1_WORKER_GPU_PREFILL_CHUNKS_H_
#define VLLM_V1_WORKER_GPU_PREFILL_CHUNKS_H_

#include <algorithm>
#include <cstdint>
#include <vector>

#include "vllm/v1/attention/backend.h"  // CommonAttentionMetadata

namespace vllm::v1 {

// THE SPLIT RULE, transcribed (see the file comment for the pinned source).
// Simulates the server's prompt-fill loop over one scheduled token range of
// `total_tokens` rows: fill greedily up to `n_batch`, break early at the
// checkpoint offsets when `checkpoints_enabled`. Each element is one chunk's
// token count; the chunks concatenate to `total_tokens` in order. Every chunk
// is >= 1 (the break is only evaluated after a token is pushed), so the
// simulation always terminates.
//
// With `checkpoints_enabled == false` the answer is exactly one chunk — the
// `n_ctx_checkpoints`-off gate of the pinned rule.
inline std::vector<int32_t> PrefillCheckpointChunks(int total_tokens,
                                                    int n_batch, int n_ubatch,
                                                    bool checkpoints_enabled) {
  std::vector<int32_t> chunks;
  int filled = 0;  // slot.prompt.n_tokens() so far, range-local.
  while (filled < total_tokens) {
    const int cap = std::min(n_batch, total_tokens - filled);
    int n = 0;  // tokens pushed into THIS server batch.
    while (n < cap) {
      ++n;  // the loop pushes a token, THEN evaluates the breaks.
      if (!checkpoints_enabled) continue;
      // server-context.cpp:4480 `static const int checkpoint_offsets[] =
      // {4 + n_ubatch, 4};` — parameterized here because OUR n_ubatch is the
      // knob, not a context constant.
      const int checkpoint_offsets[2] = {4 + n_ubatch, 4};
      bool should_break = false;
      for (const int offset : checkpoint_offsets) {
        const int n_last = std::min(n_batch, offset);
        if (total_tokens == filled + n + n_last) {
          should_break = true;
          break;
        }
      }
      if (should_break) break;
    }
    chunks.push_back(n);
    filled += n;
  }
  return chunks;
}

// THE RUNNER'S PER-STEP DECISION (spec Design 2): whether this step's
// scheduled range splits into checkpoint chunks, and into which. Empty vector
// == no split == ONE forward over the whole range — the T4 inertness
// contract. The gate mirrors the pinned `do_checkpoint` chain plus this
// runner's OWN applicability limits (spec `## Owed` defers everything but the
// single-request prefill):
//   - knob == 0                      -> no split (default inert).
//   - multi-request / pure-decode / speculative / multimodal steps -> no
//     split (the split rule is pinned per server task = per request; mixed
//     steps are owed).
//   - gathered-logits steps only: the chunk loop hands the sampler the FINAL
//     chunk's lm_head rows (the last prompt token's row). A step that owes
//     prompt logits takes the full-logits route, whose [T, vocab] output the
//     seam cannot concat per chunk — those steps do not split.
//   - stale host ids (async combine) or a LIVE device-id buffer -> no split;
//     the device-id channel is a whole-step invariant the chunk loop does not
//     maintain.
inline std::vector<int32_t> PlanPrefillChunks(
    int prefill_ubatch, int n_batch, int num_reqs, int num_actual_tokens,
    bool spec, bool multimodal, bool gathered_logits, bool device_ids_live) {
  if (prefill_ubatch <= 0) return {};
  if (num_reqs != 1) return {};
  if (num_actual_tokens <= num_reqs) return {};  // pure decode (or empty).
  if (spec || multimodal || !gathered_logits || device_ids_live) return {};
  return PrefillCheckpointChunks(num_actual_tokens, n_batch, prefill_ubatch,
                                 /*checkpoints_enabled=*/true);
}

// ONE CHUNK'S CommonAttentionMetadata, sliced from the whole-step one. The
// chunk covers token rows [begin, end) of the single request's packed stream.
// Field semantics preserved (see the struct's comments):
//   - seq_lens: context THROUGH the chunk's last token
//     (num_computed + end), not the whole step's.
//   - num_computed_tokens_cpu: context BEFORE the chunk's first token
//     (num_computed + begin) — the continuation marker that makes chunk k+1
//     read the state chunk k wrote.
//   - query_start_loc: rebuilt {0, end-begin}; num_actual_tokens/max_query_len
//     the chunk's own width; slot_mapping sliced to the chunk's rows.
//   - the block table is request-level and rides through unchanged.
inline CommonAttentionMetadata SliceCommonAttentionMetadata(
    const CommonAttentionMetadata& cam, int begin, int end) {
  CommonAttentionMetadata chunk;
  chunk.query_start_loc = {0, end - begin};
  chunk.query_start_loc_cpu = chunk.query_start_loc;
  const int computed0 = cam.num_computed_tokens_cpu.empty()
                            ? 0
                            : cam.num_computed_tokens_cpu[0];
  chunk.seq_lens = {computed0 + end};
  chunk.seq_lens_cpu = chunk.seq_lens;
  chunk.num_computed_tokens_cpu = {computed0 + begin};
  chunk.num_reqs = 1;
  chunk.num_actual_tokens = end - begin;
  chunk.max_query_len = end - begin;
  chunk.max_seq_len = cam.max_seq_len;
  chunk.block_table_tensor = cam.block_table_tensor;
  chunk.block_table_num_cols = cam.block_table_num_cols;
  // HYBRID NO-FULL-ATTN-GROUP SHAPE (consumer crash, inkling2_loop): when the
  // model's target attention group is not kFullAttention/kMlaAttention
  // (inkling2_loop publishes its packed KV group as a SlidingWindowSpec), the
  // runner's full_attn_group_id_ stays the -1 sentinel and
  // MakeCommonAttentionMetadata leaves the step's slot_mapping EMPTY — and the
  // whole-step path passes that empty vector through untouched. Mirror it: an
  // empty step-level slot_mapping rides through empty. Slicing
  // `begin() + begin` on the empty vector was the SIGSEGV.
  if (!cam.slot_mapping.empty()) {
    chunk.slot_mapping.assign(cam.slot_mapping.begin() + begin,
                              cam.slot_mapping.begin() + end);
  }
  chunk.causal = cam.causal;
  chunk.uniform_spec_query_len = 0;
  return chunk;
}

}  // namespace vllm::v1

#endif  // VLLM_V1_WORKER_GPU_PREFILL_CHUNKS_H_
