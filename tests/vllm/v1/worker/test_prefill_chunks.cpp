// ENG-CHUNKED-PREFILL: the split-rule and chunk-seam tests (spec §Tests T1–T4).
//
// ORACLE. llama.cpp `abca6920035ed77c1d80eaf23d066e9d3a7c5b23`,
// `tools/server/server-context.cpp` `pre_decode()` prompt-fill checkpoint
// policy (upstream PR #20288): the fill loop breaks early at
// `checkpoint_offsets[] = {4 + n_ubatch, 4}` when
// `task->n_tokens() == slot.prompt.n_tokens() + min(n_batch, offset)`,
// gated on `do_checkpoint` (n_ctx_checkpoints ON for COMPLETION tasks). The
// decisive instrumented experiment (2026-11-29, two clean passes) measured a
// 10-token prompt at `-b 16 -ub 16` splitting into server batches of 6 then 4
// — this suite pins that rule, not a fitted {6, 4}.
//
// CPU-only, no model: every case is a pure function of the rule.
#include <doctest/doctest.h>

#include <cstdint>
#include <vector>

#include "vllm/v1/attention/backends/gdn_attn.h"
#include "vllm/v1/worker/gpu/prefill_chunks.h"

namespace {

using vllm::v1::CommonAttentionMetadata;
using vllm::v1::GDNAttentionMetadata;
using vllm::v1::GDNAttentionMetadataBuilder;
using vllm::v1::PlanPrefillChunks;
using vllm::v1::PrefillCheckpointChunks;

int Total(const std::vector<int32_t>& chunks) {
  int t = 0;
  for (const int c : chunks) t += c;
  return t;
}

// ONE whole-step CommonAttentionMetadata for a single request whose prefill
// runs positions [computed0, computed0 + T), mirroring what
// MakeCommonAttentionMetadata builds for a prefill-only step.
CommonAttentionMetadata OneReqCam(int computed0, int t, int block_table_cols) {
  CommonAttentionMetadata cam;
  cam.query_start_loc = {0, t};
  cam.query_start_loc_cpu = cam.query_start_loc;
  cam.seq_lens = {computed0 + t};
  cam.seq_lens_cpu = cam.seq_lens;
  cam.num_computed_tokens_cpu = {computed0};
  cam.num_reqs = 1;
  cam.num_actual_tokens = t;
  cam.max_query_len = t;
  cam.max_seq_len = computed0 + t;
  cam.block_table_tensor.assign(static_cast<size_t>(block_table_cols), 7);
  cam.block_table_num_cols = block_table_cols;
  for (int i = 0; i < t; ++i) cam.slot_mapping.push_back(computed0 + i);
  cam.causal = true;
  return cam;
}

}  // namespace

// ── T1: the split rule, table-driven ─────────────────────────────────────────
TEST_CASE("T1: PrefillCheckpointChunks transcribes the pinned server rule") {
  SUBCASE("the concrete oracle case: 10 tokens, -b 16 -ub 16 -> (6, 4)") {
    // The observed prefill sequence (2026-11-29 experiment, two passes):
    // first batch stops at 6 because 10 == 6 + min(16, 4), i.e. 4 before the
    // prompt end, so the checkpoint can be created; the second batch fills
    // the remaining 4.
    CHECK(PrefillCheckpointChunks(10, 16, 16, true) ==
          std::vector<int32_t>{6, 4});
  }

  SUBCASE("prompt shorter than ub still splits 4-before-the-end") {
    // offset 4 fires at prompt_n == 1: 5 == 1 + min(16, 4).
    CHECK(PrefillCheckpointChunks(5, 16, 16, true) ==
          std::vector<int32_t>{1, 4});
    // Prompts at or under 4 tokens never reach an offset boundary.
    CHECK(PrefillCheckpointChunks(4, 16, 16, true) == std::vector<int32_t>{4});
    CHECK(PrefillCheckpointChunks(1, 16, 16, true) == std::vector<int32_t>{1});
  }

  SUBCASE("prompt == ub (16 at -b 16 -ub 16)") {
    // The greedy cap never binds; the offset-4 break fires at 12.
    CHECK(PrefillCheckpointChunks(16, 16, 16, true) ==
          std::vector<int32_t>{12, 4});
  }

  SUBCASE("prompt > ub with remainder: cap + offsets interleave") {
    // T=20, B=16, ub=16: offset 4+ub=20 fires (min(16,20)=16) at n=4 -> (4);
    // then offset 4 fires at 16 -> (12); remainder 4. 4 + 12 + 4 = 20.
    CHECK(PrefillCheckpointChunks(20, 16, 16, true) ==
          std::vector<int32_t>{4, 12, 4});
    // T=40: the n_batch cap binds first at 16, then offsets take over:
    // (16, 8, 12, 4).
    CHECK(PrefillCheckpointChunks(40, 16, 16, true) ==
          std::vector<int32_t>{16, 8, 12, 4});
  }

  SUBCASE("F2: n_batch >= n_ubatch + 4 — the 4 + n_ubatch offset fires FIRST") {
    // offsets are iterated in `{4 + n_ubatch, 4}` order and the FIRST match
    // breaks (server-context.cpp:4480-4490 @ abca69200). With ub=4 the 8
    // offset fires before the 4 offset can, so T=12 splits into three 4s —
    // NOT {8, 4}, which is what swapping the array to {n_ubatch, 4} yields.
    CHECK(PrefillCheckpointChunks(12, 16, 4, true) ==
          std::vector<int32_t>{4, 4, 4});
    // Same ordering at ub=8: the 12 offset breaks at 1, then the 4 offset at
    // 9. The {n_ubatch, 4} reading gives {5, 4, 4} here instead.
    CHECK(PrefillCheckpointChunks(13, 16, 8, true) ==
          std::vector<int32_t>{1, 8, 4});
  }

  SUBCASE("F2: 4 + n_ubatch exceeds n_batch — the min() half pins the cap") {
    // With ub=32, b=16 the first offset is 36 and min(n_batch, 36) == 16: the
    // break fires at n == T - 16 == 1, so the FIRST chunk is 1 and the rest
    // follows the 4 offset. Without the min() this offset could never fire
    // inside one batch.
    CHECK(PrefillCheckpointChunks(17, 16, 32, true) ==
          std::vector<int32_t>{1, 12, 4});
  }

  SUBCASE("checkpoints disabled -> no split (n_ctx_checkpoints off)") {
    CHECK(PrefillCheckpointChunks(10, 16, 16, false) ==
          std::vector<int32_t>{10});
    CHECK(PrefillCheckpointChunks(40, 16, 16, false) ==
          std::vector<int32_t>{16, 16, 8});
  }

  SUBCASE("a multi-sequence range is one range to the rule (spec ## Owed)") {
    // The seam currently mirrors ONE server task per step; a multi-request
    // step's scheduled range is therefore applied to the rule as a single
    // stream — the documented Owed boundary, asserted here so the behavior is
    // pinned rather than accidental.
    // T=30: offset 4+ub=20 fires (min(16,20)=16) at n=14; then offset 4 at
    // 26; remainder 4. 14 + 12 + 4 = 30.
    CHECK(PrefillCheckpointChunks(30, 16, 16, true) ==
          std::vector<int32_t>{14, 12, 4});
  }

  SUBCASE("every chunking sums to the total and has no empty chunk") {
    for (const int t : {1, 2, 3, 4, 5, 6, 7, 10, 12, 16, 17, 20, 23, 40, 64}) {
      for (const int b : {4, 8, 16, 32}) {
        for (const int u : {1, 4, 8, 16}) {
          const auto chunks = PrefillCheckpointChunks(t, b, u, true);
          REQUIRE(!chunks.empty());
          CHECK(Total(chunks) == t);
          for (const int c : chunks) CHECK(c >= 1);
        }
      }
    }
  }
}

// ── T1b/T2 planning gate: the runner's per-step decision ────────────────────
TEST_CASE("T1b: PlanPrefillChunks gates the split on the runner's limits") {
  SUBCASE("knob unset (0) -> no split, ever (T4 inertness)") {
    CHECK(PlanPrefillChunks(0, 2048, 1, 10, false, false, true, false).empty());
    CHECK(PlanPrefillChunks(0, 16, 1, 40, false, false, true, false).empty());
  }
  SUBCASE("multi-request, pure-decode, spec, mm, full-logits, live device ids") {
    CHECK(PlanPrefillChunks(16, 16, 2, 10, false, false, true, false).empty());
    CHECK(PlanPrefillChunks(16, 16, 1, 1, false, false, true, false).empty());
    CHECK(PlanPrefillChunks(16, 16, 1, 10, true, false, true, false).empty());
    CHECK(PlanPrefillChunks(16, 16, 1, 10, false, true, true, false).empty());
    CHECK(PlanPrefillChunks(16, 16, 1, 10, false, false, false, false).empty());
    CHECK(PlanPrefillChunks(16, 16, 1, 10, false, false, true, true).empty());
  }
  SUBCASE("an eligible single-request prefill splits per the rule") {
    CHECK(PlanPrefillChunks(16, 16, 1, 10, false, false, true, false) ==
          std::vector<int32_t>{6, 4});
  }
}

// ── T2: the chunk slices the step's token rows exactly ──────────────────────
TEST_CASE("T2: SliceCommonAttentionMetadata yields the chunk's token rows") {
  const CommonAttentionMetadata cam = OneReqCam(/*computed0=*/100, /*t=*/10,
                                                /*block_table_cols=*/4);
  const auto plan = PlanPrefillChunks(16, 16, 1, 10, false, false, true, false);
  REQUIRE(plan == std::vector<int32_t>{6, 4});

  int begin = 0;
  for (const int len : plan) {
    const int end = begin + len;
    const CommonAttentionMetadata chunk =
        vllm::v1::SliceCommonAttentionMetadata(cam, begin, end);
    CHECK(chunk.num_reqs == 1);
    CHECK(chunk.num_actual_tokens == len);
    CHECK(chunk.max_query_len == len);
    CHECK(chunk.query_start_loc == std::vector<int32_t>{0, len});
    // Context before the chunk = computed0 + begin; through it = computed0 + end.
    CHECK(chunk.num_computed_tokens_cpu ==
          std::vector<int32_t>{100 + begin});
    CHECK(chunk.seq_lens == std::vector<int32_t>{100 + end});
    // The chunk's KV slot ids are the step's rows [begin, end).
    REQUIRE(chunk.slot_mapping.size() == static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) {
      CHECK(chunk.slot_mapping[static_cast<size_t>(i)] == 100 + begin + i);
    }
    // The block table is request-level and rides through.
    CHECK(chunk.block_table_tensor == cam.block_table_tensor);
    CHECK(chunk.block_table_num_cols == cam.block_table_num_cols);
    begin = end;
  }
  CHECK(begin == 10);
}

// ── T2b: the hybrid no-full-attn-group shape (the consumer crash) ────────────
//
// The Inkling-2-Mini crash (ENG-CHUNKED-PREFILL, consumer report, gdb frame
// `vllm::v1::SliceCommonAttentionMetadata`): inkling2_loop publishes its packed
// KV group as a `SlidingWindowSpec` (kind kSlidingWindow), so the runner's
// `full_attn_group_id_` stays the -1 sentinel (runner.cpp only selects
// kFullAttention/kMlaAttention groups) and `MakeCommonAttentionMetadata` leaves
// the step's `slot_mapping` EMPTY (the `group < slot_mapping.size()` guard is
// false for the cast sentinel). The whole-step path passes that empty
// slot_mapping through untouched — the hybrid forward reads its pages through
// the runner's per-group tables, not through cam.slot_mapping. The chunk loop
// must mirror that: an empty step-level slot_mapping rides through empty, never
// sliced (slicing `begin()+begin` on an empty vector is the SIGSEGV).
TEST_CASE("T2b: SliceCommonAttentionMetadata rides the empty slot_mapping through") {
  CommonAttentionMetadata cam = OneReqCam(/*computed0=*/0, /*t=*/10,
                                          /*block_table_cols=*/0);
  // MakeCommonAttentionMetadata with the -1 group sentinel: no slot rows, no
  // block table — exactly the shape the whole-step path hands the model.
  cam.slot_mapping.clear();
  cam.block_table_tensor.clear();
  cam.block_table_num_cols = 0;
  const auto plan = PlanPrefillChunks(16, 16, 1, 10, false, false, true, false);
  REQUIRE(plan == std::vector<int32_t>{6, 4});

  int begin = 0;
  for (const int len : plan) {
    const int end = begin + len;
    const CommonAttentionMetadata chunk =
        vllm::v1::SliceCommonAttentionMetadata(cam, begin, end);
    // THE WHOLE-STEP MIRROR: the step carried no slot rows, so the chunk
    // carries none either — not a sliced-out-of-empty-vector read.
    CHECK(chunk.slot_mapping.empty());
    CHECK(chunk.block_table_tensor.empty());
    CHECK(chunk.block_table_num_cols == 0);
    // Everything the step DID carry is still sliced normally.
    CHECK(chunk.num_actual_tokens == len);
    CHECK(chunk.query_start_loc == std::vector<int32_t>{0, len});
    CHECK(chunk.seq_lens == std::vector<int32_t>{end});
    begin = end;
  }
  CHECK(begin == 10);
}

// ── T3: the state hand-off across a chunk boundary ──────────────────────────
TEST_CASE("T3: chunk k+1 reads the state slot chunk k wrote") {
  CommonAttentionMetadata cam = OneReqCam(0, 10, 4);
  const auto plan = PlanPrefillChunks(16, 16, 1, 10, false, false, true, false);
  REQUIRE(plan == std::vector<int32_t>{6, 4});

  // Per chunk, the runner rebuilds the GDN metadata from the chunk's cam with
  // the SAME remapped state-slot table (one compact slot per sequence; the
  // GdnStateCache buffers are persistent and written in place).
  std::vector<int32_t> gdn_state_slots = {42};  // req 0 -> slot 42.
  // The remapped state-slot table rides the block table's column 0.
  cam.block_table_tensor[0] = gdn_state_slots[0];
  vllm::v1::GDNAttentionMetadataBuilder builder;
  int begin = 0;
  int prev_slot = -1;
  int prev_has_initial = -1;
  for (const int len : plan) {
    const int end = begin + len;
    const CommonAttentionMetadata chunk =
        vllm::v1::SliceCommonAttentionMetadata(cam, begin, end);
    const vllm::v1::GDNAttentionMetadata gdn = builder.build(/*common_prefix_len=*/0,
                                                   chunk);
    // The chunk's recurrent input state is the slot table's entry, unchanged
    // across chunks: chunk k+1 addresses exactly what chunk k wrote.
    REQUIRE(gdn.prefill_state_indices.has_value());
    REQUIRE(gdn.prefill_state_indices->size() == 1);
    const int slot = (*gdn.prefill_state_indices)[0];
    CHECK(slot == gdn_state_slots[0]);
    // has_initial_state == "context before this chunk > 0": chunk 0 starts
    // fresh; every later chunk CONTINUES the previous chunk's written state.
    REQUIRE(gdn.has_initial_state.has_value());
    REQUIRE(gdn.has_initial_state->size() == 1);
    const int has_initial = (*gdn.has_initial_state)[0];
    CHECK(has_initial == (begin > 0 ? 1 : 0));
    if (begin > 0) {
      // THE HAND-OFF: the entering state (slot + continuation) is the state
      // the previous chunk addressed — no reallocation, no remap, no fresh
      // slot. The cache buffer itself is runner-persistent (written in place
      // by the GDN kernels), so bit-exactness holds by address identity.
      CHECK(slot == prev_slot);
      CHECK(has_initial == 1);
    }
    prev_slot = slot;
    prev_has_initial = has_initial;
    begin = end;
  }
  CHECK(prev_has_initial == 1);
}

// ── T4: default inertness ────────────────────────────────────────────────────
TEST_CASE("T4: knob unset plans exactly ONE forward per step") {
  // The runner consults PlanPrefillChunks BEFORE building forward input; an
  // empty plan takes the existing single-forward branch byte-identically.
  for (const int t : {1, 10, 2048}) {
    CHECK(PlanPrefillChunks(/*prefill_ubatch=*/0, 2048, 1, t, false, false,
                            true, false)
              .empty());
  }
  // And a knob whose rule yields one chunk also stays on the single-forward
  // branch (plan.size() <= 1).
  const auto plan = PlanPrefillChunks(16, 2048, 1, 3, false, false, true, false);
  REQUIRE(plan.size() == 1);
  CHECK(plan[0] == 3);
}
