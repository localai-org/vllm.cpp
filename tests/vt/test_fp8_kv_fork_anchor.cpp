// NEW-CANDIDATE-PORTS W9 stage 4: the real-weights fork-parity anchor for the
// fp8_ds_mla cache-row numerics (the W8 arms' surface, fp8_kv.h).
//
// The fixture bytes are REAL activations: the K/V latent rows one 16-token
// prefill of the PINNED checkpoint
// (`mistralai/NemoChonk-Nano-95B-A7B-Preview` @ 9cd610c3f4de49ebdaed5ca745acee74757713d6,
// the W5 pin) produced at the CPU arm's own FP8 cache-write site, captured by
// the stage-4 evidence run (see
// .agents/evidence/nemochonk-tt-w9-stage4-<date>/NOTES.md for the capture
// recipe, the fork-run recipe, and the divergence table). The goldens are the
// FORK's own reference outputs on the identical input bytes, executed on CPU
// through the Triton interpreter at the fork pin 16916ca8:
// `write_fp8_rows` (sparse_mqa_fp8_cache.py, the engine's do_kv_cache_update
// entry, sparse_mqa.py:536-543) for the 528-byte rows, and
// `triton_sparse_mqa_fp8_gather_bf16` (sparse_mqa_triton.py, the fork's
// prefill dequant, sparse_mqa.py:630-634) for the bf16 dequant.
//
// Scope (the stage-4 definition): the cache-row QUANT/DEQUANT numerics only —
// the byte path the W8 arms own. Not the attention math (the sdpa consumer's
// numeric profile is stage-1/2 recorded) and not the TT device kernel (that
// half of the spec's stage-4 stays QUEUED with the device window, recorded in
// the spec ## Owed). The floor the anchor compares at is the arm's EFFECTIVE
// cache-write floor (Fp8DsMlaEffectiveScaleFloor's 2^-23 lift) on BOTH sides;
// the fork engine's own default-floor (0.0) rows are a context measurement
// recorded in the evidence NOTES, not a gate here.
//
// Red-first record: the case ran GREEN first on real bytes (the W8 codec
// already mirrors the fork formula bit-exactly), so the red-first obligation
// is discharged by mutation — perturbing the quant's UE8M0 scale round-up in
// a scratch copy turns this case RED (every row diverges, first at payload
// byte 0, scale slots included), and the byte-for-byte restore returns it
// green (evidence NOTES, mutation table with sha-verified restores).
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "vt/fp8_kv.h"

namespace {

constexpr int64_t kHeadSize = 256;
constexpr int64_t kRowBytes = 528;   // Fp8DsMlaForkRowBytes(256)
constexpr int64_t kDeqBytes = 512;   // K bf16 (256) + V bf16 (256)

std::vector<uint8_t> ReadOrFail(const std::string& path, size_t bytes) {
  std::ifstream in(path, std::ios::binary);
  REQUIRE_MESSAGE(in, "cannot open fixture " << path);
  std::vector<uint8_t> data(bytes);
  in.read(reinterpret_cast<char*>(data.data()),
          static_cast<std::streamsize>(bytes));
  REQUIRE_MESSAGE(static_cast<size_t>(in.gcount()) == bytes,
                  "fixture " << path << " truncated: " << in.gcount()
                             << " of " << bytes << " bytes");
  return data;
}

}  // namespace

TEST_CASE("nemochonk fp8 cache rows: the W8 arms' quant/dequant numerics match "
          "the fork's own reference on real checkpoint bytes") {
  const std::string fixture_dir = NEMOCHONK_FIXTURE_DIR;
  // All 32 fixture tokens x [K f32 (256) | V f32 (256)]: records 0 and 7 of
  // the dump (the first and the last DSA sublayer); the capture recipe pins
  // which sublayers the 32 rows came from.
  constexpr int64_t kTokens = 32;
  const std::vector<uint8_t> input = ReadOrFail(
      fixture_dir + "/fp8-cache-realckpt-w9s4-kv.bin",
      static_cast<size_t>(kTokens) * 2 * kHeadSize * 4);
  const std::vector<uint8_t> fork_rows = ReadOrFail(
      fixture_dir + "/fp8-cache-realckpt-w9s4-fork-rows.bin",
      static_cast<size_t>(kTokens) * kRowBytes);
  const std::vector<uint8_t> fork_deq = ReadOrFail(
      fixture_dir + "/fp8-cache-realckpt-w9s4-fork-deq.bin",
      static_cast<size_t>(kTokens) * kDeqBytes * 2);

  const float kv_scale_floor =
      static_cast<float>(vt::Fp8DsMlaEffectiveScaleFloor(0.0));
  CHECK(kv_scale_floor == 0x1p-23f);

  for (int64_t t = 0; t < kTokens; ++t) {
    const float* k_row = reinterpret_cast<const float*>(
        &input[static_cast<size_t>((t * 2) * kHeadSize) * 4]);
    const float* v_row = reinterpret_cast<const float*>(
        &input[static_cast<size_t>((t * 2 + 1) * kHeadSize) * 4]);
    std::vector<uint8_t> our_row(static_cast<size_t>(kRowBytes), 0xABu);
    vt::WriteFp8DsMlaRow(k_row, v_row, kHeadSize, kv_scale_floor,
                         our_row.data());

    // THE ANCHOR: our quant bytes vs the fork reference's bytes on the same
    // input — the 528-byte row byte-for-byte (the E4M3 payload AND the four
    // F32 UE8M0 scale slots).
    const uint8_t* want = &fork_rows[static_cast<size_t>(t * kRowBytes)];
    const int64_t first_byte = [&] {
      for (int64_t i = 0; i < kRowBytes; ++i) {
        if (our_row[static_cast<size_t>(i)] != want[i]) return i;
      }
      return -1L;
    }();
    CHECK_MESSAGE(first_byte < 0,
                  "token ", t, ": our cache-row bytes diverge from the fork "
                  "reference (first at row byte ", first_byte, ")");

    // THE DEQUANT: our reader on our rows vs the fork gather kernel's bf16
    // output on ITS rows (identical bytes, per the check above).
    std::vector<uint16_t> our_deq(static_cast<size_t>(kDeqBytes), 0xdeadu);
    vt::DequantFp8DsMlaRow(our_row.data(), kHeadSize, our_deq.data(),
                           our_deq.data() + kHeadSize);
    const uint16_t* want_deq = reinterpret_cast<const uint16_t*>(
        &fork_deq[static_cast<size_t>(t * kDeqBytes) * 2]);
    const int64_t first_deq = [&] {
      for (int64_t i = 0; i < kDeqBytes; ++i) {
        if (our_deq[static_cast<size_t>(i)] != want_deq[i]) return i;
      }
      return -1L;
    }();
    CHECK_MESSAGE(first_deq < 0,
                  "token ", t, ": our dequantized bf16 rows diverge from the "
                  "fork reference (first at slot ", first_deq, ")");
  }
}
