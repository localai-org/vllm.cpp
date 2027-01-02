// W9 stage 1 — probe 2 (HOST, no card): the fork 528-byte row mapped into the
// pin's SCALED_FP8 row format, the scale-window assertion, and the roundtrip.
//
// SCRATCH STAGE-1 PROBE — deliberately NOT registered in any CMake target or
// test suite that gates run. Built by the explicit standalone-CMake invocation
// recorded in this directory's NOTES.md. Spec:
// .agents/specs/nemochonk-nano-tt-w9-device-fp8.md stage 1.
//
// Sources of truth, all read at the pin + 3 install (identity check in
// NOTES.md):
//   - the fork row: [K e4m3 (256) | V e4m3 (256) | 4 fp32 scales], 528 B
//     (sparse_mqa_fp8_cache.py:5-18 @ fork 16916ca8); the in-tree codec
//     vt::WriteFp8DsMlaRow / DequantFp8DsMlaRow stores and reads exactly that
//     (include/vt/fp8_kv.h:165,180).
//   - the pin row: [v_dim FP8 latent | v_dim/128 FP32 scales | K_DIM-v_dim
//     BF16 RoPE values], packed_kv_payload_bytes(K_DIM, v_dim)
//     (install/include/ttnn/operations/transformer/sdpa/device/kernels/
//     sparse_sdpa_common.hpp:84-87); the op requires v_dim % 128 == 0 and
//     (v_dim + scale bytes) % 16 == 0 (sparse_sdpa_device_operation.cpp:134-142
//     @ pin), which together force v_dim % 512 == 0.
//   - the scale window: every scale a power of two from 2^-23 to 2^7, block
//     max 448 * 2^7 = 57344, unchecked by the op (sparse_sdpa.hpp:57-62 @
//     pin); the in-op mechanism is fused_dequant_fp16_scale in the SAME pin
//     header (:40-57), included here so the assertion runs the PIN's own
//     arithmetic, not a reimplementation.
//
// Key structural finding this probe pins down (recorded in NOTES.md): the op
// reads V as the LEADING v_dim COLUMNS OF THE SAME ROW whose full width is K
// ("V = kv[..., :v_dim]", sparse_sdpa.hpp:24-25 @ pin), so an independent-K/V
// model like NemoChonk (wq/wk/wv, hd 256, NoPE — nemochonk_tt_forward.cpp:611)
// can only map V into the latent and K into the BF16 tail, with q zero on the
// latent half. The mapping below is that composition at the smallest legal
// geometry: v_dim 512 (V + zero pad), K_DIM 768 (tail = K exactly).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_common.hpp>

#include "vt/fp8_kv.h"  // the in-tree codec: the fork's exact algorithm

namespace {

constexpr int64_t kHeadSize = 256;  // fork _HEAD_SIZE (sparse_mqa_fp8_cache.py:8)
constexpr int64_t kForkRowBytes = 2 * kHeadSize + (kHeadSize / 128) * 8;  // 528
constexpr uint32_t kVDim = 512;   // smallest legal SCALED_FP8 latent
constexpr uint32_t kKDim = 768;   // tail = K_DIM - v_dim = 256 = K exactly
constexpr uint32_t kPinRowBytes = ::sparse_sdpa::packed_kv_payload_bytes(kKDim, kVDim);
static_assert(kPinRowBytes == 1040, "the recorded mapping geometry");
static_assert(::sparse_sdpa::scaled_kv_rope_offset_is_aligned(kVDim),
              "v_dim 512 passes the op's own alignment gate");

constexpr float kScaleFloor = 1.1920929e-07f;    // 2^-23, the fork's config scale floor
constexpr float kAmaxFloor = 5.34057617e-05f;    // 448 * 2^-23, the amax floor that forces it

struct ForkRowFixture {
  std::vector<uint8_t> row;    // kForkRowBytes
  std::vector<float> key_f32;  // the pre-quant K, kHeadSize
  std::vector<float> value_f32;
};

// One fork row via the IN-TREE codec (the fork's algorithm, byte-pinned by
// tests/vt/test_ops_dsa_indexer.cpp:1021,1050).
ForkRowFixture MakeForkRow(const float* key, const float* value, float scale_floor) {
  ForkRowFixture f;
  f.key_f32.assign(key, key + kHeadSize);
  f.value_f32.assign(value, value + kHeadSize);
  f.row.resize(kForkRowBytes);
  vt::WriteFp8DsMlaRow(key, value, kHeadSize, scale_floor, f.row.data());
  return f;
}

// The in-tree vt::F32ToBF16 (src/vt/dtype.cpp:340-347), mirrored LOCALLY
// because the scratch probe deliberately does not link the tree's objects:
// NaN quiet-truncate, otherwise round to nearest even.
uint16_t F32ToBf16Mirror(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x7FFFFFu)) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + rounding) >> 16);
}

uint32_t ScaleBits(float s) {
  uint32_t bits;
  std::memcpy(&bits, &s, sizeof(bits));
  return bits;
}

bool IsPow2(float s) {
  uint32_t b = ScaleBits(s);
  return s > 0.0f && (b & 0x007FFFFFu) == 0u;
}

// Decode a pin fp16-biased scale back to f32 (host-side fp16 decode, exact for
// the pow2 values the window admits).
float FusedScaleDecode(uint16_t h) {
  const uint32_t sign = (h >> 15) & 1u;
  const uint32_t biased = (h >> 10) & 0x1Fu;
  const uint32_t mantissa = h & 0x3FFu;
  double v;
  if (biased == 0) {
    v = std::ldexp(static_cast<double>(mantissa), -24);
  } else {
    v = std::ldexp(static_cast<double>(mantissa | 0x400u), static_cast<int>(biased) - 25);
  }
  return static_cast<float>(sign ? -v : v);
}

// The pin row image of one fork row, at the recorded geometry. Returns false
// when the fork row's scales fall outside the pin window (the lossless
// precondition).
bool MapForkRowToPin(const std::vector<uint8_t>& fork, std::vector<uint8_t>& pin) {
  pin.assign(kPinRowBytes, 0);
  const float* fork_scales = reinterpret_cast<const float*>(fork.data() + 2 * kHeadSize);
  // Latent: V bytes verbatim, then the zero pad whose two scale slots hold 1.0
  // (pad bytes are 0x00, so any scale dequantizes them to 0).
  std::memcpy(pin.data(), fork.data() + kHeadSize, kHeadSize);
  float* pin_scales = reinterpret_cast<float*>(pin.data() + kVDim);
  pin_scales[0] = fork_scales[2];  // the fork's V group 0
  pin_scales[1] = fork_scales[3];  // the fork's V group 1
  pin_scales[2] = 1.0f;            // zero pad, arbitrary in-window scale
  pin_scales[3] = 1.0f;
  // Tail: K carried bf16. The fork's fp8-grid K values times their pow2
  // scales are exactly representable in bf16 (4 significand bits <= 8), so
  // this leg is EXACT, not a rounding.
  for (int64_t i = 0; i < kHeadSize; ++i) {
    const float v = vt::F8E4M3ToF32(fork[static_cast<size_t>(i)]) * fork_scales[i / 128];
    const uint16_t bf = F32ToBf16Mirror(v);
    std::memcpy(pin.data() + kVDim + (kVDim / 128) * 4 + static_cast<size_t>(i) * 2, &bf, 2);
  }
  // The lossless precondition: every scale the pin row carries must sit in the
  // window the pin header names.
  for (int i = 0; i < 4; ++i) {
    const float s = pin_scales[i];
    if (!(s == 0.0f || (IsPow2(s) && s >= 1.1920929e-07f /*2^-23*/ && s <= 128.0f /*2^7*/))) {
      return false;
    }
  }
  return true;
}

// The reverse mapping: pin row back to a fork row. Payload bytes must come
// back identical and the K scales bit-identical, because the tail values are
// already on the fp8-times-pow2 grid.
bool UnmapPinRowToFork(const std::vector<uint8_t>& pin, std::vector<uint8_t>& fork) {
  fork.assign(kForkRowBytes, 0);
  std::memcpy(fork.data() + kHeadSize, pin.data(), kHeadSize);  // V bytes back
  std::memcpy(fork.data() + 2 * kHeadSize + 8, pin.data() + kVDim, 8);  // V scales back
  // K: bf16 tail -> f32 -> the codec (requant). On a mapped pin row the tail
  // values ARE fp8-grid x pow2, so the codec's ceil-pow2 scale and RNE bytes
  // must reproduce the original row exactly.
  std::vector<float> k_f32(kHeadSize);
  const uint8_t* tail = pin.data() + kVDim + (kVDim / 128) * 4;
  for (int64_t i = 0; i < kHeadSize; ++i) {
    uint16_t bf;
    std::memcpy(&bf, tail + static_cast<size_t>(i) * 2, 2);
    uint32_t wide = static_cast<uint32_t>(bf) << 16;
    std::memcpy(&k_f32[static_cast<size_t>(i)], &wide, 4);
  }
  vt::QuantE4m3Ue8m0Groups(k_f32.data(), kHeadSize, 128, kAmaxFloor, fork.data(),
                           reinterpret_cast<float*>(fork.data() + 2 * kHeadSize));
  return true;
}

}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("probe-geometry: pin row bytes for K_DIM=%u v_dim=%u = %u\n", kKDim, kVDim,
              kPinRowBytes);
  int failures = 0;

  // ── Section 1: the pin's own scale arithmetic over the window boundary ──
  // fused_dequant_fp16_scale is the pin's constexpr (sparse_sdpa_common.hpp:40
  // -57 @ pin): scales below 2^-23 flush to zero, scales above 2^7 saturate to
  // the fp16 max, in-window pow2 scales are exact. OFFSET = 9.
  std::printf(
      "scale-window: value        fp32_bits  fp16biased  outcome\n");
  struct ScaleCase { const char* name; float s; bool expect_exact; bool zero_ok; };
  const ScaleCase cases[] = {
      {"0 (zero group)", 0.0f, false, true},
      {"2^-26 (tiny)", std::ldexp(1.0f, -26), false, false},
      {"2^-23 (floor)", std::ldexp(1.0f, -23), true, false},
      {"2^-22", std::ldexp(1.0f, -22), true, false},
      {"2^0", 1.0f, true, false},
      {"2^7 (ceil)", 128.0f, true, false},
      {"2^8 (over)", 256.0f, false, false},
      {"2^12 (huge)", 4096.0f, false, false},
  };
  for (const ScaleCase& c : cases) {
    const uint16_t h = ::sparse_sdpa::fused_dequant_fp16_scale(ScaleBits(c.s));
    const float back = h == 0 ? 0.0f : FusedScaleDecode(h) / 512.0f;  // 2^OFFSET = 2^9
    const bool exact = h != 0 && back == c.s;
    // A zero-group scale maps to fp16 zero, and a zero-group's bytes are zero,
    // so the flush IS the correct dequant there (sparse_sdpa_common.hpp:53
    // "Zero (padding rows) stays zero").
    const bool ok = (exact == c.expect_exact) || (c.zero_ok && h == 0);
    if (!ok) ++failures;
    std::printf("scale-window: %-14s 0x%08X   0x%04X      %s%s\n", c.name, ScaleBits(c.s), h,
                exact ? "exact" : (h == 0 ? "FLUSHED->0" : "SATURATED"),
                ok ? "" : "  <-- UNEXPECTED");
  }
  // The block-max constant the header names: 448 * 2^7.
  const float block_max = 448.0f * std::ldexp(1.0f, 7);
  if (block_max != 57344.0f) ++failures;
  std::printf("scale-window: block max 448*2^7 = %.6g (header says 57344)\n", block_max);

  // ── Section 2: which scales the FORK codec actually produces ────────────
  // vt::QuantE4m3Ue8m0Groups is the fork's exact algorithm. With the config
  // floor at 0 the deep-underflow bins produce scales below 2^-23; with the
  // floor at 448*2^-23 none can.
  std::mt19937 rng(20270101u);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  int below_floor0 = 0, below_floored = 0, above_ceil = 0, total_groups = 0;
  for (int trial = 0; trial < 512; ++trial) {
    std::vector<float> x(128);
    // ONE exponent per group, swept across trials, so some groups are
    // entirely deep-underflow (scale below 2^-23) and some entirely huge
    // (scale above 2^7). Mixed per-element exponents would make every amax
    // huge and only the ceiling side reachable.
    const int exp_bin = -40 + static_cast<int>(unit(rng) * 60.0f);
    for (int i = 0; i < 128; ++i) {
      const float mag = std::ldexp(unit(rng), exp_bin);
      x[static_cast<size_t>(i)] = (trial % 2 ? 1.0f : -1.0f) * mag;
    }
    ++total_groups;
    std::vector<uint8_t> bytes(128);
    float s0;
    vt::QuantE4m3Ue8m0Groups(x.data(), 128, 128, 0.0f, bytes.data(), &s0);
    if (s0 != 0.0f && s0 < std::ldexp(1.0f, -23)) ++below_floor0;
    if (s0 > 128.0f) ++above_ceil;
    float s1;
    vt::QuantE4m3Ue8m0Groups(x.data(), 128, 128, kAmaxFloor, bytes.data(), &s1);
    if (s1 != 0.0f && s1 < std::ldexp(1.0f, -23)) ++below_floored;
  }
  std::printf("scale-fork: %d groups, floor 0: %d below 2^-23; floor 448*2^-23: %d below 2^-23; "
              "%d above 2^7 (|x|>57344 fixtures)\n",
              total_groups, below_floor0, below_floored, above_ceil);
  if (below_floor0 == 0) ++failures;   // the unfloored codec MUST be able to violate
  if (below_floored != 0) ++failures;  // the floored codec must never violate the floor

  // ── Section 3: the mapping roundtrip is lossless in-window ──────────────
  // Values live on the fp8 grid times a pow2 (the fork's exact dequant grid),
  // inside the window, so both directions must be byte/bit exact.
  auto grid_value = [&rng, &unit]() {
    // An EXACT e4m3-grid value: (1 + m/8) * 2^e, m in [0,7], e in [-6,6] —
    // encode and decode are both identity on these, so the roundtrip exercises
    // the mapping, not codec rounding.
    const float base = std::ldexp(1.0f + std::floor(unit(rng) * 8.0f) / 8.0f,
                                  -6 + static_cast<int>(unit(rng) * 13.0f));
    return (unit(rng) < 0.5f ? 1.0f : -1.0f) * base;
  };
  int rows_mapped = 0, rows_roundtrip_ok = 0;
  for (int trial = 0; trial < 64; ++trial) {
    std::vector<float> key(kHeadSize), value(kHeadSize);
    for (int64_t i = 0; i < kHeadSize; ++i) {
      key[static_cast<size_t>(i)] = grid_value();
      value[static_cast<size_t>(i)] = grid_value();
    }
    if (trial == 0) {  // the boundary row: block max and the floor scale
      std::fill(key.begin(), key.end(), 57344.0f);   // 448*2^7, the header's block max
      std::fill(value.begin(), value.end(), kAmaxFloor);  // 448*2^-23, the floor boundary
    }
    const ForkRowFixture fwd = MakeForkRow(key.data(), value.data(), kScaleFloor);
    std::vector<uint8_t> pin, back;
    const bool in_window = MapForkRowToPin(fwd.row, pin);
    if (!in_window) {
      std::printf("mapping: trial %d OUT of window (unexpected on grid fixtures)\n", trial);
      ++failures;
      continue;
    }
    ++rows_mapped;
    UnmapPinRowToFork(pin, back);
    const bool payload_same =
        std::equal(back.begin(), back.begin() + 2 * kHeadSize, fwd.row.begin()) &&
        std::equal(back.begin() + kHeadSize, back.begin() + 2 * kHeadSize,
                   fwd.row.begin() + kHeadSize);
    const float* a = reinterpret_cast<const float*>(back.data() + 2 * kHeadSize);
    const float* b = reinterpret_cast<const float*>(fwd.row.data() + 2 * kHeadSize);
    bool scales_same = true;
    for (int i = 0; i < 4; ++i) {
      if (ScaleBits(a[i]) != ScaleBits(b[i])) scales_same = false;
    }
    if (payload_same && scales_same) ++rows_roundtrip_ok;
    else std::printf("mapping: trial %d roundtrip DIVERGES (payload=%d scales=%d)\n", trial,
                     static_cast<int>(payload_same), static_cast<int>(scales_same));
  }
  std::printf("mapping: %d/%d fork rows mapped in-window, %d roundtrips byte/bit-exact\n",
              rows_mapped, 64, rows_roundtrip_ok);
  if (rows_roundtrip_ok != rows_mapped) ++failures;

  // The identity counterexample: the fork row reinterpreted AS a pin row at
  // K_DIM = v_dim = 512 (the only no-repack geometry) is byte-identical, and
  // semantically wrong — the op would read K = the whole [K|V] concat and
  // V = K's first 256. Recorded as the rejected candidate in NOTES.md.
  std::printf("mapping: identity reinterpretation at K_DIM=v_dim=512 keeps the 528 B row "
              "byte-identical but reads K=[K|V] and V=K[:256] — rejected, not exercised\n");

  std::printf("probe-geometry %s: failures=%d\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
