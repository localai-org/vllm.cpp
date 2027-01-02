// Tenstorrent op providers — the ttnn adapter layer (BACKEND-TENSTORRENT,
// .agents/specs/tenstorrent-backend.md). vllm.cpp original; no upstream
// mirror (vLLM has no Tenstorrent platform). Op table: OPT-125m's 9 ops plus
// the Qwen3-dense deltas (kRmsNorm first; kSiluAndMul / RoPE / Cast next),
// matching Metal's OPT→Qwen3 sequencing. ttnn for compute where available;
// host-staged pure data-movement / attention for the remainder (see
// HOST-STAGED OPS note below).
//
// SCOPE: F32 for the W0 path unless noted. kAdd allows rank-1 bias
// broadcast; kLayerNorm optional rank-1 weight/bias; kRmsNorm weight +
// optional residual stream; kEmbedding i32/i64 ids. Every other shape/dtype
// is a VT_CHECK failure — no CPU reference tier (UnifiedMemory()==false).
//
// HOST-STAGED OPS (kReshapeAndCache, kPagedAttention): this backend's Alloc is
// host memory (tenstorrent_backend.cpp). ReshapeAndCache is a pure contiguous /
// stride-aware page write. PagedAttention uses the CPU-oracle f32 softmax over
// the host-resident paged cache; mapping vLLM's block-table contract onto
// ttnn::sdpa_decode is deferred. kQkvSplit is hybrid: device-slice when the
#include "vt/tenstorrent/tenstorrent_internal.h"

#include <deque>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

#include <ttnn/operations/data_movement/bcast/bcast.hpp>
#include <ttnn/operations/data_movement/repeat/repeat.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/topk_large_indices/topk_large_indices.hpp>

namespace vt::tenstorrent {
namespace {
// TEST-ONLY composed-norm capture slot (row
// BACKEND-TENSTORRENT-RMSNORM-COMPOSED-STALE). Null in production: a test
// installs a callback to observe the row-scale broadcast of RmsNormKernel
// (the logical `inv`/`norm` operands and the pre-gamma product) so the
// stale-padding read is visible from the public op seam. The production cost
// is one predictable null check per norm call; there is no env knob and no
// captured data unless a test asks for it.
using RmsNormComposedDebugHook = void (*)(uint32_t rows, uint32_t d,
                                          const float* inv, const float* norm,
                                          const float* product);
RmsNormComposedDebugHook g_rmsnorm_composed_debug = nullptr;

// Publish a device result as the current value of `out` WITHOUT downloading
void CommitDevice2D(Tensor& out, ttnn::Tensor dev) {
  VT_CHECK(out.rank == 2 && out.IsContiguous(),
           "tenstorrent: CommitDevice2D expects contiguous rank-2 out");
  CommitDeviceLogical2D(out, std::move(dev), static_cast<uint32_t>(out.shape[0]),
                        static_cast<uint32_t>(out.shape[1]));
}

}  // namespace

// TEST-ONLY seam: see the capture slot above. Defined here so a test TU can
// install a hook without an internal header, and left as the only writer.
void SetRmsNormComposedDebugHookForTest(RmsNormComposedDebugHook hook) {
  g_rmsnorm_composed_debug = hook;
}

// Host wrote `out` in place — drop any device shadow.
void CommitHost(Tensor& out) {
  std::lock_guard<std::mutex> g(SlotMutex());
  BufferSlot* s = FindSlot(out.data);
  if (s == nullptr) return;
  s->host_current = true;
  s->device_current = false;
  s->device = std::nullopt;
  s->conv_transposed = false;
  s->device_reserved = false;  // real bytes now — the upload contract applies
}

namespace {

// Device compute: keep result on device (CommitDevice2D). Host round-trip only
// when the consumer is a host-staged op (EnsureHost) or an untracked buffer.
// The f32-output GEMM contract (the CPU row's LinearBTRaw accumulates in f32
// and its logits are NOT bf16-representable): request a FLOAT32 output tensor
// AND fp32 destination accumulation. The default config produced a bf16
// tensor upcast to f32 on commit (every router logit landed on the bf16 grid,
// per-element error up to ~5 against the CPU row) and bf16 partial sums —
// the selection-flip class that drove the L1-moe 3% divergence
// (ISSUE-LOCAL-01M4ER0E9HHM95YZYJB7T5FECN, this branch's record).
std::optional<ttnn::DeviceComputeKernelConfig> F32AccKernelConfig() {
  // W3 noise map (spec .agents/specs/tt-matmul-noise.md,
  // ISSUE-LOCAL-01M5TB3983MW41T4NPBZ5ZYF0E): the substrate noise is ttnn's
  // DEFAULT math fidelity, LoFi — product truncation, ~2.3e-2 rel_rms on
  // the micro (K/M/N- and layout-independent, perproduct probe), and it
  // reproduces on a PLAIN ttnn matmul with no vt staging
  // (test_flint_tt_w3_plain). The exactness arm (HiFi4 + approx off +
  // fp32_dest_acc_en) measures rel_rms 3.3e-4, frac_bad=0 — a ~70x micro
  // improvement — and on the W0 model it IMPROVES first-token rel_rms
  // 2.579e-1 -> 2.212e-1 (~14%) at no throughput cost: 3 alternating
  // full-wall legs each (docs/bench-evidence/tt-matmul-noise-20261025/
  // throughput-w0-legs.log), walls 853.4-882.7s shipped vs 846.1-857.9s
  // HiFi4, ~1.4% faster on the leg mean — a tie, not a claimed speedup.
  // The first W0 comparison ("shipped 2.045e-1") came from an uncommitted
  // binary and is invalid (report.md correction); the flip was re-taken on
  // the committed-head numbers and APPROVED by the developer 2026-10-26,
  // so the exactness arm IS the shipped default. The greedy chain is
  // adjudicated-divergent on BOTH arms (the first token flips 12834->269
  // either way — the recorded hard-divergence bias class, not multiply
  // noise), so the adoption trades nothing the old band could see.
  // VT_TT_MATMUL_MATH_FIDELITY=lofi restores the pre-adoption arm for
  // same-binary A/B; unset or any other value is the shipped arm.
  ttnn::DeviceComputeKernelConfig cfg{};
  static const int mode = [] {
    const char* e = std::getenv("VT_TT_MATMUL_MATH_FIDELITY");
    if (e == nullptr) return 1;
    return std::string(e) == "lofi" ? 0 : 1;
  }();
  if (mode != 1) {
    // The A/B arm: the pinned default fidelity (LoFi, approx mode on)
    // with fp32 destination accumulation — the pre-adoption shipped arm.
    cfg.fp32_dest_acc_en = true;
    return cfg;
  }
  // The shipped arm: HiFi4, approx mode off, fp32 destination accumulation.
  cfg.math_fidelity = tt::tt_metal::MathFidelity::HiFi4;
  cfg.math_approx_mode = false;
  cfg.fp32_dest_acc_en = true;
  return cfg;
}

// ttnn::matmul requires TILE operands, but the staging layer legitimately
// serves ROW_MAJOR shadows: the keep-quant int8-dot arm persists its activation
// on the slot as a ROW_MAJOR tensor (tenstorrent_keepquant.cpp, the W4b-FLIP
// persistence), and a later matmul reading the SAME live activation then got
// `TT_FATAL Inputs to matmul must be tilized` (at T < 32 `per_core_M` fails
// first, because a ROW_MAJOR tensor is not padded to a tile). A ROW_MAJOR
// operand is legal input to this op, so normalize it here instead of throwing
// from inside ttnn. The conversion is value-preserving: the persisted shadow is
// byte-identical to the host master.
ttnn::Tensor TilizeMatmulOperand(ttnn::Tensor t) {
  if (t.layout() == ttnn::Layout::TILE) return t;
  return ttnn::to_layout(std::move(t), ttnn::Layout::TILE);
}

void MatmulKernel(Queue&, Tensor& out, const Tensor& a, const Tensor& b) {
  TT_OP_TRACE("Matmul");
  VT_CHECK(a.rank == 2 && b.rank == 2 && out.rank == 2,
           "tenstorrent kMatmul: only rank-2 tensors are supported in W0");
  VT_CHECK(IsFloatDType(a.dtype) && IsFloatDType(b.dtype) &&
               (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kMatmul: float in, f32/bf16 out");
  const uint32_t M = static_cast<uint32_t>(a.shape[0]);
  const uint32_t K = static_cast<uint32_t>(a.shape[1]);
  const uint32_t N = static_cast<uint32_t>(b.shape[1]);
  VT_CHECK(b.shape[0] == K, "tenstorrent kMatmul: a/b inner dimension mismatch");
  VT_CHECK(out.shape[0] == M && out.shape[1] == N, "tenstorrent kMatmul: out shape mismatch");
  VT_CHECK(a.IsContiguous() && b.IsContiguous() && out.IsContiguous(),
           "tenstorrent kMatmul: strided (non-contiguous) tensors are not supported in W0");

  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor dev_a = TilizeMatmulOperand(EnsureDevice2D(a, device));
  ttnn::Tensor dev_b = TilizeMatmulOperand(EnsureMatmulWeightDevice(b, device));
  if (dev_b.dtype() == ttnn::DataType::BFLOAT8_B) Bfp8MatmulUse();
  const std::optional<ttnn::DataType> out_dt =
      out.dtype == DType::kF32 ? std::optional(ttnn::DataType::FLOAT32)
                               : std::nullopt;
  ttnn::Tensor dev_c = ttnn::operations::matmul::matmul(
      dev_a, dev_b, /*transpose_a=*/false, /*transpose_b=*/false,
      /*memory_config=*/std::nullopt, out_dt, /*program_config=*/std::nullopt,
      /*activation=*/std::nullopt,
      out_dt ? F32AccKernelConfig() : std::nullopt);
  CommitDevice2D(out, std::move(dev_c));
}

// kMatmulBT: `b` is a [N,K] row-major torch nn.Linear weight; computes
// `a @ b^T` (cpu_ops.cpp's MatmulBTKernel contract). ttnn's matmul() already
// exposes a transpose_b flag, so this is the same sequence as kMatmul with
// that flag flipped — no separate upload shape needed since `b` is uploaded
// in its native [N,K] layout and ttnn transposes on device.


void MatmulBTKernel(Queue&, Tensor& out, const Tensor& a, const Tensor& b) {
  TT_OP_TRACE("MatmulBT");
  VT_CHECK(a.rank == 2 && b.rank == 2 && out.rank == 2,
           "tenstorrent kMatmulBT: only rank-2 tensors are supported in W0");
  VT_CHECK(IsFloatDType(a.dtype) && IsFloatDType(b.dtype) &&
               (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kMatmulBT: float in, f32/bf16 out");
  const uint32_t M = static_cast<uint32_t>(a.shape[0]);
  const uint32_t K = static_cast<uint32_t>(a.shape[1]);
  const uint32_t N = static_cast<uint32_t>(b.shape[0]);
  VT_CHECK(b.shape[1] == K, "tenstorrent kMatmulBT: a/b inner dimension mismatch");
  VT_CHECK(out.shape[0] == M && out.shape[1] == N, "tenstorrent kMatmulBT: out shape mismatch");
  VT_CHECK(a.IsContiguous() && b.IsContiguous() && out.IsContiguous(),
           "tenstorrent kMatmulBT: strided (non-contiguous) tensors are not supported in W0");

  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor dev_a = TilizeMatmulOperand(EnsureDevice2D(a, device));
  ttnn::Tensor dev_b = TilizeMatmulOperand(EnsureMatmulWeightDevice(b, device));
  // W25 repair (ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H): the lens corruption
  // map shows a RUNTIME writer clobbering the staged BFP8 weight's exponent
  // headers (the first 8 tiles' 64-byte headers — 512 B at the buffer start;
  // mantissas intact) between staging and the spec-geometry matmul, and the
  // compute then consuming foreign exp bytes as huge values (the output's
  // first tile: bf16-max/Inf patterns while the pre-dump weight reads zeros —
  // the metadata decode is blind because exp-zero tiles decode to zero). At
  // the spec geometry (M == 9, the population the map was built on) re-stage
  // the weight unconditionally: fresh typecast = fresh allocation = clean
  // bytes (the W23-verified fact). VT_TT_BFP8_RESTAGE=0 rolls back to the
  // unrepaired arm on the SAME binary.
  static const bool bfp8_restage = [] {
    const char* e = std::getenv("VT_TT_BFP8_RESTAGE");
    return e == nullptr || e[0] != '0';
  }();
  // W27 red-proof plant (diagnostic only, VT_TT_BFP8_PLANT_HEADERS_ZERO=1):
  // fire BEFORE the DNR branch so the leg can run it with
  // VT_TT_BFP8_RESTAGE=0 (the poison reaches the matmul unrepaired — the
  // tie-band gate's corrupted-run red proof). Once per process, on the first
  // spec-geometry BFP8 weight.
  static const bool plant_corruption = [] {
    const char* e = std::getenv("VT_TT_BFP8_PLANT_HEADERS_ZERO");
    return e != nullptr && e[0] == '1';
  }();
  if (plant_corruption && M == 9 && dev_b.dtype() == ttnn::DataType::BFLOAT8_B) {
    static std::atomic<bool> planted{false};
    if (!planted.exchange(true)) Bfp8PlantHeaderZero(dev_b);
  }
  // W28 writer-catch canary: runs INDEPENDENT of the DNR branch (with
  // VT_TT_BFP8_RESTAGE=0 it still fires — the corruption-absent proof leg
  // must read the weights clean with no repair mechanism armed).
  if (M == 9 && dev_b.dtype() == ttnn::DataType::BFLOAT8_B)
    Bfp8WriterCanaryTick(b, dev_b, device);
  if (bfp8_restage && M == 9 && dev_b.dtype() == ttnn::DataType::BFLOAT8_B) {
    // W26: detect-and-repair — re-stage only the clobbered weight. The
    // unconditional W25 form re-staged all 7 weights per verify step
    // (~18.5 s/token); this form pays a KB-scale header probe per weight and
    // a full re-stage only when the fingerprint differs.
    // the class-A widening wraps every matmul operand; TilizeMatmulOperand
    // is idempotent for the clean arm's already-TILE tensor and for the
    // repair arm's fresh BFP8 restage
    dev_b = TilizeMatmulOperand(Bfp8DetectRepair(b, dev_b, device));
  }

  // W20: the bf16 GEMM's operand ledger at the spec geometry — the z GEMM
  // (N=6144) committed garbage at the first spec step's l=9 while the mixed
  // GEMM (N=10240, same h) stayed clean. The weight's staged address per
  // call answers "re-staged per call?" (the [QKVZ-W] probe's moving host
  // pointers); the dual-read of the staged weight answers "the staged
  // weight bytes are garbage?".
  if (M == 9 && std::getenv("VT_DUMP_TRUST") != nullptr &&
      !tt_capture_active()) {
    static std::atomic<int64_t> mm_seq{0};
    if (mm_seq.fetch_add(1, std::memory_order_relaxed) < 512) {
      // W20b: the ACTIVATION's trusted dual-read at the z GEMM — after the
      // mixed GEMM ran on the same h. If this reads garbage where the
      // [QKVZ-IN] probe (which runs BEFORE both GEMMs) read clean, the
      // mixed GEMM's allocations clobbered the h shadow — the alias, named.
      std::vector<float> a1 = dev_a.to_vector<float>();
      std::vector<float> a2 = dev_a.to_vector<float>();
      double aacc = 0.0;
      uint64_t anan = 0, ainf = 0;
      for (float f : a1) {
        if (std::isnan(f)) {
          ++anan;
          continue;
        }
        if (std::isinf(f)) {
          ++ainf;
          continue;
        }
        aacc += f > 0.0f ? f : -f;
      }
      std::vector<float> w1 = dev_b.to_vector<float>();
      std::vector<float> w2 = dev_b.to_vector<float>();
      const bool wagree = (w1 == w2);
      double wacc = 0.0;
      uint64_t wnan = 0, winf = 0;
      for (float f : w1) {
        if (std::isnan(f)) {
          ++wnan;
          continue;
        }
        if (std::isinf(f)) {
          ++winf;
          continue;
        }
        wacc += f > 0.0f ? f : -f;
      }
      std::fprintf(stderr,
                   "[MMBT9] N=%u wagree=%d wn=%zu w_asum=%.6g w_nan=%llu "
                   "w_inf=%llu a_addr=%llx w_addr=%llx dt=%d "
                   "a_agree=%d a_asum=%.6g a_nan=%llu a_inf=%llu\n",
                   N, wagree ? 1 : 0, w1.size(), wacc,
                   static_cast<unsigned long long>(wnan),
                   static_cast<unsigned long long>(winf),
                   static_cast<unsigned long long>(
                       dev_a.mesh_buffer().address()),
                   static_cast<unsigned long long>(
                       dev_b.mesh_buffer().address()),
                   static_cast<int>(dev_b.dtype()),
                   (a1 == a2) ? 1 : 0, aacc,
                   static_cast<unsigned long long>(anan),
                   static_cast<unsigned long long>(ainf));
      std::fflush(stderr);
    }
  }
  if (dev_b.dtype() == ttnn::DataType::BFLOAT8_B) Bfp8MatmulUse();
  const std::optional<ttnn::DataType> out_dt =
      out.dtype == DType::kF32 ? std::optional(ttnn::DataType::FLOAT32)
                               : std::nullopt;
  // The exactness arm for BOTH output dtypes. The bf16-out arm previously ran
  // the ttnn default config (LoFi fidelity, bf16 partial accumulation — the
  // W3 noise map's 2.3e-2 rel_rms per GEMM), which the drafter's 5-layer
  // forward amplifies: QWEN38-DFLASH2-STAGE-C W2 measured the 8-row block
  // forward at row PCC 0.72-0.97 against the bundle reference on this arm,
  // and at the bundle's own band on the exactness arm — the bundle's own
  // compute kernel config IS HiFi4 + fp32_dest_acc_en (dflash2.py CKC), so
  // this is parity, not tuning.
  ttnn::Tensor dev_c = ttnn::operations::matmul::matmul(
      dev_a, dev_b, /*transpose_a=*/false, /*transpose_b=*/true,
      /*memory_config=*/std::nullopt, out_dt, /*program_config=*/std::nullopt,
      /*activation=*/std::nullopt, F32AccKernelConfig());
  // W20 (ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H): the OUTPUT-BLOCK KEEP-ALIVE.
  // The z GEMM's committed output read recycled garbage at the first spec
  // step's l=9 with VERIFIED-CLEAN inputs (the [MMBT9] dual-reads: h and the
  // staged weight both clean, both stable across calls) and a PRE-COMMIT
  // read already garbage ([ZGEMM-PRECOMMIT]) — the corruption is in the
  // output buffer's bytes, not in the compute (c56's zero input produced a
  // correct all-zero output through the same program). The commit ledger
  // ([TT-COMMIT]) shows every commit replacing an ALREADY-FREED old shadow
  // (old_live=0): each call's output is a fresh ttnn allocation recycling a
  // recently-freed block, and the recycled block's bytes were replaced
  // between the previous call's verified read and this call's write. The
  // keep-alive holds the last kGemmOutKeepAliveDepth outputs per (M,N,dtype)
  // geometry, so the current call's output block is never a recent recycle
  // of this geometry's own blocks — a late or aliased writer to a recycled
  // address can no longer reach the live output. Handle copies only (shared
  // TensorAttributes keep the MeshBuffer alive — the UploadRowsBf16
  // persistent-arm mechanism); the memory cost is depth x output bytes per
  // geometry (~1.2 MiB total at the 27B spec geometry). VT_TT_GEMM_OUT_KEEPALIVE=0
  // restores the old lifetime (the same-binary rollback).
  static const bool gemm_out_keepalive = [] {
    const char* e = std::getenv("VT_TT_GEMM_OUT_KEEPALIVE");
    return e == nullptr || e[0] != '0';
  }();
  if (gemm_out_keepalive) {
    struct GemmOutKey {
      uint32_t m, n;
      unsigned dt;
      bool operator<(const GemmOutKey& o) const {
        if (m != o.m) return m < o.m;
        if (n != o.n) return n < o.n;
        return dt < o.dt;
      }
    };
    constexpr int kGemmOutKeepAliveDepth = 3;
    static std::mutex ka_mutex;  // #1486: never destroyed
    static std::map<GemmOutKey, std::deque<ttnn::Tensor>>* keepalive =
        new std::map<GemmOutKey, std::deque<ttnn::Tensor>>();
    GemmOutKey key{M, N, static_cast<unsigned>(out.dtype)};
    std::lock_guard<std::mutex> g(ka_mutex);
    auto& dq = (*keepalive)[key];
    dq.push_back(dev_c);  // handle copy — holds THIS call's block alive too
    while (static_cast<int>(dq.size()) > kGemmOutKeepAliveDepth) dq.pop_front();
  }
  // W25 (2026-11-18, ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H): the W23 lens
  // instrument, rebuilt. At every M==9 BFP8-staged matmul call (the spec
  // geometry — the failing call is the mixed qkvz GEMM), dump the RAW device
  // bytes of the staged weight (tt::tt_metal::detail::ReadFromBuffer at the
  // pin — the bytes as DRAM holds them, NOT the metadata decode), the raw
  // device bytes of the activation and the output, the host bf16 weight
  // source, and (once, for decoder verification) the metadata decode of the
  // weight. The offline decoder decodes the raw bytes under BOTH layouts
  // (plain row-major BFP8 vs the pin's BFP8_B tile/face-packed order —
  // tt_metal/impl/data_format/bfloat8.cpp pack_as_bfp8_tiles) and builds the
  // per-tile/face corruption map. Env-gated: VT_TT_BFP8_LENS=<dir>,
  // VT_TT_BFP8_LENS_MAX=<calls, default 64>. Files go OUTSIDE the tree.
  if (M == 9 && dev_b.dtype() == ttnn::DataType::BFLOAT8_B &&
      !tt_capture_active()) {
    static const char* lens_dir = std::getenv("VT_TT_BFP8_LENS");
    static const int lens_max = [] {
      const char* e = std::getenv("VT_TT_BFP8_LENS_MAX");
      return e != nullptr ? std::atoi(e) : 64;
    }();
    if (lens_dir != nullptr) {
      static std::atomic<int64_t> lens_seq{0};
      const int64_t sq = lens_seq.fetch_add(1, std::memory_order_relaxed);
      if (sq < lens_max) {
        const bool heavy = (sq == 0) || (sq >= 40) || (N == 10240);
        // The staged weight's RAW device bytes (heavy: up to ~56 MB per dump).
        if (heavy) {
          auto wbuf = dev_b.mesh_buffer().get_reference_buffer();
          const uint32_t wbytes = wbuf->size();
          std::vector<uint8_t> wraw =
              Bfp8ReadRawBytes(dev_b, wbuf, wbytes);
          char p[512];
          std::snprintf(p, sizeof(p), "%s/wraw_sq%03lld_N%u.raw", lens_dir,
                        static_cast<long long>(sq), N);
          if (FILE* f = std::fopen(p, "wb"); f != nullptr) {
            std::fwrite(wraw.data(), 1, wraw.size(), f);
            std::fclose(f);
          }
          // The HOST bf16 source (the ground truth the staging packed).
          EnsureHostBytes(b.data);
          std::snprintf(p, sizeof(p), "%s/whost_sq%03lld_N%u.b16", lens_dir,
                        static_cast<long long>(sq), N);
          if (FILE* f = std::fopen(p, "wb"); f != nullptr) {
            std::fwrite(b.data, 1,
                        static_cast<size_t>(b.shape[0]) *
                            static_cast<size_t>(b.shape[1]) * 2,
                        f);
            std::fclose(f);
          }
          // The METADATA decode, once per run (decodes the same buffered
          // bytes through tt-metal's own reader): the lens' arbitration
          // anchor. Dual-read verified.
          if (sq == 0 || sq == 40) {
            std::vector<float> m1 = dev_b.to_vector<float>();
            std::vector<float> m2 = dev_b.to_vector<float>();
            std::snprintf(p, sizeof(p), "%s/wmeta_sq%03lld_N%u.f32", lens_dir,
                          static_cast<long long>(sq), N);
            if (FILE* f = std::fopen(p, "wb"); f != nullptr) {
              std::fwrite(m1.data(), 4, m1.size(), f);
              std::fclose(f);
            }
            std::fprintf(stderr, "[BFP8-LENS] wmeta agree=%d n=%zu\n",
                         (m1 == m2) ? 1 : 0, m1.size());
          }
        }
        // The activation and the output: RAW bytes + the output's metadata
        // decode (small dumps, every lens call).
        {
          char p[512];
          auto dump_raw = [&](ttnn::Tensor& t, const char* what) {
            auto buf = t.mesh_buffer().get_reference_buffer();
            std::vector<uint8_t> raw = Bfp8ReadRawBytes(t, buf, buf->size());
            std::snprintf(p, sizeof(p), "%s/%s_sq%03lld_N%u.raw", lens_dir,
                          what, static_cast<long long>(sq), N);
            if (FILE* f = std::fopen(p, "wb"); f != nullptr) {
              std::fwrite(raw.data(), 1, raw.size(), f);
              std::fclose(f);
            }
          };
          dump_raw(dev_a, "araw");
          dump_raw(dev_c, "craw");
          std::vector<float> cm = dev_c.to_vector<float>();
          std::snprintf(p, sizeof(p), "%s/cmeta_sq%03lld_N%u.f32", lens_dir,
                        static_cast<long long>(sq), N);
          if (FILE* f = std::fopen(p, "wb"); f != nullptr) {
            std::fwrite(cm.data(), 4, cm.size(), f);
            std::fclose(f);
          }
          double cacc = 0.0;
          uint64_t cnan = 0, cinf = 0;
          for (float f : cm) {
            if (std::isnan(f)) ++cnan;
            else if (std::isinf(f)) ++cinf;
            else cacc += f > 0.0f ? f : -f;
          }
          std::fprintf(stderr,
                       "[BFP8-LENS] sq=%lld N=%u w_addr=%llx a_addr=%llx "
                       "c_addr=%llx c_dt=%d c_asum=%.6g c_nan=%llu c_inf=%llu\n",
                       static_cast<long long>(sq), N,
                       static_cast<unsigned long long>(
                           dev_b.mesh_buffer().address()),
                       static_cast<unsigned long long>(
                           dev_a.mesh_buffer().address()),
                       static_cast<unsigned long long>(
                           dev_c.mesh_buffer().address()),
                       static_cast<int>(dev_c.dtype()), cacc,
                       static_cast<unsigned long long>(cnan),
                       static_cast<unsigned long long>(cinf));
          std::fflush(stderr);
        }
      }
    }
  }
  // W20: the PRE-COMMIT trusted read of the matmul's own output — before
  // any commit/slot machinery touches it. With the keep-alive this must read
  // clean at every call; garbage here with the keep-alive on convicts the
  // matmul compute itself.
  if (M == 9 && N == 6144 && std::getenv("VT_DUMP_TRUST") != nullptr &&
      !tt_capture_active()) {
    static std::atomic<int64_t> dc_seq{0};
    if (dc_seq.fetch_add(1, std::memory_order_relaxed) < 64) {
      std::vector<float> c1 = dev_c.to_vector<float>();
      std::vector<float> c2 = dev_c.to_vector<float>();
      double acc = 0.0;
      uint64_t nan = 0, inf = 0;
      for (float f : c1) {
        if (std::isnan(f)) {
          ++nan;
          continue;
        }
        if (std::isinf(f)) {
          ++inf;
          continue;
        }
        acc += f > 0.0f ? f : -f;
      }
      std::fprintf(stderr,
                   "[ZGEMM-PRECOMMIT] agree=%d n=%zu asum=%.6g nan=%llu "
                   "inf=%llu out_addr=%llx a_addr=%llx w_addr=%llx\n",
                   (c1 == c2) ? 1 : 0, c1.size(), acc,
                   static_cast<unsigned long long>(nan),
                   static_cast<unsigned long long>(inf),
                   static_cast<unsigned long long>(
                       dev_c.mesh_buffer().address()),
                   static_cast<unsigned long long>(
                       dev_a.mesh_buffer().address()),
                   static_cast<unsigned long long>(
                       dev_b.mesh_buffer().address()));
      std::fflush(stderr);
    }
  }
  // W22 PROBE 4 (ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H): the out_proj's OWN
  // write. The GDN mixer's out_proj at the spec geometry (M=9, K=6144,
  // N=5120 — the gated norm's output @ the out_proj weight, the [T,H]
  // mixer output's producer) is the second unprobed write between the
  // norm's CLEAN operands and the [MIXER-OUT] garbage at l >= 1. Same
  // three-read shape as PROBE 3: the matmul's own output dual-read
  // pre-commit ([OUTPROJ-PRECOMMIT]), the committed shadow's dual-read
  // post-commit (DebugSlotTrustRead), raw f32 dumps of both + the
  // activation (and the weight once — the [MMBT9] evidence: byte-identical
  // across calls). Eager-only, the first 2 spec-geometry calls.
  if (M == 9 && N == 5120 && std::getenv("VT_DUMP_TRUST") != nullptr &&
      !tt_capture_active()) {
    static std::atomic<int64_t> op_seq{0};
    const int64_t opc = op_seq.fetch_add(1, std::memory_order_relaxed);
    if (opc < 2) {
      static const char* op_dir = std::getenv("VT_TT_SPEC_DUMP");
      std::vector<float> c1 = dev_c.to_vector<float>();
      std::vector<float> c2 = dev_c.to_vector<float>();
      double acc = 0.0;
      uint64_t nan = 0, inf = 0, zero = 0;
      for (float f : c1) {
        if (std::isnan(f)) { ++nan; continue; }
        if (std::isinf(f)) { ++inf; continue; }
        if (f == 0.0f) { ++zero; continue; }
        acc += f > 0.0f ? f : -f;
      }
      std::fprintf(stderr,
                   "[OUTPROJ-PRECOMMIT] agree=%d n=%zu asum=%.6g nan=%llu "
                   "inf=%llu zero=%llu out_addr=%llx a_addr=%llx\n",
                   (c1 == c2) ? 1 : 0, c1.size(), acc,
                   static_cast<unsigned long long>(nan),
                   static_cast<unsigned long long>(inf),
                   static_cast<unsigned long long>(zero),
                   static_cast<unsigned long long>(
                       dev_c.mesh_buffer().address()),
                   static_cast<unsigned long long>(
                       dev_a.mesh_buffer().address()));
      if (op_dir != nullptr && op_dir[0] != '\0') {
        const std::string pfx =
            std::string(op_dir) + "/outproj" + std::to_string(opc);
        auto wr = [&](const std::string& path, const std::vector<float>& v) {
          std::FILE* f = std::fopen(path.c_str(), "wb");
          if (f != nullptr) {
            std::fwrite(v.data(), 4, v.size(), f);
            std::fclose(f);
          }
        };
        wr(pfx + "_precommit.f32", c1);
        wr(pfx + "_a.f32", dev_a.to_vector<float>());
        if (opc == 0) wr(pfx + "_w.f32", dev_b.to_vector<float>());
      }
    }
  }
  // W22 (ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H): the MIXED qkvz GEMM's
  // pre-commit read — the same instrument as [ZGEMM-PRECOMMIT] at the mixed
  // geometry (M=9, N=10240). The W22 probe run's first garbage is THIS
  // commit: [TRUST-SLOT] qkvz-mixed-c54 asum 3.46266e+40 inf=108 at addr
  // b754800 (the address the [TT-COMMIT] installed) with the [MMBT9]
  // operands dual-read verified clean at the same site, while the z GEMM on
  // the SAME h (N=6144, same call) is clean (asum 21911.1). Garbage here
  // (pre-commit) convicts the matmul COMPUTE (the W20 z-GEMM class); clean
  // here with a garbage committed shadow convicts the WRITE.
  if (M == 9 && N == 10240 && std::getenv("VT_DUMP_TRUST") != nullptr &&
      !tt_capture_active()) {
    static std::atomic<int64_t> mx_seq{0};
    if (mx_seq.fetch_add(1, std::memory_order_relaxed) < 64) {
      std::vector<float> c1 = dev_c.to_vector<float>();
      std::vector<float> c2 = dev_c.to_vector<float>();
      double acc = 0.0;
      uint64_t nan = 0, inf = 0;
      for (float f : c1) {
        if (std::isnan(f)) {
          ++nan;
          continue;
        }
        if (std::isinf(f)) {
          ++inf;
          continue;
        }
        acc += f > 0.0f ? f : -f;
      }
      std::fprintf(stderr,
                   "[MIXED-PRECOMMIT] agree=%d n=%zu asum=%.6g nan=%llu "
                   "inf=%llu out_addr=%llx a_addr=%llx w_addr=%llx\n",
                   (c1 == c2) ? 1 : 0, c1.size(), acc,
                   static_cast<unsigned long long>(nan),
                   static_cast<unsigned long long>(inf),
                   static_cast<unsigned long long>(
                       dev_c.mesh_buffer().address()),
                   static_cast<unsigned long long>(
                       dev_a.mesh_buffer().address()),
                   static_cast<unsigned long long>(
                       dev_b.mesh_buffer().address()));
      std::fflush(stderr);
    }
  }
  CommitDevice2D(out, std::move(dev_c));
  if (M == 9 && N == 5120 && std::getenv("VT_DUMP_TRUST") != nullptr &&
      !tt_capture_active()) {
    static std::atomic<int64_t> opc_seq{0};
    const int64_t opc = opc_seq.fetch_add(1, std::memory_order_relaxed);
    if (opc < 2) {
      char tag[64];
      std::snprintf(tag, sizeof(tag), "outproj-commit-%lld",
                    static_cast<long long>(opc));
      DebugSlotTrustRead(out, tag);
      static const char* op_dir2 = std::getenv("VT_TT_SPEC_DUMP");
      if (op_dir2 != nullptr && op_dir2[0] != '\0') {
        std::optional<ttnn::Tensor> committed;
        {
          std::lock_guard<std::mutex> g(SlotMutex());
          BufferSlot* s = FindSlot(out.data);
          if (s != nullptr && s->device_current && s->device.has_value())
            committed = *s->device;
        }
        if (committed.has_value()) {
          std::vector<float> cv = committed->to_vector<float>();
          std::FILE* f = std::fopen(
              (std::string(op_dir2) + "/outproj" + std::to_string(opc) +
               "_committed.f32").c_str(), "wb");
          if (f != nullptr) {
            std::fwrite(cv.data(), 4, cv.size(), f);
            std::fclose(f);
          }
        }
      }
    }
  }
}

// kAdd: elementwise add, plus the rank-1 `b` row-broadcast form used for
// nn.Linear bias (cpu_layernorm.cpp's AddKernel contract). ttnn::add needs
// same-rank operands, so the broadcast case uploads `b` replicated into a
// [rows, d] tile rather than relying on ttnn's own broadcast rules — keeps
// this kernel's behavior pinned to the CPU reference rather than to
// whatever ttnn::add happens to support today.
// tt-27b-region-capture: the broadcast `b` upload must be warmable. The eager
// pass uploads the replicated [rows, d] tensor once and caches it keyed by the
// host pointer, the geometry, and a hash of `b`'s d values, so the capture
// pass finds it resident (a changed host value hashes differently and is
// re-uploaded in the next eager pass — a capture-scope miss is a warm hole and
// is refused by name). Before this cache the upload ran unconditionally in
// BOTH passes: every captured broadcast Add inlined a rows*d*4 B payload into
// the trace (the inline-capture-scope-upload class the
// tt-trace-record-audit-20260928 audit pinned at ~3 MB per command).
ttnn::Tensor BroadcastOperandDevice(const Tensor& b, uint32_t rows, uint32_t d,
                                    MeshDevice& device) {
  struct Entry {
    uint32_t rows, d;
    uint64_t hash;
    ttnn::Tensor dev;
  };
  static std::unordered_map<const void*, Entry> cache;
  static std::mutex mutex;
  uint64_t h = 1469598103934665603ull;
  for (uint32_t i = 0; i < d; ++i) {
    float v = LoadElemF32(b, i);
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    h = (h ^ bits) * 1099511628211ull;
  }
  if (tt_capture_active()) {
    std::lock_guard<std::mutex> g(mutex);
    auto it = cache.find(b.data);
    if (it != cache.end() && it->second.rows == rows && it->second.d == d &&
        it->second.hash == h)
      return it->second.dev;
    VT_CHECK(false,
             "tenstorrent: AddKernel broadcast replicated-tensor upload "
             "refused inside an open trace capture — no resident copy for "
             "this operand at TraceBeginCapture; warm the add in the eager "
             "pass (tt-27b-region-capture)");
  }
  std::vector<float> replicated(static_cast<size_t>(rows) * d);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t c = 0; c < d; ++c)
      replicated[static_cast<size_t>(r) * d + c] = LoadElemF32(b, c);
  ttnn::Tensor dev =
      ttnn::Tensor::from_vector<float>(replicated, TileSpecOf(rows, d), &device);
  {
    std::lock_guard<std::mutex> g(mutex);
    cache[b.data] = Entry{rows, d, h, dev};
  }
  return dev;
}

void AddKernel(Queue&, Tensor& out, const Tensor& a, const Tensor& b) {
  TT_OP_TRACE("Add");
  VT_CHECK(a.rank == 2 && out.rank == 2, "tenstorrent kAdd: `a`/`out` must be rank-2 in W0");
  VT_CHECK(b.rank == 2 || b.rank == 1, "tenstorrent kAdd: `b` must be rank-1 or rank-2 in W0");
  VT_CHECK(IsFloatDType(a.dtype) && IsFloatDType(b.dtype) &&
               (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kAdd: float in, f32/bf16 out");
  VT_CHECK(a.IsContiguous() && b.IsContiguous() && out.IsContiguous(),
           "tenstorrent kAdd: strided (non-contiguous) tensors are not supported in W0");
  const uint32_t rows = static_cast<uint32_t>(a.shape[0]);
  const uint32_t d = static_cast<uint32_t>(a.shape[1]);
  VT_CHECK(out.shape[0] == rows && out.shape[1] == d, "tenstorrent kAdd: out shape mismatch");
  const bool bcast = b.rank == 1;
  VT_CHECK(bcast ? b.shape[0] == d : (b.shape[0] == rows && b.shape[1] == d),
           "tenstorrent kAdd: `b` shape mismatch");

  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor dev_a = EnsureDevice2D(a, device);
  ttnn::Tensor dev_b;
  if (bcast) {
    EnsureHost(b);
    if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
      std::fprintf(stderr, "[TT-UP] AddKernel broadcast operand served under capture\n");
    dev_b = BroadcastOperandDevice(b, rows, d, device);
  } else {
    dev_b = EnsureDevice2D(b, device);
  }
  ttnn::Tensor dev_c = ttnn::add(dev_a, dev_b);
  // The host readback writes the SHADOW's dtype (EnsureHostBytes), so an f32
  // destination needs an f32 shadow (ClampSquareReluKernel does the same
  // widening); a bf16 shadow would half-write the n*4 host buffer.
  if (out.dtype == DType::kF32) dev_c = ttnn::typecast(dev_c, ttnn::DataType::FLOAT32);
  CommitDevice2D(out, std::move(dev_c));
}

// kRelu: elementwise max(0, x) (cpu_layernorm.cpp's ReluKernel contract).
void ReluKernel(Queue&, Tensor& out, const Tensor& x) {
  VT_CHECK(x.rank == 2 && out.rank == 2, "tenstorrent kRelu: only rank-2 tensors are supported in W0");
  VT_CHECK(IsFloatDType(x.dtype) && (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kRelu: float in, f32/bf16 out");
  VT_CHECK(x.shape[0] == out.shape[0] && x.shape[1] == out.shape[1],
           "tenstorrent kRelu: out shape mismatch");
  VT_CHECK(x.IsContiguous() && out.IsContiguous(),
           "tenstorrent kRelu: strided (non-contiguous) tensors are not supported in W0");

  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor dev_x = EnsureDevice2D(x, device);
  ttnn::Tensor dev_y = ttnn::relu(dev_x);
  // The host readback writes the SHADOW's dtype (EnsureHostBytes), so an f32
  // destination needs an f32 shadow. A freshly staged f32 input is bf16
  // (TileSpecOf) and relu keeps its dtype: committed as bf16, the readback
  // fills only the low half of the f32 destination. The typecast is a
  // widening, never a second rounding (MulScalarKernel does the same).
  if (out.dtype == DType::kF32) dev_y = ttnn::typecast(dev_y, ttnn::DataType::FLOAT32);
  CommitDevice2D(out, std::move(dev_y));
}

// kClampSquareRelu: out = relu(clamp * tanh(x / clamp))^2, the NemoChonk
// `squared_relu_tanh_clamp_scale` FFN activation. The tanh is the soft clamp
// (tanh saturates to +-1, so the magnitude never exceeds `clamp`), the relu
// precedes the square (a negative input is zero, not a positive square), and
// the square is an elementwise multiply because this pin has no unary square.
void ClampSquareReluKernel(Queue&, Tensor& out, const Tensor& x, float clamp) {
  TT_OP_TRACE("ClampSquareRelu");
  VT_CHECK(x.rank == 2 && out.rank == 2,
           "tenstorrent kClampSquareRelu: only rank-2 tensors are supported");
  VT_CHECK(IsFloatDType(x.dtype) && (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kClampSquareRelu: float in, f32/bf16 out");
  VT_CHECK(x.shape[0] == out.shape[0] && x.shape[1] == out.shape[1],
           "tenstorrent kClampSquareRelu: out shape mismatch");
  VT_CHECK(x.IsContiguous() && out.IsContiguous(),
           "tenstorrent kClampSquareRelu: strided (non-contiguous) tensors are not supported");
  VT_CHECK(std::isfinite(clamp) && clamp > 0.0f,
           "tenstorrent kClampSquareRelu: clamp must be finite and positive");

  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor dev_x = EnsureDevice2D(x, device);
  ttnn::Tensor dev_y = ttnn::tanh(ttnn::multiply(dev_x, 1.0f / clamp));
  dev_y = ttnn::relu(ttnn::multiply(dev_y, clamp));
  dev_y = ttnn::square(dev_y);
  // The device chain runs in the bf16 staging dtype; an f32 destination needs
  // an f32 shadow, or the host readback reinterprets bf16 pairs as f32
  // (MulScalarKernel does the same widening).
  if (out.dtype == DType::kF32) dev_y = ttnn::typecast(dev_y, ttnn::DataType::FLOAT32);
  CommitDevice2D(out, std::move(dev_y));
}

}  // namespace

// ---- Persistent embedding-table shadows (ROW_MAJOR BF16 on device) --------
// The vocab table is multi-hundred MB for Qwen3; re-uploading every forward
// was a pure tax. Keyed by host table base; invalidated by MarkHostWritten /
// UnregisterHostBuffer. The EmbedTableShadow struct lives in
// tenstorrent_internal.h (split stage 5: the capture TU reads the map too).
std::mutex& EmbedTableMutex() {
  static std::mutex m;
  return m;
}
std::map<uintptr_t, EmbedTableShadow>& EmbedTableShadows() {
  static std::map<uintptr_t, EmbedTableShadow>* m = new std::map<uintptr_t, EmbedTableShadow>(); // never destroyed (#1486)
  return *m;
}
namespace {

// kEmbedding: row gather `out[i,:] = table[ids[i],:]` (cpu_ops.cpp
// EmbeddingKernel contract). Two layout departures from the TILE/BFLOAT16
// linear ops, forced by ttnn::embedding's validate path:
//   1. ids upload as ROW_MAJOR UINT32 (ttnn rejects i32/i64; vt still accepts
//      kI32/kI64 at the seam and converts host-side, matching Metal/Vulkan).
//   2. table is ROW_MAJOR BFLOAT16 (cached on device after first use).
// Parameter order at the ttnn call is (ids, table) — reversed from
// vt::EmbeddingFn's (table, ids). Output is TILE so the next matmul can keep
// the activation device-resident without a host round-trip.
void EmbeddingKernel(Queue&, Tensor& out, const Tensor& table, const Tensor& ids) {
  TT_OP_TRACE("Embedding");
  VT_CHECK(table.rank == 2 && ids.rank == 1 && out.rank == 2,
           "tenstorrent kEmbedding: table rank-2, ids rank-1, out rank-2");
  VT_CHECK((IsFloatDType(table.dtype) || IsBlockQuant(table.dtype)) &&
               (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kEmbedding: float or block-quant table, f32/bf16 out");
  VT_CHECK(ids.dtype == DType::kI32 || ids.dtype == DType::kI64,
           "tenstorrent kEmbedding: ids must be i32 or i64");
  VT_CHECK(table.IsContiguous() && ids.IsContiguous() && out.IsContiguous(),
           "tenstorrent kEmbedding: strided (non-contiguous) tensors are not supported");
  const uint32_t vocab = static_cast<uint32_t>(table.shape[0]);
  const uint32_t h = static_cast<uint32_t>(table.shape[1]);
  const uint32_t t = static_cast<uint32_t>(ids.shape[0]);
  VT_CHECK(out.shape[0] == t && out.shape[1] == h, "tenstorrent kEmbedding: out shape mismatch");

  EnsureHost(ids);
  std::vector<uint32_t> host_ids(t);
  if (ids.dtype == DType::kI32) {
    const int32_t* p = ids.Ptr<int32_t>();
    for (uint32_t i = 0; i < t; ++i) {
      VT_CHECK(p[i] >= 0 && static_cast<uint32_t>(p[i]) < vocab,
               "tenstorrent kEmbedding: id out of range");
      host_ids[i] = static_cast<uint32_t>(p[i]);
    }
  } else {
    const int64_t* p = ids.Ptr<int64_t>();
    for (uint32_t i = 0; i < t; ++i) {
      VT_CHECK(p[i] >= 0 && static_cast<uint64_t>(p[i]) < vocab,
               "tenstorrent kEmbedding: id out of range");
      host_ids[i] = static_cast<uint32_t>(p[i]);
    }
  }
  MeshDevice& device = SharedMeshDevice();
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
    std::fprintf(stderr, "[TT-UP] EmbeddingKernel from_vector WRITE during capture\n");
  ttnn::Tensor dev_ids = ttnn::Tensor::from_vector<uint32_t>(
      host_ids, SpecOf(tt::tt_metal::Shape({t}), ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR),
      &device);
  ttnn::Tensor dev_out;
  if (IsBlockQuant(table.dtype)) {
    // TT-EMBED-DUAL-RESIDENCY: the block-quant gather keeps NO full-table
    // device twin. The t gathered rows are decoded on HOST into the bf16
    // twin's exact bits (RefreshQuantEmbedRows) and staged as a persistent
    // [t, h] shadow — the tied table shares the lm_head's word residency
    // instead of paying a second vocab matrix. Convert to TILE so the commit
    // tail below sees the same shape/layout promise ttnn::embedding gave.
    ttnn::Tensor dev_rows = RefreshQuantEmbedRows(table, host_ids.data(), t, device);
    // The committed shadow MUST carry the OUT slot's storage width: the
    // download path (EnsureHostBytes) writes the SHADOW's dtype, and an f32
    // out consumer reads f32 words. The row shadow is BF16 (the twin's exact
    // bits — see RefreshQuantEmbedRows), so a bf16 out commits as-is and an
    // f32 out gets the exact upcast. The typecast runs OUTSIDE any captured
    // region (this is the eager kernel); the captured path never sees it.
    dev_out = out.dtype == DType::kF32
                  ? ttnn::typecast(dev_rows, ttnn::DataType::FLOAT32)
                  : dev_rows;
  } else {
    ttnn::Tensor dev_table = EnsureEmbedTableDevice(table, device);
    // TILE output → CommitDevice2D so the first residual/RMS/matmul reuses it.
    dev_out = ttnn::embedding(dev_ids, dev_table, /*pad_token=*/std::nullopt,
                              /*layout=*/ttnn::Layout::TILE);
  }
  // embedding may return [t, h] or a higher-rank view; normalize to [t, h].
  if (dev_out.logical_shape().rank() != 2 ||
      dev_out.logical_shape()[0] != t || dev_out.logical_shape()[1] != h) {
    dev_out = ttnn::reshape(dev_out, ttnn::Shape({t, h}));
  }
  // HOST-FREE-DECODE: when the caller's buffer already carries a CURRENT
  // device shadow of the same shape (the decode-graph driver's PERSISTENT
  // hidden buffer), refresh that shadow IN PLACE (device->device copy) so
  // its device address never moves. A captured region reads the address
  // recorded at capture time; replacing the shadow here would leave every
  // replay reading the capture-step embedding. First call (no shadow yet)
  // commits normally.
  bool in_place = false;
  {
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* s = FindSlot(out.data);
    in_place = s != nullptr && s->device_current && s->device.has_value() &&
               s->dev_rows == t && s->dev_cols == h;
    if (in_place) {
      // Pure copy only: convert the committed tensor to the slot shadow's
      // current dtype/layout first (the shadow churns with whichever op
      // committed last), never asking ttnn::copy to convert — its
      // dtype-conversion path only supports TILE inputs.
      const auto& dst = *s->device;
      if (dev_out.dtype() != dst.dtype())
        dev_out = ttnn::typecast(dev_out, dst.dtype());
      if (dev_out.layout() != dst.layout())
        dev_out = ttnn::to_layout(dev_out, dst.layout());
      ttnn::copy(dev_out, *s->device);
      s->host_current = false;
    }
  }
  // An f32 destination needs an f32 shadow: EnsureHostBytes writes the
  // shadow's dtype, so committing the bf16 embedding tile would half-write
  // the n*4 host buffer (the in-place decode path above is a caller-managed
  // shadow refresh, not this kernel's destination contract).
  if (!in_place && out.dtype == DType::kF32)
    dev_out = ttnn::typecast(std::move(dev_out), ttnn::DataType::FLOAT32);
  if (!in_place) CommitDevice2D(out, std::move(dev_out));
}

// kKeepQuantDecode: packed-block decode as a device compute chain — the packed
// stream is decoded on the device, not staged through a host decode. Contracts
// are DequantQ4_K/DequantQ5_K/DequantQ6_K/DequantQ8_0 (cpu_quant_dequant.cpp;
// llama.cpp dequantize_row_q4_K:1471, q5_K:1673, q6_K:1881, q8_0:495). Q4_K:
// per block_q4_K {f16 d; f16 dmin; u8 scales[12]; u8 qs[128]}, y[g*32+l] =
// d1*(nib) - m1 with d1 = d*sc, m1 = dmin*mm, sc/mm from GetScaleMinK4(is,
// scales), groups 0..7 over the 8 32-nibble lanes (low nibbles first, then
// high nibbles, of the same 32 bytes). Every unpack step is device work:
// bitwise masks/shifts for the nibbles, scale bytes, and f16 halves;
// reshape/permute only reorder lanes; d/dmin widen f16->f32 exactly via the
// integer bit-construction chain of vt::F16ToF32 (loader
// minimax_h3_vae_loader.cpp:47): normal/inf bits are sign | (exp+112)<<23 |
// mant<<13, subnormals ride the exact integer->f32 typecast times 2^-24,
// zero keeps its sign bit, and one i32->f32 bitcast materializes the f32.
// The one divergence from F16ToF32: a NaN scale's payload canonicalizes to
// inf across the SFPU bitcast (hardware pin) — corrupt-GGUF territory, and
// every finite pattern is bit-exact. nibbles and scale factors typecast to
// f32 exactly (values <= 255); d1/m1 and the final y = d1*nib - m1 are
// separate f32 ttnn ops (no FMA), the same IEEE order as the host under
// -ffp-contract=off.
//
// THE SHARED DECODE (KEEPQUANT W2, generalized W3): the packed-block -> f32
// chains, each returning the repaired f32 {rows, nb*elems} in ROW_MAJOR.
// KeepQuantDecode commits it to the host-visible output; the quant matmul
// (MatmulBTQuantKernel below) consumes it as the weight operand. One decode
// per encoding, two consumers, one numerics authority:
//   Q4_K 144B/256 and Q5_K 176B/256: {f16 d; f16 dmin; u8 scales[12]; ...}
//   — Q5_K inserts qh[32] between scales and qs (the 5th bit, +16) and its
//   tail is Q4_K's verbatim; Q6_K 210B/256: {u8 ql[128]; u8 qh[64]; i8
//   scales[16]; f16 d} — SIGNED 8-bit scales, 16 sub-blocks of 16, no min
//   term, q = nib6 - 32; Q8_0 34B/32: {f16 d; i8 qs[32]} — plain int8 times
//   the f16 scale. 210 and 34 are not multiples of four, so those blocks pad
//   to 53 / 9 words (2 pad bytes at the stream tail, zero-filled).
//
// STAGING (W3): the packed stream is staged as a resident i32 word shadow ONCE
// per weight (EnsureKeepQuantWords below, the EnsureMatmulWeightDevice
// persistent-shadow pattern), so the per-call decode runs entirely on-core
// from the resident words — no host repack, no from_vector upload. The -0.0f
// signed-zero repair constant is built by BIT ops from the zero-cache's +0
// (multiply canonicalizes -0 to +0 on the SFPU, so the sign bit is set below
// the float domain), because a per-call from_vector of the constant would be
// exactly the captured-graph write this wave removes.




// kLayerNorm: per-row mean/var over the last dim (cpu_layernorm.cpp
// LayerNormKernel / ATen native_layer_norm). Biased (1/N) variance; optional
// rank-1 weight/bias (elementwise_affine). Uses ttnn::layer_norm with the
// same TILE/BFLOAT16 upload path as the linear ops; eps comes from
// LayerNormArgs (OPT default 1e-5, not ttnn's 1e-12 default).
void LayerNormKernel(Queue&, Tensor& out, const Tensor& x, const Tensor* weight,
                     const Tensor* bias, const LayerNormArgs& args) {
  TT_OP_TRACE("LayerNorm");
  VT_CHECK(x.rank == 2 && out.rank == 2,
           "tenstorrent kLayerNorm: only rank-2 tensors are supported in this step");
  VT_CHECK(IsFloatDType(x.dtype) && (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kLayerNorm: float in, f32/bf16 out");
  VT_CHECK(x.shape[0] == out.shape[0] && x.shape[1] == out.shape[1],
           "tenstorrent kLayerNorm: out shape mismatch");
  VT_CHECK(x.IsContiguous() && out.IsContiguous(),
           "tenstorrent kLayerNorm: strided (non-contiguous) tensors are not supported");
  VT_CHECK(args.eps >= 0.0f, "tenstorrent kLayerNorm: eps must be non-negative");
  const uint32_t d = static_cast<uint32_t>(x.shape[1]);
  for (const Tensor* p : {weight, bias}) {
    if (p == nullptr) continue;
    VT_CHECK(p->rank == 1 && p->shape[0] == d,
             "tenstorrent kLayerNorm: weight/bias must be rank-1 [D]");
    VT_CHECK(IsFloatDType(p->dtype), "tenstorrent kLayerNorm: float weight/bias");
    VT_CHECK(p->IsContiguous(), "tenstorrent kLayerNorm: weight/bias must be contiguous");
  }

  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor dev_x = EnsureDevice2D(x, device);
  std::optional<ttnn::Tensor> dev_w;
  std::optional<ttnn::Tensor> dev_b;
  if (weight != nullptr) dev_w = EnsureAffine1D(*weight, d, device);
  if (bias != nullptr) dev_b = EnsureAffine1D(*bias, d, device);
  ttnn::Tensor dev_y = ttnn::layer_norm(dev_x, args.eps, dev_w, dev_b);
  // The host readback writes the SHADOW's dtype (EnsureHostBytes), so an f32
  // destination needs an f32 shadow (ClampSquareReluKernel does the same
  // widening); a bf16 shadow would half-write the n*4 host buffer.
  if (out.dtype == DType::kF32) dev_y = ttnn::typecast(dev_y, ttnn::DataType::FLOAT32);
  CommitDevice2D(out, std::move(dev_y));
}

// kRmsNorm: per-row RMS over the last dim (cpu_ops.cpp RmsNormKernel). First
// Qwen3-dense (`Qwen3ForCausalLM`) op beyond OPT's LayerNorm set — Qwen3 uses
// RMSNorm for input/post-attn/final norms and per-head q/k norms. Weight is
// always present at the seam; optional residual is the residual stream
// (pre-norm sum written back, then normed), matching CPU residual round-trip
// for bf16 faithfulness. Gemma style (w+1) is host-only for now — Qwen3 does
// not set gemma=true.
//
// Device path: ttnn::rms_norm after residual merge (when any) and weight
// upload via the same TILE [1,D] affine helper as kLayerNorm.
void RmsNormKernel(Queue&, Tensor& out, const Tensor& x, const Tensor& weight,
                   const RmsNormArgs& args, Tensor* residual) {
  TT_OP_TRACE("RmsNorm");
  VT_CHECK(x.rank == 2 && out.rank == 2,
           "tenstorrent kRmsNorm: only rank-2 tensors are supported in this step");
  VT_CHECK(IsFloatDType(x.dtype) && (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kRmsNorm: float in, f32/bf16 out");
  VT_CHECK(x.shape[0] == out.shape[0] && x.shape[1] == out.shape[1],
           "tenstorrent kRmsNorm: out shape mismatch");
  VT_CHECK(x.IsContiguous() && out.IsContiguous() && weight.IsContiguous(),
           "tenstorrent kRmsNorm: strided (non-contiguous) tensors are not supported");
  VT_CHECK(args.eps >= 0.0f, "tenstorrent kRmsNorm: eps must be non-negative");
  const uint32_t rows = static_cast<uint32_t>(x.shape[0]);
  const uint32_t d = static_cast<uint32_t>(x.shape[1]);
  VT_CHECK(weight.rank == 1 && weight.shape[0] == d && IsFloatDType(weight.dtype),
           "tenstorrent kRmsNorm: weight must be rank-1 float [D]");
  if (residual != nullptr) {
    VT_CHECK(residual->rank == 2 && residual->shape[0] == rows && residual->shape[1] == d,
             "tenstorrent kRmsNorm: residual shape must match x");
    VT_CHECK(IsFloatDType(residual->dtype) && residual->IsContiguous(),
             "tenstorrent kRmsNorm: residual must be contiguous float");
  }

  // Host path for gemma (w+1) and for tiny residual merges: short decode
  // (rows=1) pays more for device add+rms launches than a host loop, and was
  // a measurable e2e regression vs host residual.
  constexpr uint32_t kDeviceResidualMinRows = 32;
  // HOST-FREE-FORWARD R1: force the residual merge + RMS device path at T=1 when
  // capture is desired (ttnn trace prohibits host ops in the captured region).
  // Default ON since the R5 flip; VT_TT_HOST_FREE_DECODE=0 opts out (the
  // pre-flip default). Numerics proven by BACKEND-TENSTORRENT-RESIDUAL-GOLDEN.
  const bool host_free_decode = HostFreeDecodeEnabled();
  // VT_TT_FORCE_HOST_RESIDUAL: host-free bisection — run the residual merge
  // + norm host-side even when host-free decode forces the device path.
  const bool force_host_residual = std::getenv("VT_TT_FORCE_HOST_RESIDUAL") != nullptr;
  // ROOT-CAUSE RECORD (kolibri1 TT prompt-dependent hard divergence): the
  // device rms_norm arm (ttnn::rms_norm on f32 tiles) deviates from the f32
  // oracle ~1% SYSTEMATICALLY with bit-identical inputs and gamma — the
  // micro-test (test_kolibri1_tt_b2ii "SCRATCH dbg rmsnorm micro") measures
  // sum ratio 0.9899 and max_abs 4 bf16 ULP, red against the CPU row. Two
  // repairs were tried and REFUSED by the substrate, so the baseline
  // routing below is kept and the bias stays the row's open defect:
  //   1. Composed f32 chain (x^2 -> mean -> +eps -> rsqrt -> scale): exact
  //      in the micro-test (ratio 0.9998, 1 bf16 ULP) but its [rows,1] row
  //      scale cannot reach the model — plain multiply broadcasts padded-
  //      tile garbage (sporadic 1e37 logits in the gate), BcastOpDim::W is
  //      numerically wrong (ratio 1.019), BcastOpDim::H is refused, and the
  //      repeat+same-shape multiply form is refused by binary_ng with
  //      "Invalid subtile broadcast type" in the model context.
  //   2. Serving the eager arm's residual-free short-row norms from the
  //      host f32 loop (this same branch, condition widened): the extra
  //      host round-trips of the attention/MoE intermediates desync the
  //      device shadow — the gate collapsed from 26/33 to 0/8 with 1e37
  //      garbage logits, in BOTH the all-norms and hidden-width-only
  //      narrowings. The device-shadow reconciliation this needs is the
  //      same defect class the host-free residency row is closing.
  const bool host_residual = (!host_free_decode || force_host_residual) &&
      (args.gemma || (residual != nullptr && rows < kDeviceResidualMinRows));
  if (host_residual) {
    EnsureHost(x);
    EnsureHost(weight);
    if (residual != nullptr) EnsureHost(*residual);
    if (std::getenv("VT_KOLIBRI1_TT_STAGE_DUMP") != nullptr && residual != nullptr) {
      static std::atomic<int> calls{0};
      if (calls.fetch_add(1) < 4) {
        double sx = 0, sr = 0;
        for (int64_t j = 0; j < static_cast<int64_t>(d); ++j) {
          sx += LoadElemF32(x, j);
          sr += LoadElemF32(*residual, j);
        }
        std::fprintf(stderr,
                     "[STAGE][TT] rmsnorm-host call=%d d=%lld sum(x[0..d])=%.6f "
                     "sum(res[0..d])=%.6f xfirst=[%.6f %.6f] resfirst=[%.6f %.6f]\n",
                     calls.load(), static_cast<long long>(d), sx, sr,
                     LoadElemF32(x, 0), LoadElemF32(x, 1),
                     LoadElemF32(*residual, 0), LoadElemF32(*residual, 1));
      }
    }
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
      float sumsq = 0.0f;
      for (int64_t j = 0; j < static_cast<int64_t>(d); ++j) {
        const int64_t idx = r * static_cast<int64_t>(d) + j;
        float v = LoadElemF32(x, idx);
        if (residual != nullptr) {
          v += LoadElemF32(*residual, idx);
          StoreElemF32(*residual, idx, v);
          v = LoadElemF32(*residual, idx);
        }
        sumsq += v * v;
      }
      const float inv =
          1.0f / std::sqrt(sumsq / static_cast<float>(d) + args.eps);
      for (int64_t j = 0; j < static_cast<int64_t>(d); ++j) {
        const int64_t idx = r * static_cast<int64_t>(d) + j;
        float v =
            residual != nullptr ? LoadElemF32(*residual, idx) : LoadElemF32(x, idx);
        float wj = LoadElemF32(weight, j);
        if (args.gemma) wj += 1.0f;
        StoreElemF32(out, idx, v * inv * wj);
      }
    }
    CommitHost(out);
    if (residual != nullptr) CommitHost(*residual);
    return;
  }

  // Device path: plain rms, or residual stream (x+residual → residual, then
  // rms) when rows are large enough that launches amortize.
  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor dev_x = EnsureDevice2D(x, device);
  // Gemma (w+1) is baked host-side in the oracle's f32 order — the same
  // treatment as the fused preamble's weff — because ttnn::rms_norm applies
  // gamma raw. The baked upload is TRANSIENT and deliberately bypasses the
  // EnsureAffine1D slot cache: the cached form is the RAW weight, and a
  // non-gemma consumer of the same buffer must never read the +1 version.
  // Qwen3 never sets gemma; Qwen3.5 sets it on every norm (BACKEND-TENSTORRENT-
  // QWEN35 W2b: dropping the +1 here collapsed ambient prefill to `,`).
  ttnn::Tensor dev_w;
  if (args.gemma) {
    // Gemma (w+1) is baked host-side in the oracle's f32 order — the same
    // treatment as the fused preamble's weff — because ttnn::rms_norm applies
    // gamma raw. The baked form is cached in its own slot field, distinct
    // from EnsureAffine1D's raw BF16 form: a non-gemma consumer of the same
    // buffer must never read the +1 version. Qwen3 never sets gemma; Qwen3.5
    // sets it on every norm (BACKEND-TENSTORRENT-QWEN35 W2b: dropping the +1
    // here collapsed ambient prefill to `,`). The cache is what makes the
    // captured arm legal: the first (warmup) call stages the baked tensor,
    // and every later call — including every captured step — reuses it
    // instead of issuing the per-call host write that trace capture
    // forbids (#2812: the Qwen3.5-0.8B captured battery fatalled here,
    // fd_mesh_command_queue.cpp:760, 2/2 deterministic).
    bool have_w = false;
    {
      std::lock_guard<std::mutex> g(SlotMutex());
      BufferSlot* s = FindSlot(weight.data);
      if (s != nullptr && weight.data == s->host &&
          s->gemma_device.has_value()) {
        dev_w = *s->gemma_device;
        have_w = true;
      }
    }
    if (!have_w) {
      EnsureHost(weight);
      std::vector<float> gw(static_cast<size_t>(d));
      for (uint32_t i = 0; i < d; ++i)
        gw[static_cast<size_t>(i)] =
            LoadElemF32(weight, static_cast<int64_t>(i)) + 1.0f;
      if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
        std::fprintf(stderr,
                     "[TT-UP] RmsNorm gemma from_vector WRITE during capture\n");
      dev_w = ttnn::Tensor::from_vector<float>(
          std::move(gw),
          SpecOf(tt::tt_metal::Shape({1, d}), ttnn::DataType::FLOAT32,
                 ttnn::Layout::TILE),
          &device);
      std::lock_guard<std::mutex> g(SlotMutex());
      BufferSlot* s = FindSlot(weight.data);
      if (s != nullptr && weight.data == s->host)
        s->gemma_device = dev_w;
    }
  } else {
    dev_w = EnsureAffine1D(weight, d, device);
  }
  ttnn::Tensor to_norm = dev_x;
  static const bool nores_dbg = std::getenv("VT_TT_NORM_DEBUG") != nullptr;
  if (nores_dbg && residual == nullptr) {
    auto chk0 = [&](const ttnn::Tensor& t, const char* tag) {
      auto h = t.to_vector<float>();
      double s = 0;
      for (float v : h) s += v;
      const auto ls = t.logical_shape();
      std::fprintf(stderr, "[NORM] %s shape=[%u,%u] n=%zu sum=%.6f first=%.6f\n",
                   tag, (unsigned)ls[0], (unsigned)ls[1], h.size(), s,
                   h.empty() ? 0.f : h[0]);
    };
    chk0(dev_x, "nores-dev_x");
  }
  if (residual != nullptr) {
    ttnn::Tensor dev_r = EnsureDevice2D(*residual, device);
    // SCRATCH DEBUG (host-free decode root-cause): dump the device norm
    // inputs when VT_TT_NORM_DEBUG is set.
    static const bool norm_dbg = std::getenv("VT_TT_NORM_DEBUG") != nullptr;
    if (norm_dbg) {
      auto chk = [&](const ttnn::Tensor& t, const char* tag) {
        auto h = t.to_vector<float>();
        double s = 0;
        float m = 0;
        for (float v : h) { s += v; if (std::fabs(v) > m) m = std::fabs(v); }
        std::fprintf(stderr, "[NORM] %s rows=%u d=%u n=%zu sum=%.6f max=%.6f first=%.6f\n",
                     tag, rows, d, h.size(), s, m, h.empty() ? 0.f : h[0]);
      };
      chk(dev_x, "dev_x");
      chk(dev_r, "dev_r");
    }
    to_norm = ttnn::add(dev_x, dev_r);
    CommitDevice2D(*residual, to_norm);
  }
  // F32-SHADOW NORM (pin-forward): the pinned tt-metal's device bf16 rms_norm
  // is unreliable — with the previous (bf16 TILE in, bf16 out) arm the
  // kolibri1 TT model's attention output was EXACTLY ZERO at every layer
  // (the per-head q/k norms are the first bf16 RmsNorm each block computes;
  // both arms measured on this stack), while the CPU row over identical
  // inputs produced a live attention stream. The f32 tile arm is the repair:
  // widen the normalized activation and the affine to FLOAT32 tiles, run
  // rms_norm there (the CPU oracle's f32 sumsq, matched MORE closely than
  // the bf16 arm it replaced), and round ONCE through the output store.
  // Same doctrine as SigmoidGateBf16's f32 shadow. The residual commit above
  // stays in the tensors' native dtype (the residual is read back in bf16 by
  // the next block, as before).
  // The affine rides the staged weight tensor, typecast on device (no host
  // traffic): the gemma path's baked form is already FLOAT32; the raw path's
  // EnsureAffine1D form is BF16 TILE.
  ttnn::Tensor wf32 = args.gemma
                          ? dev_w
                          : ttnn::typecast(dev_w, ttnn::DataType::FLOAT32);
  // SCRATCH FIX (kolibri1 TT prompt-dependent hard divergence, row
  // MODEL-TEXT-kolibri-1-tenstorrent): the pinned tt-metal's
  // ttnn::rms_norm deviates from the f32 oracle ~1% SYSTEMATICALLY even on
  // f32 tiles — the micro-test (test_kolibri1_tt_b2ii "SCRATCH dbg rmsnorm
  // micro") measured sum ratio 0.9899 and max_abs 0.0625 against the
  // CPU/host-double oracle on random bf16 [1,2560], with bit-identical
  // inputs and gamma. Normed once per norm site per layer, that bias
  // compounds through 50 layers into multi-nat logit shifts and the
  // prompt-dependent hard flips the teacher-forced instrument records.
  // Compose the norm from exact f32 primitives instead — the same chain the
  // CPU oracle runs (x^2 -> mean -> +eps -> rsqrt -> scale -> gamma) and the
  // same composition the L2Norm device arm already uses
  // (tenstorrent_gdn.cpp l2 lambda). VT_TT_RMSNORM_TTNN=1 restores the
  // pinned ttnn::rms_norm arm for A/B.
  ttnn::Tensor dev_y;
  // ITEM-2 DIAGNOSTIC (kolibri1 P150, not for commit beyond the instrument):
  // capture REAL in-model norm inputs — the bf16 input row and the f32 tile
  // the device rms_norm consumes — so the standalone micro can replay them.
  static const char* norm_dump_dir = std::getenv("VT_TT_NORM_DUMP_DIR");
  std::vector<float> norm_dump_x;
  if (norm_dump_dir != nullptr)
    norm_dump_x = to_norm.to_vector<float>();
  ttnn::Tensor norm_f32 = NormalizeDevF32Tile(std::move(to_norm),
                                              static_cast<uint32_t>(rows), d);
  if (norm_dump_dir != nullptr) {
    static std::atomic<unsigned> norm_dump_seq{0};
    const unsigned nseq = norm_dump_seq.fetch_add(1);
    if (nseq < 64) {  // cap: the first 64 norm sites are enough
      std::vector<float> nf = norm_f32.to_vector<float>();
      std::vector<float> xv = norm_dump_x;
      std::vector<float> wf = wf32.to_vector<float>();
      char path[512];
      std::snprintf(path, sizeof path, "%s/normrow-%03u.bin", norm_dump_dir,
                    nseq);
      if (FILE* f = std::fopen(path, "wb")) {
        const uint32_t hdr[2] = {static_cast<uint32_t>(rows),
                                 static_cast<uint32_t>(d)};
        std::fwrite(hdr, 4, 2, f);
        std::fwrite(nf.data(), 4, nf.size(), f);
        std::fwrite(xv.data(), 4, xv.size(), f);
        std::fwrite(wf.data(), 4, wf.size(), f);
        std::fclose(f);
      }
      std::fprintf(stderr, "[NORM] dumped row %u to %s\n", nseq, path);
    }
  }

  // W1 REPAIR (row BACKEND-TENSTORRENT): the device default is the composed
  // f32 chain (x^2 -> mean -> +eps -> rsqrt -> scale -> gamma) with the row
  // scale delivered as a ROW_MAJOR [rows,1] multiply against norm [rows,d].
  // It is BIT-EXACT against the CPU arm on every captured in-model row
  // (normrow-000..007 plus the random row: sum ratio 1, max_abs 0, 0
  // differing elements), where the pinned ttnn::rms_norm reads 0.9899-1.0077
  // input-dependently. VT_TT_RMSNORM_COMPOSED selects the row-scale delivery
  // for A/B (default 3):
  //   1 repeat+same-shape multiply  (refused in-model: binary_ng "Invalid
  //     subtile broadcast type" — kept only to prove reachability)
  //   2 3D-broadcast multiply       (DEFECTIVE: the [rows,1,1] TILE operand's
  //     non-logical columns are recycled from a previous tenant and the
  //     multiply reads them; row BACKEND-TENSTORRENT-RMSNORM-COMPOSED-STALE,
  //     kept as the A/B arm that reproduces it)
  //   3 ROW_MAJOR inv multiply      (the default: no tile padding to leak)
  //   4 matmul outer product        (diagnostic: the gdn record shows matmul
  //     MACs truncate f32 to tf32 on this pin, so this arm is ~2^-11-bounded)
  // The pinned ttnn::rms_norm arm stays behind VT_TT_RMSNORM_TTNN=1.
  static const int rms_composed = [] {
    if (std::getenv("VT_TT_RMSNORM_TTNN") != nullptr &&
        std::getenv("VT_TT_RMSNORM_TTNN")[0] == '1')
      return 0;
    const char* e = std::getenv("VT_TT_RMSNORM_COMPOSED");
    return e != nullptr && *e ? std::atoi(e) : 3;
  }();
  if (rms_composed == 0) {
    dev_y = ttnn::rms_norm(norm_f32, args.eps, wf32);
  } else {
    // Exact f32 reduce: ttnn::mean over the H dim is the accurate SFPU full
    // fp32 path; ttnn::sum lands on the tf32 FPU tile-reduce on this pin
    // (the tenstorrent_gdn.cpp record, commit b67b30fd).
    ttnn::Tensor sq = ttnn::multiply(norm_f32, norm_f32);
    ttnn::Tensor ms = ttnn::mean(sq, ttsl::SmallVector<int>{1},
                                 /*keep_dim=*/true);
    ttnn::Tensor inv = ttnn::rsqrt(ttnn::add(ms, args.eps));
    switch (rms_composed) {
      case 1:
        dev_y = ttnn::multiply(
            norm_f32,
            ttnn::repeat(inv, ttnn::Shape({rows, d})));
        break;
      case 2:
        dev_y = ttnn::reshape(ttnn::multiply(
                                  ttnn::reshape(norm_f32,
                                                ttnn::Shape({rows, 1, d})),
                                  ttnn::reshape(inv,
                                                ttnn::Shape({rows, 1, 1}))),
                              ttnn::Shape({rows, d}));
        break;
      case 3:
        dev_y = ttnn::multiply(
            norm_f32,
            ttnn::to_layout(inv, ttnn::Layout::ROW_MAJOR));
        break;
      default: {
        // NOTE the gdn record: matmul MACs truncate f32 to tf32 on this pin,
        // so this arm is bounded ~2^-11 — kept as a diagnostic, not a
        // candidate default (both operands must be TILE for the matmul).
        ttnn::Tensor inv_t =
            ttnn::to_layout(inv, ttnn::Layout::TILE);
        ttnn::Tensor ones_t = ttnn::ones(
            ttnn::Shape({1, d}), /*dtype=*/std::nullopt,
            /*layout=*/ttnn::Layout::TILE, /*device=*/device,
            /*memory_config=*/std::nullopt);
        dev_y = ttnn::multiply(norm_f32, ttnn::matmul(inv_t, ones_t));
        break;
      }
    }
    if (g_rmsnorm_composed_debug != nullptr) {
      // TEST-ONLY: read the logical operands and the pre-gamma row-scale
      // product back to the host for the installed hook. Never reached in
      // production (the slot is null there).
      const std::vector<float> inv_h = inv.to_vector<float>();
      const std::vector<float> norm_h = norm_f32.to_vector<float>();
      const std::vector<float> prod_h = dev_y.to_vector<float>();
      g_rmsnorm_composed_debug(static_cast<uint32_t>(rows),
                               static_cast<uint32_t>(d), inv_h.data(),
                               norm_h.data(), prod_h.data());
    }
    dev_y = ttnn::multiply(dev_y, wf32);
  }
  static const bool out_dbg = std::getenv("VT_TT_NORM_DEBUG") != nullptr;
  if (out_dbg) {
    auto chk2 = [&](const ttnn::Tensor& t, const char* tag) {
      auto h = t.to_vector<float>();
      double s = 0;
      float m = 0;
      for (float v : h) { s += v; if (std::fabs(v) > m) m = std::fabs(v); }
      const auto ls = t.logical_shape();
      std::fprintf(stderr, "[NORM] %s shape=[%u,%u] n=%zu sum=%.6f max=%.6f first=%.6f\n",
                   tag, (unsigned)ls[0], (unsigned)ls[1], h.size(), s, m,
                   h.empty() ? 0.f : h[0]);
    };
    chk2(norm_f32, "norm_f32");
    chk2(wf32, "wf32");
    chk2(dev_y, "dev_y");
    if (residual != nullptr) {
      EnsureHost(out);
      const auto* hp = static_cast<const uint16_t*>(out.data);
      double s = 0;
      auto bv = [](uint16_t bits) {
        uint32_t u = static_cast<uint32_t>(bits) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
      };
      for (int64_t i = 0; i < rows * d; ++i) s += bv(hp[i]);
      std::fprintf(stderr, "[NORM] out-after-commit sum=%.6f first=%.6f\n",
                   s, bv(hp[0]));
    }
  }
  if (out.dtype == DType::kBF16)
    dev_y = ttnn::typecast(std::move(dev_y), ttnn::DataType::BFLOAT16);
  CommitDevice2D(out, std::move(dev_y));
}

// kFusedChain: dispatch kFusedAddRmsNormStd to the same device RmsNorm path
// (residual += x; out = rms_norm(residual, weight)). Other recipes fall
// through to the CPU interpreter (host round-trip). Without this registration,
// FusedChain falls back to the CPU kernel which reads HOST memory — fatal
// when the PA output is device-resident (VT_TT_HOST_FREE_DECODE).
void FusedChainKernel(Queue& q, Tensor& out, const Tensor& x, const Tensor& weight,
                      Tensor* residual, const FusedRecipe& r, float eps) {
  TT_OP_TRACE("FusedChain");
  // kFusedAddRmsNormStd: step0 kAdd(residual = x + residual),
  // step1 kRmsNorm(out = rms_norm(residual, weight)).
  // This is exactly RmsNormKernel with the residual parameter.
  if (r.n == 2 &&
      r.steps[0].op == FOp::kAdd && r.steps[0].out == 2 &&
      r.steps[1].op == FOp::kRmsNorm && r.steps[1].out == 3 &&
      r.steps[1].gemma == false) {
    RmsNormKernel(q, out, x, weight, RmsNormArgs{eps, false}, residual);
    return;
  }
  // kFusedAddRmsNorm (gemma variant): same but gemma=true.
  if (r.n == 2 &&
      r.steps[0].op == FOp::kAdd && r.steps[0].out == 2 &&
      r.steps[1].op == FOp::kRmsNorm && r.steps[1].out == 3 &&
      r.steps[1].gemma == true) {
    RmsNormKernel(q, out, x, weight, RmsNormArgs{eps, true}, residual);
    return;
  }
  // Unknown recipe: fall back to host (safe outside capture).
  VT_CHECK(!tt_capture_active(),
           "tenstorrent: unknown FusedChain recipe during capture");
  EnsureHost(out);
  EnsureHost(x);
  EnsureHost(weight);
  if (residual != nullptr) EnsureHost(*residual);
  // Delegate to the CPU interpreter by calling the registered CPU op.
  auto cpu_fn = reinterpret_cast<FusedChainFn>(
      GetOpFallback(OpId::kFusedChain, DeviceType::kTENSTORRENT, "vt-tenstorrent"));
  if (cpu_fn) {
    cpu_fn(q, out, x, weight, residual, r, eps);
  } else {
    VT_CHECK(false, "tenstorrent: no FusedChain fallback available");
  }
}

// kSiluAndMul: SwiGLU gate half — out[i,j] = silu(x[i,j]) * x[i,j+d]
// with d = x.shape[1]/2 (cpu_ops.cpp SiluAndMulKernel). Second Qwen3-dense
// op beyond OPT (MLP: gate_up GEMM -> SiluAndMul -> down GEMM). Device path
// keeps the gate_up → SiluAndMul → down GEMM chain on-device: slice the
// last-dim halves, ttnn::silu(gate), ttnn::multiply by up. BF16 tile path
// (same envelope as matmul/norm); not bit-exact vs host f32.
void SiluAndMulKernel(Queue&, Tensor& out, const Tensor& x) {
  TT_OP_TRACE("SiluAndMul");
  VT_CHECK(x.rank == 2 && out.rank == 2,
           "tenstorrent kSiluAndMul: only rank-2 tensors are supported");
  VT_CHECK(IsFloatDType(x.dtype) && (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kSiluAndMul: float in, f32/bf16 out");
  VT_CHECK(x.IsContiguous() && out.IsContiguous(),
           "tenstorrent kSiluAndMul: strided (non-contiguous) tensors are not supported");
  VT_CHECK(x.shape[1] % 2 == 0, "tenstorrent kSiluAndMul: last dim must be even");
  const int64_t t = x.shape[0];
  const int64_t d = x.shape[1] / 2;
  VT_CHECK(out.shape[0] == t && out.shape[1] == d,
           "tenstorrent kSiluAndMul: out shape must be [T, D] with D = x.shape[1]/2");

  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor dev_x = EnsureDevice2D(x, device);
  const uint32_t tu = static_cast<uint32_t>(t);
  const uint32_t du = static_cast<uint32_t>(d);
  // x = [gate | up] along last dim.
  ttnn::Tensor gate = ttnn::slice(dev_x, ttsl::SmallVector<uint32_t>{0, 0},
                                  ttsl::SmallVector<uint32_t>{tu, du},
                                  ttsl::SmallVector<uint32_t>{1, 1});
  ttnn::Tensor up = ttnn::slice(dev_x, ttsl::SmallVector<uint32_t>{0, du},
                                ttsl::SmallVector<uint32_t>{tu, 2 * du},
                                ttsl::SmallVector<uint32_t>{1, 1});
  ttnn::Tensor silu_gate = ttnn::silu(gate);
  ttnn::Tensor dev_y = ttnn::multiply(silu_gate, up);
  // The host readback writes the SHADOW's dtype (EnsureHostBytes), so an f32
  // destination needs an f32 shadow (ClampSquareReluKernel does the same
  // widening); a bf16 shadow would half-write the n*4 host buffer.
  if (out.dtype == DType::kF32) dev_y = ttnn::typecast(dev_y, ttnn::DataType::FLOAT32);
  CommitDevice2D(out, std::move(dev_y));
}

// kMoeSiluMul: silu(gate) * up with SPLIT operands (ops.cpp MoeSiluMul -> id 63;
// cpu_ops.cpp MoeSiluMulKernel, cuda_moe.cu MoeSiluMulKernel). The split sibling
// of kSiluAndMul above: the GGUF dense MLP arm reaches the DenseMlpBlock tail
// with gate/up as TWO separate [T,I] GEMM outputs (GGUF stores ff_gate/ff_up
// unmerged), so there is no merged [T,2I] operand to slice. Same ttnn math
// (ttnn::silu + ttnn::multiply) and the same capture-safe EnsureDevice2D /
// CommitDevice2D staging as kSiluAndMul, so the captured e2e treats it
// identically. The vehicle path feeds f32 gate/up, where the CPU kernel's
// RoundThrough(gate.dtype) narrowing is the identity.
void MoeSiluMulKernel(Queue&, Tensor& out, const Tensor& gate, const Tensor& up) {
  TT_OP_TRACE("MoeSiluMul");
  VT_CHECK(gate.rank == 2 && up.rank == 2 && out.rank == 2,
           "tenstorrent kMoeSiluMul: only rank-2 tensors are supported");
  VT_CHECK(IsFloatDType(gate.dtype) && IsFloatDType(up.dtype) &&
               (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kMoeSiluMul: float in, f32/bf16 out");
  VT_CHECK(gate.IsContiguous() && up.IsContiguous() && out.IsContiguous(),
           "tenstorrent kMoeSiluMul: strided (non-contiguous) tensors are not supported");
  VT_CHECK(gate.shape[0] == out.shape[0] && gate.shape[1] == out.shape[1] &&
               up.shape[0] == gate.shape[0] && up.shape[1] == gate.shape[1],
           "tenstorrent kMoeSiluMul: gate, up and out must share one [T, I] shape");

  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor dev_g = EnsureDevice2D(gate, device);
  ttnn::Tensor dev_u = EnsureDevice2D(up, device);
  ttnn::Tensor dev_y = ttnn::multiply(ttnn::silu(dev_g), dev_u);
  // The host readback writes the SHADOW's dtype (EnsureHostBytes), so an f32
  // destination needs an f32 shadow (ClampSquareReluKernel does the same
  // widening); a bf16 shadow would half-write the n*4 host buffer.
  if (out.dtype == DType::kF32) dev_y = ttnn::typecast(dev_y, ttnn::DataType::FLOAT32);
  CommitDevice2D(out, std::move(dev_y));
}

// kSharedExpertGate: out[t,c] = bf16(sigmoid(gl[t]) * sd[t,c]) (ops.cpp
// SharedExpertGate -> id 75; cpu_ops.cpp SharedExpertGateKernel is the
// executable reference). Elementwise, so it composes natively: the gate is
// broadcast over the value axis through the same 3D form
// kQwen4ExpPleGate runs, and the bf16 store is the reference's own rounding.
// `H` must be a whole number of tiles, or the reshape across padded columns is
// not exact and the registered CPU kernel serves instead.
void SharedExpertGateTenstorrent(Queue& q, Tensor& out, const Tensor& sd,
                                 const Tensor& gl) {
  TT_OP_TRACE("SharedExpertGate");
  VT_CHECK(out.rank == 2 && sd.rank == 2 && gl.rank == 2,
           "tenstorrent kSharedExpertGate: out/sd [T,H], gl [T,1]");
  const int64_t t = out.shape[0], h = out.shape[1];
  VT_CHECK(sd.shape[0] == t && sd.shape[1] == h && gl.shape[0] == t &&
               gl.shape[1] == 1,
           "tenstorrent kSharedExpertGate: shape mismatch");
  VT_CHECK(out.dtype == DType::kBF16 &&
               (sd.dtype == DType::kF32 || sd.dtype == DType::kBF16) &&
               gl.dtype == DType::kF32,
           "tenstorrent kSharedExpertGate: bf16 out, f32/bf16 sd, f32 gl");
  VT_CHECK(out.IsContiguous() && sd.IsContiguous() && gl.IsContiguous(),
           "tenstorrent kSharedExpertGate: contiguous required");
  if (t > 0 && h % 32 == 0) {
    MeshDevice& device = SharedMeshDevice();
    const uint32_t tu = static_cast<uint32_t>(t);
    const uint32_t hu = static_cast<uint32_t>(h);
    ttnn::Tensor s = NormalizeDevF32Tile(EnsureDevice2D(sd, device), tu, hu);
    ttnn::Tensor g = NormalizeDevF32Tile(EnsureDevice2D(gl, device), tu, 1);
    ttnn::Tensor prod = ttnn::multiply(
        ttnn::reshape(ttnn::sigmoid(g), ttnn::Shape({tu, 1, 1})),
        ttnn::reshape(s, ttnn::Shape({tu, 1, hu})));
    ttnn::Tensor y = ttnn::typecast(
        ttnn::reshape(prod, ttnn::Shape({tu, hu})), ttnn::DataType::BFLOAT16);
    CommitDevice2D(out, std::move(y));
    return;
  }
  EnsureHost(sd);
  EnsureHost(gl);
  auto cpu_fn = reinterpret_cast<SharedExpertGateFn>(
      GetOp(OpId::kSharedExpertGate, DeviceType::kCPU));
  VT_CHECK(cpu_fn != nullptr,
           "tenstorrent kSharedExpertGate: the CPU reference is not registered");
  cpu_fn(q, out, sd, gl);
  CommitHost(out);
}

// kMoeCombine: the routed-expert weighted sum — gather the per-slot expert
// outputs, scale each by its router weight, accumulate in f32 in slot order,
// apply the routed scale once on the finished accumulator, add the optional
// shared term, ONE output rounding. The CPU oracle is MoeCombineKernel
// (cpu_ops.cpp); the kolibri1 TT streaming MoE (kolibri1_tt_forward.cpp)
// is the caller. HOST-STAGED: at decode shapes (T<=8 slots per step, H=2560)
// the operand bytes are one slot-block download and the f32 scalar loop is
// the exact CPU accumulation order, so TT and CPU agree by construction —
// the same host-staged, bit-exact doctrine as kGreedyArgmax and
// kCausalConv1dFwd. A device-composed tiled path (the BFP8 matmul trick over
// the slot axis) is the owed follow-up if a prefill-scale T ever streams.
// Widenings and the output store go through the dtype-erased LoadElemF32 /
// StoreElemF32 (bf16 -> f32 shift, f32 -> bf16 RNE), the same operations the
// CPU oracle's LoadF32 / StoreF32 perform.
void MoeCombineKernel(Queue&, Tensor& out, const Tensor& expert_out,
                      const Tensor& weights, const Tensor* shared,
                      float routed_scale) {
  TT_OP_TRACE("MoeCombine");
  VT_CHECK(expert_out.rank == 3 && weights.rank == 2 && out.rank == 2,
           "tenstorrent kMoeCombine: expert_out [T,K,H], weights [T,K], out [T,H]");
  const int64_t t = out.shape[0], h = out.shape[1], k = weights.shape[1];
  VT_CHECK(expert_out.shape[0] == t && expert_out.shape[1] == k &&
               expert_out.shape[2] == h && weights.shape[0] == t,
           "tenstorrent kMoeCombine: shape mismatch");
  VT_CHECK(IsFloatDType(expert_out.dtype) &&
               (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kMoeCombine: float expert_out, f32/bf16 out");
  VT_CHECK(weights.dtype == DType::kF32,
           "tenstorrent kMoeCombine: weights must be f32");
  VT_CHECK(shared == nullptr || (shared->rank == 2 && shared->shape[0] == t &&
                                 shared->shape[1] == h &&
                                 IsFloatDType(shared->dtype)),
           "tenstorrent kMoeCombine: shared must be float [T,H]");
  VT_CHECK(expert_out.IsContiguous() && weights.IsContiguous() &&
               out.IsContiguous() &&
               (shared == nullptr || shared->IsContiguous()),
           "tenstorrent kMoeCombine: contiguous required");
  EnsureHost(expert_out);
  EnsureHost(weights);
  if (shared != nullptr) EnsureHost(*shared);
  for (int64_t row = 0; row < t; ++row) {
    for (int64_t col = 0; col < h; ++col) {
      float acc = 0.0f;
      for (int64_t j = 0; j < k; ++j)
        acc += weights.Ptr<float>()[row * k + j] *
               LoadElemF32(expert_out, (row * k + j) * h + col);
      if (routed_scale != 1.0f) acc *= routed_scale;
      if (shared != nullptr) acc += LoadElemF32(*shared, row * h + col);
      StoreElemF32(out, row * h + col, acc);
    }
  }
  CommitHost(out);
}

// kCastBf16 / kCastF32: elementwise dtype convert via Load/Store (cpu_ops
// CastBf16Kernel / CastF32Kernel). Qwen3 uses these for K/V cache dtype and
// the logits / rope-cache paths. Host-staged; bit-exact for supported pairs.
// The device-pure staging below rides helpers defined later in this TU.

void CastBf16Kernel(Queue&, Tensor& out, const Tensor& in) {
  TT_OP_TRACE("CastBf16");
  VT_CHECK(out.dtype == DType::kBF16, "tenstorrent kCastBf16: out must be bf16");
  VT_CHECK(IsFloatDType(in.dtype), "tenstorrent kCastBf16: in must be float");
  VT_CHECK(out.Numel() == in.Numel(), "tenstorrent kCastBf16: numel mismatch");
  VT_CHECK(out.IsContiguous() && in.IsContiguous(),
           "tenstorrent kCastBf16: contiguous required");
  // Captured arm: the producer (fused preamble / GEMM) left `in`
  // device-authoritative, so the cast must run on the device shadow — a host
  // EnsureHost here would enqueue exactly the readback the trace forbids.
  // The device typecast is the same single RNE round the host StoreElemF32
  // makes (the SigmoidGateBf16 doctrine), so both arms stay byte-identical.
  const uint32_t n = static_cast<uint32_t>(in.Numel());
  ttnn::Tensor dev_in;
  if (ServeDeviceShadowRaw(in, 1, n, dev_in)) {
    ttnn::Tensor dev = NormalizeDevF32Tile(std::move(dev_in), 1, n);
    // Commit the SERVED geometry (#2282): a rank-2 shadow keeps its native
    // logical shape, and the record must name the geometry actually stored.
    const auto dls = dev.logical_shape();
    CommitDeviceLogical2D(out, ttnn::typecast(dev, ttnn::DataType::BFLOAT16),
                          dls[dls.rank() - 2], dls[dls.rank() - 1]);
    return;
  }
  {
    // The host fallback below is legal mid-capture ONLY while the bytes are
    // already host-current (EnsureHost would no-op). An untracked tensor is
    // host-only by construction. Anything else would need exactly the
    // readback a trace capture forbids, so refuse it loudly instead.
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* cs = FindSlot(in.data);
    VT_CHECK(!tt_capture_active() || cs == nullptr || cs->host_current,
             "tenstorrent kCastBf16: input arrived without a servable device "
             "shadow during trace capture and is not host-current — the "
             "readback the host path would need is what capture forbids");
  }
  EnsureHost(in);
  const int64_t ne = out.Numel();
  for (int64_t i = 0; i < ne; ++i) StoreElemF32(out, i, LoadElemF32(in, i));
  CommitHost(out);
}

void CastF32Kernel(Queue&, Tensor& out, const Tensor& in) {
  TT_OP_TRACE("CastF32");
  VT_CHECK(out.dtype == DType::kF32, "tenstorrent kCastF32: out must be f32");
  VT_CHECK(IsFloatDType(in.dtype), "tenstorrent kCastF32: in must be float");
  VT_CHECK(out.Numel() == in.Numel(), "tenstorrent kCastF32: numel mismatch");
  VT_CHECK(out.IsContiguous() && in.IsContiguous(),
           "tenstorrent kCastF32: contiguous required");
  // Captured arm, identical to kCastBf16 above: the producer (the lm_head
  // GEMM) left `in` device-authoritative, so the cast must run on the device
  // shadow — a host EnsureHost here would enqueue exactly the readback the
  // trace forbids. NormalizeDevF32Tile yields f32 TILE, which is the target
  // dtype, so no typecast remains; the ROW_MAJOR round-trip is a pure copy.
  const uint32_t nf = static_cast<uint32_t>(in.Numel());
  ttnn::Tensor dev_in;
  if (ServeDeviceShadowRaw(in, 1, nf, dev_in)) {
    ttnn::Tensor dev = NormalizeDevF32Tile(std::move(dev_in), 1, nf);
    // SERVED geometry, as in kCastBf16 above.
    const auto dls = dev.logical_shape();
    CommitDeviceLogical2D(out, std::move(dev), dls[dls.rank() - 2],
                          dls[dls.rank() - 1]);
    return;
  }
  {
    // Same host-current discipline as kCastBf16 above.
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* cs = FindSlot(in.data);
    VT_CHECK(!tt_capture_active() || cs == nullptr || cs->host_current,
             "tenstorrent kCastF32: input arrived without a servable device "
             "shadow during trace capture and is not host-current — the "
             "readback the host path would need is what capture forbids");
  }
  EnsureHost(in);
  const int64_t n = out.Numel();
  for (int64_t i = 0; i < n; ++i) StoreElemF32(out, i, LoadElemF32(in, i));
  CommitHost(out);
}

// kSigmoidGateBf16: out[i] = F32ToBF16(attn[i] * sigmoid(gate[i])) — the
// full-attention o_proj gate (cpu_ops.cpp SigmoidGateBf16Kernel; wrapper
// ops.cpp:4136-4153). The gate must NOT be rounded before the sigmoid
// (ops.cpp:4140: "sigmoid input must not be rounded"), so both operands ride
// FLOAT32 tile shadows and the product runs in f32; the single RNE round to
// bf16 happens in ttnn::typecast (the device fp32->fp16b cast: +0x7FFF+lsb
// then mask, ckernel_sfpu_typecast.h:246-262 — bit-identical to F32ToBF16;
// ttnn::to_dtype is HOST-ONLY at this pin, tensor_ops.cpp:533). The
// only TT-vs-CPU delta is the SFPU f32 sigmoid (accurate exp +
// reciprocal_iter<2> vs std::exp) — a few f32 ULP that can flip at most one
// bf16 rounding; the doctest envelope is one bf16 ULP.
// (UploadTensor / DeviceRows / ServePostConvAB / CachedTile / ServeActF32
// forward declarations removed by the stage-3 split: their definitions
// gained external linkage and tenstorrent_internal.h declarations, and a
// declaration left inside this anonymous namespace would name a distinct,
// never-defined internal entity that shadows them.)
// kDFlashGroupedConv: the DFlash2 draft's GROUPED DYNAMIC CONV on Tenstorrent
// (QWEN38-DFLASH2-STAGE-C W2). The op was CUDA/CPU-only until this row — the
// drafter forward could not run on the P150 at all ("no kernel for op
// DFlashGroupedConv ... on device tenstorrent"), which is exactly the missing
// piece W2 owns. The math is the CPU kernel's (cpu_ops.cpp
// DFlashGroupedConvKernel) and the upstream `_grouped_conv` it ports:
//
//   out[i,c] = sum_{t<=pos(i)} round(k(i,side,t,g) * x[i-t,c]),
//   k = round(base[side,t,c] + coefficients[i,side,t,g]),
//   pos(i) = i mod block_size (the power-of-two `&` arm included),
//   g = c / group_size  (the group expansion: one coefficient per group of
//       `group_size` columns),
// with a round to the shared model dtype after each step.
//
// The TT composition keeps that rounding STRUCTURE by staying in the SHARED
// dtype throughout: ttnn::add / ttnn::multiply on bf16 (or f32) tensors round
// each elementwise step to the tensors' dtype, which IS the CPU kernel's
// `round()` up to TIES: the pinned substrate's f32->bf16 conversion does not
// round half to even (measured on the P150, the W2 parity case — the exact tie
// 170.5 ulp rounds up, another exact tie 207.5 ulp rounds down), so k =
// bf16(b + d) can land one k-ulp away from the CPU kernel wherever b + d is an
// exact tie, and a k≈0 cancellation can flip a tap term. The op's gate is
// therefore the operand-magnitude envelope in
// tests/vllm/models/test_qwen38_dflash2_drafter_tt.cpp, not bit equality.
// The group expansion runs as a one-hot matmul, whose one-product
// rows are exact in either dtype; the t>0 shifted taps ride a concat zero row,
// and the t<=pos gate is a per-row 0/1 mask multiply whose zero adds are exact.
// No native TT-NN kernel is written: the op is a composition of the same
// primitives every other TT op here uses (slice/matmul/add/multiply/concat).
void DFlashGroupedConvKernel(Queue&, Tensor& out, const Tensor& x,
                             const Tensor& coefficients, const Tensor& base,
                             const DFlashGroupedConvArgs& args) {
  TT_OP_TRACE("DFlashGroupedConv");
  const bool trace = std::getenv("VT_DFLASH_CONV_TRACE") != nullptr;
  VT_CHECK(x.rank == 2 && out.rank == 2,
           "tenstorrent kDFlashGroupedConv: x/out must be rank-2 [T,H]");
  VT_CHECK(x.IsContiguous() && out.IsContiguous(),
           "tenstorrent kDFlashGroupedConv: contiguous required");
  VT_CHECK(IsFloatDType(x.dtype) && out.dtype == x.dtype,
           "tenstorrent kDFlashGroupedConv: the shared float dtype is required");
  const int64_t T = x.shape[0];
  const int64_t h = args.num_groups * args.group_size;
  const int64_t taps = args.taps;
  const int64_t sides = coefficients.shape[1];
  const int64_t side = args.side;
  VT_CHECK(x.shape[1] == h && out.shape[0] == T && out.shape[1] == h,
           "tenstorrent kDFlashGroupedConv: shape mismatch");
  VT_CHECK(T >= 1 && taps >= 1 && side >= 0 && side < sides,
           "tenstorrent kDFlashGroupedConv: degenerate geometry");

  MeshDevice& device = SharedMeshDevice();
  // Rank-2 VIEWS over the same device-resident slots: EnsureDevice2D keys on
  // the host data pointer, and these views preserve the base pointer and the
  // numel, so the tracked serve paths resolve unchanged.
  Tensor c2 = coefficients.View({T, sides * taps * args.num_groups});
  Tensor b2 = base.View({sides * taps, h});
  ttnn::Tensor dev_c = EnsureDevice2D(c2, device);
  if (trace) std::fprintf(stderr, "[CONV] c ok\n");
  ttnn::Tensor dev_b = EnsureDevice2D(b2, device);
  if (trace) std::fprintf(stderr, "[CONV] b ok\n");
  ttnn::Tensor dev_x = EnsureDevice2D(x, device);
  const ttnn::DataType dt = (x.dtype == DType::kF32) ? ttnn::DataType::FLOAT32
                                                     : ttnn::DataType::BFLOAT16;
  const uint32_t tu = static_cast<uint32_t>(T);
  const uint32_t hu = static_cast<uint32_t>(h);
  const uint32_t gu = static_cast<uint32_t>(args.num_groups);

  // The group-expansion matrix [groups, H]: row g carries 1.0 on columns
  // [g*group_size, (g+1)*group_size) — the bundle's `_expansion` — so the
  // matmul below replicates each group coefficient across its columns.
  std::vector<float> expansion_host(static_cast<size_t>(args.num_groups) * h, 0.0f);
  for (int64_t g = 0; g < args.num_groups; ++g)
    for (int64_t j = 0; j < args.group_size; ++j)
      expansion_host[static_cast<size_t>(g * h + g * args.group_size + j)] = 1.0f;
  const ttnn::Tensor expansion = ttnn::Tensor::from_vector<float>(
      expansion_host,
      SpecOf(tt::tt_metal::Shape({gu, hu}), ttnn::DataType::FLOAT32,
             ttnn::Layout::TILE),
      &device);
  const ttnn::Tensor expansion_dt = (dt == ttnn::DataType::FLOAT32)
                                        ? expansion
                                        : ttnn::typecast(expansion, dt);
  if (trace) std::fprintf(stderr, "[CONV] E ok\n");

  // The t>0 tap input: x shifted one row down, with a zero row at index 0
  // (the row's mask multiplies it out when pos < t anyway).
  ttnn::Tensor shifted;
  if (taps > 1 && T > 1) {
    if (trace) std::fprintf(stderr, "[CONV] shift begin\n");
    // ROW_MAJOR for the slice+concat: the TILE concat of a tile-padded 1-row
    // fragment with a (T-1)-row fragment crashed at this pin. The tensor goes
    // back to TILE before the multiply below.
    const ttnn::Tensor x_rm = ttnn::to_layout(dev_x, ttnn::Layout::ROW_MAJOR);
    const ttnn::Tensor zero_row =
        ttnn::zeros(tt::tt_metal::Shape({1u, hu}), dt,
                    ttnn::Layout::ROW_MAJOR, std::ref(device));
    if (trace) std::fprintf(stderr, "[CONV] zero ok\n");
    const ttnn::Tensor x_head =
        ttnn::slice(x_rm, ttsl::SmallVector<uint32_t>{0u, 0u},
                    ttsl::SmallVector<uint32_t>{tu - 1u, hu},
                    ttsl::SmallVector<uint32_t>{1u, 1u});
    if (trace) std::fprintf(stderr, "[CONV] x_head ok\n");
    shifted = ttnn::to_layout(
        ttnn::concat(std::vector<ttnn::Tensor>{zero_row, x_head}, 0),
        ttnn::Layout::TILE);
    if (trace) std::fprintf(stderr, "[CONV] shifted ok\n");
  }

  ttnn::Tensor acc;
  for (int64_t t = 0; t < taps; ++t) {
    // d[T, groups] = coefficients[:, side, t, :]; expand to [T, H].
    const uint32_t coff =
        static_cast<uint32_t>((side * taps + t) * args.num_groups);
    ttnn::Tensor d =
        ttnn::slice(dev_c, ttsl::SmallVector<uint32_t>{0u, coff},
                    ttsl::SmallVector<uint32_t>{tu, coff + gu},
                    ttsl::SmallVector<uint32_t>{1u, 1u});
    if (trace) std::fprintf(stderr, "[CONV] d sliced t=%lld\n", (long long)t);
    ttnn::Tensor k = ttnn::operations::matmul::matmul(d, expansion_dt);
    if (trace) std::fprintf(stderr, "[CONV] matmul ok t=%lld\n", (long long)t);
    // + the base row: [1,H] broadcast add; the dtype round here IS the CPU
    // kernel's round(b + d).
    const uint32_t brow = static_cast<uint32_t>(side * taps + t);
    const ttnn::Tensor base_row =
        ttnn::slice(dev_b, ttsl::SmallVector<uint32_t>{brow, 0u},
                    ttsl::SmallVector<uint32_t>{brow + 1u, hu},
                    ttsl::SmallVector<uint32_t>{1u, 1u});
    k = ttnn::add(k, base_row);
    if (trace) std::fprintf(stderr, "[CONV] add ok t=%lld\n", (long long)t);
    // term = round(k * x_t)
    ttnn::Tensor term = ttnn::multiply(k, (t == 0) ? dev_x : shifted);
    if (trace) std::fprintf(stderr, "[CONV] mul ok t=%lld\n", (long long)t);
    if (t > 0) {
      // The t <= pos(i) gate: pos(i) = i mod block_size (the CPU kernel's
      // power-of-two `&` arm included). A 0/1 per-row mask; the masked-out
      // term is exact 0, so the add below is the CPU kernel's acc unchanged.
      std::vector<float> mask_host(static_cast<size_t>(T), 0.0f);
      const int64_t block = args.block_size;
      const bool pot = (block & (block - 1)) == 0;
      for (int64_t i = 0; i < T; ++i) {
        const int64_t pos = pot ? (i & (block - 1)) : (i % block);
        mask_host[static_cast<size_t>(i)] = (pos >= t) ? 1.0f : 0.0f;
      }
      const ttnn::Tensor mask = ttnn::Tensor::from_vector<float>(
          mask_host,
          SpecOf(tt::tt_metal::Shape({tu, 1u}), ttnn::DataType::FLOAT32,
                 ttnn::Layout::TILE),
          &device);
      term = ttnn::multiply(term, (dt == ttnn::DataType::FLOAT32)
                                      ? mask
                                      : ttnn::typecast(mask, dt));
      if (trace) std::fprintf(stderr, "[CONV] mask ok t=%lld\n", (long long)t);
    }
    acc = (t == 0) ? std::move(term) : ttnn::add(acc, term);
  }
  CommitDevice2D(out, std::move(acc));
}

// kIndexSelect: row gather out[i] = in[idx[i]] on Tenstorrent
// (QWEN38-DFLASH2-STAGE-C W3). The direct-argmax draft arm's accepted-prefix
// context append (AppendContextKVDeviceRows, qwen3_dflash.cpp:1558) gathers
// device-resident rows; the CPU/CUDA backends had the op and Tenstorrent did
// not — the same gap class W2 closed for the scatter twin (kIndexCopy below).
//
// The composition mirrors kIndexCopy: a ONE-HOT matmul with M[i, idx[i]] = 1
// (else 0) over [out_rows, in_rows], then out = M @ in — every output row is
// one one-hot product, so the result is the source row EXACTLY, but only in
// bf16 (tf32 truncation cannot touch bf16-valued operands). An f32 input would
// lose low mantissa bits, so the op refuses f32 by name rather than silently
// corrupting a gather. The index is read on the host (the DBuf-built index
// tensors keep a host master); the out side commits through its tracked slot
// so the base buffer the caller holds a view of becomes device-current.
void IndexSelectKernel(Queue&, Tensor& out, const Tensor& in, const Tensor& idx) {
  TT_OP_TRACE("IndexSelect");
  VT_CHECK(in.dtype == DType::kBF16,
           "tenstorrent kIndexSelect: only bf16 rows are supported (the one-hot "
           "matmul is exact there; an f32 in would lose mantissa bits to tf32)");
  const int64_t rows = idx.shape[0];
  if (rows == 0) return;
  const int64_t out_rows = out.shape[0];
  const int64_t in_rows = in.shape[0];
  int64_t inner = 1;
  for (int r = 1; r < out.rank; ++r) inner *= out.shape[r];
  int64_t inner_in = 1;
  for (int r = 1; r < in.rank; ++r) inner_in *= in.shape[r];
  VT_CHECK(inner == inner_in, "tenstorrent kIndexSelect: inner extent mismatch");

  EnsureHost(idx);
  const int32_t* ix = idx.Ptr<int32_t>();
  std::vector<float> onehot_host(static_cast<size_t>(rows) * in_rows, 0.0f);
  for (int64_t i = 0; i < rows; ++i) {
    VT_CHECK(ix[i] >= 0 && ix[i] < in_rows,
             "tenstorrent kIndexSelect: idx out of range");
    onehot_host[static_cast<size_t>(i) * in_rows + ix[i]] = 1.0f;
  }

  MeshDevice& device = SharedMeshDevice();
  Tensor out2 = out.View({out_rows, inner});
  Tensor in2 = in.View({in_rows, inner});
  ttnn::Tensor dev_in = EnsureDevice2D(in2, device);
  const ttnn::Tensor onehot = ttnn::Tensor::from_vector<float>(
      onehot_host,
      SpecOf(tt::tt_metal::Shape({static_cast<uint32_t>(rows),
                                   static_cast<uint32_t>(in_rows)}),
             ttnn::DataType::FLOAT32, ttnn::Layout::TILE),
      &device);
  const ttnn::Tensor onehot_bf = ttnn::typecast(onehot, ttnn::DataType::BFLOAT16);
  ttnn::Tensor dev_out = ttnn::operations::matmul::matmul(onehot_bf, dev_in);
  CommitDevice2D(out2, std::move(dev_out));
}
// kIndexCopy: row scatter out[idx[i]] = in[i] on Tenstorrent (QWEN38-DFLASH2-
// STAGE-C W2). The DFlash2 drafter's combined [context; block] K/V assembly
// (qwen3_dflash.cpp:988-994) scatters device-resident rows into a fresh combined
// buffer per layer per step, and the TT backend had no kernel for the op — the
// same gap that hid the drafter forward from the P150.
//
// The composition is a ONE-HOT matmul: M[out_rows, in_rows] with M[idx[i], i] =
// 1 (else 0), then out = M @ in. Every output row is one one-hot product, so
// the result is the source row EXACTLY — but only in bf16, where the matmul's
// tf32 truncation cannot touch bf16-valued operands; an f32 in would lose low
// mantissa bits to tf32, so the op REFUSES f32 by name rather than silently
// corrupting a copy. The index is read on the host (the DBuf-built index
// tensors keep a host master); the out side commits through its tracked slot
// so the base buffer the caller holds a view of becomes device-current.
void IndexCopyKernel(Queue&, Tensor& out, const Tensor& in, const Tensor& idx) {
  TT_OP_TRACE("IndexCopy");
  VT_CHECK(in.dtype == DType::kBF16,
           "tenstorrent kIndexCopy: only bf16 rows are supported (the one-hot "
           "matmul is exact there; an f32 in would lose mantissa bits to tf32)");
  const int64_t rows = idx.shape[0];
  if (rows == 0) return;
  const int64_t out_rows = out.shape[0];
  int64_t inner = 1;
  for (int r = 1; r < out.rank; ++r) inner *= out.shape[r];
  int64_t inner_in = 1;
  for (int r = 1; r < in.rank; ++r) inner_in *= in.shape[r];
  VT_CHECK(inner == inner_in, "tenstorrent kIndexCopy: inner extent mismatch");

  EnsureHost(idx);
  const int32_t* ix = idx.Ptr<int32_t>();
  std::vector<float> onehot_host(static_cast<size_t>(out_rows) * rows, 0.0f);
  for (int64_t i = 0; i < rows; ++i) {
    VT_CHECK(ix[i] >= 0 && ix[i] < out_rows,
             "tenstorrent kIndexCopy: idx out of range");
    onehot_host[static_cast<size_t>(ix[i]) * rows + i] = 1.0f;
  }

  MeshDevice& device = SharedMeshDevice();
  Tensor out2 = out.View({out_rows, inner});
  Tensor in2 = in.View({rows, inner});
  ttnn::Tensor dev_in = EnsureDevice2D(in2, device);
  const ttnn::Tensor onehot = ttnn::Tensor::from_vector<float>(
      onehot_host,
      SpecOf(tt::tt_metal::Shape({static_cast<uint32_t>(out_rows),
                                   static_cast<uint32_t>(rows)}),
             ttnn::DataType::FLOAT32, ttnn::Layout::TILE),
      &device);
  const ttnn::Tensor onehot_bf = ttnn::typecast(onehot, ttnn::DataType::BFLOAT16);
  ttnn::Tensor dev_out = ttnn::operations::matmul::matmul(onehot_bf, dev_in);
  CommitDevice2D(out2, std::move(dev_out));
}

void SigmoidGateBf16Kernel(Queue&, Tensor& out, const Tensor& attn,
                           const Tensor& gate) {
  TT_OP_TRACE("SigmoidGateBf16");
  VT_CHECK(out.dtype == DType::kBF16,
           "tenstorrent kSigmoidGateBf16: out must be bf16");
  VT_CHECK((attn.dtype == DType::kF32 || attn.dtype == DType::kBF16) &&
               gate.dtype == DType::kF32,
           "tenstorrent kSigmoidGateBf16: attn must be f32/bf16, gate f32");
  VT_CHECK(out.Numel() == attn.Numel() && out.Numel() == gate.Numel(),
           "tenstorrent kSigmoidGateBf16: out/attn/gate same element count");
  VT_CHECK(out.IsContiguous() && attn.IsContiguous() && gate.IsContiguous(),
           "tenstorrent kSigmoidGateBf16: contiguous required");
  const uint32_t n = static_cast<uint32_t>(out.Numel());
  MeshDevice& device = SharedMeshDevice();
  // UploadTensor FLOAT32 (not the bf16 EnsureDevice2D shadow): bf16 attn
  // upcasts exactly, and f32 attn keeps its full mantissa — a bf16 shadow
  // would pre-round the attn operand and widen the envelope (the f32 arm of
  // the doctest exists to catch exactly that).
  // Capture staging: in the captured arm attn arrives device-resident (the
  // PA sdpa commit) and the gate rides the same device-authoritative commit
  // path, so ServeActF32 serves those f32 TILE shadows and refuses under
  // capture when neither a shadow nor host bytes are readable — a ToHostF32
  // here would enqueue exactly the readback the trace forbids. Eager keeps
  // the host staging (ServeActF32's fallback is byte-identical to it).
  ttnn::Tensor dev_attn = ServeActF32(attn, 1, n, "kSigmoidGateBf16 attn", device);
  ttnn::Tensor dev_gate = ServeActF32(gate, 1, n, "kSigmoidGateBf16 gate", device);
  ttnn::Tensor sig = ttnn::sigmoid(dev_gate);
  ttnn::Tensor prod = ttnn::multiply(dev_attn, sig);
  ttnn::Tensor dev_y = ttnn::typecast(prod, ttnn::DataType::BFLOAT16);
  CommitDeviceLogical2D(out, std::move(dev_y), 1, n);
}

// Content-checked serve of the fused preamble's cos|sin table. The host bytes
// of `cos_sin` are fresh (the in-region RopeCosSinCacheKernel refill ran
// before this op), so equality against the warmed table proves the persistent
// device tensor holds THIS step's content. Returns false on miss.
static bool LookupAttnCSTable(const Tensor& cos_sin, uint32_t t, uint32_t rot,
                              ttnn::Tensor& out) {
  EnsureHost(cos_sin);
  const int64_t n = static_cast<int64_t>(t) * rot;
  std::vector<float> host(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i)
    host[static_cast<size_t>(i)] = LoadElemF32(cos_sin, i);
  std::lock_guard<std::mutex> g(AttnCSMutex());
  auto it = AttnCSCache().find(AttnCSKey(t, rot));
  if (tt_capture_active() && std::getenv("VT_TT_TRACE_DEBUG") != nullptr)
    std::fprintf(stderr,
                 "[TT-TRACE] attn-cs lookup key=%ux%u found=%d eq=%d "
                 "want_first=%f have_first=%f\n",
                 t, rot, it != AttnCSCache().end() ? 1 : 0,
                 it != AttnCSCache().end() && it->second.cs_host == host ? 1 : 0,
                 host.empty() ? -1.0f : host.front(),
                 (it == AttnCSCache().end() || it->second.cs_host.empty())
                     ? -1.0f
                     : it->second.cs_host.front());
  if (it == AttnCSCache().end() || it->second.cs_host != host) return false;
  out = it->second.cs;
  return true;
}

// kAttnQkNormRopeGate: fused full-attention preamble = split q|gate +
// per-head gemma qk-RMSNorm + partial NeoX RoPE-from-cos_sin + exact gate
// passthrough, in ONE launch (cpu_ops.cpp AttnQkNormRopeGateKernel:1216-1270;
// wrapper ops.cpp:1638-1689; production call qwen3_5.cpp:5206-5224, gemma=true,
// rot < Dh). qgate/kf arrive as merged-QKV strided views (rows
// inner-contiguous); the split into per-head [T*H, Dh] rows happens in the
// HOST gather, and each leg is uploaded already in its final logical shape
// (no device slice/reshape: measured on the P150, first green attempt, a
// column slice + ttnn::reshape chain returned wrong data for the qgate legs
// while the full-width kf leg stayed correct — only a fresh contiguous
// upload is a safe reshape input at this pin). Norm+rope ride FLOAT32 tiles
// end to end (the SigmoidGateBf16 doctrine): rsqrt, the weight mix and the
// cos/sin rotation never round before the single output typecast, so an f32
// out sits within reduction-order ULPs of the scalar-f32 oracle and a bf16
// out is its exact RNE round. The gate leg is a plain device copy — no
// arithmetic touches it, so the f32 passthrough is bit-exact (the sigmoid
// input must not be rounded, ops.cpp:1660-1662/4140). The gemma weight w+1
// is computed host-side in f32, the same add GemmaNormElem does
// (cpu_ops.cpp:1204-1208).
void AttnQkNormRopeGateKernel(Queue&, Tensor& q_out, Tensor& k_out,
                              Tensor& gate_out, const Tensor& qgate,
                              const Tensor& kf, const Tensor& q_norm,
                              const Tensor& k_norm, const Tensor& cos_sin,
                              const RmsNormArgs& na, const RopeArgs& ra) {
  TT_OP_TRACE("AttnQkNormRopeGate");
  VT_CHECK((q_out.dtype == DType::kF32 || q_out.dtype == DType::kBF16) &&
               k_out.dtype == q_out.dtype &&
               (gate_out.dtype == q_out.dtype ||
                (q_out.dtype == DType::kBF16 && gate_out.dtype == DType::kF32)),
           "tenstorrent kAttnQkNormRopeGate: q/k/gate out f32 or bf16 "
           "(gate f32 allowed with bf16 q/k)");
  VT_CHECK(IsFloatDType(qgate.dtype) && kf.dtype == qgate.dtype,
           "tenstorrent kAttnQkNormRopeGate: qgate/kf float, same dtype");
  VT_CHECK(q_out.IsContiguous() && k_out.IsContiguous() &&
               gate_out.IsContiguous() && qgate.stride[1] == 1 &&
               qgate.stride[0] >= qgate.shape[1] && kf.stride[1] == 1 &&
               kf.stride[0] >= kf.shape[1] && q_norm.IsContiguous() &&
               k_norm.IsContiguous() && cos_sin.IsContiguous(),
           "tenstorrent kAttnQkNormRopeGate: contiguous required "
           "(qgate/kf row views excepted)");
  const int64_t t = q_out.shape[0], hq = q_out.shape[1], dh = q_out.shape[2];
  const int64_t hkv = k_out.shape[1];
  const int64_t rot = ra.rotary_dim, half = rot / 2;
  const int64_t qrow = qgate.shape[1], krow = kf.shape[1];
  VT_CHECK(qrow == hq * 2 * dh && krow == hkv * dh,
           "tenstorrent kAttnQkNormRopeGate: qgate [T, Hq*2*Dh], kf [T, Hkv*Dh]");

  MeshDevice& device = SharedMeshDevice();
  // Host-gather the strided merged-QKV rows straight into per-head [T*H, Dh]
  // legs (the q|gate split is the host half of this fused op). The FLOAT32
  // upload also upcasts a bf16 input exactly (LoadElemF32), so every later
  // leg is dtype-uniform.
  // ---- device-pure staging ------------------------------------------------
  // qgate is the merged q|gate view: one [q(dh)|gate(dh)] block per head.
  // Serving the legs is pure data movement on the committed shadow — a
  // ROW_MAJOR materialize (the safe reshape input at this pin), the
  // [t*hq, 2*dh] head-row metadata view, then the two TILE column slices
  // (the dev_conv slice precedent). kf normalizes straight to its rows.
  // Every fallback below stays in the eager arm: an EnsureHost on a
  // committed activation is exactly the readback the trace refuses, and
  // the gathered re-uploads are capture-time writes.
  ttnn::Tensor dev_q, dev_gate, dev_k;
  {
    const uint32_t tw = static_cast<uint32_t>(t);
    const uint32_t qw = static_cast<uint32_t>(qgate.shape[1]);
    const uint32_t kw = static_cast<uint32_t>(kf.shape[1]);
    ttnn::Tensor qg_shadow, kf_shadow;
    const bool qg_ok = ServeDeviceShadowRaw(qgate, tw, qw, qg_shadow) ||
                       ServeDeviceWindow(qgate, tw, qw, qg_shadow);
    const bool kf_ok = ServeDeviceShadowRaw(kf, tw, kw, kf_shadow) ||
                       ServeDeviceWindow(kf, tw, kw, kf_shadow);
    if (qg_ok && kf_ok) {
      auto rm_f32 = [](ttnn::Tensor x, uint32_t r, uint32_t c) {
        x = ttnn::to_layout(x, ttnn::Layout::ROW_MAJOR);
        const auto ls = x.logical_shape();
        if (ls.rank() != 2 || ls[0] != r || ls[1] != c)
          x = ttnn::reshape(x, ttnn::Shape({r, c}));
        if (x.dtype() != ttnn::DataType::FLOAT32)
          x = ttnn::typecast(x, ttnn::DataType::FLOAT32);
        return x;
      };
      const uint32_t rows_q = static_cast<uint32_t>(t * hq);
      ttnn::Tensor qg = rm_f32(std::move(qg_shadow), tw, qw);
      qg = ttnn::reshape(qg, ttnn::Shape({rows_q, static_cast<uint32_t>(2 * dh)}));
      qg = ttnn::to_layout(qg, ttnn::Layout::TILE);
      dev_q = ttnn::slice(qg, ttsl::SmallVector<uint32_t>{0, 0},
                          ttsl::SmallVector<uint32_t>{rows_q,
                                                      static_cast<uint32_t>(dh)},
                          ttsl::SmallVector<uint32_t>{1, 1});
      dev_gate = ttnn::slice(qg, ttsl::SmallVector<uint32_t>{0,
                                                             static_cast<uint32_t>(dh)},
                             ttsl::SmallVector<uint32_t>{rows_q,
                                                         static_cast<uint32_t>(2 * dh)},
                             ttsl::SmallVector<uint32_t>{1, 1});
      dev_k = NormalizeDevF32Tile(std::move(kf_shadow),
                                  static_cast<uint32_t>(t * hkv),
                                  static_cast<uint32_t>(dh));
      // NormalizeDevF32Tile preserves the shadow's native [t, hkv*dh] geometry
      // (PR #3206 L1 fix). Reshape to the intended [t*hkv, dh] — safe on TILE
      // (view_device guard at tensor_ops.cpp:398: layout != ROW_MAJOR
      // short-circuits before the page_size rebuild that corrupts ROW_MAJOR).
      {
        const auto k_target = ttnn::Shape({static_cast<uint32_t>(t * hkv),
                                            static_cast<uint32_t>(dh)});
        if (dev_k.logical_shape() != k_target)
          dev_k = CaptureSafeReshape(dev_k, k_target);
      }
    } else {
      VT_CHECK(!tt_capture_active(),
               "tenstorrent kAttnQkNormRopeGate: qgate/kf arrived without a "
               "servable device shadow during trace capture — the producer "
               "must commit device-side before the captured region");
      EnsureHost(qgate);
      EnsureHost(kf);
      std::vector<float> qh(static_cast<size_t>(t * hq * dh)),
          gh(qh.size()), kh(static_cast<size_t>(t * hkv * dh));
      for (int64_t i = 0; i < t; ++i) {
        for (int64_t h = 0; h < hq; ++h) {
          const int64_t base = i * qgate.stride[0] + h * 2 * dh;
          const size_t dst = static_cast<size_t>((i * hq + h) * dh);
          for (int64_t j = 0; j < dh; ++j) {
            qh[dst + j] = LoadElemF32(qgate, base + j);
            gh[dst + j] = LoadElemF32(qgate, base + dh + j);
          }
        }
        for (int64_t h = 0; h < hkv; ++h) {
          const int64_t base = i * kf.stride[0] + h * dh;
          const size_t dst = static_cast<size_t>((i * hkv + h) * dh);
          for (int64_t j = 0; j < dh; ++j)
            kh[dst + j] = LoadElemF32(kf, base + j);
        }
      }
      dev_q = UploadTensor(std::move(qh),
                           ttnn::Shape({static_cast<uint32_t>(t * hq),
                                        static_cast<uint32_t>(dh)}),
                           ttnn::DataType::FLOAT32, ttnn::Layout::TILE, device);
      dev_gate = UploadTensor(std::move(gh),
                              ttnn::Shape({static_cast<uint32_t>(t * hq),
                                           static_cast<uint32_t>(dh)}),
                              ttnn::DataType::FLOAT32, ttnn::Layout::TILE, device);
      dev_k = UploadTensor(std::move(kh),
                           ttnn::Shape({static_cast<uint32_t>(t * hkv),
                                        static_cast<uint32_t>(dh)}),
                           ttnn::DataType::FLOAT32, ttnn::Layout::TILE, device);
    }
  }
  // Gemma effective weight (host f32 add, oracle-identical): immutable
  // model constants, so the tiles ride the content-checked cache (the warm
  // step builds them; an in-region rebuild is refused by name).
  EnsureHost(q_norm);
  EnsureHost(k_norm);
  auto weff = [&](const Tensor& w) {
    std::vector<float> v(static_cast<size_t>(dh));
    for (int64_t j = 0; j < dh; ++j) {
      const float wj = LoadElemF32(w, j);
      v[static_cast<size_t>(j)] = na.gemma ? wj + 1.0f : wj;
    }
    return v;
  };
  const uint32_t du = static_cast<uint32_t>(dh);
  ttnn::Tensor dev_wq = CachedTile(q_norm.data, du, na.gemma ? 1 : 0, 0,
                                   [&] { return weff(q_norm); },
                                   ttnn::Shape({1, du}), device);
  ttnn::Tensor dev_wk = CachedTile(k_norm.data, du, na.gemma ? 1 : 0, 0,
                                   [&] { return weff(k_norm); },
                                   ttnn::Shape({1, du}), device);
  // cos_sin: the driver stages the step's table device-side in the captured
  // arm; the eager arm falls back to the host bytes. Both arms then share
  // the same device expansion: the [cos|sin] halves are TILE column slices,
  // and the per-(token,head) repeat is a dim-0 gather under the cached
  // full-width u32 index (the GdnDecode head-map precedent) — pure data
  // movement, bit-exact against the host expansion it replaces.
  ttnn::Tensor dev_cs;
  {
    ttnn::Tensor cs_shadow;
    if (ServeDeviceShadowRaw(cos_sin, static_cast<uint32_t>(t),
                             static_cast<uint32_t>(rot), cs_shadow) ||
        ServeDeviceWindow(cos_sin, static_cast<uint32_t>(t),
                          static_cast<uint32_t>(rot), cs_shadow)) {
      dev_cs = NormalizeDevF32Tile(std::move(cs_shadow),
                                   static_cast<uint32_t>(t),
                                   static_cast<uint32_t>(rot));
    } else {
      // Capture: serve the persistent per-step table the driver's
      // WarmAttnCosSin refreshes OUTSIDE capture (WarmRopeCosSin pattern).
      ttnn::Tensor cs_cached;
      if (LookupAttnCSTable(cos_sin, static_cast<uint32_t>(t),
                            static_cast<uint32_t>(rot), cs_cached)) {
        dev_cs = std::move(cs_cached);  // already f32 TILE [t, rot]
      } else {
        VT_CHECK(!tt_capture_active(),
                 "tenstorrent kAttnQkNormRopeGate: cos_sin arrived without a "
                 "servable device shadow during trace capture — the "
                 "decode-graph driver must call WarmAttnCosSin for the step's "
                 "positions BEFORE BeginCapture (the WarmRopeCosSin pattern)");
        EnsureHost(cos_sin);
        std::vector<float> cs(static_cast<size_t>(t) * rot);
        for (int64_t i = 0; i < t; ++i)
          for (int64_t j = 0; j < rot; ++j)
            cs[static_cast<size_t>(i) * rot + j] = LoadElemF32(cos_sin, i * rot + j);
        dev_cs = UploadTensor(std::move(cs),
                              ttnn::Shape({static_cast<uint32_t>(t),
                                           static_cast<uint32_t>(rot)}),
                              ttnn::DataType::FLOAT32, ttnn::Layout::TILE, device);
      }
    }
  }
  const uint32_t halfu = static_cast<uint32_t>(half);
  const uint32_t rotu = static_cast<uint32_t>(rot);
  const uint32_t tu = static_cast<uint32_t>(t);
  ttnn::Tensor dev_cosh = ttnn::slice(
      dev_cs, ttsl::SmallVector<uint32_t>{0, 0},
      ttsl::SmallVector<uint32_t>{tu, halfu}, ttsl::SmallVector<uint32_t>{1, 1});
  ttnn::Tensor dev_sinh = ttnn::slice(
      dev_cs, ttsl::SmallVector<uint32_t>{0, halfu},
      ttsl::SmallVector<uint32_t>{tu, rotu}, ttsl::SmallVector<uint32_t>{1, 1});
  // normed = x * rsqrt(mean(x^2)+eps) * (w+gemma); NeoX half-split rotation of
  // the leading rot cols; tail [rot, Dh) passes through NORMED (not rotated).
  auto norm_rope = [&](ttnn::Tensor x, const ttnn::Tensor& dev_w,
                       const ttnn::Tensor& dev_cos,
                       const ttnn::Tensor& dev_sin, int64_t nrows) {
    const uint32_t nr = static_cast<uint32_t>(nrows);
    // f32-exact row statistic. On the tt-metal stack this backend builds
    // against (tt_umd 0.9.12 era, /tmp/umdtrial-install), an f32 ttnn::sum
    // lands on the tf32 FPU tile-reduce: the pin's own headers document the
    // split (generic_reductions.hpp: mean's default
    // fast_and_approximate_mode=false is "the accurate SFPU path (full
    // fp32)", true is "the faster tf32 FPU path", and sum has no SFPU arm;
    // reduce_helpers_common.hpp:14 "Fast keeps fp32 on the FPU/GMPOOL path
    // (inputs truncated to tf32 — faster, lossy)"). The row scale therefore
    // carried a 2^-11 truncation, and THIS row is kept at f32 (the model's
    // dq3/dk3 are DType::kF32, qwen3_5.cpp:5877-5878), so the truncation was
    // the op's dominant error: the device case measured 3.5e-4..5.2e-4 abs
    // against the CPU f32 oracle, 35-52 percent of its 1e-3 floor.
    // ttnn::mean takes the accurate SFPU path, and the CPU oracle's chain is
    // rsqrt(mean(x^2)+eps) (cpu_ops.cpp:1707) — the same mean scale this arm
    // now uses, where the sum arm applied eps at the sum scale. Measured on
    // the P150: 3.5e-4 -> 4.8e-7 abs (the bf16-out arm becomes the
    // oracle's exact RNE round, which the op's own doctrine at :1077-1082
    // claims it should be).
    ttnn::Tensor sq = ttnn::multiply(x, x);
    ttnn::Tensor m = ttnn::mean(sq, ttsl::SmallVector<int>{1}, true);
    ttnn::Tensor denom = ttnn::add(m, na.eps);
    ttnn::Tensor inv = ttnn::rsqrt(denom);
    ttnn::Tensor normed = ttnn::multiply(ttnn::multiply(x, inv), dev_w);
    ttnn::Tensor x1 = ttnn::slice(normed, ttsl::SmallVector<uint32_t>{0, 0},
                                  ttsl::SmallVector<uint32_t>{nr, halfu},
                                  ttsl::SmallVector<uint32_t>{1, 1});
    ttnn::Tensor x2 = ttnn::slice(normed,
                                   ttsl::SmallVector<uint32_t>{0, halfu},
                                   ttsl::SmallVector<uint32_t>{nr, rotu},
                                   ttsl::SmallVector<uint32_t>{1, 1});
    ttnn::Tensor o1 = ttnn::subtract(ttnn::multiply(x1, dev_cos),
                                     ttnn::multiply(x2, dev_sin));
    ttnn::Tensor o2 = ttnn::add(ttnn::multiply(x1, dev_sin),
                                ttnn::multiply(x2, dev_cos));
    ttnn::Tensor out =
        ttnn::concat(std::vector<ttnn::Tensor>{o1, o2}, /*dim=*/1);
    if (rot < dh) {
      ttnn::Tensor tail =
          ttnn::slice(normed, ttsl::SmallVector<uint32_t>{0, rotu},
                      ttsl::SmallVector<uint32_t>{nr, du},
                      ttsl::SmallVector<uint32_t>{1, 1});
      out = ttnn::concat(std::vector<ttnn::Tensor>{out, tail}, /*dim=*/1);
    }
    return out;
  };
  // Gate leg FIRST (plain device copy of its own upload — no math, so the
  // passthrough stays bit-exact), then the q/k norm+rope legs.
  if (gate_out.dtype == DType::kBF16)
    dev_gate = ttnn::typecast(dev_gate, ttnn::DataType::BFLOAT16);
  CommitDeviceLogical2D(gate_out, std::move(dev_gate),
                        static_cast<uint32_t>(t * hq),
                        static_cast<uint32_t>(dh));
  ttnn::Tensor cos_q = ttnn::gather(dev_cosh, /*dim=*/0,
                                    CachedRepeatIdx(t, hq, half, device),
                                    /*sparse_grad=*/false, std::nullopt);
  ttnn::Tensor sin_q = ttnn::gather(dev_sinh, /*dim=*/0,
                                    CachedRepeatIdx(t, hq, half, device),
                                    /*sparse_grad=*/false, std::nullopt);
  ttnn::Tensor q_dev = norm_rope(std::move(dev_q), dev_wq, cos_q, sin_q,
                                 t * hq);
  if (q_out.dtype == DType::kBF16)
    q_dev = ttnn::typecast(q_dev, ttnn::DataType::BFLOAT16);
  CommitDeviceLogical2D(q_out, std::move(q_dev), static_cast<uint32_t>(t * hq),
                        static_cast<uint32_t>(dh));
  ttnn::Tensor cos_k = ttnn::gather(dev_cosh, /*dim=*/0,
                                    CachedRepeatIdx(t, hkv, half, device),
                                    /*sparse_grad=*/false, std::nullopt);
  ttnn::Tensor sin_k = ttnn::gather(dev_sinh, /*dim=*/0,
                                    CachedRepeatIdx(t, hkv, half, device),
                                    /*sparse_grad=*/false, std::nullopt);
  ttnn::Tensor k_dev =
      norm_rope(std::move(dev_k), dev_wk, cos_k, sin_k, t * hkv);
  if (k_out.dtype == DType::kBF16)
    k_dev = ttnn::typecast(k_dev, ttnn::DataType::BFLOAT16);
  CommitDeviceLogical2D(k_out, std::move(k_dev),
                        static_cast<uint32_t>(t * hkv),
                        static_cast<uint32_t>(dh));
}



// Device NeoX apply: view [T,H,D] as [T*H,D], rotate leading `rot` cols via
// slice + mul/sub/add + concat. Reuses EnsureDevice2D so a prior RmsNorm on the
// [T*H,D] view leaves the shadow resident (no re-upload). BF16 tile path.
void RopeApplyDeviceNeox(Tensor& x3, const float* cos_t, const float* sin_t,
                         int64_t tokens, int64_t heads, int64_t d, int64_t rot,
                         MeshDevice& device) {
  VT_CHECK(x3.rank == 3 && x3.IsContiguous() && x3.shape[0] == tokens &&
               x3.shape[1] == heads && x3.shape[2] == d,
           "tenstorrent device rope: rank-3 contiguous [T,H,D]");
  VT_CHECK(rot > 0 && (rot % 2) == 0 && rot <= d, "tenstorrent device rope: rotary_dim");
  const int64_t half = rot / 2;
  const int64_t th = tokens * heads;
  Tensor x_mat = x3.View({th, d});
  ttnn::Tensor dev_x = EnsureDevice2D(x_mat, device);

  std::vector<float> cos_exp, sin_exp;
  ExpandCosSinPerHead(cos_t, sin_t, tokens, heads, half, cos_exp, sin_exp);
  const uint32_t thu = static_cast<uint32_t>(th);
  const uint32_t halfu = static_cast<uint32_t>(half);
  const uint32_t rotu = static_cast<uint32_t>(rot);
  const uint32_t du = static_cast<uint32_t>(d);
  // ITEM 5: persistent cos/sin — build outside capture, copy in-region.
  const std::string rk = RopeCSKey(thu, halfu);
  ttnn::Tensor dev_cos, dev_sin;
  bool cache_hit = false;
  {
    std::lock_guard<std::mutex> g(RopeCSMutex());
    auto it = RopeCSCache().find(rk);
    if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
      std::fprintf(stderr,
                   "[TT-TRACE] rope lookup key=%s found=%d content_eq=%d "
                   "(want first=%f n=%zu)\n",
                   rk.c_str(), it != RopeCSCache().end(),
                   it != RopeCSCache().end() && it->second.cos_host == cos_exp,
                   cos_exp.empty() ? -1.0f : cos_exp.front(), cos_exp.size());
    if (it != RopeCSCache().end() && it->second.cos_host == cos_exp) {
      dev_cos = it->second.cos;
      dev_sin = it->second.sin;
      cache_hit = true;
    }
  }
  if (!cache_hit) {
    VT_CHECK(!tt_capture_active(),
             "tenstorrent: rope cos/sin cache miss during capture — the "
             "table changed (positions moved); the decode-graph driver must "
             "call WarmRopeCosSin for the step's positions BEFORE BeginCapture "
             "(the SizeSlot::Refresh pattern)");
    dev_cos = UploadRows(cos_exp.data(), thu, halfu, device);
    dev_sin = UploadRows(sin_exp.data(), thu, halfu, device);
    std::lock_guard<std::mutex> g(RopeCSMutex());
    RopeCSEntry e;
    e.cos = dev_cos;
    e.sin = dev_sin;
    e.cos_host = cos_exp;
    RopeCSCache()[rk] = std::move(e);
  }
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
    std::fprintf(stderr, "[TT-TRACE] rope cos/sin cache %s during capture "
                 "(key th=%u half=%u first=%f)\n",
                 cache_hit ? "HIT" : "MISS", thu, halfu,
                 cos_exp.empty() ? -1.0f : cos_exp.front());

  // x1 = x[..., :half], x2h = x[..., half:rot]  (NeoX half-split)
  ttnn::Tensor x1 = ttnn::slice(dev_x, ttsl::SmallVector<uint32_t>{0, 0},
                                ttsl::SmallVector<uint32_t>{thu, halfu},
                                ttsl::SmallVector<uint32_t>{1, 1});
  ttnn::Tensor x2h = ttnn::slice(dev_x, ttsl::SmallVector<uint32_t>{0, halfu},
                                 ttsl::SmallVector<uint32_t>{thu, rotu},
                                 ttsl::SmallVector<uint32_t>{1, 1});
  ttnn::Tensor o1 = ttnn::subtract(ttnn::multiply(x1, dev_cos), ttnn::multiply(x2h, dev_sin));
  ttnn::Tensor o2 = ttnn::add(ttnn::multiply(x1, dev_sin), ttnn::multiply(x2h, dev_cos));
  ttnn::Tensor rotated = ttnn::concat(std::vector<ttnn::Tensor>{o1, o2}, /*dim=*/1);
  ttnn::Tensor out_dev;
  if (rot == d) {
    out_dev = std::move(rotated);
  } else {
    ttnn::Tensor tail = ttnn::slice(dev_x, ttsl::SmallVector<uint32_t>{0, rotu},
                                    ttsl::SmallVector<uint32_t>{thu, du},
                                    ttsl::SmallVector<uint32_t>{1, 1});
    out_dev = ttnn::concat(std::vector<ttnn::Tensor>{rotated, tail}, /*dim=*/1);
  }
  CommitDevice2D(x_mat, std::move(out_dev));
}

// Gather per-token cos|sin from a [P, rot] cache via rank-1 positions.
void GatherCosSinRows(const Tensor& cache, const Tensor& positions, int64_t tokens,
                      int rot, std::vector<float>& cos_t, std::vector<float>& sin_t) {
  EnsureHost(cache);
  EnsureHost(positions);
  const int64_t half = rot / 2;
  cos_t.resize(static_cast<size_t>(tokens * half));
  sin_t.resize(static_cast<size_t>(tokens * half));
  for (int64_t t = 0; t < tokens; ++t) {
    const int64_t position = positions.dtype == DType::kI32
                                 ? static_cast<int64_t>(positions.Ptr<int32_t>()[t])
                                 : positions.Ptr<int64_t>()[t];
    VT_CHECK(position >= 0 && position < cache.shape[0],
             "tenstorrent rope: position outside cache");
    const int64_t cache_off = position * rot;
    for (int64_t i = 0; i < half; ++i) {
      cos_t[static_cast<size_t>(t * half + i)] = LoadElemF32(cache, cache_off + i);
      sin_t[static_cast<size_t>(t * half + i)] =
          LoadElemF32(cache, cache_off + half + i);
    }
  }
}


// Host NeoX/GPT-J apply from a precomputed cos|sin table. Fast path for short
// decode: many tiny device launches (slice/mul/concat × q/k) lose to this.
void RopeApplyHost(Tensor& qs, Tensor* ks, const float* cos_t, const float* sin_t,
                   int64_t tokens, int64_t hq, int64_t hk, int64_t d, int rot,
                   bool is_neox) {
  EnsureHost(qs);
  if (ks != nullptr) EnsureHost(*ks);
  const int64_t half = rot / 2;
  auto apply_one = [&](Tensor& x, int64_t heads) {
    for (int64_t token = 0; token < tokens; ++token) {
      for (int64_t pair = 0; pair < half; ++pair) {
        const float c = cos_t[static_cast<size_t>(token * half + pair)];
        const float s = sin_t[static_cast<size_t>(token * half + pair)];
        const int64_t first = is_neox ? pair : pair * 2;
        const int64_t second = is_neox ? pair + half : pair * 2 + 1;
        for (int64_t head = 0; head < heads; ++head) {
          const int64_t off = (token * heads + head) * d;
          const float xv = LoadElemF32(x, off + first);
          const float yv = LoadElemF32(x, off + second);
          StoreElemF32(x, off + first, xv * c - yv * s);
          StoreElemF32(x, off + second, xv * s + yv * c);
        }
      }
    }
  };
  apply_one(qs, hq);
  if (ks != nullptr) apply_one(*ks, hk);
  CommitHost(qs);
  if (ks != nullptr) CommitHost(*ks);
}

// Prefer device apply only when T*H amortizes the slice/mul/concat launches.
// Short Qwen3 decode (T=1,H=16) is host-faster even when Q is already on device
// (measured regression when always-device-for-resident was forced).

inline bool PreferDeviceRope(int64_t tokens, int64_t heads) {
  // HOST-FREE-FORWARD R1: force device RoPE at T=1 for capture (see RmsNorm note).
  // HOST-FREE-FORWARD R1 forces the device apply at T=1 so the CAPTURED region
  // has no host rope. The eager (non-capture) path has no such constraint, and
  // the T=1 device apply is where the kolibri1 host-free corruption lived
  // (ISSUE-LOCAL-01M4JK8PT8NF9TQ7M06VS51JJH): the rope's shadow replacement
  // raced the async queue on this near-full device. Scope the force to the
  // case that justifies it — an active capture — and let the eager decode use
  // the host apply the >=64-row heuristic already prefers.
  if (tt_capture_active() && HostFreeDecodeEnabled() &&
      std::getenv("VT_TT_FORCE_HOST_ROPE") == nullptr)
    return true;
  return tokens * heads >= 64;
}

// kRopeNeox: Qwen3-dense RoPE. Device NeoX for large [T*H]; host for short decode.
void RopeNeoxKernel(Queue&, Tensor& qs, Tensor& ks, const Tensor& pos, const RopeArgs& args) {
  TT_OP_TRACE("RopeNeox");
  VT_CHECK(qs.rank == 3 && ks.rank == 3, "tenstorrent kRopeNeox: qs/ks rank-3");
  VT_CHECK(IsFloatDType(qs.dtype) && qs.dtype == ks.dtype,
           "tenstorrent kRopeNeox: qs/ks float same dtype");
  VT_CHECK(pos.rank == 1 && (pos.dtype == DType::kI32 || pos.dtype == DType::kI64),
           "tenstorrent kRopeNeox: positions rank-1 i32/i64");
  VT_CHECK(qs.IsContiguous() && ks.IsContiguous() && pos.IsContiguous(),
           "tenstorrent kRopeNeox: contiguous required");
  VT_CHECK(args.rotary_dim > 0 && (args.rotary_dim % 2) == 0 &&
               args.rotary_dim <= qs.shape[2],
           "tenstorrent kRopeNeox: rotary_dim must be even and <= head_dim");
  const int64_t t = qs.shape[0], hq = qs.shape[1], hk = ks.shape[1], d = qs.shape[2];
  VT_CHECK(ks.shape[0] == t && ks.shape[2] == d, "tenstorrent kRopeNeox: ks shape");
  VT_CHECK(pos.shape[0] == t, "tenstorrent kRopeNeox: positions length");

  std::vector<float> cos_t, sin_t;
  BuildCosSinFromPositions(pos, t, args.rotary_dim, static_cast<double>(args.base), args, cos_t,
                           sin_t);
  if (std::getenv("VT_TT_TRACE_DEBUG") != nullptr && tt_capture_active())
    std::fprintf(stderr, "[TT-TRACE] rope kernel pos0=%d t=%lld hq=%lld cos_first=%f\n",
                 (int)(pos.dtype == DType::kI32 ? pos.Ptr<int32_t>()[0]
                                                : static_cast<int32_t>(pos.Ptr<int64_t>()[0])),
                 (long long)t, (long long)hq,
                 cos_t.empty() ? -1.0f : cos_t.front());
  if (PreferDeviceRope(t, hq)) {
    MeshDevice& device = SharedMeshDevice();
    RopeApplyDeviceNeox(qs, cos_t.data(), sin_t.data(), t, hq, d, args.rotary_dim, device);
    RopeApplyDeviceNeox(ks, cos_t.data(), sin_t.data(), t, hk, d, args.rotary_dim, device);
  } else {
    RopeApplyHost(qs, &ks, cos_t.data(), sin_t.data(), t, hq, hk, d, args.rotary_dim,
                  /*is_neox=*/true);
  }
}

// kRopeCosSinCache: per-step cos|sin table [T, rot] (cpu_ops RopeCosSinCacheKernel).
// Stays host — table is small and built once per step; apply is device.
void RopeCosSinCacheKernel(Queue&, Tensor& cos_sin, const Tensor& positions,
                           const RopeArgs& args) {
  VT_CHECK(cos_sin.rank == 2 && cos_sin.dtype == DType::kF32 && cos_sin.IsContiguous(),
           "tenstorrent kRopeCosSinCache: cos_sin contiguous f32 [T,rot]");
  VT_CHECK(positions.rank == 1 &&
               (positions.dtype == DType::kI32 || positions.dtype == DType::kI64) &&
               positions.IsContiguous(),
           "tenstorrent kRopeCosSinCache: positions rank-1 i32/i64");
  VT_CHECK(args.rotary_dim > 0 && (args.rotary_dim % 2) == 0,
           "tenstorrent kRopeCosSinCache: rotary_dim even > 0");
  const int64_t t = cos_sin.shape[0];
  const int rot = args.rotary_dim;
  VT_CHECK(cos_sin.shape[1] == rot && positions.shape[0] == t,
           "tenstorrent kRopeCosSinCache: shape mismatch");
  EnsureHost(positions);
  const int64_t half = rot / 2;
  const double base = static_cast<double>(args.base);
  for (int64_t i = 0; i < t; ++i) {
    const int64_t p = positions.dtype == DType::kI32 ? positions.Ptr<int32_t>()[i]
                                                     : positions.Ptr<int64_t>()[i];
    for (int64_t pair = 0; pair < half; ++pair) {
      double freq =
          std::pow(base, -2.0 * static_cast<double>(pair) / static_cast<double>(rot));
      freq = Llama3ScaleFreq(freq, args);
      const double angle = static_cast<double>(p) * freq;
      StoreElemF32(cos_sin, i * rot + pair, static_cast<float>(std::cos(angle)));
      StoreElemF32(cos_sin, i * rot + half + pair, static_cast<float>(std::sin(angle)));
    }
  }
  CommitHost(cos_sin);
}

// kRopeFromCache: apply precomputed cos|sin (cpu_ops RopeFromCacheKernel).
// Rank-1 positions only (Qwen3-dense); mrope deferred. DEFAULT Qwen3 path
// (VT_QWEN3_ROPE_CACHE). Device NeoX when T*H is large; host for short decode
// and GPT-J interleave.
void RopeFromCacheKernel(Queue&, Tensor& qs, Tensor* ks, const Tensor& positions,
                         const Tensor& cache, const RopeArgs& args) {
  VT_CHECK(qs.rank == 3 && IsFloatDType(qs.dtype) && qs.IsContiguous(),
           "tenstorrent kRopeFromCache: qs rank-3 contiguous float");
  VT_CHECK(positions.rank == 1 &&
               (positions.dtype == DType::kI32 || positions.dtype == DType::kI64) &&
               positions.IsContiguous(),
           "tenstorrent kRopeFromCache: rank-1 positions only (no mrope yet)");
  VT_CHECK(cache.rank == 2 && IsFloatDType(cache.dtype) && cache.IsContiguous(),
           "tenstorrent kRopeFromCache: cache rank-2 contiguous float");
  VT_CHECK(args.rotary_dim > 0 && (args.rotary_dim % 2) == 0 &&
               args.rotary_dim <= qs.shape[2],
           "tenstorrent kRopeFromCache: rotary_dim");
  const int64_t tokens = qs.shape[0];
  const int64_t hq = qs.shape[1];
  const int64_t d = qs.shape[2];
  const int64_t hk = ks == nullptr ? 0 : ks->shape[1];
  if (ks != nullptr) {
    VT_CHECK(ks->rank == 3 && ks->dtype == qs.dtype && ks->IsContiguous(),
             "tenstorrent kRopeFromCache: ks must match qs");
    VT_CHECK(ks->shape[0] == tokens && ks->shape[2] == d,
             "tenstorrent kRopeFromCache: ks shape");
  }
  VT_CHECK(positions.shape[0] == tokens, "tenstorrent kRopeFromCache: positions length");

  std::vector<float> cos_t, sin_t;
  GatherCosSinRows(cache, positions, tokens, args.rotary_dim, cos_t, sin_t);

  if (args.is_neox_style && PreferDeviceRope(tokens, hq)) {
    MeshDevice& device = SharedMeshDevice();
    RopeApplyDeviceNeox(qs, cos_t.data(), sin_t.data(), tokens, hq, d, args.rotary_dim, device);
    if (ks != nullptr) {
      RopeApplyDeviceNeox(*ks, cos_t.data(), sin_t.data(), tokens, hk, d, args.rotary_dim,
                          device);
    }
    return;
  }
  RopeApplyHost(qs, ks, cos_t.data(), sin_t.data(), tokens, hq, hk, d, args.rotary_dim,
                args.is_neox_style);
}

// kQkvSplit: column split of merged [T, q+k+v] into q/k/v (cpu_ops QkvSplitKernel).
//
// Device path when qkv already has a resident shadow (post MatmulBT): slice the
// last dim on-device and CommitDevice2D each shard so qk-RmsNorm can reshape-
// reuse without download+reupload. Host path (bit-exact memcpy) when qkv is
// host-only — unit tests and weight-load style callers.
void QkvSplitKernel(Queue&, Tensor& q_out, Tensor& k_out, Tensor& v_out, const Tensor& qkv) {
  TT_OP_TRACE("QkvSplit");
  VT_CHECK(qkv.rank == 2 && IsFloatDType(qkv.dtype),
           "tenstorrent kQkvSplit: rank-2 float qkv required");
  VT_CHECK(q_out.dtype == qkv.dtype && k_out.dtype == qkv.dtype && v_out.dtype == qkv.dtype,
           "tenstorrent kQkvSplit: q/k/v out must match qkv dtype");
  VT_CHECK(q_out.IsContiguous() && k_out.IsContiguous() && v_out.IsContiguous() &&
               qkv.IsContiguous(),
           "tenstorrent kQkvSplit: contiguous required");
  const int64_t t = qkv.shape[0];
  const int64_t q_dim = q_out.Numel() / t;
  const int64_t k_dim = k_out.Numel() / t;
  const int64_t v_dim = v_out.Numel() / t;
  const int64_t total = q_dim + k_dim + v_dim;
  VT_CHECK(qkv.shape[1] == total, "tenstorrent kQkvSplit: inner dim mismatch");
  // Cross-backend flat-width contract (cpu_ops QkvSplitKernel, vulkan_ops,
  // metal_ops): the widths are Numel/t and the outs may be rank-2 [T, dim] or
  // the head-shaped rank-3 [T, H, Dh] the OPT caller passes. Contiguous and
  // first-dim==t is all the copy needs.
  VT_CHECK((q_out.rank == 2 || q_out.rank == 3) && (k_out.rank == 2 || k_out.rank == 3) &&
               (v_out.rank == 2 || v_out.rank == 3) && q_out.shape[0] == t &&
               k_out.shape[0] == t && v_out.shape[0] == t,
           "tenstorrent kQkvSplit: out shapes must be [T, *] or [T, H, Dh]");

  const uint32_t tu = static_cast<uint32_t>(t);
  const uint32_t total_u = static_cast<uint32_t>(total);
  const uint32_t qd = static_cast<uint32_t>(q_dim);
  const uint32_t kd = static_cast<uint32_t>(k_dim);
  const uint32_t vd = static_cast<uint32_t>(v_dim);

  if (DeviceShadowExact(qkv, tu, total_u)) {
    MeshDevice& device = SharedMeshDevice();
    ttnn::Tensor dev = EnsureDevice2D(qkv, device);
    ttnn::Tensor dq = ttnn::slice(dev, ttsl::SmallVector<uint32_t>{0, 0},
                                  ttsl::SmallVector<uint32_t>{tu, qd},
                                  ttsl::SmallVector<uint32_t>{1, 1});
    ttnn::Tensor dk = ttnn::slice(dev, ttsl::SmallVector<uint32_t>{0, qd},
                                  ttsl::SmallVector<uint32_t>{tu, qd + kd},
                                  ttsl::SmallVector<uint32_t>{1, 1});
    ttnn::Tensor dv = ttnn::slice(dev, ttsl::SmallVector<uint32_t>{0, qd + kd},
                                  ttsl::SmallVector<uint32_t>{tu, qd + kd + vd},
                                  ttsl::SmallVector<uint32_t>{1, 1});
    CommitDeviceLogical2D(q_out, std::move(dq), tu, static_cast<uint32_t>(q_dim));
    CommitDeviceLogical2D(k_out, std::move(dk), tu, static_cast<uint32_t>(k_dim));
    CommitDeviceLogical2D(v_out, std::move(dv), tu, static_cast<uint32_t>(v_dim));
    return;
  }

  EnsureHost(qkv);
  const size_t esz = SizeOf(qkv.dtype);
  const auto* src = static_cast<const uint8_t*>(qkv.data);
  auto* qdst = static_cast<uint8_t*>(q_out.data);
  auto* kdst = static_cast<uint8_t*>(k_out.data);
  auto* vdst = static_cast<uint8_t*>(v_out.data);
  for (int64_t i = 0; i < t; ++i) {
    const uint8_t* row = src + static_cast<size_t>(i * total) * esz;
    std::memcpy(qdst + static_cast<size_t>(i * q_dim) * esz, row,
                static_cast<size_t>(q_dim) * esz);
    std::memcpy(kdst + static_cast<size_t>(i * k_dim) * esz, row + static_cast<size_t>(q_dim) * esz,
                static_cast<size_t>(k_dim) * esz);
    std::memcpy(vdst + static_cast<size_t>(i * v_dim) * esz,
                row + static_cast<size_t>(q_dim + k_dim) * esz, static_cast<size_t>(v_dim) * esz);
  }
  CommitHost(q_out);
  CommitHost(k_out);
  CommitHost(v_out);
}

// kMulScalar: out = x * scalar (cpu_ops.cpp MulScalarKernel). The device arm
// multiplies a resident BF16 tile shadow by the scalar; the host arm is the CPU
// f32 multiply with an out-dtype store, bit-exact. In-place is legal (the same
// element is read and written), and the production PLE caller uses it that way
// on a row view (qwen4_exp_ple_block.cpp:587).
void MulScalarKernel(Queue&, Tensor& out, const Tensor& x, double scalar) {
  TT_OP_TRACE("MulScalar");
  VT_CHECK(out.rank == x.rank,
           "tenstorrent kMulScalar: out rank must match x");
  for (int i = 0; i < x.rank; ++i)
    VT_CHECK(out.shape[i] == x.shape[i],
             "tenstorrent kMulScalar: out shape must match x");
  VT_CHECK(IsFloatDType(x.dtype) &&
               (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kMulScalar: float in, f32/bf16 out");
  VT_CHECK(x.IsContiguous() && out.IsContiguous(),
           "tenstorrent kMulScalar: contiguous required");
  const float s = static_cast<float>(scalar);
  if (x.rank == 2) {
    const uint32_t rows = static_cast<uint32_t>(x.shape[0]);
    const uint32_t cols = static_cast<uint32_t>(x.shape[1]);
    if (DeviceShadowExact(x, rows, cols)) {
      MeshDevice& device = SharedMeshDevice();
      ttnn::Tensor dev_x = EnsureDevice2D(x, device);
      ttnn::Tensor dev_y = ttnn::multiply(dev_x, s);
      // The host readback writes the SHADOW's dtype (EnsureHostBytes), so an
      // f32 destination needs an f32 shadow. The staging is bf16, so this is a
      // widening, never a second rounding.
      if (out.dtype == DType::kF32)
        dev_y = ttnn::typecast(dev_y, ttnn::DataType::FLOAT32);
      // The mirror image for a bf16 destination: an input whose shadow is
      // already f32 (a committed f32 result) makes the product f32, and
      // committed as f32 it is read back at f32 width into the bf16
      // destination. The narrowing is the store the host arm's StoreElemF32
      // does, so the shadow carries the destination's dtype either way.
      else if (dev_y.dtype() == ttnn::DataType::FLOAT32)
        dev_y = ttnn::typecast(dev_y, ttnn::DataType::BFLOAT16);
      CommitDevice2D(out, std::move(dev_y));
      return;
    }
  }
  EnsureHost(x);
  const int64_t n = x.Numel();
  for (int64_t i = 0; i < n; ++i) StoreElemF32(out, i, LoadElemF32(x, i) * s);
  CommitHost(out);
}

// kAttnGateSplit: split a fused [T, Hq*2*Dh] q/gate projection into
// q [T,Hq,Dh] and gate [T,Hq,Dh] (cpu_ops.cpp AttnGateSplitKernel). The device
// arm reshapes a resident shadow to [T,Hq,2,Dh] and slices the two planes; the
// host arm is the CPU loop.
void AttnGateSplitKernel(Queue&, Tensor& q_out, Tensor& gate_out,
                         const Tensor& qgate) {
  TT_OP_TRACE("AttnGateSplit");
  VT_CHECK(q_out.rank == 3 && gate_out.rank == 3,
           "tenstorrent kAttnGateSplit: q_out/gate_out must be rank-3 [T,Hq,Dh]");
  VT_CHECK(qgate.rank == 2,
           "tenstorrent kAttnGateSplit: qgate must be rank-2 [T, Hq*2*Dh]");
  const int64_t t = q_out.shape[0], hq = q_out.shape[1], dh = q_out.shape[2];
  VT_CHECK(gate_out.shape[0] == t && gate_out.shape[1] == hq &&
               gate_out.shape[2] == dh,
           "tenstorrent kAttnGateSplit: gate_out must match q_out [T,Hq,Dh]");
  VT_CHECK(qgate.shape[0] == t && qgate.shape[1] == hq * 2 * dh,
           "tenstorrent kAttnGateSplit: qgate must be [T, Hq*2*Dh]");
  VT_CHECK(q_out.dtype == DType::kF32 || q_out.dtype == DType::kBF16,
           "tenstorrent kAttnGateSplit: q_out must be f32 or bf16");
  VT_CHECK(gate_out.dtype == DType::kF32,
           "tenstorrent kAttnGateSplit: gate_out must be f32");
  VT_CHECK(IsFloatDType(qgate.dtype),
           "tenstorrent kAttnGateSplit: qgate must be float");
  VT_CHECK(q_out.IsContiguous() && gate_out.IsContiguous() &&
               qgate.IsContiguous(),
           "tenstorrent kAttnGateSplit: contiguous required");

  const uint32_t tu = static_cast<uint32_t>(t);
  const uint32_t hu = static_cast<uint32_t>(hq);
  const uint32_t du = static_cast<uint32_t>(dh);
  if (DeviceShadowExact(qgate, tu, hu * 2u * du)) {
    MeshDevice& device = SharedMeshDevice();
    ttnn::Tensor dev = EnsureDevice2D(qgate, device);
    // Slice the head plane, not the last dim: [T,Hq,2,Dh] keeps Dh whole, so
    // the sub-tile last-dim slice this pin refuses never runs.
    ttnn::Tensor r4 = ttnn::reshape(dev, ttnn::Shape({tu, hu, 2u, du}));
    ttnn::Tensor q4 =
        ttnn::slice(r4, ttsl::SmallVector<uint32_t>{0, 0, 0, 0},
                    ttsl::SmallVector<uint32_t>{tu, hu, 1, du},
                    ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
    ttnn::Tensor g4 =
        ttnn::slice(r4, ttsl::SmallVector<uint32_t>{0, 0, 1, 0},
                    ttsl::SmallVector<uint32_t>{tu, hu, 2, du},
                    ttsl::SmallVector<uint32_t>{1, 1, 1, 1});
    ttnn::Tensor q3 = ttnn::reshape(q4, ttnn::Shape({tu, hu, du}));
    ttnn::Tensor g3 = ttnn::reshape(g4, ttnn::Shape({tu, hu, du}));
    q3 = ttnn::typecast(q3, q_out.dtype == DType::kBF16
                                ? ttnn::DataType::BFLOAT16
                                : ttnn::DataType::FLOAT32);
    g3 = ttnn::typecast(g3, ttnn::DataType::FLOAT32);
    CommitDeviceLogical2D(q_out, std::move(q3), tu * hu, du);
    CommitDeviceLogical2D(gate_out, std::move(g3), tu * hu, du);
    return;
  }

  EnsureHost(qgate);
  for (int64_t i = 0; i < t; ++i) {
    for (int64_t h = 0; h < hq; ++h) {
      const int64_t base = i * (hq * 2 * dh) + h * 2 * dh;
      const int64_t off = (i * hq + h) * dh;
      for (int64_t d = 0; d < dh; ++d) {
        StoreElemF32(q_out, off + d, LoadElemF32(qgate, base + d));
        StoreElemF32(gate_out, off + d, LoadElemF32(qgate, base + dh + d));
      }
    }
  }
  CommitHost(q_out);
  CommitHost(gate_out);
}

// kVHeadPermute: re-index whole V-head blocks from one head order to the other
// (cpu_ops.cpp VHeadPermuteKernel is the executable reference). The map is the
// K/R transpose: grouped g = k*R + r, tiled t = r*K + k. Reshaping the body to
// [T, outer, inner, W] in the SOURCE's order and permuting to [T, inner, outer,
// W] is exactly one direction, and the same transpose is its own inverse. The
// device arm composes that from reshape/permute/reshape; the host arm is the
// CPU memcpy gather.
namespace {

// The deferred V-head permutation is a COLUMN RE-INDEX: every row of the
// [T, N] input takes the SAME index vector, so on the transposed [N, T]
// tensor it is one exact dim-0 gather. Pure data movement, therefore
// bit-identical, and it keeps the dim-0 discipline the slice chain below
// needed (this pin's slice/concat are exact on dim 0 only).
//
// The chain it replaces issued 32 dim-0 slices plus a concat per call. At
// the production BA geometry ([1, 32], one element per value head) that
// host dispatch IS the op's cost: the two b/a permutations measured 2.25 ms
// per call of the GDN block's 6.6 ms `gdn.proj_ba` per layer, while the two
// int8-dot matmuls beside them move 0.05 GMAC/s worth of work.
//
// The index is step-constant per geometry and staged once. A cold build
// during capture refuses by name (the CachedHeadMapIdx discipline): the
// eager warm step reaches every geometry before the captured region.
struct VHeadIdxKey {
  uint64_t n, rows, pre, kk, rr, w;
  bool inverse;
  bool operator<(const VHeadIdxKey& o) const {
    return std::tie(n, rows, pre, kk, rr, w, inverse) <
           std::tie(o.n, o.rows, o.pre, o.kk, o.rr, o.w, o.inverse);
  }
};
struct VHeadIdxEntry {
  ttnn::Tensor dev;
};
std::mutex& VHeadIdxMutex() {
  static std::mutex* m = new std::mutex();  // never destroyed (#1486)
  return *m;
}
std::map<VHeadIdxKey, VHeadIdxEntry>& VHeadIdxMap() {
  static auto* m = new std::map<VHeadIdxKey, VHeadIdxEntry>();
  return *m;
}

// The source column each output column reads, mirroring the slice loop it
// replaces: prefix columns are identity, then head h, element e reads the
// permuted head sh(h).
std::vector<uint32_t> VHeadIndexVector(const VHeadPermuteArgs& args,
                                       int64_t n) {
  const int64_t kk = args.num_key_heads, rr = args.heads_per_key;
  const int64_t w = args.head_width, pre = args.prefix_elems;
  std::vector<uint32_t> idx(static_cast<size_t>(n));
  for (int64_t j = 0; j < n; ++j) {
    if (j < pre) {
      idx[static_cast<size_t>(j)] = static_cast<uint32_t>(j);
      continue;
    }
    const int64_t h = (j - pre) / w, e = (j - pre) % w;
    const int64_t sh = args.inverse ? (h % kk) * rr + (h / kk)
                                    : (h % rr) * kk + (h / rr);
    idx[static_cast<size_t>(j)] = static_cast<uint32_t>(pre + sh * w + e);
  }
  return idx;
}

// The [N, T] u32 TILE index, staged once per geometry.
ttnn::Tensor CachedVHeadIdx(const VHeadPermuteArgs& args, uint64_t rows,
                            uint64_t n, MeshDevice& device) {
  const VHeadIdxKey key{n, rows, static_cast<uint64_t>(args.prefix_elems),
                        static_cast<uint64_t>(args.num_key_heads),
                        static_cast<uint64_t>(args.heads_per_key),
                        static_cast<uint64_t>(args.head_width), args.inverse};
  std::lock_guard<std::mutex> g(VHeadIdxMutex());
  auto it = VHeadIdxMap().find(key);
  if (it != VHeadIdxMap().end()) return it->second.dev;
  VT_CHECK(!tt_capture_active(),
           "tenstorrent kVHeadPermute: gather index not warmed before trace "
           "capture -- run the geometry eagerly once first");
  const std::vector<uint32_t> col =
      VHeadIndexVector(args, static_cast<int64_t>(n));
  // ROW-MAJOR [N, T]: row i is the source column repeated across the rows.
  std::vector<uint32_t> flat(static_cast<size_t>(n) * rows);
  for (uint64_t i = 0; i < n; ++i)
    for (uint64_t t = 0; t < rows; ++t)
      flat[static_cast<size_t>(i) * rows + t] = col[static_cast<size_t>(i)];
  VHeadIdxEntry e;
  e.dev = UploadIdxU32(
      std::move(flat),
      ttnn::Shape({static_cast<uint32_t>(n), static_cast<uint32_t>(rows)}),
      ttnn::Layout::TILE, device);
  VHeadIdxMap().emplace(key, std::move(e));
  return VHeadIdxMap()[key].dev;
}

}  // namespace

void VHeadPermuteKernel(Queue&, Tensor& out, const Tensor& in,
                        const VHeadPermuteArgs& args) {
  TT_OP_TRACE("VHeadPermute");
  VT_CHECK(in.rank == 2 && out.rank == 2,
           "tenstorrent kVHeadPermute: in/out must be rank-2 [T, N]");
  VT_CHECK(in.dtype == out.dtype,
           "tenstorrent kVHeadPermute: dtype mismatch");
  VT_CHECK(in.shape[0] == out.shape[0] && in.shape[1] == out.shape[1],
           "tenstorrent kVHeadPermute: in/out shape mismatch");
  VT_CHECK(args.num_key_heads > 0 && args.heads_per_key > 0 &&
               args.head_width > 0 && args.prefix_elems >= 0,
           "tenstorrent kVHeadPermute: non-positive geometry");
  const int64_t rows = in.shape[0];
  const int64_t n = in.shape[1];
  const int64_t kk = args.num_key_heads;
  const int64_t rr = args.heads_per_key;
  const int64_t w = args.head_width;
  const int64_t heads = kk * rr;
  const int64_t pre = args.prefix_elems;
  VT_CHECK(pre + heads * w == n,
           "tenstorrent kVHeadPermute: prefix + K*R*head_width != N");
  VT_CHECK(in.IsContiguous() && out.IsContiguous(),
           "tenstorrent kVHeadPermute: contiguous required");

  const uint32_t ru = static_cast<uint32_t>(rows);
  const uint32_t nu = static_cast<uint32_t>(n);
  if (rows > 0 && DeviceShadowExact(in, ru, nu)) {
    MeshDevice& device = SharedMeshDevice();
    ttnn::Tensor dev = EnsureDevice2D(in, device);
    // Work on the TRANSPOSE: head blocks are then ROWS, and at this pin slice
    // and concat are exact on dim 0 only (sub-tile last-dim windows are not),
    // so every block move below is a dim-0 window of a [N, T] tensor. This is
    // also why the prefix needs no special case: it is one more row window.
    ttnn::Tensor tr = ttnn::transpose(dev, 0, 1);  // [N, T]
    // VT_TT_VH_SLICE=1 restores the slice chain: the A/B arm and the
    // diagnosis, not a mode anyone should run.
    static const bool slice_arm = [] {
      const char* e = std::getenv("VT_TT_VH_SLICE");
      return e != nullptr && e[0] == '1';
    }();
    ttnn::Tensor res;
    if (slice_arm) {
      std::vector<ttnn::Tensor> parts;
      parts.reserve(static_cast<size_t>(heads) + (pre > 0 ? 1u : 0u));
      if (pre > 0)
        parts.push_back(ttnn::slice(
            tr, ttsl::SmallVector<uint32_t>{0, 0},
            ttsl::SmallVector<uint32_t>{static_cast<uint32_t>(pre), ru},
            ttsl::SmallVector<uint32_t>{1, 1}));
      for (int64_t h = 0; h < heads; ++h) {
        const int64_t sh = args.inverse ? (h % kk) * rr + (h / kk)
                                        : (h % rr) * kk + (h / rr);
        const uint32_t lo = static_cast<uint32_t>(pre + sh * w);
        parts.push_back(ttnn::slice(
            tr, ttsl::SmallVector<uint32_t>{lo, 0},
            ttsl::SmallVector<uint32_t>{lo + static_cast<uint32_t>(w), ru},
            ttsl::SmallVector<uint32_t>{1, 1}));
      }
      ttnn::Tensor cat = ttnn::concat(parts, /*dim=*/0);  // [N, T]
      res = ttnn::transpose(cat, 0, 1);
    } else {
      ttnn::Tensor idx = CachedVHeadIdx(args, ru, nu, device);
      ttnn::Tensor trt = ttnn::to_layout(tr, ttnn::Layout::TILE);
      ttnn::Tensor g = ttnn::gather(trt, /*dim=*/0, idx, /*sparse_grad=*/false,
                                   std::nullopt);
      ttnn::Tensor gr = ttnn::to_layout(g, ttnn::Layout::ROW_MAJOR);
      res = ttnn::transpose(gr, 0, 1);
    }
    // Match the destination dtype: the readback writes the SHADOW's dtype.
    res = ttnn::typecast(res, out.dtype == DType::kBF16
                                 ? ttnn::DataType::BFLOAT16
                                 : ttnn::DataType::FLOAT32);
    CommitDevice2D(out, std::move(res));
    return;
  }
  {
    // Host fallback: legal mid-capture only while the bytes are already
    // host-current (kCastBf16's discipline).
    std::lock_guard<std::mutex> g(SlotMutex());
    BufferSlot* cs = FindSlot(in.data);
    VT_CHECK(!tt_capture_active() || cs == nullptr || cs->host_current,
             "tenstorrent kVHeadPermute: the host gather mid-capture would "
             "need a readback that capture forbids");
  }
  EnsureHost(in);
  const size_t esz = SizeOf(out.dtype);
  const auto* src = static_cast<const char*>(in.data);
  auto* dst = static_cast<char*>(out.data);
  for (int64_t row = 0; row < rows; ++row) {
    const char* sr = src + static_cast<size_t>(row) *
                               static_cast<size_t>(in.stride[0]) * esz;
    char* dr = dst + static_cast<size_t>(row) *
                         static_cast<size_t>(out.stride[0]) * esz;
    if (pre > 0) std::memcpy(dr, sr, static_cast<size_t>(pre) * esz);
    for (int64_t h = 0; h < heads; ++h) {
      const int64_t sh = args.inverse ? (h % kk) * rr + (h / kk)
                                      : (h % rr) * kk + (h / rr);
      std::memcpy(dr + static_cast<size_t>(pre + h * w) * esz,
                  sr + static_cast<size_t>(pre + sh * w) * esz,
                  static_cast<size_t>(w) * esz);
    }
  }
  CommitHost(out);
}

// kGreedyArgmax: per-row lowest-index max of f32 logits (cpu_sample.cpp).
// OPT's lm_head produces F32 logits; host-staged, bit-exact with CPU.
void GreedyArgmaxKernel(Queue&, Tensor& token_ids, const Tensor& logits) {
  VT_CHECK(logits.rank == 2 && logits.dtype == DType::kF32 && logits.IsContiguous(),
           "tenstorrent kGreedyArgmax: logits must be contiguous f32 [N,V]");
  VT_CHECK(token_ids.rank == 1 && token_ids.dtype == DType::kI64 && token_ids.IsContiguous() &&
               token_ids.shape[0] == logits.shape[0],
           "tenstorrent kGreedyArgmax: token_ids must be i64 [N]");
  EnsureHost(logits);
  const int64_t n = logits.shape[0], v = logits.shape[1];
  const float* lp = logits.Ptr<float>();
  int64_t* out = token_ids.Ptr<int64_t>();
  for (int64_t i = 0; i < n; ++i) {
    const float* row = lp + i * v;
    int64_t best = 0;
    float best_v = row[0];
    for (int64_t j = 1; j < v; ++j) {
      if (row[j] > best_v) {
        best_v = row[j];
        best = j;
      }
    }
    out[i] = best;
  }
  CommitHost(token_ids);
}

// ─── kGreedyRejectionSample on Tenstorrent (QWEN38-DFLASH2-STAGE-C W4) ───────
// ISSUE-LOCAL-01M7FTQR1HT8B61DVC00Y5AHZ8: the verify's greedy sampler had no
// TT kernel — the by-name refusal that follows the kGdnSpecDecode port in the
// wired loop. Host-staged (the kGreedyArgmax precedent): PHASE 1 is the
// per-row argmax over the verify's block logits — the same download the
// direct-argmax draft arm already pays every verify step — and PHASE 2 is a
// tiny integer accept walk. Ported 1:1 from the CPU reference
// (cpu_sample.cpp GreedyRejectionSampleKernel — the _rejection_kernel
// is_greedy branch, rejection_sampler_utils.py:564-585/:628 plus the greedy
// short-circuits :846-849/:828-841): same strict-`>` lowest-index tie-break,
// same walk, same PLACEHOLDER_TOKEN_ID pad — the TT arm is BIT-EXACT vs the
// CPU oracle by construction (identical host arithmetic; no device float
// path). The eager arm is the arm the spec verify runs (the captured
// spec-verify refusal stands — the acceptance metadata has no persistent
// device refresh on this backend); the captured sampler arm is that same
// named owed item.
void GreedyRejectionSampleKernel(Queue&, Tensor& sampled, Tensor& num_sampled,
                                 Tensor& target_argmax, const Tensor& logits,
                                 const Tensor& draft_sampled,
                                 const Tensor& cu_num_logits) {
  const int64_t vocab = logits.shape[1];
  const int64_t num_logits = logits.shape[0];
  const int64_t num_reqs = cu_num_logits.shape[0] - 1;
  const int64_t width = sampled.shape[1];
  EnsureHost(logits);
  EnsureHost(draft_sampled);
  EnsureHost(cu_num_logits);
  const float* lp = logits.Ptr<float>();
  const int32_t* dp = draft_sampled.Ptr<int32_t>();
  const int32_t* cu = cu_num_logits.Ptr<int32_t>();
  int32_t* sp = sampled.Ptr<int32_t>();
  int32_t* ns = num_sampled.Ptr<int32_t>();
  int32_t* ta = target_argmax.Ptr<int32_t>();

  // argmax(logits[row]) with torch.argmax's lowest-index tie-break.
  const auto row_argmax = [&](int64_t row) -> int32_t {
    const float* r = lp + row * vocab;
    int64_t best = 0;
    float best_v = r[0];
    for (int64_t j = 1; j < vocab; ++j) {
      if (r[j] > best_v) {  // strict `>` => first occurrence of the max wins
        best_v = r[j];
        best = j;
      }
    }
    return static_cast<int32_t>(best);
  };

  // PHASE 1, over every expanded row: upstream's _compute_global_target_argmax
  // (rejection_sampler_utils.py:923-946).
  for (int64_t row = 0; row < num_logits; ++row) ta[row] = row_argmax(row);

  // PHASE 2: one sequential accept walk per request over the phase-1 argmaxes.
  for (int64_t req = 0; req < num_reqs; ++req) {
    const int64_t start = cu[req];
    const int64_t end = cu[req + 1];
    const int64_t num_draft_tokens = end - start - 1;
    int32_t* row = sp + req * width;
    for (int64_t j = 0; j < width; ++j) row[j] = -1;  // PLACEHOLDER_TOKEN_ID pad

    bool accepted = true;
    int64_t accepted_length = 0;
    for (int64_t i = 0; i < num_draft_tokens; ++i) {
      if (!accepted) break;  // upstream `elif accepted:` guard
      const int32_t row_target = ta[start + i];
      // NOTE the +1: draft token i is the INPUT id at the NEXT expanded row
      // (rejection_sampler_utils.py:534). A -1 placeholder can never equal an
      // argmax (>= 0), so it is rejected with no out-of-bounds read.
      const int32_t draft = dp[start + i + 1];
      accepted = (row_target == draft);
      row[i] = accepted ? draft : row_target;
      accepted_length += accepted ? 1 : 0;
    }
    // Bonus token: every draft accepted -> resample (greedy: argmax) at the
    // bonus row. On a rejection the target argmax is already stored, so
    // _resample_kernel returns early (:846-849).
    if (accepted_length == num_draft_tokens) {
      row[accepted_length] = ta[start + accepted_length];
    }
    // _insert_resampled_kernel:834 — num_sampled = accepted_length + 1.
    ns[req] = static_cast<int32_t>(accepted_length) + 1;
  }
  CommitHost(sampled);
  CommitHost(num_sampled);
  CommitHost(target_argmax);
}

// ---- kSigmoidBiasTopK: the Kolibri-1 router ON DEVICE ------------------------
// Composite of device ops mirroring SigmoidLogitAddRouting
// (kolibri1_shared.h / kolibri1.py:126-142; the CPU kernel in cpu_ops.cpp is
// the reference): selection score = RAW logit + bias (broadcast add), top-k
// selection via ttnn::experimental::topk_large_indices, the UNBIASED logit
// gathered at the selected ids (ttnn::gather), weight = ttnn::sigmoid. Only
// the [T,K] ids + weights cross back to the host — the full [T,E] logits
// tail NEVER downloads (the per-layer full-tail drain was the top
// serialization in the kolibri1 decode step).
//
// TIE DEVIATION (recorded): the host rule breaks an exact score tie to the
// LOWER expert index (strict `>` ascending scan). topk_large_indices packs
// (value, index) words for its TopK LLK, which also prefers the lower index
// on an exact tie, but that is the substrate's behavior, not a contract we
// own; the unit test pins the constructed-tie case against the CPU kernel.
void SigmoidBiasTopKKernel(Queue&, Tensor& weights, Tensor& indices,
                           const Tensor& logits, const Tensor& bias, int top_k) {
  TT_OP_TRACE("SigmoidBiasTopK");
  VT_CHECK(logits.rank == 2 && weights.rank == 2 && indices.rank == 2,
           "tenstorrent kSigmoidBiasTopK: rank-2 logits/weights/indices");
  VT_CHECK(logits.dtype == DType::kF32 && bias.dtype == DType::kF32 &&
               weights.dtype == DType::kF32 && indices.dtype == DType::kI32,
           "tenstorrent kSigmoidBiasTopK: f32 logits/bias/weights, i32 indices");
  VT_CHECK(logits.IsContiguous() && bias.IsContiguous() &&
               weights.IsContiguous() && indices.IsContiguous(),
           "tenstorrent kSigmoidBiasTopK: contiguous required");
  const uint32_t t = static_cast<uint32_t>(logits.shape[0]);
  const uint32_t e = static_cast<uint32_t>(logits.shape[1]);
  const uint32_t k = static_cast<uint32_t>(top_k);
  VT_CHECK(bias.rank == 1 && bias.shape[0] == e,
           "tenstorrent kSigmoidBiasTopK: bias must be [E]");
  VT_CHECK(weights.shape[0] == t && weights.shape[1] == k &&
               indices.shape[0] == t && indices.shape[1] == k,
           "tenstorrent kSigmoidBiasTopK: weights/indices must be [T, K]");

  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor dev_logits = EnsureDevice2D(logits, device);  // [T,E] f32
  EnsureHost(bias);
  ttnn::Tensor dev_biasb = BroadcastOperandDevice(bias, t, e, device);
  ttnn::Tensor scores = ttnn::add(dev_logits, dev_biasb);
  // SUBSTRATE CONSTRAINT (recorded): topk_large_indices — the ONLY top-k op
  // on this tt-metal — requires a ROW_MAJOR BFLOAT16 input and k in
  // multiples of 16. The selection therefore rounds the biased scores to
  // bf16 (the router GEMM itself is already bf16 compute; the weights stay
  // f32 below) and requests the k-slot bucket, then keeps the leading
  // `top_k` of the descending order.
  ttnn::Tensor scores_bf16 = ttnn::typecast(
      ttnn::to_layout(scores, ttnn::Layout::ROW_MAJOR),
      ttnn::DataType::BFLOAT16);
  uint32_t k_bucket = ((k + 15u) / 16u) * 16u;
  ttnn::Tensor ids_top = ttnn::experimental::topk_large_indices(
      scores_bf16, k_bucket);
  ttnn::Tensor ids =
      k_bucket == k
          ? ids_top
          : ttnn::slice(ids_top,
                        ttsl::SmallVector<int>{0, 0},
                        ttsl::SmallVector<int>{static_cast<int>(t),
                                               static_cast<int>(k)},
                        ttsl::SmallVector<int>{1, 1});
  // The WEIGHT reads the UNBIASED logit at each selected id (dim=1 gather),
  // in f32 — the selection precision stays bf16, the weight does not.
  ttnn::Tensor logits_rm = ttnn::to_layout(dev_logits, ttnn::Layout::ROW_MAJOR);
  ttnn::Tensor sel = ttnn::gather(logits_rm, /*dim=*/1, ids,
                                  /*sparse_grad=*/false, std::nullopt);
  ttnn::Tensor w = ttnn::sigmoid(ttnn::to_layout(sel, ttnn::Layout::ROW_MAJOR));

  std::vector<uint32_t> host_ids = ids.to_vector<uint32_t>();
  std::vector<float> host_w = w.to_vector<float>();
  VT_CHECK(host_ids.size() == static_cast<size_t>(t) * k &&
               host_w.size() == static_cast<size_t>(t) * k,
           "tenstorrent kSigmoidBiasTopK: device returned wrong element count");
  std::memcpy(weights.data, host_w.data(), host_w.size() * sizeof(float));
  int32_t* out_ids = indices.Ptr<int32_t>();
  for (size_t i = 0; i < host_ids.size(); ++i) {
    VT_CHECK(host_ids[i] < e,
             "tenstorrent kSigmoidBiasTopK: expert id out of range");
    out_ids[i] = static_cast<int32_t>(host_ids[i]);
  }
  CommitHost(weights);
  CommitHost(indices);
}

// ---- Qwen4-EXP hyper-connection pair + grouped norm (W2) ---------------------
// Composed from existing ttnn primitives; no new device kernel.
//
// DevGroupedRmsNorm: the exact f32 chain RmsNormKernel already runs
// (x^2 -> mean -> +eps -> rsqrt -> 3D-broadcast scale), with the reduction
// narrowed from the row to `group_size` consecutive elements by reshaping the
// resident f32 tile to [rows*groups, group_size]. `weight` spans the whole row
// (the flat index), so it is applied after the reshape back, exactly as the
// CPU reference does. Both extents must be tile aligned: a non-aligned group
// would reshape across padded columns, which this pin does not serve exactly.
ttnn::Tensor DevGroupedRmsNorm(ttnn::Tensor x, const Tensor& weight,
                              uint32_t rows, uint32_t cols,
                              uint32_t group_size, bool gemma, float eps,
                              MeshDevice& device) {
  const uint32_t groups = cols / group_size;
  const uint32_t rg = rows * groups;
  ttnn::Tensor xf = NormalizeDevF32Tile(std::move(x), rows, cols);
  ttnn::Tensor x3 = ttnn::reshape(xf, ttnn::Shape({rg, group_size}));
  ttnn::Tensor sq = ttnn::multiply(x3, x3);
  ttnn::Tensor ms = ttnn::mean(sq, ttsl::SmallVector<int>{1}, /*keep_dim=*/true);
  ttnn::Tensor inv = ttnn::rsqrt(ttnn::add(ms, eps));
  ttnn::Tensor y = ttnn::reshape(
      ttnn::multiply(
          ttnn::reshape(x3, ttnn::Shape({rg, 1, group_size})),
          ttnn::reshape(inv, ttnn::Shape({rg, 1, 1}))),
      ttnn::Shape({rg, group_size}));
  y = ttnn::reshape(y, ttnn::Shape({rows, cols}));
  ttnn::Tensor wf =
      ttnn::typecast(EnsureAffine1D(weight, cols, device), ttnn::DataType::FLOAT32);
  if (gemma) wf = ttnn::add(wf, 1.0f);
  return ttnn::multiply(y, wf);
}

// kRmsNormGroup: grouped RMS norm (cpu_ops.cpp RmsNormGroupKernel is the
// executable reference). Device arm = DevGroupedRmsNorm; the host arm reuses
// the REGISTERED CPU kernel through GetOpFallback so the two cannot drift.
void RmsNormGroupKernel(Queue& q, Tensor& out, const Tensor& x,
                        const Tensor& weight, const RmsNormGroupArgs& args) {
  TT_OP_TRACE("RmsNormGroup");
  VT_CHECK(x.rank == 2 && out.rank == 2 && weight.rank == 1,
           "tenstorrent kRmsNormGroup: x/out rank-2, w rank-1");
  VT_CHECK(x.shape[0] == out.shape[0] && x.shape[1] == out.shape[1],
           "tenstorrent kRmsNormGroup: out shape mismatch");
  VT_CHECK(weight.shape[0] == x.shape[1],
           "tenstorrent kRmsNormGroup: weight size mismatch");
  VT_CHECK(args.group_size >= 1 && x.shape[1] % args.group_size == 0,
           "tenstorrent kRmsNormGroup: group_size must divide the last dim");
  VT_CHECK(IsFloatDType(x.dtype) && IsFloatDType(weight.dtype) &&
               (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kRmsNormGroup: float in, f32/bf16 out");
  VT_CHECK(x.IsContiguous() && out.IsContiguous() && weight.IsContiguous(),
           "tenstorrent kRmsNormGroup: contiguous required");
  const int64_t rows = x.shape[0], d = x.shape[1];
  const int64_t gs = args.group_size;
  // The reshape [rows,d] -> [rows*groups,gs] is a metadata view only when both
  // extents are whole tiles; otherwise the padded columns would be folded into
  // a group. Those shapes take the host arm.
  const bool tile_aligned = (d % 32 == 0) && (gs % 32 == 0);
  if (rows > 0 && tile_aligned && DeviceShadowExact(x, static_cast<uint32_t>(rows),
                                                  static_cast<uint32_t>(d))) {
    MeshDevice& device = SharedMeshDevice();
    ttnn::Tensor x_dev = EnsureDevice2D(x, device);
    ttnn::Tensor y =
        DevGroupedRmsNorm(std::move(x_dev), weight, static_cast<uint32_t>(rows),
                          static_cast<uint32_t>(d), static_cast<uint32_t>(gs),
                          args.gemma, args.eps, device);
    if (out.dtype == DType::kBF16)
      y = ttnn::typecast(std::move(y), ttnn::DataType::BFLOAT16);
    CommitDevice2D(out, std::move(y));
    return;
  }
  EnsureHost(x);
  EnsureHost(weight);
  auto cpu_fn = reinterpret_cast<RmsNormGroupFn>(
      GetOp(OpId::kRmsNormGroup, DeviceType::kCPU));
  VT_CHECK(cpu_fn != nullptr,
           "tenstorrent kRmsNormGroup: the CPU reference is not registered");
  cpu_fn(q, out, x, weight, args);
  CommitHost(out);
}

// kQwen4ExpGatedResidual: the attention hyper-connection mix
// (qwen4_exp_forward.cpp:630; cpu_qwen4_exp.cpp Qwen4ExpGatedResidualKernel is
// the executable reference). Device arm composes grouped norm, the two
// low-rank projections as ttnn matmuls with fp32 accumulation, the SiLU and
// sigmoid activations, the branch mean as hc tile-aligned column windows, and
// the optional injection projection. Block-encoded mix weights (the released
// checkpoint's Q8_0) are refused by name: that arm is owed, not silently
// decoded.
void Qwen4ExpGatedResidualKernel(Queue& q, Tensor& mixed, Tensor* injection,
                                 const Tensor& hyper, const Tensor& hc_norm_w,
                                 const Tensor& mix_down, const Tensor& mix_up,
                                 const Tensor* block_inject,
                                 const Qwen4ExpGatedResidualArgs& args) {
  TT_OP_TRACE("Qwen4ExpGatedResidual");
  const int64_t hc = args.hc_count, H = args.hidden_size;
  const int64_t flat = hc * H;
  const int64_t T = hyper.shape[0];
  VT_CHECK(IsFloatDType(hyper.dtype) && IsFloatDType(hc_norm_w.dtype) &&
               (IsFloatDType(mix_down.dtype) || IsBlockQuant(mix_down.dtype)) &&
               (IsFloatDType(mix_up.dtype) || IsBlockQuant(mix_up.dtype)) &&
               (block_inject == nullptr ||
                IsFloatDType(block_inject->dtype) ||
                IsBlockQuant(block_inject->dtype)) &&
               (mixed.dtype == DType::kF32 || mixed.dtype == DType::kBF16),
           "tenstorrent kQwen4ExpGatedResidual: float or block-encoded mix "
           "weights, float hyper/norm, f32/bf16 out");
  if (T <= 0 || !DeviceShadowExact(hyper, static_cast<uint32_t>(T),
                                  static_cast<uint32_t>(flat))) {
    EnsureHost(hyper);
    EnsureHost(hc_norm_w);
    EnsureHost(mix_down);
    EnsureHost(mix_up);
    if (block_inject != nullptr) {
      EnsureHost(*block_inject);
      EnsureHost(*injection);
    }
    auto cpu_fn = reinterpret_cast<Qwen4ExpGatedResidualFn>(
        GetOp(OpId::kQwen4ExpGatedResidual, DeviceType::kCPU));
    VT_CHECK(cpu_fn != nullptr,
             "tenstorrent kQwen4ExpGatedResidual: the CPU reference is not "
             "registered");
    cpu_fn(q, mixed, injection, hyper, hc_norm_w, mix_down, mix_up,
           block_inject, args);
    CommitHost(mixed);
    if (injection != nullptr) CommitHost(*injection);
    return;
  }
  VT_CHECK(H % 32 == 0,
           "tenstorrent kQwen4ExpGatedResidual: hidden_size must be a whole "
           "number of tiles for the grouped-norm reshape");
  MeshDevice& device = SharedMeshDevice();
  const uint32_t Tu = static_cast<uint32_t>(T);
  const uint32_t Hu = static_cast<uint32_t>(H);
  const uint32_t fu = static_cast<uint32_t>(flat);
  const float hc_f = static_cast<float>(hc);

  ttnn::Tensor normed =
      DevGroupedRmsNorm(EnsureDevice2D(hyper, device), hc_norm_w, Tu, fu,
                        Hu, /*gemma=*/true, args.eps, device);  // [T, flat] f32

  const auto matmul_f32 = [](ttnn::Tensor a, ttnn::Tensor b) {
    // The keep-quant weight decode (DecodeKeepQuantBlocksF32, below) returns a
    // ROW_MAJOR f32 tensor for some encodings, and ttnn::matmul requires TILE.
    // The VM6 memory-peak run stopped here on a [256,8192] ROW_MAJOR wdown.
    a = TilizeMatmulOperand(std::move(a));
    b = TilizeMatmulOperand(std::move(b));
    return ttnn::operations::matmul::matmul(
        a, b, /*transpose_a=*/false, /*transpose_b=*/true,
        /*memory_config=*/std::nullopt, std::optional(ttnn::DataType::FLOAT32),
        /*program_config=*/std::nullopt, /*activation=*/std::nullopt,
        F32AccKernelConfig());
  };

  // low = silu(down(x) / hc)
  // A BLOCK-ENCODED mix weight is decoded on device to f32 through the existing
  // keep-quant chain (the same DecodeKeepQuantWordsF32 the packed matmul slices)
  // and then consumed by the same float matmul. The HC weights are small
  // ([R, W] and [W, R] with R = lowrank, W = hc * hidden), so the decoded twin is
  // a few MiB and the packed words stay the only full-size staging.
  //
  // THE TWIN IS DECODED ONCE, NOT ONCE PER CALL. These weights are constant for
  // the life of the model, and the decode chain is ~20 ttnn launches per
  // matrix, run for three matrices on every one of the 80 mixes in a step.
  // BufferSlot::decoded_f32 keeps the tensor the decode produced, keyed by the
  // view geometry, so a repeat call is a map lookup and the numerics are
  // BIT-IDENTICAL (the same tensor, not a re-decode). The slot's lifecycle
  // drops it: an in-place rewrite, a pool re-hand, or the free itself.
  const auto weight_f32 = [&](const Tensor& w) {
    if (!IsBlockQuant(w.dtype))
      return ttnn::typecast(EnsureDevice2D(w, device), ttnn::DataType::FLOAT32);
    const uintptr_t view = reinterpret_cast<uintptr_t>(w.data);
    const uint32_t rows = static_cast<uint32_t>(w.shape[0]);
    const uint32_t cols = static_cast<uint32_t>(w.shape[1]);
    const DType enc = w.dtype;
    if (std::optional<ttnn::Tensor> cached =
            CachedDecodedF32(w.data, view, rows, cols, enc))
      return *cached;
    ttnn::Tensor decoded = DecodeKeepQuantBlocksF32(
        w, w.dtype, static_cast<int64_t>(w.shape[0]),
        static_cast<int64_t>(w.shape[1]) / BlockElems(w.dtype), device);
    StoreDecodedF32(w.data, view, rows, cols, enc, decoded);
    return decoded;
  };
  ttnn::Tensor wdown = weight_f32(mix_down);
  ttnn::Tensor low = ttnn::silu(ttnn::divide(matmul_f32(normed, wdown), hc_f));

  // gate = sigmoid(up(low))
  ttnn::Tensor wup = weight_f32(mix_up);
  ttnn::Tensor gate = ttnn::sigmoid(matmul_f32(low, wup));  // [T, flat]

  // mixed = mean_j(gate_j * normed_j); the hc windows are tile aligned because
  // H is, and each is a dim-1 column window of a 2D tile tensor.
  ttnn::Tensor prod = ttnn::multiply(gate, normed);
  auto col = [&](int64_t j) {
    return ttnn::slice(prod, ttsl::SmallVector<uint32_t>{0, static_cast<uint32_t>(j * H)},
                       ttsl::SmallVector<uint32_t>{Tu, static_cast<uint32_t>((j + 1) * H)},
                       ttsl::SmallVector<uint32_t>{1, 1});
  };
  ttnn::Tensor acc = col(0);
  for (int64_t j = 1; j < hc; ++j) acc = ttnn::add(acc, col(j));
  ttnn::Tensor mixed_dev = ttnn::divide(acc, hc_f);
  if (mixed.dtype == DType::kBF16)
    mixed_dev = ttnn::typecast(std::move(mixed_dev), ttnn::DataType::BFLOAT16);
  CommitDevice2D(mixed, std::move(mixed_dev));

  if (block_inject != nullptr) {
    ttnn::Tensor winj = weight_f32(*block_inject);
    ttnn::Tensor ipre =
        ttnn::multiply(ttnn::sigmoid(ttnn::divide(matmul_f32(normed, winj), hc_f)),
                       2.0f);  // [T, hc]
    CommitDeviceLogical2D(*injection, std::move(ipre), Tu,
                          static_cast<uint32_t>(hc));
  }
}

// kQwen4ExpGatedResidualWriteBack: in-place rank-1 update
// hyper[t, j*H+h] += block_out[t,h] * injection[t,j]
// (qwen4_exp_forward.cpp:681; cpu_qwen4_exp.cpp
// Qwen4ExpGatedResidualWriteBackKernel is the executable reference). The device
// arm builds the outer product per branch j: injection is transposed to [hc, T]
// so each branch is a dim-0 row window (exact at this pin), then the [T,1]
// coefficient is broadcast over H through the proven 3D form.
void Qwen4ExpGatedResidualWriteBackKernel(
    Queue& q, Tensor& hyper, const Tensor& block_out, const Tensor& injection,
    const Qwen4ExpGatedResidualArgs& args) {
  TT_OP_TRACE("Qwen4ExpGatedResidualWriteBack");
  const int64_t hc = args.hc_count, H = args.hidden_size;
  const int64_t flat = hc * H, T = hyper.shape[0];
  VT_CHECK(IsFloatDType(hyper.dtype) && IsFloatDType(block_out.dtype) &&
               IsFloatDType(injection.dtype),
           "tenstorrent kQwen4ExpGatedResidualWriteBack: float operands");
  if (T <= 0 ||
      !DeviceShadowExact(hyper, static_cast<uint32_t>(T), static_cast<uint32_t>(flat)) ||
      !DeviceShadowExact(block_out, static_cast<uint32_t>(T), static_cast<uint32_t>(H)) ||
      !DeviceShadowExact(injection, static_cast<uint32_t>(T), static_cast<uint32_t>(hc))) {
    EnsureHost(hyper);
    EnsureHost(block_out);
    EnsureHost(injection);
    auto cpu_fn = reinterpret_cast<Qwen4ExpGatedResidualWriteBackFn>(
        GetOp(OpId::kQwen4ExpGatedResidualWriteBack, DeviceType::kCPU));
    VT_CHECK(cpu_fn != nullptr,
             "tenstorrent kQwen4ExpGatedResidualWriteBack: the CPU reference is "
             "not registered");
    cpu_fn(q, hyper, block_out, injection, args);
    CommitHost(hyper);
    return;
  }
  MeshDevice& device = SharedMeshDevice();
  const uint32_t Tu = static_cast<uint32_t>(T);
  const uint32_t Hu = static_cast<uint32_t>(H);
  const uint32_t hcu = static_cast<uint32_t>(hc);
  const uint32_t fu = static_cast<uint32_t>(flat);

  ttnn::Tensor dev_h =
      NormalizeDevF32Tile(EnsureDevice2D(hyper, device), Tu, fu);
  ttnn::Tensor dev_b =
      NormalizeDevF32Tile(EnsureDevice2D(block_out, device), Tu, Hu);
  ttnn::Tensor dev_i =
      NormalizeDevF32Tile(EnsureDevice2D(injection, device), Tu, hcu);
  // The outer product in one 3D broadcast: [T,1,H] against [T,hc,1] yields
  // [T,hc,H] with no sub-tile last-dim window, then the reshape to [T,flat] is
  // the same layout hyper uses.
  ttnn::Tensor b3 = ttnn::reshape(dev_b, ttnn::Shape({Tu, 1, Hu}));
  ttnn::Tensor i3 = ttnn::reshape(dev_i, ttnn::Shape({Tu, hcu, 1}));
  ttnn::Tensor prod = ttnn::reshape(ttnn::multiply(b3, i3),
                                   ttnn::Shape({Tu, fu}));
  ttnn::Tensor res = ttnn::add(dev_h, prod);
  if (hyper.dtype == DType::kBF16)
    res = ttnn::typecast(std::move(res), ttnn::DataType::BFLOAT16);
  CommitDevice2D(hyper, std::move(res));
}

// ---- Qwen4-EXP PLE group + the batched dot (W3) ------------------------------
// Composed from existing ttnn primitives; no new device kernel.
//
// kQwen4ExpPleGate (qwen4_exp_ple_block.cpp:560; cpu_qwen4_exp_ple.cpp
// Qwen4ExpPleGateKernel is the executable reference). g = score / divisor,
// |g| floored at clamp_min, square root, sign, sigmoid, then broadcast over the
// H value axis. max(|g|, m) is spelled `m + relu(|g| - m)` so the chain uses
// only the eltwise ops this TU already includes. The [T,hc,1] x [T,1,H]
// broadcast is the same 3D form kQwen4ExpGatedResidualWriteBack runs.
void Qwen4ExpPleGateKernel(Queue& q, Tensor& out, const Tensor& score,
                           const Tensor& value,
                           const Qwen4ExpPleGateArgs& args) {
  TT_OP_TRACE("Qwen4ExpPleGate");
  VT_CHECK(out.rank == 2 && score.rank == 2 && value.rank == 2,
           "tenstorrent kQwen4ExpPleGate: out [T,hc*H], score [T,hc], value [T,H]");
  const int64_t t = score.shape[0], hc = score.shape[1], h = value.shape[1];
  VT_CHECK(out.shape[0] == t && value.shape[0] == t,
           "tenstorrent kQwen4ExpPleGate: out/score/value must agree on T");
  VT_CHECK(out.shape[1] == hc * h,
           "tenstorrent kQwen4ExpPleGate: out must be [T, hc*H]");
  VT_CHECK(score.dtype == DType::kF32,
           "tenstorrent kQwen4ExpPleGate: score must be f32");
  VT_CHECK(IsFloatDType(value.dtype) &&
               (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kQwen4ExpPleGate: float value, f32/bf16 out");
  VT_CHECK(out.IsContiguous() && score.IsContiguous() && value.IsContiguous(),
           "tenstorrent kQwen4ExpPleGate: contiguous required");
  VT_CHECK(args.gate_divisor > 0.0f && args.clamp_min > 0.0f,
           "tenstorrent kQwen4ExpPleGate: gate_divisor and clamp_min must be > 0");
  const uint32_t tu = static_cast<uint32_t>(t);
  const uint32_t hcu = static_cast<uint32_t>(hc);
  const uint32_t hu = static_cast<uint32_t>(h);
  // The final multiply is a 3D broadcast whose last dim is H, so H must be a
  // whole number of tiles; anything else takes the host arm.
  if (t > 0 && hc > 0 && h % 32 == 0) {
    MeshDevice& device = SharedMeshDevice();
    ttnn::Tensor g =
        NormalizeDevF32Tile(EnsureDevice2D(score, device), tu, hcu);
    g = ttnn::divide(g, args.gate_divisor);
    // max(|g|, clamp_min), the two-op identity: m + relu(|g| - m).
    ttnn::Tensor mag = ttnn::abs(g);
    ttnn::Tensor floored = ttnn::add(
        ttnn::relu(ttnn::subtract(mag, args.clamp_min)), args.clamp_min);
    ttnn::Tensor gate = ttnn::multiply(ttnn::sign(g), ttnn::sqrt(floored));
    ttnn::Tensor w = ttnn::sigmoid(gate);  // [T, hc]
    ttnn::Tensor v = NormalizeDevF32Tile(EnsureDevice2D(value, device), tu, hu);
    ttnn::Tensor prod = ttnn::multiply(
        ttnn::reshape(w, ttnn::Shape({tu, hcu, 1})),
        ttnn::reshape(v, ttnn::Shape({tu, 1, hu})));  // [T, hc, H]
    ttnn::Tensor flat = ttnn::reshape(prod, ttnn::Shape({tu, hcu * hu}));
    flat = ttnn::typecast(flat, out.dtype == DType::kBF16
                                   ? ttnn::DataType::BFLOAT16
                                   : ttnn::DataType::FLOAT32);
    CommitDevice2D(out, std::move(flat));
    return;
  }
  EnsureHost(score);
  EnsureHost(value);
  auto cpu_fn = reinterpret_cast<Qwen4ExpPleGateFn>(
      GetOp(OpId::kQwen4ExpPleGate, DeviceType::kCPU));
  VT_CHECK(cpu_fn != nullptr,
           "tenstorrent kQwen4ExpPleGate: the CPU reference is not registered");
  cpu_fn(q, out, score, value, args);
  CommitHost(out);
}

// kQwen4ExpPleConv (qwen4_exp_ple_block.cpp:609; cpu_qwen4_exp_ple.cpp
// Qwen4ExpPleConvKernel is the executable reference). The MAC is per-channel
// and causal, so it composes: per sequence build hist = [state | x] on dim 0
// (concat is exact on dim 0 at this pin), take the K tap windows as dim-0
// slices, multiply each by its weight column broadcast over channels and add
// them, then SiLU. The ring update is the last S rows of the same hist. The
// state ring crosses the host boundary once per sequence (read into the tile,
// written back from the slice) because the caller's [N,C,S] layout keeps a
// 9-wide last dim that this pin cannot serve as a device window; a device
// conv-state shadow is owed, not silently skipped.
void Qwen4ExpPleConvKernel(Queue& q, Tensor& out, const Tensor& x,
                           const Tensor& weight, Tensor& conv_state,
                           const Tensor& query_start_loc,
                           const Tensor* conv_state_indices,
                           const Qwen4ExpPleConvArgs& args) {
  TT_OP_TRACE("Qwen4ExpPleConv");
  VT_CHECK(x.rank == 2 && out.rank == 2 && weight.rank == 2 &&
               conv_state.rank == 3,
           "tenstorrent kQwen4ExpPleConv: x/out [T,C], weight [C,K], conv_state [N,C,S]");
  const int64_t total = x.shape[0], c_dim = x.shape[1], k = weight.shape[1];
  const int64_t state_len = conv_state.shape[2];
  VT_CHECK(out.shape[0] == total && out.shape[1] == c_dim,
           "tenstorrent kQwen4ExpPleConv: out shape must match x");
  VT_CHECK(weight.shape[0] == c_dim,
           "tenstorrent kQwen4ExpPleConv: weight channel dim mismatch");
  VT_CHECK(k >= 2 && args.dilation >= 1 &&
               state_len == (k - 1) * args.dilation,
           "tenstorrent kQwen4ExpPleConv: conv_state must be [N,C,(K-1)*dilation]");
  VT_CHECK(IsFloatDType(x.dtype) && IsFloatDType(weight.dtype) &&
               (out.dtype == DType::kF32 || out.dtype == DType::kBF16),
           "tenstorrent kQwen4ExpPleConv: float x/weight, f32/bf16 out");
  VT_CHECK(conv_state.dtype == DType::kF32 || conv_state.dtype == DType::kBF16,
           "tenstorrent kQwen4ExpPleConv: conv_state must be f32 or bf16");
  VT_CHECK(x.IsContiguous() && out.IsContiguous() && weight.IsContiguous() &&
               conv_state.IsContiguous(),
           "tenstorrent kQwen4ExpPleConv: contiguous required");
  VT_CHECK(query_start_loc.rank == 1 && query_start_loc.shape[0] >= 2 &&
               query_start_loc.dtype == DType::kI32,
           "tenstorrent kQwen4ExpPleConv: query_start_loc must be i32 [num_seqs + 1]");
  const int64_t n_seqs = query_start_loc.shape[0] - 1;
  EnsureHost(query_start_loc);
  const int32_t* qsl = query_start_loc.Ptr<int32_t>();
  VT_CHECK(qsl[0] == 0 && qsl[n_seqs] == total,
           "tenstorrent kQwen4ExpPleConv: query_start_loc must run from 0 to T");
  for (int64_t i = 0; i < n_seqs; ++i)
    VT_CHECK(qsl[i + 1] >= qsl[i],
             "tenstorrent kQwen4ExpPleConv: query_start_loc must be non-decreasing");
  const int32_t* rows = nullptr;
  if (conv_state_indices != nullptr) {
    VT_CHECK(conv_state_indices->rank == 1 &&
                 conv_state_indices->shape[0] == n_seqs &&
                 conv_state_indices->dtype == DType::kI32,
             "tenstorrent kQwen4ExpPleConv: conv_state_indices must be i32 [num_seqs]");
    EnsureHost(*conv_state_indices);
    rows = conv_state_indices->Ptr<int32_t>();
  }
  for (int64_t s = 0; s < n_seqs; ++s) {
    const int64_t row = rows == nullptr ? s : rows[s];
    VT_CHECK(row >= 0 && row < conv_state.shape[0],
             "tenstorrent kQwen4ExpPleConv: conv_state row out of range");
  }

  if (total > 0 && c_dim % 32 == 0) {
    MeshDevice& device = SharedMeshDevice();
    // f32 TILE uploads: the ring and the tap weights must stay f32 (UploadRows
    // builds a BF16 spec through TileSpecOf, which is the staging dtype).
    const auto upload_f32 = [&device](const std::vector<float>& host,
                                     uint32_t rows, uint32_t cols) {
      return ttnn::Tensor::from_vector<float>(
          host,
          SpecOf(tt::tt_metal::Shape({rows, cols}), ttnn::DataType::FLOAT32,
                 ttnn::Layout::TILE),
          &device);
    };
    ttnn::Tensor dev_x = NormalizeDevF32Tile(
        EnsureDevice2D(x, device), static_cast<uint32_t>(total),
        static_cast<uint32_t>(c_dim));
    EnsureHost(weight);
    std::vector<float> wtap(static_cast<size_t>(k) * static_cast<size_t>(c_dim));
    for (int64_t kk = 0; kk < k; ++kk)
      for (int64_t c = 0; c < c_dim; ++c)
        wtap[static_cast<size_t>(kk * c_dim + c)] =
            LoadElemF32(weight, c * k + kk);
    ttnn::Tensor dev_w = upload_f32(wtap, static_cast<uint32_t>(k),
                                   static_cast<uint32_t>(c_dim));
    EnsureHost(conv_state);
    std::vector<ttnn::Tensor> parts;
    for (int64_t s = 0; s < n_seqs; ++s) {
      const int64_t t0 = qsl[s], tokens = qsl[s + 1] - t0;
      if (tokens <= 0) continue;
      const int64_t row = rows == nullptr ? s : rows[s];
      std::vector<float> shost(
          static_cast<size_t>(state_len) * static_cast<size_t>(c_dim));
      for (int64_t c = 0; c < c_dim; ++c)
        for (int64_t j = 0; j < state_len; ++j)
          shost[static_cast<size_t>(j * c_dim + c)] =
              LoadElemF32(conv_state, (row * c_dim + c) * state_len + j);
      ttnn::Tensor dev_s = upload_f32(
          shost, static_cast<uint32_t>(state_len),
          static_cast<uint32_t>(c_dim));
      ttnn::Tensor x_rows = ttnn::slice(
          dev_x, ttsl::SmallVector<uint32_t>{static_cast<uint32_t>(t0), 0},
          ttsl::SmallVector<uint32_t>{static_cast<uint32_t>(t0 + tokens),
                                      static_cast<uint32_t>(c_dim)},
          ttsl::SmallVector<uint32_t>{1, 1});
      ttnn::Tensor hist = ttnn::concat({dev_s, x_rows}, /*dim=*/0);
      const uint32_t tok = static_cast<uint32_t>(tokens);
      const uint32_t cd = static_cast<uint32_t>(c_dim);
      ttnn::Tensor acc = ttnn::multiply(
          ttnn::slice(hist, ttsl::SmallVector<uint32_t>{0, 0},
                      ttsl::SmallVector<uint32_t>{tok, cd},
                      ttsl::SmallVector<uint32_t>{1, 1}),
          ttnn::slice(dev_w, ttsl::SmallVector<uint32_t>{0, 0},
                      ttsl::SmallVector<uint32_t>{1, cd},
                      ttsl::SmallVector<uint32_t>{1, 1}));
      for (int64_t kk = 1; kk < k; ++kk) {
        const uint32_t lo = static_cast<uint32_t>(kk * args.dilation);
        acc = ttnn::add(
            acc,
            ttnn::multiply(
                ttnn::slice(hist, ttsl::SmallVector<uint32_t>{lo, 0},
                            ttsl::SmallVector<uint32_t>{lo + tok, cd},
                            ttsl::SmallVector<uint32_t>{1, 1}),
                ttnn::slice(dev_w, ttsl::SmallVector<uint32_t>{static_cast<uint32_t>(kk), 0},
                            ttsl::SmallVector<uint32_t>{static_cast<uint32_t>(kk + 1), cd},
                            ttsl::SmallVector<uint32_t>{1, 1})));
      }
      parts.push_back(ttnn::silu(acc));
      // The ring keeps the last S columns of [state | chunk], the same slice the
      // host reference copies back (cache_utils.py:1068).
      ttnn::Tensor ns = ttnn::slice(
          hist, ttsl::SmallVector<uint32_t>{tok, 0},
          ttsl::SmallVector<uint32_t>{tok + static_cast<uint32_t>(state_len), cd},
          ttsl::SmallVector<uint32_t>{1, 1});
      const std::vector<float> nsh = ns.to_vector<float>();
      VT_CHECK(nsh.size() == static_cast<size_t>(state_len) *
                                  static_cast<size_t>(c_dim),
               "tenstorrent kQwen4ExpPleConv: state readback size mismatch");
      for (int64_t c = 0; c < c_dim; ++c)
        for (int64_t j = 0; j < state_len; ++j)
          StoreElemF32(conv_state, (row * c_dim + c) * state_len + j,
                       nsh[static_cast<size_t>(j * c_dim + c)]);
    }
    CommitHost(conv_state);
    if (!parts.empty()) {
      ttnn::Tensor all = parts.size() == 1 ? parts[0] : ttnn::concat(parts, 0);
      all = ttnn::typecast(all, out.dtype == DType::kBF16
                                    ? ttnn::DataType::BFLOAT16
                                    : ttnn::DataType::FLOAT32);
      CommitDevice2D(out, std::move(all));
    }
    return;
  }

  EnsureHost(x);
  EnsureHost(weight);
  EnsureHost(conv_state);
  auto cpu_fn = reinterpret_cast<Qwen4ExpPleConvFn>(
      GetOp(OpId::kQwen4ExpPleConv, DeviceType::kCPU));
  VT_CHECK(cpu_fn != nullptr,
           "tenstorrent kQwen4ExpPleConv: the CPU reference is not registered");
  cpu_fn(q, out, x, weight, conv_state, query_start_loc, conv_state_indices,
         args);
  CommitHost(out);
  CommitHost(conv_state);
}

// kBatchedMatmul (`torch.bmm`, cpu_ops.cpp BatchedMatmulKernel is the
// executable reference). The PLE score at qwen4_exp_ple_block.cpp:549 is
// [T*hc,1,H] x [T*hc,H,1] -> [T*hc,1,1]: a per-row DOT, which composes as one
// elementwise multiply and a row sum. Both operands are contiguous [G,K] views
// there, so EnsureDevice2D serves the resident [T,W] shadow by its same-numel
// reshape. Other geometries (the MLA absorption's general bmm) take the host
// arm; a device tiled bmm is owed, not silently claimed.
void BatchedMatmulKernel(Queue& q, Tensor& out, const Tensor& a,
                         const Tensor& b) {
  TT_OP_TRACE("BatchedMatmul");
  const int64_t g = a.shape[0], m = a.shape[1], kk = a.shape[2], nn = b.shape[2];
  VT_CHECK(b.shape[0] == g && out.shape[0] == g,
           "tenstorrent kBatchedMatmul: batch dim mismatch");
  VT_CHECK(b.shape[1] == kk && out.shape[1] == m && out.shape[2] == nn,
           "tenstorrent kBatchedMatmul: shape mismatch");
  if (g > 0 && m == 1 && nn == 1 && kk % 32 == 0 && a.IsContiguous() &&
      b.IsContiguous() && out.IsContiguous()) {
    MeshDevice& device = SharedMeshDevice();
    // Normalize both operands to f32 TILE: the resident shadow is bf16 (the
    // staging dtype), and a bf16 multiply would round every product before the
    // row sum.
    ttnn::Tensor av = NormalizeDevF32Tile(
        EnsureDevice2D(a.View({g, kk}), device), static_cast<uint32_t>(g),
        static_cast<uint32_t>(kk));
    ttnn::Tensor bv = NormalizeDevF32Tile(
        EnsureDevice2D(b.View({g, kk}), device), static_cast<uint32_t>(g),
        static_cast<uint32_t>(kk));
    ttnn::Tensor dot = ttnn::sum(ttnn::multiply(av, bv), 1, /*keepdim=*/true);
    dot = ttnn::typecast(dot, out.dtype == DType::kBF16
                                  ? ttnn::DataType::BFLOAT16
                                  : ttnn::DataType::FLOAT32);
    CommitDeviceLogical2D(out, std::move(dot), static_cast<uint32_t>(g), 1);
    return;
  }
  EnsureHost(a);
  EnsureHost(b);
  auto cpu_fn = reinterpret_cast<BatchedMatmulFn>(
      GetOp(OpId::kBatchedMatmul, DeviceType::kCPU));
  VT_CHECK(cpu_fn != nullptr,
           "tenstorrent kBatchedMatmul: the CPU reference is not registered");
  cpu_fn(q, out, a, b);
  CommitHost(out);
}

// ---- Qwen4-EXP QSA group (W4) ------------------------------------------------
// The pooled-key compressor and the MQA block score. The gather consumer is not
// here: see the note above the GDN section.
//
// One bf16 round trip, the `MaybeBf16` of the CPU references: typecast down and
// back up. `round_intermediates_to_bf16` is the model-dtype rounding the bf16
// oracle was dumped under, and it is load-bearing (spec .agents/specs/
// qwen4-exp-flash-next.md), so the TT arm reproduces it at the SAME points
// rather than rounding once on the store.
ttnn::Tensor RoundViaBf16(ttnn::Tensor x) {
  return ttnn::typecast(ttnn::typecast(std::move(x), ttnn::DataType::BFLOAT16),
                       ttnn::DataType::FLOAT32);
}

// UploadRows stages through TileSpecOf, which is the BF16 staging dtype (the
// PleConv comment above records the same). A table that must stay f32 -- the
// rope cos/sin, whose rounding moved a result by 0.6% when it was staged bf16
// -- needs the explicit FLOAT32 spec.
ttnn::Tensor UploadF32Tile(const std::vector<float>& host, uint32_t rows,
                           uint32_t cols, MeshDevice& device) {
  return ttnn::Tensor::from_vector<float>(
      host, SpecOf(tt::tt_metal::Shape({rows, cols}), ttnn::DataType::FLOAT32,
                   ttnn::Layout::TILE),
      &device);
}

// kQwen4ExpQsaCompress (qwen4_exp_qsa_block.cpp:306; cpu_qwen4_exp_qsa.cpp
// Qwen4ExpQsaCompressKernel is the executable reference). Three stages, each
// composed from primitives this TU already uses:
//   pool   one strided dim-0 row window per tap, accumulated in the CPU
//          reference's order, then / CR
//   norm   DevGroupedRmsNorm with group = D and gemma = (1 + w)
//   rope   NeoX half-split over the LEADING rot dims at position CR*b, from the
//          f32 full tables, as slice/mul/add/concat
// A non-tile last extent, or a half-split off a tile boundary, takes the host
// arm (the registered CPU reference): this pin serves exact last-dim windows
// only at tile boundaries.
void Qwen4ExpQsaCompressKernel(Queue& q, Tensor& block_keys, const Tensor& raw_keys,
                               const Tensor& k_norm_weight, const Tensor& cos,
                               const Tensor& sin,
                               const Qwen4ExpQsaCompressArgs& args) {
  TT_OP_TRACE("Qwen4ExpQsaCompress");
  VT_CHECK(raw_keys.rank == 2 && block_keys.rank == 2 && k_norm_weight.rank == 1,
           "tenstorrent kQwen4ExpQsaCompress: raw_keys/block_keys rank-2, weight rank-1");
  const int64_t num_keys = raw_keys.shape[0];
  const int64_t d = raw_keys.shape[1];
  const int64_t cr = args.compress_ratio;
  const int64_t rot = args.rotary_dim;
  const int64_t half = rot / 2;
  VT_CHECK(cr > 1 && num_keys % cr == 0,
           "tenstorrent kQwen4ExpQsaCompress: raw_keys must be whole COMPLETE blocks");
  const int64_t nb = num_keys / cr;
  VT_CHECK(block_keys.shape[0] == nb && block_keys.shape[1] == d,
           "tenstorrent kQwen4ExpQsaCompress: block_keys must be [num_keys/CR, D]");
  VT_CHECK(k_norm_weight.shape[0] == d,
           "tenstorrent kQwen4ExpQsaCompress: k_norm weight must be [D]");
  VT_CHECK(rot >= 0 && rot <= d && rot % 2 == 0,
           "tenstorrent kQwen4ExpQsaCompress: rotary_dim must be even and fit D");
  VT_CHECK(cos.rank == 2 && sin.rank == 2 && cos.shape[1] == rot &&
               sin.shape[1] == rot && cos.shape[0] >= num_keys &&
               sin.shape[0] >= num_keys,
           "tenstorrent kQwen4ExpQsaCompress: cos/sin must be f32 [>= num_keys, rot]");
  VT_CHECK(IsFloatDType(raw_keys.dtype) && IsFloatDType(k_norm_weight.dtype) &&
               (block_keys.dtype == DType::kF32 || block_keys.dtype == DType::kBF16),
           "tenstorrent kQwen4ExpQsaCompress: float in, f32/bf16 out");
  VT_CHECK(raw_keys.IsContiguous() && block_keys.IsContiguous() &&
               k_norm_weight.IsContiguous() && cos.IsContiguous() &&
               sin.IsContiguous(),
           "tenstorrent kQwen4ExpQsaCompress: contiguous required");
  const bool tile_ok = (d % 32 == 0) && (rot == 0 || half % 32 == 0);
  if (nb > 0 && tile_ok) {
    MeshDevice& device = SharedMeshDevice();
    const uint32_t du = static_cast<uint32_t>(d);
    const uint32_t nbu = static_cast<uint32_t>(nb);
    const uint32_t cru = static_cast<uint32_t>(cr);
    const uint32_t rotu = static_cast<uint32_t>(rot);
    const uint32_t halfu = static_cast<uint32_t>(half);
    const bool round = args.round_intermediates_to_bf16;

    ttnn::Tensor raw = NormalizeDevF32Tile(EnsureDevice2D(raw_keys, device),
                                          static_cast<uint32_t>(num_keys), du);
    // The pool is a strided row window per tap, accumulated in the CPU
    // reference's own order: dim-0 slices are exact at this pin, and a
    // non-last-dim reduction of the 3D reshape is not (it moved the result by
    // ~0.6%, measured). Tap i is rows i, i+CR, ... in block order.
    const auto tap = [&raw, num_keys, du, cru](int64_t i) {
      return ttnn::slice(raw,
                         ttsl::SmallVector<uint32_t>{static_cast<uint32_t>(i), 0},
                         ttsl::SmallVector<uint32_t>{static_cast<uint32_t>(num_keys), du},
                         ttsl::SmallVector<uint32_t>{cru, 1});
    };
    ttnn::Tensor pooled = tap(0);
    for (int64_t i = 1; i < cr; ++i) pooled = ttnn::add(pooled, tap(i));
    pooled = ttnn::divide(pooled, static_cast<float>(cr));
    if (round) pooled = RoundViaBf16(std::move(pooled));

    ttnn::Tensor out = DevGroupedRmsNorm(std::move(pooled), k_norm_weight, nbu, du,
                                        du, /*gemma=*/true, args.eps, device);
    if (round) out = RoundViaBf16(std::move(out));

    if (rot > 0) {
      EnsureHost(cos);
      EnsureHost(sin);
      std::vector<float> ch(static_cast<size_t>(nb * rot));
      std::vector<float> sh(static_cast<size_t>(nb * rot));
      for (int64_t b = 0; b < nb; ++b) {
        for (int64_t i = 0; i < rot; ++i) {
          ch[static_cast<size_t>(b * rot + i)] =
              LoadElemF32(cos, (b * cr) * rot + i);
          sh[static_cast<size_t>(b * rot + i)] =
              LoadElemF32(sin, (b * cr) * rot + i);
        }
      }
      ttnn::Tensor dev_cos = UploadF32Tile(ch, nbu, rotu, device);
      ttnn::Tensor dev_sin = UploadF32Tile(sh, nbu, rotu, device);
      const auto cut = [nbu](const ttnn::Tensor& t, uint32_t lo, uint32_t hi) {
        return ttnn::slice(t, ttsl::SmallVector<uint32_t>{0, lo},
                           ttsl::SmallVector<uint32_t>{nbu, hi},
                           ttsl::SmallVector<uint32_t>{1, 1});
      };
      const ttnn::Tensor x1 = cut(out, 0, halfu);
      const ttnn::Tensor x2 = cut(out, halfu, rotu);
      const ttnn::Tensor c1 = cut(dev_cos, 0, halfu);
      const ttnn::Tensor c2 = cut(dev_cos, halfu, rotu);
      const ttnn::Tensor s1 = cut(dev_sin, 0, halfu);
      const ttnn::Tensor s2 = cut(dev_sin, halfu, rotu);
      const auto prod = [round](ttnn::Tensor a, ttnn::Tensor b) {
        ttnn::Tensor p = ttnn::multiply(std::move(a), std::move(b));
        return round ? RoundViaBf16(std::move(p)) : p;
      };
      const auto plus = [round](ttnn::Tensor a, ttnn::Tensor b) {
        ttnn::Tensor s = ttnn::add(std::move(a), std::move(b));
        return round ? RoundViaBf16(std::move(s)) : s;
      };
      const auto minus = [round](ttnn::Tensor a, ttnn::Tensor b) {
        ttnn::Tensor s = ttnn::subtract(std::move(a), std::move(b));
        return round ? RoundViaBf16(std::move(s)) : s;
      };
      // The CPU reference's per-element form, in its own order: the first half
      // pairs with the second, the second with the first, and each product is
      // rounded before the sum when the flag is set.
      // NeoX rotate_half: the FIRST half subtracts its partner, the second
      // half adds it (cpu_qwen4_exp_qsa.cpp `rot_src` is `-normed[d+half]` for
      // d < half). The product is rounded before the sum on the round arm.
      std::vector<ttnn::Tensor> parts{minus(prod(x1, c1), prod(x2, s1)),
                                     plus(prod(x2, c2), prod(x1, s2))};
      if (rot < d) parts.push_back(cut(out, rotu, du));
      out = ttnn::concat(parts, /*dim=*/1);
    }

    out = ttnn::typecast(std::move(out), block_keys.dtype == DType::kBF16
                                             ? ttnn::DataType::BFLOAT16
                                             : ttnn::DataType::FLOAT32);
    CommitDevice2D(block_keys, std::move(out));
    return;
  }

  EnsureHost(raw_keys);
  EnsureHost(k_norm_weight);
  EnsureHost(cos);
  EnsureHost(sin);
  auto cpu_fn = reinterpret_cast<Qwen4ExpQsaCompressFn>(
      GetOp(OpId::kQwen4ExpQsaCompress, DeviceType::kCPU));
  VT_CHECK(cpu_fn != nullptr,
           "tenstorrent kQwen4ExpQsaCompress: the CPU reference is not registered");
  cpu_fn(q, block_keys, raw_keys, k_norm_weight, cos, sin, args);
  CommitHost(block_keys);
}

// kDsaIndexerLogits (cpu_dsa_indexer.cpp DsaIndexerLogitsKernel is the
// executable reference): fold[t,h] = w*[q_scale]*softmax_scale*n_head_scale,
// then logit[t,s] = sum_h fold[t,h] * ReLU(q[t,h,:] . k[s,:]) inside
// [win_start[t], win_end[t]) and -inf outside. Composed as one transposed
// matmul ([T*H,D] x [S,D]^T), ReLU, the 3D fold broadcast, a head sum, and the
// window mask as an additive [T,S] of 0 / -inf (which reproduces the
// reference's pre-filled row exactly: a finite value plus -inf is -inf).
void DsaIndexerLogitsKernel(Queue& q, Tensor& logits, const Tensor& q_states,
                            const Tensor& k, const Tensor& weights,
                            const Tensor& win_start, const Tensor& win_end,
                            const DsaIndexerLogitsArgs& args) {
  TT_OP_TRACE("DsaIndexerLogits");
  VT_CHECK(q_states.rank == 3 && k.rank == 2 && logits.rank == 2 &&
               weights.rank == 2 && win_start.rank == 1 && win_end.rank == 1,
           "tenstorrent kDsaIndexerLogits: q [T,H,D], k [S,D], logits [T,S], "
           "weights [T,H], win_start/win_end [T]");
  const int64_t t = q_states.shape[0];
  const int64_t h = q_states.shape[1];
  const int64_t d = q_states.shape[2];
  const int64_t s = k.shape[0];
  VT_CHECK(t > 0 && h > 0 && d > 0 && s > 0,
           "tenstorrent kDsaIndexerLogits: dimensions must be > 0");
  VT_CHECK(k.shape[1] == d && weights.shape[0] == t && weights.shape[1] == h &&
               logits.shape[0] == t && logits.shape[1] == s &&
               win_start.shape[0] == t && win_end.shape[0] == t,
           "tenstorrent kDsaIndexerLogits: shape mismatch");
  VT_CHECK(logits.dtype == DType::kF32 &&
               win_start.dtype == DType::kI32 && win_end.dtype == DType::kI32,
           "tenstorrent kDsaIndexerLogits: f32 logits, i32 windows");
  // The FP8 indexer cache's raw E4M3 rows are staged on the HOST: this pin has
  // no device FP8 compute, so the arm passes the DECODED f32/bf16 values plus
  // the row scales as args.k_scale (the decoded-equivalent contract the CPU
  // kernel records beside LoadKeyFloat). Device FP8 compute is Owed
  // (nemochonk-nano-tt-w8-fp8-arms ## Owed).
  VT_CHECK(k.dtype != DType::kI8,
           "tenstorrent kDsaIndexerLogits: the E4M3 K rows are staged on the host — "
           "pass the decoded values and the row scales as args.k_scale (device FP8 "
           "compute is Owed)");
  VT_CHECK(IsFloatDType(q_states.dtype) && k.dtype == q_states.dtype &&
               weights.dtype == q_states.dtype,
           "tenstorrent kDsaIndexerLogits: q/k/weights share one float dtype");
  VT_CHECK(args.softmax_scale > 0.0f && args.n_head_scale > 0.0f,
           "tenstorrent kDsaIndexerLogits: softmax_scale and n_head_scale must be > 0");
  const bool contiguous_ok =
      q_states.IsContiguous() && k.IsContiguous() && weights.IsContiguous() &&
      logits.IsContiguous() && win_start.IsContiguous() && win_end.IsContiguous() &&
      (args.q_scale == nullptr || args.q_scale->IsContiguous()) &&
      (args.k_scale == nullptr || args.k_scale->IsContiguous());
  if (contiguous_ok) {
    MeshDevice& device = SharedMeshDevice();
    const uint32_t tu = static_cast<uint32_t>(t);
    const uint32_t hu = static_cast<uint32_t>(h);
    const uint32_t du = static_cast<uint32_t>(d);
    const uint32_t su = static_cast<uint32_t>(s);
    const uint32_t thu = static_cast<uint32_t>(t * h);

    ttnn::Tensor dev_q = NormalizeDevF32Tile(
        EnsureDevice2D(q_states.View({t * h, d}), device), thu, du);
    ttnn::Tensor dev_k =
        NormalizeDevF32Tile(EnsureDevice2D(k, device), su, du);
    ttnn::Tensor scores = ttnn::operations::matmul::matmul(
        dev_q, dev_k, /*transpose_a=*/false, /*transpose_b=*/true,
        /*memory_config=*/std::nullopt,
        std::optional<ttnn::DataType>(ttnn::DataType::FLOAT32),
        /*program_config=*/std::nullopt, /*activation=*/std::nullopt,
        F32AccKernelConfig());
    scores = ttnn::relu(scores);  // [T*H, S]

    ttnn::Tensor dev_w =
        NormalizeDevF32Tile(EnsureDevice2D(weights, device), tu, hu);
    if (args.q_scale != nullptr) {
      VT_CHECK(args.q_scale->rank == 2 && args.q_scale->shape[0] == t &&
                   args.q_scale->shape[1] == h &&
                   args.q_scale->dtype == DType::kF32,
               "tenstorrent kDsaIndexerLogits: q_scale must be f32 [T,H]");
      ttnn::Tensor dev_qs = NormalizeDevF32Tile(
          EnsureDevice2D(*args.q_scale, device), tu, hu);
      dev_w = ttnn::multiply(dev_w, dev_qs);
    }
    dev_w = ttnn::multiply(dev_w, args.softmax_scale * args.n_head_scale);

    ttnn::Tensor s3 = ttnn::reshape(scores, ttnn::Shape({tu, hu, su}));
    ttnn::Tensor f3 = ttnn::reshape(dev_w, ttnn::Shape({tu, hu, 1}));
    ttnn::Tensor acc = ttnn::sum(ttnn::multiply(s3, f3),
                                ttsl::SmallVector<int>{1}, /*keepdim=*/true);
    acc = ttnn::reshape(acc, ttnn::Shape({tu, su}));
    if (args.k_scale != nullptr) {
      VT_CHECK(args.k_scale->rank == 1 && args.k_scale->shape[0] == s &&
                   args.k_scale->dtype == DType::kF32,
               "tenstorrent kDsaIndexerLogits: k_scale must be f32 [num_keys]");
      // Applied BEFORE the mask add: a zero scale must yield a -inf window
      // entry (0 + -inf), never the NaN that -inf * 0 would store.
      EnsureHost(*args.k_scale);
      const float* ks = args.k_scale->Ptr<float>();
      ttnn::Tensor dev_ks = UploadF32Tile(std::vector<float>(ks, ks + s), 1, su, device);
      acc = ttnn::multiply(acc, dev_ks);  // [T,S] * [1,S] broadcast
    }

    EnsureHost(win_start);
    EnsureHost(win_end);
    const int32_t* ws = win_start.Ptr<int32_t>();
    const int32_t* we = win_end.Ptr<int32_t>();
    std::vector<float> mask(static_cast<size_t>(t * s));
    for (int64_t row = 0; row < t; ++row) {
      const int64_t s0 = std::max<int64_t>(0, ws[row]);
      const int64_t s1 = std::min<int64_t>(s, we[row]);
      for (int64_t col = 0; col < s; ++col) {
        mask[static_cast<size_t>(row * s + col)] =
            (col >= s0 && col < s1) ? 0.0f
                                   : -std::numeric_limits<float>::infinity();
      }
    }
    ttnn::Tensor dev_mask = UploadF32Tile(mask, tu, su, device);
    ttnn::Tensor res = ttnn::add(acc, dev_mask);
    CommitDevice2D(logits, std::move(res));
    return;
  }

  EnsureHost(q_states);
  EnsureHost(k);
  EnsureHost(weights);
  EnsureHost(win_start);
  EnsureHost(win_end);
  if (args.q_scale != nullptr) EnsureHost(*args.q_scale);
  if (args.k_scale != nullptr) EnsureHost(*args.k_scale);
  auto cpu_fn = reinterpret_cast<DsaIndexerLogitsFn>(
      GetOp(OpId::kDsaIndexerLogits, DeviceType::kCPU));
  VT_CHECK(cpu_fn != nullptr,
           "tenstorrent kDsaIndexerLogits: the CPU reference is not registered");
  cpu_fn(q, logits, q_states, k, weights, win_start, win_end, args);
  CommitHost(logits);
}

// kDsaTopkSelect (cpu_dsa_indexer.cpp DsaTopkSelectKernel is the executable
// reference). The SELECTION is control flow with an exact tie rule
// (ties-to-lower-index) and an ascending emission, not a tensor expression: at
// this pin the only device top-k is topk_large_indices, which requires a bf16
// input and k a multiple of 16 and leaves ties to the substrate, so it cannot
// reproduce an f32 selection. The arm therefore stages the selection on the
// host: the device logits are read back once and the REGISTERED CPU reference
// decides. A device selection is OWED, not silently claimed (spec Owed).
void DsaTopkSelectKernel(Queue& q, Tensor& indices, Tensor& counts,
                         const Tensor& logits, const Tensor& win_start,
                         const Tensor& win_end) {
  TT_OP_TRACE("DsaTopkSelect");
  VT_CHECK(indices.rank == 2 && counts.rank == 1 && logits.rank == 2 &&
               win_start.rank == 1 && win_end.rank == 1,
           "tenstorrent kDsaTopkSelect: indices [T,K], counts [T], logits [T,S]");
  VT_CHECK(indices.dtype == DType::kI32 && counts.dtype == DType::kI32 &&
               win_start.dtype == DType::kI32 && win_end.dtype == DType::kI32 &&
               logits.dtype == DType::kF32,
           "tenstorrent kDsaTopkSelect: i32 indices/counts/windows, f32 logits");
  EnsureHost(logits);
  EnsureHost(win_start);
  EnsureHost(win_end);
  auto cpu_fn = reinterpret_cast<DsaTopkSelectFn>(
      GetOp(OpId::kDsaTopkSelect, DeviceType::kCPU));
  VT_CHECK(cpu_fn != nullptr,
           "tenstorrent kDsaTopkSelect: the CPU reference is not registered");
  cpu_fn(q, indices, counts, logits, win_start, win_end);
  CommitHost(indices);
  CommitHost(counts);
}

// kMoeRouterTopK: the MoE router's top-k, renormalization and (optional) expert
// bias correction, reached through the shared MoE seam (`qwen3_5.cpp:6849` and
// seven more sites). The device arm is the HOST SELECTION, for the same reason
// kDsaTopkSelect above takes it: the only device top-k at this pin is bf16 and
// tie-unspecified, while the router's emission order and its tie rule are part
// of the output the experts are scattered by. The CPU reference is the
// registered kernel, so the two arms cannot drift. An exact f32 device
// selection is owed (the same debt the W4 top-k carries).
void MoeRouterTopKTenstorrent(Queue& q, Tensor& weights, Tensor& indices,
                              const Tensor& logits,
                              const MoeRouterTopKArgs& args,
                              const Tensor* bias) {
  TT_OP_TRACE("MoeRouterTopK");
  EnsureHost(logits);
  if (bias != nullptr) EnsureHost(*bias);
  auto cpu_fn = reinterpret_cast<MoeRouterTopKFn>(
      GetOp(OpId::kMoeRouterTopK, DeviceType::kCPU));
  VT_CHECK(cpu_fn != nullptr,
           "tenstorrent kMoeRouterTopK: the CPU reference is not registered");
  cpu_fn(q, weights, indices, logits, args, bias);
  CommitHost(weights);
  CommitHost(indices);
}

// ---- Qwen4-EXP QSA gather consumer (W5) -------------------------------------
// kQwen4ExpQsaGatherAttention (qwen4_exp_qsa_block.cpp:484;
// cpu_qwen4_exp_qsa.cpp Qwen4ExpQsaGatherAttentionKernel is the executable
// reference): dense GQA over ONLY the gathered rows, batched over query
// tokens, with the softmax denominator accumulated SERIALLY ASCENDING.
//
// WHAT RUNS ON THE DEVICE: THE ADDRESS GATHER. For each query token the block
// ids expand to raw positions -- selected block b IS [CR*b, CR*b+CR), plus the
// always-attended ragged tail -- and each position resolves to a row of the
// cache. The union of those rows, and only they, is pulled off the device with
// ONE ttnn::embedding over the cache flattened to [rows*HKV, DH], so the D2H
// traffic is proportional to the attended set and not to kv_len. That is the
// long-context lever the op exists for, and it is why a dense mask over the
// cache was rejected (llama.cpp #27739: a sparse MASK costs what dense
// attention costs).
//
// WHAT RUNS ON THE HOST: THE SERIAL FOLD. The denominator's ascending order is
// the property the softmax probe exists to measure, and no ttnn reduction at
// this pin preserves it (`ttnn::sum` is a tree; a reassociated fold passed
// every committed suite before the probe landed). The gathered rows are
// therefore folded in the reference's order on the host, exactly as the
// reference does, and `keys_visited` counts that fold's key-row reads (two
// softmax passes per query head) -- the reference's own number. A device fold
// that keeps the reduction resident is OWED (spec `## Owed`).
//
// A PAGED cache (args.kv_block_table) is served by the host arm: its K/V are
// strided rank-4 views with no flat 2D device shadow to gather from, so the
// rows are read at the reference's addresses from the host-authoritative
// cache. That device gather is OWED too.
//
// THE DEVICE GATHER IS EXACT ONLY WHERE THE SHADOW IS. At this pin a staged
// f32 operand's device shadow is BF16 (EnsureDevice2D stages through
// UploadRowsBf16), so a gathered value is the bf16 rounding of the host one.
// The test feeds bf16-grid values, where that rounding is the identity, and
// the fold is then bit-identical to the CPU arm.
namespace {
bool HasCurrentDeviceShadow(const Tensor& t) {
  std::lock_guard<std::mutex> g(SlotMutex());
  BufferSlot* s = FindSlot(t.data);
  return s != nullptr && s->device_current && s->device.has_value();
}

// Pull `rows` (ascending, unique flat row indices) out of a device-resident
// [rows_total, cols] view with one ttnn::embedding. Returns rows.size() * cols
// host values in the same order, or empty when the view has no current device
// shadow (the caller then reads the host bytes).
std::vector<float> GatherRowsFromDevice(const Tensor& table2d,
                                        const std::vector<uint32_t>& rows) {
  if (rows.empty() || !HasCurrentDeviceShadow(table2d)) return {};
  MeshDevice& device = SharedMeshDevice();
  ttnn::Tensor dev_table = EnsureDevice2D(table2d, device);
  if (dev_table.layout() != ttnn::Layout::TILE)
    dev_table = ttnn::to_layout(dev_table, ttnn::Layout::TILE);
  ttnn::Tensor dev_ids = ttnn::Tensor::from_vector<uint32_t>(
      rows, SpecOf(tt::tt_metal::Shape({static_cast<uint32_t>(rows.size())}),
                   ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR),
      &device);
  ttnn::Tensor dev_out =
      ttnn::embedding(dev_ids, dev_table, /*pad_token=*/std::nullopt,
                      /*layout=*/ttnn::Layout::TILE);
  ttnn::Tensor host = dev_out.cpu(/*blocking=*/true);
  return host.to_vector<float>();
}
}  // namespace

void Qwen4ExpQsaGatherAttentionKernel(Queue&, Tensor& out, const Tensor& query,
                                      const Tensor& key, const Tensor& value,
                                      const Tensor& block_ids,
                                      const Tensor& kv_lens,
                                      const Qwen4ExpQsaAttnArgs& args) {
  TT_OP_TRACE("Qwen4ExpQsaGatherAttention");
  VT_CHECK(args.scale > 0.0f,
           "tenstorrent kQwen4ExpQsaGatherAttention: scale must be > 0");
  VT_CHECK(args.compress_ratio > 0,
           "tenstorrent kQwen4ExpQsaGatherAttention: compress_ratio must be > 0");
  VT_CHECK(query.rank == 3 && out.rank == 3 && block_ids.rank == 2 &&
               kv_lens.rank == 1,
           "tenstorrent kQwen4ExpQsaGatherAttention: query/out rank-3, "
           "block_ids rank-2, kv_lens rank-1");
  const int64_t T = query.shape[0];
  const int64_t HQ = query.shape[1];
  const int64_t DH = query.shape[2];
  VT_CHECK(out.shape[0] == T && out.shape[1] == HQ && out.shape[2] == DH &&
               block_ids.shape[0] == T && kv_lens.shape[0] == T,
           "tenstorrent kQwen4ExpQsaGatherAttention: shape mismatch");
  VT_CHECK(block_ids.dtype == DType::kI32 && kv_lens.dtype == DType::kI32,
           "tenstorrent kQwen4ExpQsaGatherAttention: block_ids/kv_lens must be i32");
  const bool paged = args.kv_block_table != nullptr;
  VT_CHECK(paged ? (key.rank == 4 && value.rank == 4)
                 : (key.rank == 3 && value.rank == 3),
           "tenstorrent kQwen4ExpQsaGatherAttention: contiguous K/V are rank-3, "
           "paged K/V are rank-4");
  const int64_t HKV = key.shape[paged ? 2 : 1];
  VT_CHECK(HKV > 0 && HQ % HKV == 0,
           "tenstorrent kQwen4ExpQsaGatherAttention: GQA ratio");
  const int64_t page_size = args.kv_block_size;
  const int32_t* pages =
      paged ? args.kv_block_table->Ptr<int32_t>() : nullptr;
  const int64_t num_pages_named =
      paged ? args.kv_block_table->shape[1] : 0;
  const int64_t max_kv = paged ? num_pages_named * page_size : key.shape[0];
  const int64_t topk = block_ids.shape[1];
  const int64_t CR = args.compress_ratio;
  const int64_t groups = HQ / HKV;
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();

  EnsureHost(query);
  EnsureHost(block_ids);
  EnsureHost(kv_lens);
  if (paged) {
    VT_CHECK(page_size > 0,
             "tenstorrent kQwen4ExpQsaGatherAttention: kv_block_size must be > 0 "
             "when kv_block_table is set");
    EnsureHost(*args.kv_block_table);
    EnsureHost(key);
    EnsureHost(value);
  }
  const int32_t* ids = block_ids.Ptr<int32_t>();
  const int32_t* lens = kv_lens.Ptr<int32_t>();

  // The reference's one address, mirroring vLLM's paged read
  // (block = block_table[j / block_size], offset = j % block_size).
  auto RowBase = [&](const Tensor& c, int64_t p, int64_t kvh) -> int64_t {
    if (!paged) return (p * HKV + kvh) * DH;
    const int64_t page = pages[p / page_size];
    VT_CHECK(page >= 0 && page < c.shape[0],
             "tenstorrent kQwen4ExpQsaGatherAttention: kv_block_table names "
             "physical page " + std::to_string(page) + ", outside the " +
                 std::to_string(c.shape[0]) + " pages the cache holds");
    return page * c.stride[0] + (p % page_size) * c.stride[1] + kvh * c.stride[2];
  };

  // THE EXPANSION, exactly the reference's: ascending block ids, each expanded
  // to ADDRESSES, then the always-attended ragged tail.
  std::vector<std::vector<int64_t>> sels(static_cast<size_t>(T));
  for (int64_t t = 0; t < T; ++t) {
    const int64_t kv_len = lens[t];
    VT_CHECK(kv_len >= 0 && kv_len <= max_kv,
             "tenstorrent kQwen4ExpQsaGatherAttention: kv_lens[" +
                 std::to_string(t) + "] is " + std::to_string(kv_len) +
                 ", past the " + std::to_string(max_kv) + " rows the cache holds");
    const int64_t complete = kv_len / CR;
    std::vector<int64_t>& sel = sels[static_cast<size_t>(t)];
    int64_t prev = -1;
    for (int64_t j = 0; j < topk; ++j) {
      const int64_t b = ids[t * topk + j];
      if (b < 0) break;
      VT_CHECK(b > prev && b < complete,
               "tenstorrent kQwen4ExpQsaGatherAttention: selected block " +
                   std::to_string(b) + " for query token " + std::to_string(t) +
                   " must be ASCENDING and inside the " + std::to_string(complete) +
                   " COMPLETE blocks visible at kv_len " + std::to_string(kv_len));
      prev = b;
      for (int64_t i = 0; i < CR; ++i) sel.push_back(b * CR + i);
    }
    for (int64_t p = complete * CR; p < kv_len; ++p) sel.push_back(p);
    VT_CHECK(!sel.empty() || kv_len == 0,
             "tenstorrent kQwen4ExpQsaGatherAttention: a causal query attends at "
             "least itself");
  }

  // THE DEVICE GATHER: the union of every (position, kv head) row any query
  // needs, once per cache. Ascending and unique so the fold can binary-search
  // its slot; the embedding preserves the requested order.
  std::vector<uint32_t> rows;
  std::vector<float> k_gathered, v_gathered;
  if (!paged) {
    for (const std::vector<int64_t>& sel : sels)
      for (int64_t p : sel)
        for (int64_t g = 0; g < HKV; ++g)
          rows.push_back(static_cast<uint32_t>(p * HKV + g));
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    const Tensor k2 = key.View({max_kv * HKV, DH});
    const Tensor v2 = value.View({max_kv * HKV, DH});
    k_gathered = GatherRowsFromDevice(k2, rows);
    v_gathered = GatherRowsFromDevice(v2, rows);
    if (k_gathered.empty()) EnsureHost(key);
    if (v_gathered.empty()) EnsureHost(value);
  }
  // The gathered slot of flat row `idx`, or -1 when that cache stayed on host.
  auto SlotOf = [&rows](int64_t idx) -> int64_t {
    const auto it = std::lower_bound(rows.begin(), rows.end(),
                                    static_cast<uint32_t>(idx));
    return (it != rows.end() && *it == static_cast<uint32_t>(idx))
               ? static_cast<int64_t>(it - rows.begin())
               : -1;
  };
  auto KAt = [&](int64_t p, int64_t kvh, int64_t d) -> float {
    if (!k_gathered.empty()) {
      const int64_t s = SlotOf(p * HKV + kvh);
      VT_CHECK(s >= 0, "tenstorrent kQwen4ExpQsaGatherAttention: gathered K slot");
      return k_gathered[static_cast<size_t>(s * DH + d)];
    }
    return LoadElemF32(key, RowBase(key, p, kvh) + d);
  };
  auto VAt = [&](int64_t p, int64_t kvh, int64_t d) -> float {
    if (!v_gathered.empty()) {
      const int64_t s = SlotOf(p * HKV + kvh);
      VT_CHECK(s >= 0, "tenstorrent kQwen4ExpQsaGatherAttention: gathered V slot");
      return v_gathered[static_cast<size_t>(s * DH + d)];
    }
    return LoadElemF32(value, RowBase(value, p, kvh) + d);
  };

  // THE KEY-ROW READ COUNT, taken AT the read: two softmax passes over the
  // gathered rows, per query head. The reference's own number.
  int64_t reads = 0;
  std::vector<float> qrow(static_cast<size_t>(DH));
  std::vector<float> acc(static_cast<size_t>(DH));
  // THE ROW IS RESOLVED ONCE PER ROW, NOT ONCE PER ELEMENT. `RowBase` derives a
  // row from the page table (a division, a bounds check, the per-head stride) and
  // the fold below reads that ONE row `DH` times in a row. Hoisting it out of the
  // `d` loop is pure addressing: the bytes read, their conversion and the
  // ascending accumulation order are unchanged.
  // The dots pass 1 produces, one per selected row, kept for pass 2. The two
  // passes compute the SAME dot from the same operands in the same order, so
  // the second one is redundant: reusing the float changes no value, and the
  // read counter still charges the reference's second key-row pass (it is the
  // op's output contract, not this kernel's I/O).
  std::vector<float> dots;
  for (int64_t t = 0; t < T; ++t) {
    const std::vector<int64_t>& sel = sels[static_cast<size_t>(t)];
    for (int64_t h = 0; h < HQ; ++h) {
      const int64_t kvh = h / groups;
      for (int64_t d = 0; d < DH; ++d)
        qrow[static_cast<size_t>(d)] = LoadElemF32(query, (t * HQ + h) * DH + d);
      // Pass 1: the max over the gathered rows only.
      float m = kNegInf;
      dots.resize(sel.size());
      for (size_t i = 0; i < sel.size(); ++i) {
        const int64_t p = sel[i];
        ++reads;
        float dot = 0.0f;
        if (k_gathered.empty()) {
          const int64_t kb = RowBase(key, p, kvh);
          for (int64_t d = 0; d < DH; ++d)
            dot += qrow[static_cast<size_t>(d)] * LoadElemF32(key, kb + d);
        } else {
          for (int64_t d = 0; d < DH; ++d)
            dot += qrow[static_cast<size_t>(d)] * KAt(p, kvh, d);
        }
        dots[i] = dot;
        m = std::max(m, dot * args.scale);
      }
      // Pass 2: the weights and the value reduction, ascending. The probe
      // stores `w` as produced and `denom` once finished: it changes no
      // arithmetic, so the order a caller checks is the order this loop runs.
      const int64_t probe_pair = t * HQ + h;
      float denom = 0.0f;
      std::fill(acc.begin(), acc.end(), 0.0f);
      int64_t probe_s = 0;
      for (size_t i = 0; i < sel.size(); ++i) {
        const int64_t p = sel[i];
        ++reads;
        const float w = std::exp(dots[i] * args.scale - m);
        if (args.softmax_probe_weights != nullptr &&
            probe_s < args.softmax_probe_stride) {
          args.softmax_probe_weights[probe_pair * args.softmax_probe_stride +
                                     probe_s] = w;
        }
        ++probe_s;
        denom += w;
        if (v_gathered.empty()) {
          const int64_t vb = RowBase(value, p, kvh);
          for (int64_t d = 0; d < DH; ++d)
            acc[static_cast<size_t>(d)] += w * LoadElemF32(value, vb + d);
        } else {
          for (int64_t d = 0; d < DH; ++d)
            acc[static_cast<size_t>(d)] += w * VAt(p, kvh, d);
        }
      }
      if (args.softmax_probe_denom != nullptr)
        args.softmax_probe_denom[probe_pair] = denom;
      for (int64_t d = 0; d < DH; ++d)
        StoreElemF32(out, (t * HQ + h) * DH + d,
                     acc[static_cast<size_t>(d)] / denom);
    }
  }
  if (args.keys_visited != nullptr) *args.keys_visited = reads;
  CommitHost(out);
}


// ---- GDN prefill op set (BACKEND-TENSTORRENT-GDN W1) -------------------------
// kL2Norm / kRmsNormGated / kCausalConv1dFwd / kGdnPrefill: the op chain the
// Qwen3.5-family GDN layer issues in prefill. The CPU f32 arm (cpu_ops.cpp
// GdnPrefillKernel / CausalConv1dFwdKernel / L2NormKernel / RmsNormGatedKernel)
// is the correctness oracle; the tt-metal substrate is the implementation.
// Device-composed: kL2Norm (square → row-sum → rsqrt → scale, bf16 tiles),
// kRmsNormGated (ttnn::rms_norm + silu/sigmoid gate eltwise), kGdnPrefill
// (ttnn::transformer::chunk_gated_delta_rule behind a varlen→dense adapter).
// Host-staged in W1: kCausalConv1dFwd (the varlen window build + rolling
// conv_state writeback is pure data movement at these shapes; the conv-state
// device shadow that would make a composed path win is W2's decode work).
}  // namespace

namespace {
struct Registrar {
  Registrar() {
    // VT_TT_DISABLE=1: the same registration opt-out the backend registrar
    // takes (tenstorrent_backend.cpp). The probe opens and starts the device,
    // which a held card refuses (UmdException in map_host_mem_channels,
    // observed 2026-12-28); skipping the registration keeps every
    // TenstorrentPresent()-gated case on its skip contract and lets the
    // host-staged tests run without touching the device.
    if (std::getenv("VT_TT_DISABLE") != nullptr) return;
    if (!DeviceAvailable()) return;
    RegisterOp(OpId::kMatmul, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<MatmulFn>(&MatmulKernel)));
    RegisterOp(OpId::kMatmulBT, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<MatmulFn>(&MatmulBTKernel)));
    RegisterOp(OpId::kAdd, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<AddFn>(&AddKernel)));
    RegisterOp(OpId::kRelu, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<ReluFn>(&ReluKernel)));
    RegisterOp(OpId::kClampSquareRelu, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(
                   static_cast<ClampSquareReluFn>(&ClampSquareReluKernel)));
    RegisterOp(OpId::kEmbedding, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<EmbeddingFn>(&EmbeddingKernel)));
    // TT-EMBED-DUAL-RESIDENCY: the SAME kernel serves the block-quant table
    // (it branches on IsBlockQuant and decodes the gathered rows), so
    // registering it under the quant id is what makes the TT block-gather
    // capability VISIBLE to OpRegistered — which is how the GGUF residency
    // policy stops expanding the tied table to a bf16 twin. Same shape as the
    // CPU's registration (cpu_ops.cpp:4657-4663).
    RegisterOp(OpId::kEmbeddingQuant, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<EmbeddingFn>(&EmbeddingKernel)));
    RegisterOp(OpId::kKeepQuantDecode, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<KeepQuantDecodeFn>(&KeepQuantDecodeKernel)));
    RegisterOp(OpId::kMatmulBTQuant, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<MatmulFn>(&MatmulBTQuantKernel)));
    RegisterOp(OpId::kMatmulBTQuantGrouped, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<MatmulBTQuantGroupedFn>(
                   &MatmulBTQuantGroupedKernel)));
    RegisterOp(OpId::kLayerNorm, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<LayerNormFn>(&LayerNormKernel)));
    RegisterOp(OpId::kRmsNorm, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<RmsNormFn>(&RmsNormKernel)));
    RegisterOp(OpId::kSiluAndMul, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<SiluAndMulFn>(&SiluAndMulKernel)));
    RegisterOp(OpId::kMoeSiluMul, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<MoeSiluMulFn>(&MoeSiluMulKernel)));
    RegisterOp(OpId::kMoeCombine, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(
                   static_cast<MoeCombineFn>(&MoeCombineKernel)));
    RegisterOp(OpId::kSharedExpertGate, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<SharedExpertGateFn>(
                   &SharedExpertGateTenstorrent)));
    RegisterOp(OpId::kSigmoidBiasTopK, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(
                   static_cast<SigmoidBiasTopKFn>(&SigmoidBiasTopKKernel)));
    RegisterOp(OpId::kMoeRouterTopK, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(
                   static_cast<MoeRouterTopKFn>(&MoeRouterTopKTenstorrent)));
    RegisterOp(OpId::kCastBf16, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<CastBf16Fn>(&CastBf16Kernel)));
    RegisterOp(OpId::kCastF32, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<CastF32Fn>(&CastF32Kernel)));
    RegisterOp(OpId::kIndexSelect, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<IndexSelectFn>(&IndexSelectKernel)));
    RegisterOp(OpId::kIndexCopy, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<IndexCopyFn>(&IndexCopyKernel)));
    RegisterOp(OpId::kDFlashGroupedConv, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<DFlashGroupedConvFn>(
                   &DFlashGroupedConvKernel)));
    RegisterOp(OpId::kRopeNeox, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<RopeFn>(&RopeNeoxKernel)));
    RegisterOp(OpId::kRopeCosSinCache, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<RopeCosSinCacheFn>(&RopeCosSinCacheKernel)));
    RegisterOp(OpId::kRopeFromCache, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<RopeFromCacheFn>(&RopeFromCacheKernel)));
    RegisterOp(OpId::kQkvSplit, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<QkvSplitFn>(&QkvSplitKernel)));
    RegisterOp(OpId::kMulScalar, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<MulScalarFn>(&MulScalarKernel)));
    RegisterOp(OpId::kAttnGateSplit, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(
                   static_cast<AttnGateSplitFn>(&AttnGateSplitKernel)));
    RegisterOp(OpId::kVHeadPermute, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(
                   static_cast<VHeadPermuteFn>(&VHeadPermuteKernel)));
    RegisterOp(OpId::kRmsNormGroup, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(
                   static_cast<RmsNormGroupFn>(&RmsNormGroupKernel)));
    RegisterOp(OpId::kQwen4ExpGatedResidual, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<Qwen4ExpGatedResidualFn>(
                   &Qwen4ExpGatedResidualKernel)));
    RegisterOp(OpId::kQwen4ExpGatedResidualWriteBack, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(
                   static_cast<Qwen4ExpGatedResidualWriteBackFn>(
                       &Qwen4ExpGatedResidualWriteBackKernel)));
    RegisterOp(OpId::kQwen4ExpPleGate, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<Qwen4ExpPleGateFn>(
                   &Qwen4ExpPleGateKernel)));
    RegisterOp(OpId::kQwen4ExpPleConv, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<Qwen4ExpPleConvFn>(
                   &Qwen4ExpPleConvKernel)));
    RegisterOp(OpId::kBatchedMatmul, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(
                   static_cast<BatchedMatmulFn>(&BatchedMatmulKernel)));
    RegisterOp(OpId::kQwen4ExpQsaCompress, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<Qwen4ExpQsaCompressFn>(
                   &Qwen4ExpQsaCompressKernel)));
    RegisterOp(OpId::kDsaIndexerLogits, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<DsaIndexerLogitsFn>(
                   &DsaIndexerLogitsKernel)));
    RegisterOp(OpId::kDsaTopkSelect, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<DsaTopkSelectFn>(
                   &DsaTopkSelectKernel)));
    RegisterOp(OpId::kDsaSparseSdpa, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<DsaSparseSdpaFn>(
                   &tenstorrent::DsaSparseSdpaKernelEntry)));
    RegisterOp(OpId::kDsaSparseSdpaDecode, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<DsaSparseSdpaFn>(
                   &tenstorrent::DsaSparseSdpaDecodeKernelEntry)));
    RegisterOp(OpId::kQwen4ExpQsaGatherAttention, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<Qwen4ExpQsaGatherAttentionFn>(
                   &Qwen4ExpQsaGatherAttentionKernel)));
    RegisterOp(OpId::kReshapeAndCache, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<ReshapeAndCacheFn>(&ReshapeAndCacheKernel)));
    RegisterOp(OpId::kPagedAttention, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<PagedAttentionFn>(&PagedAttentionKernel)));
    RegisterOp(OpId::kGreedyArgmax, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<GreedyArgmaxFn>(&GreedyArgmaxKernel)));
    RegisterOp(OpId::kGreedyRejectionSample, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<GreedyRejectionSampleFn>(
                   &GreedyRejectionSampleKernel)));
    RegisterOp(OpId::kFusedChain, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<FusedChainFn>(&FusedChainKernel)));
    RegisterOp(OpId::kL2Norm, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<L2NormFn>(&L2NormKernel)));
    RegisterOp(OpId::kRmsNormGated, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<RmsNormGatedFn>(&RmsNormGatedKernel)));
    RegisterOp(OpId::kCausalConv1dFwd, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<CausalConv1dFwdFn>(&CausalConv1dFwdKernel)));
  RegisterOp(OpId::kGdnPrefill, DeviceType::kTENSTORRENT,
             reinterpret_cast<void*>(static_cast<GdnPrefillFn>(&GdnPrefillKernel)));
    RegisterOp(OpId::kCausalConv1dUpdate, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<CausalConv1dUpdateFn>(&CausalConv1dUpdateKernel)));
    RegisterOp(OpId::kCausalConv1dSpecUpdate, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<CausalConv1dSpecUpdateFn>(
                   &CausalConv1dSpecUpdateKernel)));
    RegisterOp(OpId::kGdnDecode, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<GdnDecodeFn>(&GdnDecodeKernel)));
    RegisterOp(OpId::kGdnSpecDecode, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<GdnSpecDecodeFn>(
                  &GdnSpecDecodeKernel)));
    RegisterOp(OpId::kGdnStateGather, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<GdnStateGatherFn>(&GdnStateGatherKernel)));
    RegisterOp(OpId::kGdnStateScatter, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(
                   static_cast<GdnStateScatterFn>(&GdnStateScatterKernel)));
    RegisterOp(OpId::kGdnPostConv, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<GdnPostConvFn>(&GdnPostConvKernel)));
    // NemoChonk GDP mixer (BACKEND-TENSTORRENT-GDN W2): the Householder-
    // expanded gated delta rule as one registration (gdp.py:122-147,160-205).
    RegisterOp(OpId::kGdpDeltaRule, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<GdpDeltaRuleFn>(&GdpDeltaRuleKernel)));
    RegisterOp(OpId::kSigmoidGateBf16, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(static_cast<SigmoidGateBf16Fn>(&SigmoidGateBf16Kernel)));
    RegisterOp(OpId::kAttnQkNormRopeGate, DeviceType::kTENSTORRENT,
               reinterpret_cast<void*>(
                   static_cast<AttnQkNormRopeGateFn>(&AttnQkNormRopeGateKernel)));
  }
} registrar;

}  // namespace


}  // namespace vt::tenstorrent
