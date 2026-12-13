// Shared Tenstorrent mesh-device lifecycle for the backend, op providers, and
// the platform registrar (BACKEND-TENSTORRENT W0, .agents/specs/
// tenstorrent-backend.md). vllm.cpp original; no upstream mirror.
#pragma once

#include <cstdint>
#include <vector>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>

// ttnn::MeshDevice (ttnn/api/ttnn/device.hpp) is a `using` alias for this real
// type, brought into ttnn:: scope via `using namespace device;` there — the
// alias itself is not forward-declarable, so this header names the concrete
// type it resolves to.
namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

// Forward declarations: this header stays light (the backend TU includes
// only vt/backend.h); the definition links against vt/ops.h types.
// MSVC C4099 (W-X): the real definitions are structs (vt/tensor.h:15,
// vt/device.h:107); forward-declaring them as class breaks /WX builds on
// windows the moment a TU includes vt/ops.h before this header.
namespace vt { struct Tensor; struct Queue; }

namespace vt::tenstorrent {

using MeshDevice = tt::tt_metal::distributed::MeshDevice;

// True iff at least one Tenstorrent device is enumerable on this host. Cheap
// (tt::tt_metal::GetNumAvailableDevices(), no device open) — the same
// runtime-probe-before-registering shape vulkan_context.h's Available() uses,
// so a Tenstorrent-enabled build on a host with no Blackhole card registers
// nothing instead of throwing during static init.
#ifdef VLLM_CPP_TENSTORRENT
bool DeviceAvailable();
#else
// No Tenstorrent backend is linked: no device is ever enumerable.
inline bool DeviceAvailable() { return false; }
#endif

// True iff host-free decode is enabled. Default ON; VT_TT_HOST_FREE_DECODE=0
// opts out (reproduces the pre-flip default path). No function-local static
// caching: tests toggle this env per case in one process (#1604).
inline bool HostFreeDecodeEnabled() {
  const char* e = std::getenv("VT_TT_HOST_FREE_DECODE");
  return e == nullptr || std::string_view(e) != "0";
}

// True iff captured decode is enabled. Default ON since the #1625 flip — same
// parse as HostFreeDecodeEnabled ("0" opts out and restores the eager
// host-free arm) — where before the flip capture additionally required the
// env to be present, because the captured arm hung on the first multi-request
// run. That hang was the short-chunk device KV push clobber (#2669), repaired
// on this row; the captured multi-request battery is 16/16 green and
// hang-free. The parity test's golden selection calls this same function, so
// the gate can never adjudicate a different arm than the engine runs. No
// function-local static caching: tests toggle this env per case in one
// process.
inline bool DecodeCaptureEnabled() {
  const char* e = std::getenv("VT_TT_DECODE_CAPTURE");
  return e == nullptr || std::string_view(e) != "0";
}

// The pre-flip polarity: capture only when EXPLICITLY requested. The decode
// graph drivers whose TT captured arm has no committed gate evidence conjunct
// this, so the #1625 default-on flips only the arm classes with evidence
// (Qwen3-dense, Mistral-7B and, since the GDN device-pure wave, the
// Qwen3.5-GDN dense driver: its captured arm resolves the #2812 blocker —
// the GDN ops are device-resident under capture — and gates against its own
// committed teacher-forced pair).
inline bool DecodeCaptureRequested() {
  const char* e = std::getenv("VT_TT_DECODE_CAPTURE");
  return e != nullptr && std::string_view(e) != "0";
}

// The #1625 flip's evidence families: Qwen3 dense causal-LM, Mistral
// checkpoints and the Qwen3.5 GDN dense driver. Each captured arm gates
// against its own committed teacher-forced pair (0.6B/4B, Mistral-7B,
// Qwen3.5-0.8B — #2812); Llama and InternLM2 construct the SAME graph class
// and keep the explicit opt-in until their captured arms are brought up
// (#2812).
inline bool DecodeCaptureDefaultArch(
    const std::vector<std::string>& architectures) {
  for (const auto& a : architectures) {
    if (a == "Qwen3ForCausalLM") return true;
    if (a == "MistralForCausalLM") return true;
    if (a == "Qwen3_5ForConditionalGeneration") return true;
  }
  return false;
}

// Opens (lazily, once) and returns the single process-wide mesh device this
// W0 skeleton targets — device index 0 only, no multi-device mesh. Throws if
// DeviceAvailable() was not already checked true. DELIBERATELY LEAKED (see
// the .cpp): a plain static shared_ptr's destructor reproducibly segfaults at
// process exit, inside MeshDevice's own teardown chain, a cross-DSO static
// destruction ordering hazard the real device-driver state survives fine
// either way.
// TT-only section: MeshDevice is an incomplete type here, so no non-TT stub
// can exist. R3 of scripts/check-tt-public-surface.py fails any
// always-compiled TU that references this — call it only from TT TUs or
// behind #ifdef VLLM_CPP_TENSTORRENT.
#ifdef VLLM_CPP_TENSTORRENT
MeshDevice& SharedMeshDevice();
#endif

// Host-allocation registry for device-resident shadows (BACKEND-TENSTORRENT
// residency). Implemented in tenstorrent_ops.cpp (the only TU that links
// ttnn); called from TenstorrentBackend::Alloc/Free/Copy so Free drops any
// cached ttnn::Tensor that still owns device pages for that host pointer.
// No-ops until the ops registrar has loaded (static init order: backend may
// Free before ops if a test tears down early — Unregister is tolerant).
// Defined in tenstorrent_ops.cpp (needs ttnn). Declared here so model TUs
// can ask for a device-side readback of a staged tensor without linking
// ttnn themselves. `Queue`/`Tensor` are vt types (vt/ops.h is in scope
// wherever this header is included after it).
std::vector<float> DebugDeviceReadbackF32(Queue& q, const Tensor& t);
// VT_TT_GDN_SPEC_DEBUG W7: the slot state + the resident buffer's DRAM
// address for one host pointer (the aliasing probe). Same gating pattern as
// DebugDeviceReadbackF32 — defined in the TT-gated ops TU, inline no-op
// otherwise.
struct DebugSlotState {
  bool tracked = false;
  uint32_t dev_rows = 0, dev_cols = 0;
  size_t bytes = 0;
  bool host_current = false, device_current = false, reserved = false;
  int dev_dtype = -1;
  uint64_t dev_buf_addr = 0;
};
DebugSlotState DebugSlotStateOf(const Tensor& t);
// W20: the READ-ONLY trusted dual-read of the tensor's committed device
// shadow (two passes must agree; no slot-state mutation). Defined in the
// TT-gated ops TU, inline no-op otherwise.
void DebugSlotTrustRead(const Tensor& t, const char* tag);
// W20c: the COLD BFP8 staging path for the focused test (see the residency
// TU). Defined in the TT-gated ops TU, inline no-op otherwise.
void Bfp8StageForTest(const Tensor& t);
// W21 (the interleaved-op harness): the engine's EXACT multi-replacement
// indexed_fill form and the exact GatherRowsExact form as test surfaces
// (see the gdn TU). Defined in the TT-gated gdn TU, inline no-op otherwise.
std::vector<float> ConvSpecFillForTest(const std::vector<float>& base,
                                       const std::vector<float>& vals,
                                       const std::vector<uint32_t>& ids,
                                       int64_t base_rows, int64_t cols);
std::vector<float> GatherRowsForTest(const std::vector<float>& cache,
                                     const std::vector<uint32_t>& row_ids,
                                     int64_t cache_rows, int64_t cols);
// TRUSTED dump: whole tensor, typed header, dual-read verified (see ops.cpp).
void TrustDump(Queue& q, const char* dir, const char* name, const Tensor& t);
// Review finding F1 (#1715): these two are defined only in the TT-gated ops
// TU, but model TUs call them under a RUNTIME env check. Follow the
// WarmPagedKvShadow pattern: inline no-ops when the backend is not linked,
// so a default (non-tt-metal) configure of examples still links.
#ifdef VLLM_CPP_TENSTORRENT
#else
inline std::vector<float> DebugDeviceReadbackF32(Queue&, const Tensor&) {
  return {};
}
inline DebugSlotState DebugSlotStateOf(const Tensor&) { return {}; }
inline void DebugSlotTrustRead(const Tensor&, const char*) {}
inline void Bfp8StageForTest(const Tensor&) {}
inline std::vector<float> ConvSpecFillForTest(const std::vector<float>&,
                                              const std::vector<float>&,
                                              const std::vector<uint32_t>&,
                                              int64_t, int64_t) {
  return {};
}
inline std::vector<float> GatherRowsForTest(const std::vector<float>&,
                                            const std::vector<uint32_t>&,
                                            int64_t, int64_t) {
  return {};
}
inline void TrustDump(Queue&, const char*, const char*, const Tensor&) {}
#endif
// Every symbol in this block is defined only in a TT-only TU; the #else stubs
// keep the default (non-TT) configure linkable for always-compiled TUs that
// call them behind a runtime DeviceType check (the WarmPagedKvShadow pattern,
// and R4 of scripts/check-tt-public-surface.py fails a declaration that skips
// it).
#ifdef VLLM_CPP_TENSTORRENT
void RegisterHostBuffer(void* host, size_t bytes);
void UnregisterHostBuffer(void* host);
// A borrowed host mapping is dying: drop every keep-quant shadow keyed inside
// [host, host+bytes) after draining the device queue. The Tenstorrent
// backend's OnHostRangeReleased hook (tenstorrent_keepquant.cpp).
void DropKeepQuantShadowsInRange(const void* host, size_t bytes);
// Host bytes at `host` (or any interior pointer into that allocation) were
// written by a host-side path (Backend::Copy, Memset, host op). Invalidates
// any device shadow so the next EnsureDevice re-uploads.
void MarkHostWritten(void* host);
// DevicePool::Get hands a retained block to a NEW tenant: the slot state
// MarkHostWritten registers, plus the W7 (#2282) reservation — the resident
// device allocation and the host bytes both belong to the previous tenant, so
// the new tenant's first device use is served WITHOUT staging; the pending op
// establishes the content by writing the buffer it is served. Any host write
// (CommitHost / MarkHostWritten) clears the reservation and restores the
// upload-on-stale contract.
void MarkScratchAcquired(void* host);
// If `host` is inside a registered buffer whose device shadow is the source
// of truth, download to host. Used by Backend::Copy so D2H-style reads see
// device-resident results without every op writing host eagerly.
void EnsureHostBytes(void* host);
// Download `t`'s device shadow to its host master (the blocking read the
// residency layer brackets with StepPhaseReadBegin/End). Moved here from
// tenstorrent_internal.h (ISSUE-LOCAL-01M7W2ZKR8HRBYJF6HCPP46AGH) so
// always-compiled TUs can call it without pulling the ttnn-pulling internal
// header; the drafter test forward-declared it by hand and broke the
// CPU-only link.
void EnsureHost(Tensor& t);
void EnsureHost(const Tensor& t);
// HOST-FREE-FORWARD R2: when capture is active and BOTH dst and src carry a
// current device shadow, do a device->device copy (ttnn) instead of staging
// through host. Returns true if it performed a device copy, false if the
// caller should fall back to host memcpy.
bool CopyDeviceDeviceIfCapture(void* dst, const void* src, size_t bytes);
// HOST-FREE-FORWARD R3: when capture/host-free is active, fill the buffer's
// device shadow on-device (ttnn::zeros, matching the shadow's own
// shape/dtype) instead of host memset. Only value==0 is handled; every other
// value declines so Backend::Memset falls back to host memset. Requires the
// buffer to already carry a current device shadow.
bool MemsetDeviceIfCapture(void* p, int value, size_t bytes);
// BACKEND-TENSTORRENT-QWEN35 W7 (#2282): the EAGER arms of the same two
// primitives, for steps that run outside capture and outside host-free decode.
// MemsetDeviceFill zero-fills a device-resident slot's shadow on-device for a
// FULL-slot memset(0) and KEEPS the shadow (the caller still memsets the host
// bytes), so the next device read serves the shadow instead of restaging the
// zeros. CopyDeviceDeviceIfResident runs the device->device copy whenever the
// source shadow is current and the destination already owns a persistent
// buffer — a cold destination is a host reader's buffer (d2h readback, dump)
// and keeps the host path. Each returns false when a precondition does not
// hold and the caller falls back to the host write it has always done.
bool MemsetDeviceFill(void* p, int value, size_t bytes);
bool CopyDeviceDeviceIfResident(void* dst, const void* src, size_t bytes);
#else
inline void RegisterHostBuffer(void*, size_t) {}
inline void UnregisterHostBuffer(void*) {}
inline void DropKeepQuantShadowsInRange(const void*, size_t) {}
inline void MarkHostWritten(void*) {}
inline void MarkScratchAcquired(void*) {}
inline void EnsureHostBytes(void*) {}
inline void EnsureHost(Tensor&) {}
inline void EnsureHost(const Tensor&) {}
// The device-copy/memset probes decline without a device, so the caller takes
// the host path it has always had.
inline bool CopyDeviceDeviceIfCapture(void*, const void*, size_t) {
  return false;
}
inline bool MemsetDeviceIfCapture(void*, int, size_t) { return false; }
inline bool MemsetDeviceFill(void*, int, size_t) { return false; }
inline bool CopyDeviceDeviceIfResident(void*, const void*, size_t) {
  return false;
}
#endif

// BACKEND-TENSTORRENT-KEEPQUANT W3 capture-safety probe: how many staging
// writes (host repack + from_vector upload) the keep-quant decode path has
// performed while a trace capture was active. The staged arm performs ZERO —
// the i32 word shadow is resident before capture and the per-call decode
// recomputes from it — so any positive count inside a captured run is the
// #2812 class (a captured graph reading a buffer its replay cannot refresh).
// The reset hook exists for the op-level red-first test only. Defined only
// when the backend is built (tenstorrent_ops.cpp); inline no-ops otherwise,
// the WarmPagedKvShadow pattern, so device-agnostic TUs may call them.
#ifdef VLLM_CPP_TENSTORRENT
int64_t KeepQuantCaptureStagingWrites();
void ResetKeepQuantCaptureStagingWritesForTest();

// BACKEND-TENSTORRENT-KEEPQUANT W4a wave-3a test hooks (the red/green
// measurement pair for the chunked E=1 arm):
//  - LastTraceBytesForTest: the device-reported total live trace-buffer
//    bytes as of the last EndCapture — the observable for the wave-1b
//    falsification class (a whole-weight tile inside a captured graph
//    demanding 425,754,624 B against the 52,428,800 B region). The reading
//    accumulates across every live trace, so tests release a graph before
//    measuring the next one in isolation.
//  - KeepQuantChunkRowsOverrideForTest: forces the E=1 slice-decode chunk
//    row count (0 = the production policy default), so the sweep and the
//    bit-exact legs execute MANY chunks at shapes whose policy chunk would
//    cover the whole [N, K] slice in one pass.
int64_t LastTraceBytesForTest();
void KeepQuantChunkRowsOverrideForTest(int64_t rows);

// BACKEND-TENSTORRENT-KEEPQUANT W4a wave-3b-1 residency-policy probes, one
// per shadow map, so the twin policy is a measurement and not a claim:
//  - KeepQuantWordShadowPresentForTest: the PACKED i32 word shadow for a host
//    weight is staged. The dense keep-quant matmul's residency — the chunked
//    E=1 arm decodes from it every call.
//  - DecodedWeightShadowPresentForTest: a decoded bf16 TWIN for a host weight
//    exists. The dense keep-quant matmul must NOT build one — an entry here
//    for a matmul weight is the wave-2 twin residency surviving the switch.
//  - EmbedTableShadowPresentForTest: the embedding gather's bf16 table twin
//    exists — the gather-class survivor the twin policy deliberately keeps
//    (the vehicle's tied head shares the table: its GATHER keeps the twin,
//    its MATMUL stages only the packed words).
bool KeepQuantWordShadowPresentForTest(const void* host);
// TT-KEEPQUANT-Q8K-WEIGHTS: read the staged PACKED i32 word shadow back to
// the host (a blocking to_vector read, the EnsureHostBytes precedent). The
// staging test's byte-exact observable: the words the device resident holds,
// not the bytes the host packed. False (and *out untouched) when no shadow
// is staged for `host`.
bool KeepQuantWordShadowWordsForTest(const void* host,
                                     std::vector<int32_t>* out);
// TT-STAGING-FOOTPRINT: the ROW-PACKED shadow probe (one 64-B-multiple page
// per weight row) — the dense int8-dot arm's residency for kQ8_0/kQ6_K.
bool KeepQuantRowWordsPresentForTest(const void* host);
// TT-STAGING-FOOTPRINT F1: geometry + content readbacks for the pad-rule
// mutation class. The row-page size (ceil64(nb x block_bytes)) and the
// legacy per-block word width (wpb, the 64-B-multiple block grid) are
// load-bearing — the int8-dot kernel strides the staged words tensor by
// 64-B accessor pages — so the focused cases must assert the exact staged
// geometry AND that every pad word is zero. A ceil64->ceil32 rounding
// mutation (or a wpb shrink) changes the geometry the hooks report and the
// pads the readbacks return, so the case goes red instead of silently
// serving a tighter grid.
int64_t KeepQuantRowWordsRowsForTest(const void* host);
int64_t KeepQuantRowWordsRowWordsForTest(const void* host);
std::vector<int32_t> KeepQuantRowWordsReadBackForTest(const void* host);
int64_t KeepQuantWordWpbForTest(const void* host);
std::vector<int32_t> KeepQuantWordReadBackForTest(const void* host);
// The borrowed-mapping release probe: total staged word BYTES and entry COUNT
// held by both keep-quant shadow maps. A mapping's release must return both
// to zero; a second mapping at a different address must add exactly one
// mapping's worth, never double.
int64_t KeepQuantShadowBytesForTest();
int64_t KeepQuantShadowCountForTest();
bool DecodedWeightShadowPresentForTest(const void* host);
// The hyper-connection mix's decoded f32 weight twins (BufferSlot::
// decoded_f32), counted across every slot. A forward that ran the mix on a
// block-quant checkpoint leaves at least one; zero after such a run means the
// decode-once path did not run and the per-call decode chain came back.
int64_t HcDecodedF32ViewsForTest();
bool EmbedTableShadowPresentForTest(const void* host);
// W4d W0 (#3042): device-side allocation trace — interleaves
// get_memory_view snapshots between ops to attribute the 27B OOM.
// Gated by VT_TT_ALLOC_TRACE. The snapshot count and max-allocation-delta
// probes are the red-first observables: zero before any device work,
// positive after the keep-quant path runs instrumented.
void AllocTraceSnapshot(MeshDevice& device, const char* label);
int64_t AllocTraceSnapshotCountForTest();
int64_t AllocTraceMaxDeltaForTest();
void ResetAllocTraceForTest();
// W4d W2 (#3042): total free DRAM across banks, the residency-reclaim
// observable — the W1 trace proved the decode planes never return to the
// allocator; this is the red-first probe the reclaim test asserts on.
int64_t FreeDeviceDramBytesForTest();
// Total DRAM across banks (capacity, not free) — the platform's probed
// total for the placement fit (ISSUE-LOCAL-01M2ACXRJYFW7R7BP2ABQS3VY2).
int64_t DeviceDramTotalBytes();
// W4d W3 focused-test hook: stage `t`'s bf16 TILE form exactly as
// EnsureDevice2D does (creating the slot's persistent buffer), reproducing
// the loader's weight staging before a keep-quant matmul.
void StageWeightBf16ForTest(const Tensor& t, MeshDevice& device);
// Stale-serve-fix test hook: stage `t` exactly as EnsureMatmulWeightDevice
// routes an interior bf16 weight view (a WeightViewShadows entry keyed by
// the view's host pointer), and report the entry count, so a focused case
// can verify that freeing the owning buffer drops the entries inside it.
void StageWeightViewForTest(const Tensor& t);
size_t WeightViewShadowCountForTest();
// Stage `t` (contiguous rank-2 bf16) into a device tensor OWNED BY THE
// CALLER: the returned handle keeps the resident staging alive and its
// deleter removes the lookup entry. Matmuls over views of the same host
// buffer are served from this staging (EnsureMatmulWeightDevice consults it
// first) and never key it into the transient weight-view shadow maps, so
// freeing the buffer drops the staging exactly once and no range sweep ever
// sees it — the kolibri1 TT routed-expert memo's eviction hot path
// (ISSUE-LOCAL-01M54CJVSXAW32PB9AVKGJG2RH).
std::shared_ptr<void> StageOwnedWeight(const Tensor& t);
// W4d W6: stage the keep-quant word shadow for a block-quant weight at
// LOAD time (the residency pre-pass; no-op for non-block dtypes).
void StageKeepQuantWordsFor(const Tensor& packed);
// Attribution (W4d W3): dump resident slot bytes by holder (device shadow /
// persistent staged buffer / gemma) + top holders. Gated by the caller.
void DumpSlotCensus(const char* label);
// W4d W3: release consumer shadows whose rows match the warm forward's
// shape (recipe-gated via VT_TT_RELEASE_WARM_ROWS; see the ops-side comment).
void ReleaseWarmShapeSlots(uint32_t rows);
// TT-27B-STEP-DECOMPOSE (VT_TT_STEP_PHASES): the captured decode step's
// host-side phase clock. READ-ONLY instrument — it brackets existing calls
// and reads existing counters, touches no numeric surface, and the anchor's
// token stream is byte-identical with the knob set (the row's gate 1). Zero
// cost when the env is unset: every entry point is a getenv compare.
//  - StepPhasesEnabled/StepPhaseMode: the knob and its raw value ("1" = the
//    per-step phase lines; "sync" additionally enables the per-layer probe).
//  - StepPhaseNoteLaunch: record the pending launch timestamp (the trace
//    replay enqueue inside TraceReplayGraph, or an eager forward's last
//    enqueue) so the FIRST blocking host read after it can report the step's
//    completion wait.
//  - StepPhaseReadBegin/End: bracket the blocking read (EnsureHostBytes'
//    to_vector); End prints the per-read sync line and consumes the pending
//    launch. A read with no pending launch reports its own duration (an
//    eager path's device tail).
//  - DeviceDramFreeBytes: free DRAM across banks — the per-step retention
//    read-out (the ~950 MB/request staircase, tt-metal#57970).
//  - StepPhaseSyncProbe: a blocking queue drain on a persistent 1-element
//    device tensor, so the per-layer sampling probe (VT_TT_STEP_PHASES=sync)
//    can report true per-layer DEVICE time on the eager pass. The probe
//    tensor is created on first use OUTSIDE capture and never freed (#1486).
//  - TraceCaptureActive: is a trace capture open right now (the layer probe
//    is inert during capture — a readback inside the region is prohibited).
bool StepPhasesEnabled();
const char* StepPhaseMode();
void StepPhaseNoteLaunch(const char* kind);
void StepPhaseReadBegin();
void StepPhaseReadEnd(int64_t bytes);
int64_t DeviceDramFreeBytes();
void StepPhaseSyncProbe();
bool TraceCaptureActive();
#else
inline int64_t KeepQuantCaptureStagingWrites() { return 0; }
inline void ResetKeepQuantCaptureStagingWritesForTest() {}
inline int64_t LastTraceBytesForTest() { return 0; }
inline void KeepQuantChunkRowsOverrideForTest(int64_t) {}
inline bool KeepQuantWordShadowPresentForTest(const void*) { return false; }
inline bool KeepQuantWordShadowWordsForTest(const void*,
                                            std::vector<int32_t>*) {
  return false;
}
inline bool KeepQuantRowWordsPresentForTest(const void*) { return false; }
inline int64_t KeepQuantRowWordsRowsForTest(const void*) { return 0; }
inline int64_t KeepQuantRowWordsRowWordsForTest(const void*) { return 0; }
inline std::vector<int32_t> KeepQuantRowWordsReadBackForTest(const void*) {
  return {};
}
inline int64_t KeepQuantWordWpbForTest(const void*) { return 0; }
inline std::vector<int32_t> KeepQuantWordReadBackForTest(const void*) {
  return {};
}
inline int64_t KeepQuantShadowBytesForTest() { return 0; }
inline int64_t KeepQuantShadowCountForTest() { return 0; }
inline bool DecodedWeightShadowPresentForTest(const void*) { return false; }
inline int64_t HcDecodedF32ViewsForTest() { return 0; }
inline bool EmbedTableShadowPresentForTest(const void*) { return false; }
inline void AllocTraceSnapshot(MeshDevice&, const char*) {}
inline int64_t AllocTraceSnapshotCountForTest() { return 0; }
inline int64_t AllocTraceMaxDeltaForTest() { return 0; }
inline void ResetAllocTraceForTest() {}
inline int64_t FreeDeviceDramBytesForTest() { return 0; }
inline int64_t DeviceDramTotalBytes() { return 0; }
inline void StageWeightBf16ForTest(const Tensor&, MeshDevice&) {}
inline void StageWeightViewForTest(const Tensor&) {}
inline size_t WeightViewShadowCountForTest() { return 0; }
inline std::shared_ptr<void> StageOwnedWeight(const Tensor&) { return {}; }
inline void StageKeepQuantWordsFor(const Tensor&) {}
inline void DumpSlotCensus(const char*) {}
inline void ReleaseWarmShapeSlots(uint32_t) {}
inline bool StepPhasesEnabled() { return false; }
inline const char* StepPhaseMode() { return ""; }
inline void StepPhaseNoteLaunch(const char*) {}
inline void StepPhaseReadBegin() {}
inline void StepPhaseReadEnd(int64_t) {}
inline int64_t DeviceDramFreeBytes() { return 0; }
inline void StepPhaseSyncProbe() {}
inline bool TraceCaptureActive() { return false; }
#endif

// ITEM 5 (rope): driver-side warm hook — populate the persistent device
// cos/sin tensors for the step's positions BEFORE BeginCapture (the
// SizeSlot::Refresh slot), so the captured rope cache-HITs. No-op unless
// VT_TT_HOST_FREE_DECODE is set. vt::RopeArgs is declared in vt/ops.h
// (included by every TU that needs the args); this header stays ttnn-free.
// (Plain-field args keep this header free of vt/ops.h; llama3 rope scaling
// is NOT supported on the warm path — TT host-free decode is Qwen3/Mistral
// plain-rope only, matching the current allowlist.)
// ITEM 5 (RAC): eagerly create the paged-KV device shadow (ttnn tensor) for
// the given k_cache / v_cache host buffers during warmup, so the captured
// RAC + PA find the shadow without an in-region upload. No-op unless
// VT_TT_HOST_FREE_DECODE. Takes raw host ptrs + geometry (no ttnn types).
#ifdef VLLM_CPP_TENSTORRENT
void WarmPagedKvShadow(void* k_cache_data, void* v_cache_data,
                      int64_t num_blocks, int64_t block_size,
                      int64_t num_kv_heads, int64_t head_size,
                      int64_t used_blocks);
// TEST-ONLY (the DeviceShadowExact pattern): read the paged-KV DEVICE shadow
// for this cache buffer back to host (row-major [nb, bs, nkv, d] floats), so
// a focused case can verify what the captured RAC replay wrote without going
// through the stale host master.
bool ReadPagedKvShadowForTest(const void* k_cache_data, float* dst, int64_t n);
// TEST-ONLY (TT-PA-SMALL-WINDOW W1): toggle the MeshDevice program cache so a
// focused case can run the same op sequence with the cache-hit path removed.
// tt-metal's ProgramCache is enabled by default (program_cache.hpp
// is_enabled_ = true), so the OFF arm is the non-default state.
void ProgramCacheToggleForTest(bool enable);
#else
inline void WarmPagedKvShadow(void*, void*, int64_t, int64_t, int64_t, int64_t,
                              int64_t) {}
inline bool ReadPagedKvShadowForTest(const void*, float*, int64_t) {
  return false;
}
inline void ProgramCacheToggleForTest(bool) {}
#endif

// GDN conv-state shadow serveability (decode side): true when the transposed
// [sl+1, slots*C] f32 TILE shadow that the captured CausalConv1dUpdate
// fast-path serves is current for this buffer. A prefill-bearing step's
// ssm/cache role transition (GdnStateGather) clears it; the decode driver
// must then run the step eagerly — which rebuilds the shadow — BEFORE any
// graph may capture or replay against the buffer again.
#ifdef VLLM_CPP_TENSTORRENT
bool ConvShadowServeable(const void* conv_state_data, int64_t slots,
                         int64_t conv_dim, int64_t state_len);
#else
inline bool ConvShadowServeable(const void*, int64_t, int64_t, int64_t) {
  return true;
}
#endif

// (W2 of the capture-warmup redesign removed the GDN-shadow
// snapshot/restore API: the warmup's scatter commit IS the geometry the
// capture's first read serves, so restoring pre-warmup shadows only
// discarded the warmup's state update — the frozen GDN recurrence.
// ISSUE-LOCAL-01M3918KQ580Z3NHVRNXVF15FZ.)
// for THIS slot mapping, outside capture (driver Refresh slot). No-op unless
// VT_TT_HOST_FREE_DECODE. slot_mapping_owner is the host buffer the captured
// ReshapeAndCache will see as its slot_mapping (keyed identity). page_table is
// the block table (virtual→physical block mapping, int32, [num_reqs, cols]).
// positions are the sequence positions for this step (int32). Both are used to
// build the update_idxs (positions) and page_table tensors paged_update_cache
// reads at replay time.
#ifdef VLLM_CPP_TENSTORRENT
void WarmRacIdx(const void* slot_mapping_owner, const int64_t* slots,
                int64_t num_slots, int64_t block_size,
                const int32_t* page_table, int64_t page_table_cols,
                const int32_t* positions);
#else
inline void WarmRacIdx(const void*, const int64_t*, int64_t, int64_t,
                       const int32_t*, int64_t, const int32_t*) {}
#endif

// ITEM 5 (PA): warm persistent page_table + cur_pos device tensors.
// When `advance_on_device` is true, cur_pos is seeded once and then advanced
// in-trace via CaptureDecodePosAdvance (ttnn::plus_one); WarmPaMeta's cur_pos
// copy_to_device is skipped in steady-state replay (R2 on-device state advance).
#ifdef VLLM_CPP_TENSTORRENT
void WarmPaMeta(const int32_t* block_table, int64_t num_reqs, int64_t max_blocks,
                int64_t bt_row_stride, int64_t bt_col_stride,
                const int32_t* seq_lens);
#else
inline void WarmPaMeta(const int32_t*, int64_t, int64_t, int64_t, int64_t,
                       const int32_t*) {}
#endif

// R2 (on-device state advance): seed the persistent cur_pos device tensor
// (= seq_lens - 1) for this step. Called on every cold/warm/capture step
// (re-seed), never on a replay step — the captured plus_one advances it
// on-device. Also warms the plus_one program (program cache) so
// CaptureDecodePosAdvance can run inside the trace without a "load new
// binaries during capture" fatal.
#ifdef VLLM_CPP_TENSTORRENT
// replay_regime=true: this step replays a captured trace whose plus_one owns
// the cur_pos advance — do not touch the tensor. replay_regime=false (cold,
// warm, or capture step): re-seed cur_pos = seq_lens-1 for THIS step. The
// re-seed is what makes a RE-capture correct (#1476): Reset() releases the
// trace but the cold eager step that follows runs no plus_one, so without a
// re-seed the newly captured trace reads cur_pos one position behind.
void WarmDecodePos(const int32_t* seq_lens, int64_t num_reqs, bool replay_regime);
#else
inline void WarmDecodePos(const int32_t*, int64_t, bool) {}
#endif

// R2: capture ttnn::plus_one(cur_pos) at the END of the trace body (after all
// reads of cur_pos in sdpa_decode / paged_update_cache), so the NEXT replay
// sees cur_pos+1. Must be called INSIDE BeginCapture/EndCapture.
#ifdef VLLM_CPP_TENSTORRENT
void CaptureDecodePosAdvance(int64_t num_reqs);
#else
inline void CaptureDecodePosAdvance(int64_t) {}
#endif

// HOST-FREE-DECODE: stage the persistent device decode-ids tensor (UINT32 [n],
// ROW_MAJOR) for THIS step's token ids, outside capture. The captured
// embedding reads this stable address; each replay step only refreshes its
// content (copy_to_device — allocation-free). No-op unless
// VT_TT_HOST_FREE_DECODE.
#ifdef VLLM_CPP_TENSTORRENT
void WarmDecodeIds(const int32_t* ids, int64_t n);
#else
inline void WarmDecodeIds(const int32_t*, int64_t) {}
#endif

// TT-EMBED-DUAL-RESIDENCY: the replay-step refresh for a BLOCK-QUANT gather
// table (kEmbeddingQuant). The captured embedding reads the persistent [n, h]
// bf16 row shadow this refreshes (decoded on host from the table's packed
// bytes — the bf16 twin's exact bits). Must be called beside WarmDecodeIds on
// every replay step; a float table no-ops (its twin warms once, never
// changes).
#ifdef VLLM_CPP_TENSTORRENT
void WarmEmbedQuantRows(const Tensor& table, const int32_t* ids, int64_t n);
#else
inline void WarmEmbedQuantRows(const Tensor&, const int32_t*, int64_t) {}
#endif

// TT-EMBED-DUAL-RESIDENCY: true when `table_host` maps a block-quant gather
// table whose persistent [n, h] bf16 row shadow serves this embedding shape —
// the same condition EmbedDeviceIdsInto's quant arm matches. A recorded
// ttnn::copy FROM that shadow replays CAPTURE-TIME bytes (the trace pins the
// staged buffer's content, not just its address — the poison probe: the whole
// shadow zeroed per replay step, the captured stream unchanged), so the quant
// arm's embed commit must run OUTSIDE the captured region: drivers gate the
// in-region EmbedDeviceIdsInto on this returning false, and commit per replay
// step beside WarmEmbedQuantRows instead.
#ifdef VLLM_CPP_TENSTORRENT
bool EmbedQuantRowArm(const void* table_host, int64_t n, int64_t hidden);
#else
inline bool EmbedQuantRowArm(const void*, int64_t, int64_t) { return false; }
#endif

// HOST-FREE-DECODE: capture-safe embedding over the persistent decode-ids
// tensor (see WarmDecodeIds) into the hidden buffer whose host base is
// `out_host` — the same device->device in-place refresh EmbeddingKernel
// performs on its warm path, but with no host ids upload, so it can run
// INSIDE the captured region. `table_host` is the embedding table's host
// base (device shadow cached by the kEmbedding path). Requires WarmDecodeIds
// to have staged ids for this n first.
#ifdef VLLM_CPP_TENSTORRENT
void EmbedDeviceIdsInto(void* out_host, int64_t rows, int64_t cols,
                        const void* table_host, int64_t vocab, int64_t hidden,
                        int64_t n);
#else
inline void EmbedDeviceIdsInto(void*, int64_t, int64_t, const void*, int64_t,
                               int64_t, int64_t) {}
#endif



#ifdef VLLM_CPP_TENSTORRENT
void WarmRopeCosSin(const int32_t* positions, int64_t tokens, int64_t hq,
                    int64_t hk, int64_t rot, double base);
#else
inline void WarmRopeCosSin(const int32_t*, int64_t, int64_t, int64_t, int64_t,
                           double) {}
#endif

// Fused-preamble cos|sin table (kAttnQkNormRopeGate): the dense decode-graph
// driver refreshes the persistent device [T, rot] table OUTSIDE capture every
// step so the captured preamble serves the step's content (WarmRopeCosSin
// pattern). No-op off the TT host-free-decode lane.
#ifdef VLLM_CPP_TENSTORRENT
void WarmAttnCosSin(const int32_t* positions, int64_t tokens, int64_t rot,
                    double base);
#else
inline void WarmAttnCosSin(const int32_t*, int64_t, int64_t, double) {}
#endif

// TT-GDN-REGION-REPLAY attribution instrument: checksum the CURRENT device
// shadow a GDN state cache (ssm or conv) holds, between steps and outside
// capture (the driver calls this from the decode graph; a replay runs no
// host code and a download is the read a trace capture refuses). Advances
// print changing FNVs; a slot frozen at the capture-time values prints one
// identical checksum at every replay. Read-only; inert while a trace capture
// is open.
#ifdef VLLM_CPP_TENSTORRENT
void GdnShadowProbe(const void* host_ptr, const char* what);
#else
inline void GdnShadowProbe(const void*, const char*) {}
#endif

// QWEN38-DFLASH2-STAGE-B: the GDN two-buffer commit-or-restore. The captured
// verify trace bakes content-keyed state gathers at capture time, so a
// rejected speculative step's out-of-place commit invalidates the next
// replay's baked read address. Before a captured spec step the driver stages
// each live GDN state slot's device shadow into a side copy (STAGE); on a
// full accept it frees the side copies (COMMIT — the step's own out-of-place
// result stays); on a reject it installs the side copies back over the live
// slots with the recorded geometry preserved (RESTORE). RESTORE declines
// (returns false) when the slot no longer exists, lost its device shadow, or
// changed geometry since the stage — the caller then takes the
// gdn_idx_changed full-re-gather reset lane. Implemented in
// tenstorrent_residency.cpp. All three are no-ops off the TT lane.
#ifdef VLLM_CPP_TENSTORRENT
// Stage every live GDN state slot shadow named by the two host-pointer arrays
// (one entry per cache layer: ssm and conv). Returns the number of LAYER pairs
// staged; a slot with no device-current shadow is skipped (nothing to restore
// later — the eager re-gather covers it).
int StageGdnStateShadow(const void* const* ssm_hosts, const void* const* conv_hosts,
                        int count);
// Install the staged copies back over the live slots (the hosts and geometries
// recorded at stage time). Returns the number of slots restored, or -1 when any
// slot declined (evicted / geometry changed): the caller must take the
// gdn_idx_changed reset lane when it does.
int RestoreGdnStateShadow();
// Drop the staged copies without touching the live slots (the accept arm).
void FreeGdnStateShadow();
// True when staged copies are live (a spec step is pending resolution).
bool GdnStateShadowStaged();
#else
inline int StageGdnStateShadow(const void* const*, const void* const*, int) {
  return 0;
}
inline int RestoreGdnStateShadow() { return 0; }
inline void FreeGdnStateShadow() {}
inline bool GdnStateShadowStaged() { return false; }
#endif

// ---- ttnn mesh-trace capture (Backend graph-capture mapping) --------------
// Maps vt::Backend::{BeginCapture,EndCapture,Replay} onto
// ttnn::operations::trace::{begin,end,execute}_trace_capture. Implemented in
// tenstorrent_ops.cpp so the backend TU stays free of ttnn headers.
//
// Contract (same class as CUDA graphs): every op between Begin and End must
// stay async on the mesh CQ with fixed device buffers; host Ensure/Download
// and fresh program compiles during capture are illegal and will throw.
// Warm the program cache with an identical shape before BeginCapture.
#ifdef VLLM_CPP_TENSTORRENT
void TraceBeginCapture();
void TraceEndCapture();           // stores the default single-slot replay id
void TraceReplay();               // replay the single-slot id
void* TraceEndCaptureGraph();     // returns an opaque MeshTraceId* (caller owns)
void TraceReplayGraph(void* graph);
void TraceDestroyGraph(void* graph);
#else
inline void TraceBeginCapture() {}
inline void TraceEndCapture() {}
inline void TraceReplay() {}
inline void* TraceEndCaptureGraph() { return nullptr; }
inline void TraceReplayGraph(void*) {}
inline void TraceDestroyGraph(void*) {}
#endif

// ---- BACKEND-TENSTORRENT-GDN W2: GDN state/conv-shadow PCIe traffic counters
// The spec's Evidence gate requires the "no per-token state round-trip" claim
// PROVEN by a counter, not assumed. The counters cover ONLY the state /
// conv-state caches the GDN ops own (decode state, conv state, the gather /
// scatter cache): bytes the ops themselves upload (h2d) or download (d2h), and
// one step per kGdnDecode / kCausalConv1dUpdate invocation. A decode replay of
// T tokens must show steps == T, h2d == exactly ONE upload of the cache, and
// d2h == 0. Implemented in tenstorrent_ops.cpp; ttnn-free on the no-op arm.
struct GdnShadowTraffic {
  uint64_t state_h2d_bytes = 0;  // state/conv cache host→device uploads
  uint64_t state_d2h_bytes = 0;  // state/conv cache device→host downloads
  uint64_t decode_steps = 0;     // kGdnDecode + kCausalConv1dUpdate calls
  uint64_t state_commit_bytes = 0;  // device bytes the decode state commit moves
};
#ifdef VLLM_CPP_TENSTORRENT
GdnShadowTraffic GetGdnShadowTraffic();
void ResetGdnShadowTraffic();
#else
inline GdnShadowTraffic GetGdnShadowTraffic() { return {}; }
inline void ResetGdnShadowTraffic() {}
#endif

// ---- BACKEND-TENSTORRENT-QWEN35 W4 (#2107): bulk host→device staging -------
// counters. The W4 gate pins the ROUTE, not only the bytes: EnsureDevice2D
// must stage a contiguous bf16 master through the bulk path (raw bf16 bytes
// handed to ttnn from_span — no f32 intermediate, no per-element dtype
// dispatch), and the counter is the observable that proves the route ran for
// a given staging. staged_f32_elems counts elements that still go through the
// per-element f32 reference path (f16/f32 masters, genuine conversions — the
// f32 logits GEMM output keeps its declared dtype). Implemented in
// tenstorrent_ops.cpp; ttnn-free on the no-op arm.
struct StagingStats {
  uint64_t uploads_bulk_bf16 = 0;   // bulk bf16 uploads from EnsureDevice2D
  uint64_t staged_bulk_bf16_bytes = 0;
  uint64_t staged_f32_elems = 0;    // elements staged via the f32 path
  // ---- BACKEND-TENSTORRENT-QWEN35 W5 (#2244): allocation-free staging ----
  // Subdivision of uploads_bulk_bf16 (which keeps counting every bulk bf16
  // staging, W4 route pin unchanged). uploads_persistent_bf16 counts the
  // uploads written IN PLACE into the per-slot persistent device buffer via
  // the mesh command queue; uploads_persistent_allocs counts the (re)
  // allocations of that buffer — cold slot or staging-geometry change. A
  // steady-state decode step must show allocs == 0 and every bulk upload on
  // the persistent route; churn in allocs is visible debt for the profile.
  uint64_t uploads_persistent_bf16 = 0;
  uint64_t uploads_persistent_allocs = 0;
  uint64_t staged_persistent_bf16_bytes = 0;
  // ---- BACKEND-TENSTORRENT-QWEN35 W7 (#2282): staging-write elimination ----
  // The W6 probe read the per-step staging-write count off
  // uploads_persistent_bf16 (~7-8/step) and traced every one to the residency
  // state dropping a shadow a consumer could have served. These count the
  // staging writes W7 eliminates, per class: reservation (a pool-acquired
  // scratch block served from its resident allocation instead of restaging
  // garbage), device_memset (an eager full-slot zero-fill that keeps the shadow
  // alive), device_copy (a device-resident D2D copy that skips the
  // download+restage pair). A post-W7 step's write count is
  // uploads_persistent_bf16; the avoided counters attribute which precise-
  // residency arm removed each write the pre-W7 baseline paid.
  uint64_t stages_avoided_reservation = 0;
  uint64_t stages_avoided_device_memset = 0;
  uint64_t stages_avoided_device_copy = 0;
};
#ifdef VLLM_CPP_TENSTORRENT
StagingStats GetStagingStats();
void ResetStagingStats();
#else
inline StagingStats GetStagingStats() { return {}; }
inline void ResetStagingStats() {}
#endif

// ---- Kolibri-1 B2b-i device bring-up (MODEL-TEXT-kolibri-1-tenstorrent,
// spec .agents/specs/kolibri-tt.md ### B2 scope — B2b addendum, slice i) ----
// The B2b-i first slice's device staging: the dense-resident slice's
// operands staged on the shared mesh device, BYTES VERBATIM per the
// wave-A dtype decision — FP8_E4M3 operands native ROW_MAJOR (the pin
// marks FP8_E4M3 "Blackhole only, ROW-MAJOR only for now",
// tt_metal/api/tt-metalium/tensor/tensor_types.hpp:35-37), bf16/f32
// ROW_MAJOR. This is the residency the B2b device forward consumes.
// Implemented in tenstorrent_staging.cpp (a ttnn-linking TU of the same
// object library as tenstorrent_ops.cpp); the structs are plain data so
// model TUs and tests drive the staging without ttnn headers.

// One resident operand described host-side: the packed bytes at `host`,
// staged verbatim in the given kind. rows x cols, with cols == 1 for
// rank-1 tensors.
struct TtStageOperand {
  const void* host = nullptr;
  int64_t rows = 0;
  int64_t cols = 0;
  enum class Kind : uint8_t { kFp8E4M3, kBf16, kF32 } kind = Kind::kBf16;
};

struct TtStagingReport {
  int64_t tensors = 0;
  int64_t fp8_tensors = 0;
  int64_t bf16_tensors = 0;
  int64_t f32_tensors = 0;
  int64_t bytes_staged = 0;           // device bytes (packed operands)
  int64_t dram_total_bytes = 0;       // probed chip DRAM (capacity)
  int64_t dram_free_after_bytes = 0;  // probed after the staging
  int64_t chips = 0;
  int64_t first_chip_id = -1;
};

// Stages every operand on the shared mesh device, verbatim, and returns
// the report. Staged tensors are addressable by handle 0..n-1 in request
// order through ReadbackStagedOperandF32; they live for the process
// lifetime (the #1486 never-destroyed residency pattern — the smoke's
// staged slice is the bring-up's deliverable, not a per-call transient).
TtStagingReport StageResidentOperands(Queue& q,
                                      const std::vector<TtStageOperand>& ops);

// Readback of staged operand `handle` as f32 values (row-major, rows*cols
// elements, in request order). FP8_E4M3 operands go through the dtype
// pivot the pin requires: the pin's to_vector has no FP8 case and its
// to_dtype needs host storage (ttnn/core/tensor/tensor_ops.cpp:595-599),
// so the staged tensor is brought to host (cpu()) and pivoted host-side
// FP8→F32 (tt_metal/impl/tensor/tensor_apis.cpp:429) — the same pivot the
// pin's own print path uses (ttnn/core/tensor/tensor_impl.cpp:267-275).
std::vector<float> ReadbackStagedOperandF32(Queue& q, int64_t handle);

// Raw-byte readback of staged operand `handle`: the packed bytes exactly as
// they sit on the host after a blocking cpu(), with NO dtype pivot. The
// FP8_E4M3 pivot above is NOT byte-exact — tt-metal's host FP8→F32 decode
// flushes subnormals to zero (tt_metal/impl/data_format/float8.cpp,
// float8_e4m3::operator float: "HW flushes subnormals"), and to_vector has
// no FP8_E4M3 case — so byte-level verification of an fp8 operand goes
// through the host buffer directly (DistributedHostBuffer::apply +
// HostBuffer::view_bytes, dtype-agnostic).
std::vector<uint8_t> ReadbackStagedOperandBytes(Queue& q, int64_t handle);

#ifdef VLLM_CPP_TENSTORRENT
#else
inline TtStagingReport StageResidentOperands(
    Queue&, const std::vector<TtStageOperand>&) {
  return {};
}
inline std::vector<float> ReadbackStagedOperandF32(Queue&, int64_t) {
  return {};
}
inline std::vector<uint8_t> ReadbackStagedOperandBytes(Queue&, int64_t) {
  return {};
}
#endif

}  // namespace vt::tenstorrent
