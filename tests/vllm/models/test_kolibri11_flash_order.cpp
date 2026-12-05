// Kolibri-1.1 U3: the kolibri attention path sets the shared
// ggml-flash-order arm of vt::PagedAttention.
//
// The 2026-11-29 stage proof localized the last fp-noise divergence INSIDE
// the attention core at (L13, pos1): the oracle computes attention through
// ggml CPU flash_attn_ext (GGML_PREC_F32, F16 K/V,
// ggml/src/ggml-cpu/ops.cpp:8858-9076 @ 5f4d22289, llama-graph.cpp:3173-3340)
// while our default vt::PagedAttention body is a two-pass softmax — same
// math, different fp accumulation order. The KERNEL-ATTN-PAGED shared seam
// carries the additive `ggml_flash_order` arm reproducing ggml's order
// bit-for-byte (tests/vt/test_ops_paged_attn_ggml_flash_order.cpp); kolibri
// parity REQUIRES the arm on every PagedAttention call of the kolibri1
// forward (one call site covers the dense and indexed legs — the sparse
// kept-token mask is an additional arg on the same call).
//
// Red-first: the wiring helper does not exist before the rewire (the test
// fails at link); the escape hatch mirrors VT_U3_Q4K_TWIN_OFF — it exists so
// the lane can A/B the arm against its own inputs, it is NOT a way to ship
// the arm off (default is ON).
#include <doctest/doctest.h>

#include <cstdlib>
#include <string>

#include "vllm/model_executor/models/kolibri1_forward.h"

TEST_CASE("kolibri1 forward arms the ggml flash order") {
  CHECK(vllm::Kolibri1GgmlFlashOrderArm() == true);
}

TEST_CASE("VT_KOLIBRI11_U3_FLASH_ORDER=0 declines the arm (A/B hatch)") {
  ::setenv("VT_KOLIBRI11_U3_FLASH_ORDER", "0", 1);
  CHECK(vllm::Kolibri1GgmlFlashOrderArm() == false);
  ::setenv("VT_KOLIBRI11_U3_FLASH_ORDER", "1", 1);
  CHECK(vllm::Kolibri1GgmlFlashOrderArm() == true);
  ::unsetenv("VT_KOLIBRI11_U3_FLASH_ORDER");
}
