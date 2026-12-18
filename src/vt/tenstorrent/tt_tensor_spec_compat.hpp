// Compat shim for the tt-metal pin forward (tt-metal 9cca6a3e893, built at source head 6d4d8323dc + SFPI 8.6.0).
//
// The updated tt-metal stack moved the tensor spec headers under the
// `experimental` include subtree:
//   tt-metalium/tensor/spec/... -> tt-metalium/tensor/spec/...
// Everything else this backend includes stayed put. Include this header
// instead of the four spec paths directly so the next move is a one-file fix.
#pragma once

#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/layout/page_config.hpp>
