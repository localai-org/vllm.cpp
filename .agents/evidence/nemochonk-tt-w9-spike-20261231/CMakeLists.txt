# SCRATCH SPIKE BUILD — deliberately NOT referenced by the repository's
# CMakeLists.txt. No gate, suite, or target list includes this file; it exists
# only for the explicit build invocation recorded in
# .agents/evidence/nemochonk-tt-w9-spike-20261231/NOTES.md.
# Build (from the worktree root):
#   cmake -S .agents/evidence/nemochonk-tt-w9-spike-20261231 -B /tmp/nemochonk-tt-w9-build \
#     -DCMAKE_PREFIX_PATH="/tmp/ttmetal-freshen-20261218/install/lib64/cmake;/tmp/ttmetal-freshen-20261218/install/share/cmake" \
#     -DCMAKE_BUILD_TYPE=Release -G Ninja
#   ninja -C /tmp/nemochonk-tt-w9-build
# Run (after the device ritual, from the worktree source root):
#   TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium \
#     taskset -c 32-63 /tmp/nemochonk-tt-w9-build/probe_elementwise_fp8
# NOTE: the include set is TTNN's own dirs plus the worktree include/ —
# deliberately NOT the tree's third_party/ (the nlohmann ABI trap the tree's
# CMakeLists.txt:1920-1936 records for tenstorrent_ops.cpp).
cmake_minimum_required(VERSION 3.24)
project(nemochonk_tt_w9_fp8_spike CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(TT-Metalium QUIET)
find_package(TT-NN REQUIRED)
add_executable(probe_elementwise_fp8 probe_elementwise_fp8.cpp)
target_link_libraries(probe_elementwise_fp8 PRIVATE TTNN::TTNN)
target_include_directories(probe_elementwise_fp8
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../include)
add_executable(probe_matmul_bfp8 probe_matmul_bfp8.cpp)
target_link_libraries(probe_matmul_bfp8 PRIVATE TTNN::TTNN)
target_include_directories(probe_matmul_bfp8
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../include)
