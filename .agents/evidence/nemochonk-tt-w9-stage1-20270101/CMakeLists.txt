# SCRATCH STAGE-1 PROBE BUILD — deliberately NOT referenced by the
# repository's CMakeLists.txt. No gate, suite, or target list includes this
# file; it exists only for the explicit build invocation recorded in
# .agents/evidence/nemochonk-tt-w9-stage1-20270101/NOTES.md (the spike's
# pattern, unchanged).
# Build (from the worktree root):
#   cmake -S .agents/evidence/nemochonk-tt-w9-stage1-20270101 -B /tmp/nemochonk-tt-w9-stage1-build \
#     -DCMAKE_PREFIX_PATH="/tmp/ttmetal-freshen-20261218/install/lib64/cmake;/tmp/ttmetal-freshen-20261218/install/share/cmake" \
#     -DCMAKE_BUILD_TYPE=Release -G Ninja
#   ninja -C /tmp/nemochonk-tt-w9-stage1-build
# Run the HOST probe anywhere; the DEVICE probe only under the ritual
# (flock, luwen reset, shm cleanup, metal-cache wipe), from the worktree
# source root:
#   TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium \
#     taskset -c 32-63 /tmp/nemochonk-tt-w9-stage1-build/probe_sdpa_exec
# NOTE: the include set is TTNN's own dirs plus the worktree include/ —
# deliberately NOT the tree's third_party/ (the nlohmann ABI trap the tree's
# CMakeLists.txt:1920-1936 records for tenstorrent_ops.cpp).
cmake_minimum_required(VERSION 3.24)
project(nemochonk_tt_w9_stage1 CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(TT-NN REQUIRED)
add_executable(probe_geometry_map probe_geometry_map.cpp)
target_link_libraries(probe_geometry_map PRIVATE TTNN::TTNN)
target_include_directories(probe_geometry_map
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../include
          /tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium/ttnn/cpp)
add_executable(probe_sdpa_exec probe_sdpa_exec.cpp)
target_link_libraries(probe_sdpa_exec PRIVATE TTNN::TTNN)
target_include_directories(probe_sdpa_exec
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../include
          /tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium/ttnn/cpp)
