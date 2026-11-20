# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)

# Standalone invocation is supported; in the test build, mpds_core already
# exists and the generator reuses its configured dependencies and toolchain.
if(NOT TARGET mpds_core)
  project(mpds_golden_v2 LANGUAGES C CXX)
  add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../../../.." core)
endif()

add_executable(mpds_generate_golden_v2 generate.cpp)
target_link_libraries(mpds_generate_golden_v2 PRIVATE mpds_core)
target_compile_definitions(mpds_generate_golden_v2 PRIVATE
  MPDS_GOLDEN_DIR="${CMAKE_CURRENT_LIST_DIR}/..")
