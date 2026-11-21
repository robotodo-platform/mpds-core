# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(mpds_benchmarks LANGUAGES C CXX)
enable_testing()

find_package(mpds_core CONFIG REQUIRED)

add_executable(mpds_dataset_multitrack_bench dataset_multitrack_bench.cpp)
target_link_libraries(mpds_dataset_multitrack_bench PRIVATE mpds_core::mpds_core)
add_test(NAME mpds_dataset_multitrack_bench COMMAND mpds_dataset_multitrack_bench)
