cmake_minimum_required(VERSION 3.20)
project(mpds_benchmarks LANGUAGES C CXX)
include(CTest)
add_subdirectory(.. "${CMAKE_CURRENT_BINARY_DIR}/core")
find_package(PkgConfig REQUIRED)
pkg_check_modules(GSTREAMER REQUIRED IMPORTED_TARGET
  gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0 gstreamer-pbutils-1.0)

# Preserve executable paths after moving benchmark configuration.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
add_executable(mpds_torchcodec_parity torchcodec_parity.cpp)
target_link_libraries(mpds_torchcodec_parity PRIVATE mpds_core PkgConfig::GSTREAMER)
if(MPDS_WITH_GSTREAMER_CUDA)
  target_compile_definitions(mpds_torchcodec_parity PRIVATE MPDS_BENCH_CUDA=1)
  target_link_libraries(mpds_torchcodec_parity PRIVATE CUDA::cuda_driver)
endif()
add_executable(mpds_mp4_compare mp4_compare.cpp)
target_link_libraries(mpds_mp4_compare PRIVATE mpds_core PkgConfig::GSTREAMER)
add_executable(mpds_mp4_encode_compare mp4_encode_compare.cpp)
target_link_libraries(mpds_mp4_encode_compare PRIVATE mpds_core PkgConfig::GSTREAMER)
add_executable(mpds_dataset_multitrack_bench dataset_multitrack_bench.cpp)
target_link_libraries(mpds_dataset_multitrack_bench PRIVATE mpds_core PkgConfig::GSTREAMER)
add_executable(mpds_dataset_bench dataset_bench.cpp)
target_compile_definitions(mpds_dataset_bench PRIVATE MPDS_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures")
target_link_libraries(mpds_dataset_bench PRIVATE mpds_core PkgConfig::GSTREAMER)
target_compile_definitions(mpds_dataset_bench PRIVATE
  MPDS_BENCH_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
  MPDS_BENCH_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
  MPDS_BENCH_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
  MPDS_BENCH_PROCESSOR="${CMAKE_SYSTEM_PROCESSOR}")
if(BUILD_TESTING)
  add_test(NAME mpds_dataset_benchmark_smoke COMMAND mpds_dataset_bench --smoke)
endif()
add_executable(mpds_nvidia_dataset_bench nvidia_dataset_bench.cpp)
target_link_libraries(mpds_nvidia_dataset_bench PRIVATE mpds_core PkgConfig::GSTREAMER)
if(BUILD_TESTING AND MPDS_TEST_NVIDIA)
  # Exercising repeated Dataset seeks catches GStreamer decoder-state
  # regressions absent from short NVENC/NVDEC round-trip fixtures.
  add_test(NAME mpds_nvidia_dataset_benchmark_smoke COMMAND mpds_nvidia_dataset_bench --smoke)
  set_tests_properties(mpds_nvidia_dataset_benchmark_smoke PROPERTIES
    ENVIRONMENT "G_DEBUG=fatal-criticals" TIMEOUT 120)
  if(MPDS_WITH_GSTREAMER_CUDA)
    add_test(NAME mpds_nvidia_shared_context_benchmark_smoke COMMAND mpds_nvidia_dataset_bench --smoke)
    set_tests_properties(mpds_nvidia_shared_context_benchmark_smoke PROPERTIES
      ENVIRONMENT "G_DEBUG=fatal-criticals;MPDS_BENCH_SHARE_CUDA_CONTEXT=1" TIMEOUT 120)
  endif()
endif()
if(BUILD_TESTING AND MPDS_TEST_JETSON_V4L2)
  # The smoke case deliberately uses B=0: Thor's V4L2 B=2 encoder may
  # stall and is independently gated behind MPDS_TEST_JETSON_BFRAMES.
  add_test(NAME mpds_jetson_v4l2_dataset_benchmark_smoke
    COMMAND mpds_nvidia_dataset_bench 320 180 36 18 0)
  set_tests_properties(mpds_jetson_v4l2_dataset_benchmark_smoke PROPERTIES
    ENVIRONMENT "G_DEBUG=fatal-criticals;MPDS_BENCH_JETSON_V4L2=1" TIMEOUT 120)
endif()
