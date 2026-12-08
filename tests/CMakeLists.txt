# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(mpds_tests LANGUAGES C CXX)
enable_testing()

find_package(mpds_core CONFIG REQUIRED)

# Consumer executables follow the public components under include/mpds/.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

option(MPDS_BENCHMARKS_ONLY "Build benchmarks instead of correctness tests" OFF)
if(MPDS_BENCHMARKS_ONLY)
  file(GLOB_RECURSE MPDS_CONSUMER_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/benchmark_*/benchmark_*.cpp")
else()
  find_package(Threads REQUIRED)
  add_subdirectory(test_dataset/fixtures/v2 EXCLUDE_FROM_ALL)
  file(GLOB_RECURSE MPDS_CONSUMER_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/test_*/test_*.cpp")
endif()

foreach(source IN LISTS MPDS_CONSUMER_SOURCES)
  file(RELATIVE_PATH relative "${CMAKE_CURRENT_SOURCE_DIR}" "${source}")
  string(REPLACE "/" "_" target "${relative}")
  string(REGEX REPLACE "\\.cpp$" "" target "mpds_${target}")

  add_executable(${target} "${source}")
  target_link_libraries(${target} PRIVATE mpds_core::mpds_core)

  if(MPDS_BENCHMARKS_ONLY)
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES LABELS benchmark)
    continue()
  endif()

  target_sources(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/support/main.cpp")
  target_link_libraries(${target} PRIVATE Threads::Threads)
  target_compile_definitions(${target} PRIVATE
    MPDS_CONTAINER_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test_container/fixtures"
    MPDS_DATASET_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test_dataset/fixtures")
  # These are assertion-based standalone programs: never compile out assert().
  if(MSVC)
    target_compile_options(${target} PRIVATE /UNDEBUG)
  else()
    target_compile_options(${target} PRIVATE -UNDEBUG)
  endif()

  if(relative STREQUAL "test_dataset/test_dataset_io.cpp")
    add_test(NAME ${target}
      COMMAND ${target} "${PROJECT_BINARY_DIR}/io-dataset-test.bin")
    set_tests_properties(${target} PROPERTIES SKIP_RETURN_CODE 77 LABELS integration)
  elseif(relative STREQUAL "test_dataset/test_dataset_codecs.cpp")
    # TODO: Restore H.265 coverage after the x265 CPU-dispatch portability
    # issue is resolved and validated on Orin:
    # https://github.com/Multicorewareinc/x265/issues/735
    foreach(codec_case IN ITEMS json arraycodec h264 av1 av1-preference jpeg x264-timing)
      add_test(NAME "${target}_${codec_case}" COMMAND ${target} "${codec_case}")
      set_tests_properties("${target}_${codec_case}" PROPERTIES
        SKIP_RETURN_CODE 77 LABELS integration)
      if(codec_case STREQUAL "av1-preference")
        set_tests_properties("${target}_${codec_case}" PROPERTIES
          ENVIRONMENT "GST_PLUGIN_FEATURE_RANK=svtav1enc:512,rav1enc:64")
      endif()
    endforeach()
  else()
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES SKIP_RETURN_CODE 77)
    if(relative MATCHES "^test_(dataset|container)/")
      set_tests_properties(${target} PROPERTIES LABELS integration)
    else()
      set_tests_properties(${target} PROPERTIES LABELS unit)
    endif()
  endif()
endforeach()
