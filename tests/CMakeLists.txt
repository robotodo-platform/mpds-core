# C++ tests mirror src/: test_<component>/test_<name>.cpp.
# CMake automatically discovers new files; no per-file target registration.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
if(EMSCRIPTEN)
  if(MPDS_BUILD_WEB_TEST_FIXTURES)
    # The browser harness executes these C++ tests through real WebCodecs.
    function(mpds_add_web_fixture name source output)
      add_executable(${name} "${source}")
      target_link_libraries(${name} PRIVATE mpds::core)
      target_compile_options(${name} PRIVATE -fexceptions)
      target_link_options(${name} PRIVATE
        -fexceptions
        "-sMODULARIZE=1" "-sEXPORT_ES6=1" "-sENVIRONMENT=web,worker"
        "-sALLOW_MEMORY_GROWTH=1" "-sNO_EXIT_RUNTIME=1"
        "-sEXPORTED_FUNCTIONS=[\"_malloc\",\"_free\"]"
        "-sEXPORTED_RUNTIME_METHODS=[\"HEAPU8\",\"UTF8ToString\"]")
      set_target_properties(${name} PROPERTIES
        SUFFIX ".mjs"
        OUTPUT_NAME "${output}"
        RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/web")
    endfunction()
    mpds_add_web_fixture(mpds_web_codec_fixture
      "${CMAKE_CURRENT_SOURCE_DIR}/test_codecs/test_av_webcodecs/test_codec.cpp" "codec-wasm")
    mpds_add_web_fixture(mpds_web_dataset_fixture
      "${CMAKE_CURRENT_SOURCE_DIR}/test_codecs/test_av_webcodecs/test_dataset.cpp" "dataset-wasm")
  endif()
  return()
endif()

if(MPDS_WITH_GSTREAMER)
  option(MPDS_TEST_NVIDIA "Enable NVIDIA NVENC/NVDEC hardware integration tests" OFF)
  option(MPDS_TEST_JETSON_V4L2 "Enable Jetson V4L2/NVMM hardware integration tests" OFF)
  if(MPDS_TEST_JETSON_V4L2)
    option(MPDS_TEST_JETSON_BFRAMES "Enable known-failing Thor V4L2 B-frame timestamp tests" OFF)
  endif()
endif()

find_program(MPDS_TEST_FFMPEG ffmpeg)
find_program(MPDS_TEST_FFPROBE ffprobe)

file(GLOB_RECURSE MPDS_TEST_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/test_*/test_*.cpp")

foreach(source IN LISTS MPDS_TEST_SOURCES)
  file(RELATIVE_PATH relative "${CMAKE_CURRENT_SOURCE_DIR}" "${source}")
  get_filename_component(directory "${relative}" DIRECTORY)

  # WebCodecs tests are built for Emscripten above, not a native executable.
  if(directory STREQUAL "test_codecs/test_av_webcodecs")
    continue()
  endif()
  if(directory STREQUAL "test_codecs/test_av_gstreamer" AND NOT MPDS_WITH_GSTREAMER)
    continue()
  endif()
  if(relative STREQUAL "test_codecs/test_av_gstreamer/test_cuda_interop.cpp"
      AND (NOT MPDS_WITH_GSTREAMER_CUDA OR NOT MPDS_TEST_NVIDIA))
    continue()
  endif()
  if((relative STREQUAL "test_dataset/test_dataset_factory.cpp"
       OR relative STREQUAL "test_dataset/test_dataset_concurrency.cpp"
       OR relative STREQUAL "test_container/test_mp4_video_track.cpp")
      AND NOT MPDS_WITH_GSTREAMER)
    continue()
  endif()

  string(REPLACE "/" "_" test_name "${relative}")
  string(REGEX REPLACE "\\.cpp$" "" test_name "${test_name}")
  set(target "mpds_${test_name}")

  add_executable(${target} "${source}" "${CMAKE_CURRENT_SOURCE_DIR}/support/main.cpp")
  target_link_libraries(${target} PRIVATE mpds::core)
  target_compile_definitions(${target} PRIVATE
    MPDS_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
    MPDS_TEST_OUTPUT_DIR="${PROJECT_BINARY_DIR}")
  # These are assertion-based standalone programs: never compile out assert().
  if(MSVC)
    target_compile_options(${target} PRIVATE /UNDEBUG)
  else()
    target_compile_options(${target} PRIVATE -UNDEBUG)
  endif()

  if(directory STREQUAL "test_codecs/test_av_gstreamer")
    target_link_libraries(${target} PRIVATE PkgConfig::GSTREAMER)
    target_compile_definitions(${target} PRIVATE MPDS_TEST_GSTREAMER_IMAGE=1)
    if(MPDS_TEST_FFMPEG)
      target_compile_definitions(${target} PRIVATE MPDS_TEST_FFMPEG="${MPDS_TEST_FFMPEG}")
    endif()
  endif()
  if(relative STREQUAL "test_codecs/test_av_gstreamer/test_cuda_interop.cpp")
    target_link_libraries(${target} PRIVATE PkgConfig::GSTREAMER_CUDA CUDA::cuda_driver)
  endif()
  if(MPDS_WITH_GSTREAMER AND
      (relative STREQUAL "test_dataset/test_dataset_json.cpp"
       OR relative STREQUAL "test_dataset/test_dataset_schema.cpp"))
    target_link_libraries(${target} PRIVATE PkgConfig::GSTREAMER)
    target_compile_definitions(${target} PRIVATE MPDS_TEST_GSTREAMER_IMAGE=1)
  endif()
  if(MPDS_WITH_GSTREAMER AND
      (relative STREQUAL "test_dataset/test_dataset_concurrency.cpp"
       OR relative STREQUAL "test_container/test_mp4_video_track.cpp"))
    target_link_libraries(${target} PRIVATE PkgConfig::GSTREAMER)
  endif()

  if(relative STREQUAL "test_dataset/test_dataset_io.cpp")
    add_test(NAME ${target}
      COMMAND ${target} "${PROJECT_BINARY_DIR}/io-dataset-test.bin")
  else()
    add_test(NAME ${target} COMMAND ${target})
  endif()
  set_tests_properties(${target} PROPERTIES SKIP_RETURN_CODE 77)

  if(directory STREQUAL "test_codecs/test_av_gstreamer" AND
      relative STREQUAL "test_codecs/test_av_gstreamer/test_cuda_interop.cpp")
    set_tests_properties(${target} PROPERTIES LABELS hardware
      ENVIRONMENT "G_DEBUG=fatal-criticals" TIMEOUT 120)
  elseif(relative MATCHES "^test_dataset/" OR relative MATCHES "^test_container/"
      OR directory STREQUAL "test_codecs/test_av_gstreamer")
    set_tests_properties(${target} PROPERTIES LABELS integration)
  else()
    set_tests_properties(${target} PROPERTIES LABELS unit)
  endif()
endforeach()

# A single GStreamer executable retains additional hardware modes. These are
# CLI modes, not independently discoverable C++ files.
if(MPDS_WITH_GSTREAMER)
  set(codec_test mpds_test_codecs_test_av_gstreamer_test_codec)
  add_test(NAME mpds_gstreamer_native_image_tests
    COMMAND ${codec_test} --native-image)
  set_tests_properties(mpds_gstreamer_native_image_tests PROPERTIES
    LABELS integration SKIP_RETURN_CODE 77)
  if(MPDS_TEST_NVIDIA)
    add_test(NAME mpds_nvenc_rgb_gray_tests COMMAND ${codec_test} --nvenc-rgb-gray)
    add_test(NAME mpds_nvidia_codec_tests COMMAND ${codec_test} --nvidia)
    if(MPDS_WITH_GSTREAMER_CUDA)
      add_test(NAME mpds_nvenc_cuda_handoff_tests COMMAND ${codec_test} --nvenc-cuda-handoff)
      add_test(NAME mpds_nvidia_shared_cuda_tests COMMAND ${codec_test} --nvidia-shared)
    endif()
  endif()
  if(MPDS_TEST_JETSON_V4L2)
    add_test(NAME mpds_v4l2_rgb_gray_tests COMMAND ${codec_test} --v4l2-rgb-gray)
    add_test(NAME mpds_jetson_v4l2_tests COMMAND ${codec_test} --jetson-v4l2-b0)
    if(MPDS_TEST_JETSON_BFRAMES)
      add_test(NAME mpds_jetson_v4l2_bframes_tests
        COMMAND ${codec_test} --jetson-v4l2-b2)
    endif()
  endif()
  foreach(name IN ITEMS mpds_nvenc_rgb_gray_tests mpds_nvenc_cuda_handoff_tests
      mpds_nvidia_codec_tests mpds_nvidia_shared_cuda_tests
      mpds_v4l2_rgb_gray_tests mpds_jetson_v4l2_tests
      mpds_jetson_v4l2_bframes_tests)
    if(TEST ${name})
      set_tests_properties(${name} PROPERTIES LABELS hardware TIMEOUT 60 SKIP_RETURN_CODE 77
        ENVIRONMENT "G_DEBUG=fatal-criticals")
    endif()
  endforeach()
endif()

# Optional independent FFmpeg/FFprobe interoperability verification.
if(MPDS_TEST_FFPROBE)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME mpds_editlist_interop
      COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/verify_editlist.py"
      "${MPDS_TEST_FFPROBE}" "${PROJECT_BINARY_DIR}/aligned.mp4"
      "${PROJECT_BINARY_DIR}/negative_dts.mp4")
    set_tests_properties(mpds_editlist_interop PROPERTIES
      DEPENDS mpds_test_container_test_mp4 LABELS integration)
  endif()
endif()
if(MPDS_TEST_FFMPEG)
  add_test(NAME mpds_codec_remux_decode COMMAND "${MPDS_TEST_FFMPEG}" -v error -xerror
    -i "${PROJECT_BINARY_DIR}/remux.mp4" -map 0:v -f null -)
  set_tests_properties(mpds_codec_remux_decode PROPERTIES
    DEPENDS mpds_test_container_test_mp4 LABELS integration)
endif()

# Browser harness is only a transport for the C++ Emscripten tests.
find_program(MPDS_TEST_NODE node)
if(MPDS_TEST_NODE AND MPDS_TEST_FFMPEG AND MPDS_TEST_FFPROBE)
  if(DEFINED ENV{MPDS_PLAYWRIGHT_MODULE})
    add_test(NAME mpds_webcodecs_chromium_tests COMMAND "${MPDS_TEST_NODE}" --test
      "${PROJECT_SOURCE_DIR}/scripts/webcodecs_harness.mjs")
    set_tests_properties(mpds_webcodecs_chromium_tests PROPERTIES
      ENVIRONMENT "MPDS_WEB_BROWSER=chromium;MPDS_PLAYWRIGHT_MODULE=$ENV{MPDS_PLAYWRIGHT_MODULE};MPDS_CHROMIUM_EXECUTABLE=$ENV{MPDS_CHROMIUM_EXECUTABLE};MPDS_WASM_BROWSER_MODULE=$ENV{MPDS_WASM_BROWSER_MODULE};MPDS_DATASET_WASM_MODULE=$ENV{MPDS_DATASET_WASM_MODULE}"
      LABELS browser TIMEOUT 120)
  endif()
  if(DEFINED ENV{MPDS_SELENIUM_MODULE} AND DEFINED ENV{MPDS_GECKODRIVER})
    add_test(NAME mpds_webcodecs_firefox_tests COMMAND "${MPDS_TEST_NODE}" --test
      "${PROJECT_SOURCE_DIR}/scripts/webcodecs_harness.mjs")
    set_tests_properties(mpds_webcodecs_firefox_tests PROPERTIES
      ENVIRONMENT "MPDS_WEB_BROWSER=firefox;MPDS_SELENIUM_MODULE=$ENV{MPDS_SELENIUM_MODULE};MPDS_GECKODRIVER=$ENV{MPDS_GECKODRIVER};MPDS_WASM_BROWSER_MODULE=$ENV{MPDS_WASM_BROWSER_MODULE};MPDS_DATASET_WASM_MODULE=$ENV{MPDS_DATASET_WASM_MODULE}"
      LABELS browser TIMEOUT 120)
  endif()
endif()
