cmake_minimum_required(VERSION 3.20)
project(mpds_core VERSION 0.1.0 LANGUAGES C CXX)

include(FetchContent)
include(GNUInstallDirs)
# Dataset schema and JSON feature values use jsoncons.
set(BUILD_SHARED_LIBS OFF)
# jsoncons provides structured schema serialization; it is not wrapped in a
# project-owned JSON helper API.
FetchContent_Declare(jsoncons
  GIT_REPOSITORY https://github.com/danielaparker/jsoncons.git
  GIT_TAG d35782026b6208d7c0ed80f5a8165a7a3b868e2f
  SOURCE_SUBDIR __mpds_header_only_no_cmake
)
FetchContent_MakeAvailable(jsoncons)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/dlpack/include/dlpack/dlpack.h")
  message(FATAL_ERROR "DLPack submodule missing; run git submodule update --init --recursive")
endif()

option(MPDS_CORE_SHARED "Build the core as a shared library for native C++ kernels" OFF)
set(MPDS_CORE_LIBRARY_TYPE STATIC)
if(MPDS_CORE_SHARED)
  set(MPDS_CORE_LIBRARY_TYPE SHARED)
endif()

add_library(mpds_core ${MPDS_CORE_LIBRARY_TYPE}
  src/codecs/data_json.cpp
  src/dataset.cpp
  src/container/mp4_track_decoder.cpp
  src/container/mp4_track_encoder.cpp
  src/spec.cpp
  src/datatypes/buffer.cpp
  src/datatypes/image.cpp
  src/datatypes/tensor.cpp
  src/utils/fraction.cpp
  src/utils/io.cpp)
if(NOT EMSCRIPTEN)
  target_sources(mpds_core PRIVATE src/utils/executor.cpp)
endif()
target_include_directories(mpds_core PUBLIC $<BUILD_INTERFACE:${jsoncons_SOURCE_DIR}/include>)
target_include_directories(mpds_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/dlpack/include>)
add_library(mpds::core ALIAS mpds_core)
target_compile_features(mpds_core PUBLIC cxx_std_20)
target_include_directories(mpds_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_options(mpds_core PRIVATE -Wall -Wextra -Wpedantic)
if(NOT EMSCRIPTEN)
  install(TARGETS mpds_core LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  install(DIRECTORY include/mpds DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  install(FILES thirdparty/dlpack/include/dlpack/dlpack.h
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/dlpack")
endif()

option(MPDS_WITH_GSTREAMER "Build GStreamer codec" OFF)
if(MPDS_WITH_GSTREAMER)
  find_package(PkgConfig REQUIRED)
endif()
  include(ExternalProject)
  set(GPAC_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/gpac")
  if(NOT EXISTS "${GPAC_SOURCE_DIR}/configure")
    message(FATAL_ERROR "GPAC submodule missing; run git submodule update --init --recursive")
  endif()
  set(GPAC_PREFIX "${CMAKE_CURRENT_BINARY_DIR}/gpac-install")
  file(MAKE_DIRECTORY "${GPAC_PREFIX}/include")
  # Browser MPDS executes on the event loop: GPAC's default Emscripten
  # configuration enables pthreads, but isomedia can run without them.
  # --enable-dasher keeps GPAC's MPD structures available to its shared
  # media_tools/mpd.c compilation unit (isomedia-only otherwise fails).
  # Keep the browser build independent of cross-origin isolation.
  if(EMSCRIPTEN)
    set(MPDS_GPAC_CONFIG_ARGS
      "--emscripten" "--disable-threads" "--isomedia-only"
      "--enable-dasher" "--static-build")
    set(MPDS_GPAC_BUILD_COMMAND make -j2 lib)
  else()
    set(MPDS_GPAC_CONFIG_ARGS
      "--isomedia-only" "--enable-dasher" "--static-build"
      "--disable-dvb4linux" "--disable-alsa" "--disable-pulseaudio"
      "--disable-jack" "--disable-oss" "--use-curl=no" "--use-ssl=no"
      "--use-nghttp2=no" "--use-ngtcp2=no" "--use-nghttp3=no")
    set(MPDS_GPAC_BUILD_COMMAND make -j2 lib)
  endif()
  ExternalProject_Add(gpac_build
    SOURCE_DIR "${GPAC_SOURCE_DIR}"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/gpac-build"
    CONFIGURE_COMMAND "${GPAC_SOURCE_DIR}/configure" "--prefix=${GPAC_PREFIX}" ${MPDS_GPAC_CONFIG_ARGS}
    # For Emscripten, GPAC's command-line programs are not part of MPDS and
    # can pull compositor/audio symbols disabled in our isomedia-only runtime.
    BUILD_COMMAND ${MPDS_GPAC_BUILD_COMMAND}
    INSTALL_COMMAND make install
    BUILD_BYPRODUCTS "${GPAC_PREFIX}/lib/libgpac_static.a"
    INSTALL_DIR "${GPAC_PREFIX}"
    UPDATE_COMMAND ""
  )
  add_library(mpds_gpac STATIC IMPORTED GLOBAL)
  set_target_properties(mpds_gpac PROPERTIES
    IMPORTED_LOCATION "${GPAC_PREFIX}/lib/libgpac_static.a"
    INTERFACE_INCLUDE_DIRECTORIES "${GPAC_PREFIX}/include"
  )
  add_dependencies(mpds_gpac gpac_build)
  target_sources(mpds_core PRIVATE src/container/mp4.cpp)
  target_link_libraries(mpds_core PUBLIC mpds_gpac)
  if(EMSCRIPTEN)
    target_link_libraries(mpds_core PUBLIC m z)
    target_link_options(mpds_core INTERFACE
      "-sUSE_ZLIB=1" "-sUSE_LIBJPEG=1" "-sUSE_LIBPNG=1")
  else()
    # The isomedia-only GPAC build disables optional host multimedia packages.
    find_package(Threads REQUIRED)
    find_package(ZLIB REQUIRED)
    target_link_libraries(mpds_core PUBLIC ${CMAKE_DL_LIBS} m ZLIB::ZLIB Threads::Threads)
    # GPAC's static isomedia library may enable LZMA when available on the
    # target (notably Jetson). Link its optional dependency explicitly.
    find_package(LibLZMA QUIET)
    if(LIBLZMA_FOUND)
      target_link_libraries(mpds_core PUBLIC LibLZMA::LibLZMA)
    endif()
  endif()
  add_dependencies(mpds_core gpac_build)
if(MPDS_WITH_GSTREAMER)
  pkg_check_modules(GSTREAMER REQUIRED IMPORTED_TARGET
    gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0 gstreamer-pbutils-1.0)
  target_compile_definitions(mpds_core PRIVATE MPDS_WITH_GSTREAMER=1)
  target_sources(mpds_core PRIVATE src/codecs/av_gstreamer/codec.cpp)
  target_link_libraries(mpds_core PRIVATE PkgConfig::GSTREAMER)
  option(MPDS_WITH_GSTREAMER_CUDA "Build shared CUDA context support (requires CUDA headers)" OFF)
  if(MPDS_WITH_GSTREAMER_CUDA)
    pkg_check_modules(GSTREAMER_CUDA REQUIRED IMPORTED_TARGET gstreamer-cuda-1.0)
    find_package(CUDAToolkit REQUIRED)
    # CUDA::cuda_driver links against the toolkit's driver stub, whose RPATH
    # must not precede real toolkit libraries (notably NVRTC) at runtime.
    list(PREPEND CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
    target_link_libraries(mpds_core PRIVATE PkgConfig::GSTREAMER_CUDA CUDA::cuda_driver)
    target_compile_definitions(mpds_core PRIVATE MPDS_HAS_GSTREAMER_CUDA=1)
  endif()
endif()

if(EMSCRIPTEN)
  target_sources(mpds_core PRIVATE src/codecs/av_webcodecs/codec.cpp)
  # Dataset, typed codec APIs, and coroutine promises propagate exceptions
  # across asynchronous callbacks. Emscripten does not necessarily enable
  # exception catches for static-library objects by default. Enabling
  # exceptions only in the final fixture executable leaves Task promises
  # suspended forever on codec errors.
  target_compile_options(mpds_core PRIVATE -fexceptions)
  target_link_options(mpds_core INTERFACE -fexceptions)
  option(MPDS_BUILD_WEB_TEST_FIXTURES
    "Build real-browser WebCodecs and MPDS Dataset integration fixtures" OFF)
  if(MPDS_BUILD_WEB_TEST_FIXTURES)
    # Test-only WASM exports. Browser adapters remain in the normal
    # mpds_core library; these binaries supply native integration drivers.
    function(mpds_add_browser_fixture target source output_name)
      add_executable(${target} "${source}")
      target_link_libraries(${target} PRIVATE mpds::core)
      target_compile_options(${target} PRIVATE -fexceptions)
      target_link_options(${target} PRIVATE
        -fexceptions
        "-sMODULARIZE=1" "-sEXPORT_ES6=1" "-sENVIRONMENT=web,worker"
        "-sALLOW_MEMORY_GROWTH=1" "-sNO_EXIT_RUNTIME=1"
        "-sEXPORTED_FUNCTIONS=[\"_malloc\",\"_free\"]"
        "-sEXPORTED_RUNTIME_METHODS=[\"HEAPU8\",\"UTF8ToString\"]")
      set_target_properties(${target} PROPERTIES
        SUFFIX ".mjs"
        OUTPUT_NAME "${output_name}"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/web")
    endfunction()

    mpds_add_browser_fixture(mpds_web_codec_fixture
      tests/codecs_test/av_webcodecs/codec_test.cpp "codec-wasm")
    mpds_add_browser_fixture(mpds_web_dataset_fixture
      tests/codecs_test/av_webcodecs/dataset_test.cpp "dataset-wasm")
  endif()
endif()

include(CTest)
if(NOT EMSCRIPTEN)
  if(BUILD_TESTING)
    add_executable(mpds_io_dataset_tests tests/dataset_test/dataset_io_test.cpp)
    target_link_libraries(mpds_io_dataset_tests PRIVATE mpds::core)
    add_test(NAME mpds_io_dataset_tests
      COMMAND mpds_io_dataset_tests "${CMAKE_CURRENT_BINARY_DIR}/io-dataset-test.bin")
  endif()
endif()

if(BUILD_TESTING)
  # Real-browser WebCodecs tests require Playwright plus a browser binary
  # and FFmpeg to generate the actual AVC test streams. Never substitute
  # mocked VideoDecoder/VideoFrame objects for a passing browser test.
  find_program(MPDS_TEST_NODE node)
  find_program(MPDS_TEST_FFMPEG_BROWSER ffmpeg)
  find_program(MPDS_TEST_FFPROBE_BROWSER ffprobe)
  if(MPDS_TEST_NODE AND MPDS_TEST_FFMPEG_BROWSER AND MPDS_TEST_FFPROBE_BROWSER)
    if(DEFINED ENV{MPDS_PLAYWRIGHT_MODULE})
      add_test(NAME mpds_webcodecs_chromium_tests COMMAND "${MPDS_TEST_NODE}" --test
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/codecs_test/av_webcodecs/browser_test.mjs")
      set_tests_properties(mpds_webcodecs_chromium_tests PROPERTIES
        ENVIRONMENT "MPDS_WEB_BROWSER=chromium;MPDS_PLAYWRIGHT_MODULE=$ENV{MPDS_PLAYWRIGHT_MODULE};MPDS_CHROMIUM_EXECUTABLE=$ENV{MPDS_CHROMIUM_EXECUTABLE};MPDS_WASM_BROWSER_MODULE=$ENV{MPDS_WASM_BROWSER_MODULE};MPDS_DATASET_WASM_MODULE=$ENV{MPDS_DATASET_WASM_MODULE}"
        TIMEOUT 120)
    endif()
    if(DEFINED ENV{MPDS_SELENIUM_MODULE} AND DEFINED ENV{MPDS_GECKODRIVER})
      add_test(NAME mpds_webcodecs_firefox_tests COMMAND "${MPDS_TEST_NODE}" --test
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/codecs_test/av_webcodecs/browser_test.mjs")
      set_tests_properties(mpds_webcodecs_firefox_tests PROPERTIES
        ENVIRONMENT "MPDS_WEB_BROWSER=firefox;MPDS_SELENIUM_MODULE=$ENV{MPDS_SELENIUM_MODULE};MPDS_GECKODRIVER=$ENV{MPDS_GECKODRIVER};MPDS_WASM_BROWSER_MODULE=$ENV{MPDS_WASM_BROWSER_MODULE};MPDS_DATASET_WASM_MODULE=$ENV{MPDS_DATASET_WASM_MODULE}"
        TIMEOUT 120)
    endif()
  endif()
  if(MPDS_WITH_GSTREAMER)
    add_executable(mpds_gstreamer_tests tests/codecs_test/av_gstreamer/codec_test.cpp)
    target_link_libraries(mpds_gstreamer_tests PRIVATE
      mpds::core PkgConfig::GSTREAMER)
    target_compile_definitions(mpds_gstreamer_tests PRIVATE MPDS_TEST_GSTREAMER_IMAGE=1)
    target_compile_definitions(mpds_gstreamer_tests PRIVATE MPDS_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
    find_program(MPDS_TEST_FFMPEG ffmpeg)
    if(MPDS_TEST_FFMPEG)
      target_compile_definitions(mpds_gstreamer_tests PRIVATE MPDS_TEST_FFMPEG="${MPDS_TEST_FFMPEG}")
    endif()
    add_test(NAME mpds_gstreamer_tests COMMAND mpds_gstreamer_tests)
    add_test(NAME mpds_gstreamer_native_image_tests
      COMMAND mpds_gstreamer_tests --native-image)
    option(MPDS_TEST_NVIDIA "Enable NVIDIA NVENC/NVDEC hardware integration tests" OFF)
    option(MPDS_TEST_JETSON_V4L2 "Enable Jetson V4L2/NVMM hardware integration tests" OFF)
    if(MPDS_TEST_NVIDIA)
      add_test(NAME mpds_nvenc_rgb_gray_tests COMMAND mpds_gstreamer_tests --nvenc-rgb-gray)
      add_test(NAME mpds_nvenc_cuda_handoff_tests COMMAND mpds_gstreamer_tests --nvenc-cuda-handoff)
      add_test(NAME mpds_nvidia_codec_tests COMMAND mpds_gstreamer_tests --nvidia)
      if(MPDS_WITH_GSTREAMER_CUDA)
        add_test(NAME mpds_nvidia_shared_cuda_tests COMMAND mpds_gstreamer_tests --nvidia-shared)
      endif()
    endif()
    if(MPDS_TEST_JETSON_V4L2)
      add_test(NAME mpds_v4l2_rgb_gray_tests COMMAND mpds_gstreamer_tests --v4l2-rgb-gray)
      set_tests_properties(mpds_v4l2_rgb_gray_tests PROPERTIES
        ENVIRONMENT "G_DEBUG=fatal-criticals" TIMEOUT 60)
      # Thor R38.2.0: Baseline + B-frames stalls; Main/High encodes B-slices
      # but reports PTS=DTS despite reordered POC. Gate known-failing B-frame
      # MP4/seek checks until the AV timestamp problem has a validated fix.
      add_test(NAME mpds_jetson_v4l2_tests COMMAND mpds_gstreamer_tests --jetson-v4l2-b0)
      set_tests_properties(mpds_jetson_v4l2_tests PROPERTIES
        ENVIRONMENT "G_DEBUG=fatal-criticals" TIMEOUT 60)
      option(MPDS_TEST_JETSON_BFRAMES "Enable known-failing Thor V4L2 B-frame timestamp tests" OFF)
      if(MPDS_TEST_JETSON_BFRAMES)
        add_test(NAME mpds_jetson_v4l2_bframes_tests COMMAND mpds_gstreamer_tests --jetson-v4l2-b2)
        set_tests_properties(mpds_jetson_v4l2_bframes_tests
          PROPERTIES ENVIRONMENT "G_DEBUG=fatal-criticals" TIMEOUT 60)
      endif()
    endif()
  endif()
  add_executable(mpds_codec_tests tests/codecs_test/av_codec_test.cpp)
  target_link_libraries(mpds_codec_tests PRIVATE mpds::core)
  add_test(NAME mpds_codec_tests COMMAND mpds_codec_tests)
  add_executable(mpds_json_tests tests/codecs_test/data_json_test.cpp)
  target_link_libraries(mpds_json_tests PRIVATE mpds::core)
  target_compile_definitions(mpds_json_tests PRIVATE
    MPDS_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
  add_test(NAME mpds_json_tests COMMAND mpds_json_tests)
  add_executable(mpds_json_dataset_tests tests/dataset_test/dataset_json_test.cpp)
  target_link_libraries(mpds_json_dataset_tests PRIVATE mpds::core)
  if(MPDS_WITH_GSTREAMER)
    target_link_libraries(mpds_json_dataset_tests PRIVATE PkgConfig::GSTREAMER)
    target_compile_definitions(mpds_json_dataset_tests PRIVATE MPDS_TEST_GSTREAMER_IMAGE=1)
  endif()
  add_test(NAME mpds_json_dataset_tests COMMAND mpds_json_dataset_tests)
  add_executable(mpds_core_tests tests/dataset_test/dataset_test.cpp)
  target_link_libraries(mpds_core_tests PRIVATE mpds::core)
  add_test(NAME mpds_core_tests COMMAND mpds_core_tests)
  add_executable(mpds_isomedia_tests tests/container_test/mp4_test.cpp)
  target_link_libraries(mpds_isomedia_tests PRIVATE mpds::core)
  target_compile_definitions(mpds_isomedia_tests PRIVATE MPDS_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures" MPDS_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME mpds_isomedia_tests COMMAND mpds_isomedia_tests)
endif()

# This independent check runs after the memory-backed writer regression test.
find_program(MPDS_FFPROBE ffprobe)
find_package(Python3 COMPONENTS Interpreter QUIET)
if(BUILD_TESTING AND MPDS_FFPROBE AND Python3_Interpreter_FOUND)
  add_test(NAME mpds_editlist_interop COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/container_test/verify_editlist.py"
    "${MPDS_FFPROBE}" "${CMAKE_CURRENT_BINARY_DIR}/aligned.mp4"
    "${CMAKE_CURRENT_BINARY_DIR}/negative_dts.mp4")
  set_tests_properties(mpds_editlist_interop PROPERTIES DEPENDS mpds_isomedia_tests)
endif()

find_program(MPDS_FFMPEG ffmpeg)
if(BUILD_TESTING AND MPDS_FFMPEG)
  add_test(NAME mpds_codec_remux_decode COMMAND "${MPDS_FFMPEG}" -v error -xerror
    -i "${CMAKE_CURRENT_BINARY_DIR}/remux.mp4" -map 0:v -f null -)
  set_tests_properties(mpds_codec_remux_decode PROPERTIES DEPENDS mpds_isomedia_tests)
endif()

if(BUILD_TESTING)
  add_executable(mpds_executor_tests tests/utils_test/executor_test.cpp)
  target_link_libraries(mpds_executor_tests PRIVATE mpds::core)
  add_test(NAME mpds_executor_tests COMMAND mpds_executor_tests)

  if(MPDS_WITH_GSTREAMER)
    add_executable(mpds_async_dataset_factory_tests tests/dataset_test/dataset_factory_test.cpp)
    target_link_libraries(mpds_async_dataset_factory_tests PRIVATE mpds::core)
    add_test(NAME mpds_async_dataset_factory_tests COMMAND mpds_async_dataset_factory_tests)
  endif()
endif()

if(BUILD_TESTING)
  add_executable(mpds_concurrent_reader_tests tests/container_test/concurrent_reader_test.cpp)
  target_link_libraries(mpds_concurrent_reader_tests PRIVATE mpds::core)
  target_compile_definitions(mpds_concurrent_reader_tests PRIVATE MPDS_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
  add_test(NAME mpds_concurrent_reader_tests COMMAND mpds_concurrent_reader_tests)
endif()

if(BUILD_TESTING AND MPDS_WITH_GSTREAMER)
  add_executable(mpds_video_track_tests tests/container_test/mp4_video_track_test.cpp)
  target_link_libraries(mpds_video_track_tests PRIVATE mpds::core PkgConfig::GSTREAMER)
  add_test(NAME mpds_video_track_tests COMMAND mpds_video_track_tests)

  add_executable(mpds_dataset_concurrency_tests tests/dataset_test/dataset_concurrency_test.cpp)
  target_link_libraries(mpds_dataset_concurrency_tests PRIVATE mpds::core PkgConfig::GSTREAMER)
  add_test(NAME mpds_dataset_concurrency_tests COMMAND mpds_dataset_concurrency_tests)
endif()

if(BUILD_TESTING AND MPDS_WITH_GSTREAMER_CUDA AND MPDS_TEST_NVIDIA)
  add_executable(mpds_cuda_interop_tests tests/codecs_test/av_gstreamer/cuda_interop_test.cpp)
  target_link_libraries(mpds_cuda_interop_tests PRIVATE mpds::core PkgConfig::GSTREAMER_CUDA
    CUDA::cuda_driver)
  add_test(NAME mpds_cuda_interop_tests COMMAND mpds_cuda_interop_tests)
  set_tests_properties(mpds_cuda_interop_tests PROPERTIES
    ENVIRONMENT "G_DEBUG=fatal-criticals" TIMEOUT 120)
endif()

if(BUILD_TESTING)
  add_executable(mpds_spec_tests tests/spec_test/spec_test.cpp)
  target_link_libraries(mpds_spec_tests PRIVATE mpds::core)
  add_test(NAME mpds_spec_tests COMMAND mpds_spec_tests)
endif()

if(BUILD_TESTING)
  add_executable(mpds_dataset_schema_tests tests/dataset_test/dataset_schema_test.cpp)
  target_link_libraries(mpds_dataset_schema_tests PRIVATE mpds::core)
  if(MPDS_WITH_GSTREAMER)
    target_link_libraries(mpds_dataset_schema_tests PRIVATE PkgConfig::GSTREAMER)
    target_compile_definitions(mpds_dataset_schema_tests PRIVATE MPDS_TEST_GSTREAMER_IMAGE=1)
  endif()
  add_test(NAME mpds_dataset_schema_tests COMMAND mpds_dataset_schema_tests)
endif()

if(BUILD_TESTING)
  add_executable(mpds_tensor_image_tests tests/datatypes_test/tensor_image_test.cpp)
  target_link_libraries(mpds_tensor_image_tests PRIVATE mpds::core)
  add_test(NAME mpds_tensor_image_tests COMMAND mpds_tensor_image_tests)
endif()

if(BUILD_TESTING)
  add_executable(mpds_fraction_tests tests/utils_test/fraction_test.cpp)
  target_link_libraries(mpds_fraction_tests PRIVATE mpds::core)
  add_test(NAME mpds_fraction_tests COMMAND mpds_fraction_tests)
endif()

if(BUILD_TESTING)
  add_executable(mpds_adversarial_dataset_tests tests/dataset_test/dataset_adversarial_test.cpp)
  target_link_libraries(mpds_adversarial_dataset_tests PRIVATE mpds::core)
  add_test(NAME mpds_adversarial_dataset_tests COMMAND mpds_adversarial_dataset_tests)
endif()

if(BUILD_TESTING)
  add_executable(mpds_reserved_track_dataset_tests tests/dataset_test/dataset_reserved_track_test.cpp)
  target_link_libraries(mpds_reserved_track_dataset_tests PRIVATE mpds::core)
  target_compile_definitions(mpds_reserved_track_dataset_tests PRIVATE
    MPDS_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
  add_test(NAME mpds_reserved_track_dataset_tests COMMAND mpds_reserved_track_dataset_tests)
endif()

option(MPDS_BUILD_BENCHMARKS "Build MPDS performance benchmarks" OFF)
option(MPDS_BUILD_PYTHON "Build minimal Python Dataset bindings" OFF)
if(MPDS_BUILD_PYTHON)
  if(EMSCRIPTEN OR NOT MPDS_WITH_GSTREAMER)
    message(FATAL_ERROR "Python Dataset bindings require native GStreamer")
  endif()
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
  find_package(nanobind 2.15 CONFIG REQUIRED)
  set_target_properties(mpds_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
  nanobind_add_module(mpds_python bindings/python/module.cpp)
  set_target_properties(mpds_python PROPERTIES OUTPUT_NAME mpds_core)
  target_link_libraries(mpds_python PRIVATE mpds::core)
  if(MPDS_WITH_GSTREAMER_CUDA)
    target_include_directories(mpds_python PRIVATE src)
    target_link_libraries(mpds_python PRIVATE CUDA::cuda_driver)
    target_compile_definitions(mpds_python PRIVATE MPDS_HAS_GSTREAMER_CUDA=1)
  endif()
  nanobind_add_stub(mpds_python_stubs MODULE mpds_core
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/mpds_core.pyi"
    DEPENDS mpds_python)
  # Ask the selected Python for its platform-specific site-packages layout.
  # An absolute Python3_SITEARCH would bypass CMAKE_INSTALL_PREFIX.
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
      "import sysconfig; print(sysconfig.get_path('platlib', vars={'base': '.', 'platbase': '.'}))"
    OUTPUT_VARIABLE MPDS_PYTHON_SITEARCH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
  file(RELATIVE_PATH MPDS_PYTHON_TO_LIB
    "${CMAKE_INSTALL_PREFIX}/${MPDS_PYTHON_SITEARCH}"
    "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}")
  set_target_properties(mpds_python PROPERTIES
    INSTALL_RPATH "$ORIGIN/${MPDS_PYTHON_TO_LIB}")
  install(TARGETS mpds_python LIBRARY DESTINATION "${MPDS_PYTHON_SITEARCH}")
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/mpds_core.pyi"
          DESTINATION "${MPDS_PYTHON_SITEARCH}")
  if(BUILD_TESTING)
    add_test(NAME mpds_python_dataset_demo
      COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/bindings/python/tests/dataset_test.py"
              "${CMAKE_CURRENT_BINARY_DIR}/python-dataset-demo.mp4")
    set_tests_properties(mpds_python_dataset_demo PROPERTIES
      ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:mpds_python>")
    add_test(NAME mpds_python_json_dataset_tests
      COMMAND "${Python_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/bindings/python/tests/json_dataset_test.py"
        "${CMAKE_CURRENT_BINARY_DIR}/python-json-dataset.mp4")
    set_tests_properties(mpds_python_json_dataset_tests PROPERTIES
      ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:mpds_python>")
    if(MPDS_WITH_GSTREAMER_CUDA AND MPDS_TEST_NVIDIA)
      add_test(NAME mpds_python_cuda_interop_tests
        COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/bindings/python/tests/cuda_interop_test.py"
                "${CMAKE_CURRENT_BINARY_DIR}/python-cuda-test.mp4")
      set_tests_properties(mpds_python_cuda_interop_tests PROPERTIES
        ENVIRONMENT_MODIFICATION "PYTHONPATH=path_list_prepend:$<TARGET_FILE_DIR:mpds_python>"
        ENVIRONMENT "G_DEBUG=fatal-criticals"
        SKIP_RETURN_CODE 77 TIMEOUT 120)
    endif()
  endif()
endif()
if(MPDS_BUILD_BENCHMARKS AND MPDS_WITH_GSTREAMER)
  add_executable(mpds_torchcodec_parity benchmarks/torchcodec_parity.cpp)
  target_link_libraries(mpds_torchcodec_parity PRIVATE mpds::core PkgConfig::GSTREAMER)
  if(MPDS_WITH_GSTREAMER_CUDA)
    target_compile_definitions(mpds_torchcodec_parity PRIVATE MPDS_BENCH_CUDA=1)
    target_link_libraries(mpds_torchcodec_parity PRIVATE CUDA::cuda_driver)
  endif()
  add_executable(mpds_mp4_compare benchmarks/mp4_compare.cpp)
  target_link_libraries(mpds_mp4_compare PRIVATE mpds::core PkgConfig::GSTREAMER)
  add_executable(mpds_mp4_encode_compare benchmarks/mp4_encode_compare.cpp)
  target_link_libraries(mpds_mp4_encode_compare PRIVATE mpds::core PkgConfig::GSTREAMER)
  add_executable(mpds_dataset_multitrack_bench benchmarks/dataset_multitrack_bench.cpp)
  target_link_libraries(mpds_dataset_multitrack_bench PRIVATE mpds::core PkgConfig::GSTREAMER)
endif()
if((BUILD_TESTING OR MPDS_BUILD_BENCHMARKS) AND MPDS_WITH_GSTREAMER)
  add_executable(mpds_dataset_bench benchmarks/dataset_bench.cpp)
  target_compile_definitions(mpds_dataset_bench PRIVATE MPDS_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
  target_link_libraries(mpds_dataset_bench PRIVATE mpds::core PkgConfig::GSTREAMER)
  target_compile_definitions(mpds_dataset_bench PRIVATE
    MPDS_BENCH_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
    MPDS_BENCH_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
    MPDS_BENCH_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
    MPDS_BENCH_PROCESSOR="${CMAKE_SYSTEM_PROCESSOR}")
  if(BUILD_TESTING)
    add_test(NAME mpds_dataset_benchmark_smoke COMMAND mpds_dataset_bench --smoke)
  endif()
  add_executable(mpds_nvidia_dataset_bench benchmarks/nvidia_dataset_bench.cpp)
  target_link_libraries(mpds_nvidia_dataset_bench PRIVATE mpds::core PkgConfig::GSTREAMER)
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
endif()

# Tests live beside the component they exercise. Labels describe how they run,
# without duplicating the source hierarchy under unit/integration directories.
if(BUILD_TESTING)
  foreach(name IN ITEMS
      mpds_codec_tests mpds_executor_tests mpds_spec_tests
      mpds_tensor_image_tests mpds_fraction_tests)
    if(TEST ${name})
      set_property(TEST ${name} APPEND PROPERTY LABELS unit)
    endif()
  endforeach()

  foreach(name IN ITEMS
      mpds_io_dataset_tests mpds_core_tests mpds_isomedia_tests
      mpds_async_dataset_factory_tests mpds_concurrent_reader_tests
      mpds_video_track_tests mpds_dataset_concurrency_tests
      mpds_dataset_schema_tests mpds_adversarial_dataset_tests
      mpds_reserved_track_dataset_tests mpds_gstreamer_tests
      mpds_gstreamer_native_image_tests mpds_python_dataset_demo
      mpds_editlist_interop mpds_codec_remux_decode)
    if(TEST ${name})
      set_property(TEST ${name} APPEND PROPERTY LABELS integration)
    endif()
  endforeach()

  foreach(name IN ITEMS
      mpds_nvenc_rgb_gray_tests mpds_nvenc_cuda_handoff_tests
      mpds_nvidia_codec_tests mpds_nvidia_shared_cuda_tests
      mpds_v4l2_rgb_gray_tests mpds_jetson_v4l2_tests
      mpds_jetson_v4l2_bframes_tests mpds_cuda_interop_tests
      mpds_python_cuda_interop_tests mpds_nvidia_dataset_benchmark_smoke
      mpds_nvidia_shared_context_benchmark_smoke
      mpds_jetson_v4l2_dataset_benchmark_smoke)
    if(TEST ${name})
      set_property(TEST ${name} APPEND PROPERTY LABELS hardware)
    endif()
  endforeach()

  foreach(name IN ITEMS mpds_webcodecs_chromium_tests mpds_webcodecs_firefox_tests)
    if(TEST ${name})
      set_property(TEST ${name} APPEND PROPERTY LABELS browser)
    endif()
  endforeach()
  if(TEST mpds_dataset_benchmark_smoke)
    set_property(TEST mpds_dataset_benchmark_smoke APPEND PROPERTY LABELS smoke)
  endif()
endif()
