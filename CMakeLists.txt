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
endif()

include(CTest)
if(BUILD_TESTING OR (EMSCRIPTEN AND MPDS_BUILD_WEB_TEST_FIXTURES))
  add_subdirectory(tests)
endif()

option(MPDS_BUILD_BENCHMARKS "Build MPDS performance benchmarks" OFF)
option(MPDS_BUILD_PYTHON "Build minimal Python Dataset bindings" OFF)
if(MPDS_BUILD_PYTHON)
  add_subdirectory(bindings/python)
endif()
if(MPDS_BUILD_BENCHMARKS AND MPDS_WITH_GSTREAMER)
  add_subdirectory(benchmarks)
endif()
