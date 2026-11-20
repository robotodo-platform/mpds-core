# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.26)
project(mpds_core VERSION 0.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(ExternalProject)

file(GLOB_RECURSE MPDS_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
if(EMSCRIPTEN)
  list(FILTER MPDS_SOURCES EXCLUDE REGEX "/src/codecs/av_gstreamer/|/src/utils/executor\\.cpp$")
  set(GPAC_ARGS --emscripten --disable-threads --isomedia-only --enable-dasher --static-build)
else()
  list(FILTER MPDS_SOURCES EXCLUDE REGEX "/src/codecs/av_webcodecs/")
  set(GPAC_ARGS
    --isomedia-only --enable-dasher --static-build
    --use-freetype=no --disable-lzma
    --disable-dvb4linux --disable-alsa --disable-pulseaudio
    --disable-jack --disable-oss --use-curl=no --use-ssl=no
    --use-nghttp2=no --use-ngtcp2=no --use-nghttp3=no)
endif()

add_library(mpds_core ${MPDS_SOURCES})
target_compile_features(mpds_core PUBLIC cxx_std_20)
target_compile_options(mpds_core PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(mpds_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/jsoncons/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/dlpack/include>
  $<INSTALL_INTERFACE:include>)

set(GPAC_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/gpac")
set(GPAC_PREFIX "${CMAKE_CURRENT_BINARY_DIR}/gpac-install")
file(MAKE_DIRECTORY "${GPAC_PREFIX}/include")
ExternalProject_Add(gpac_build
  SOURCE_DIR "${GPAC_SOURCE_DIR}"
  BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/gpac-build"
  CONFIGURE_COMMAND "${GPAC_SOURCE_DIR}/configure" "--prefix=${GPAC_PREFIX}" ${GPAC_ARGS}
  BUILD_COMMAND make lib
  INSTALL_COMMAND make install-lib
  INSTALL_BYPRODUCTS "${GPAC_PREFIX}/lib/libgpac_static.a"
  UPDATE_COMMAND "")
add_library(mpds_gpac STATIC IMPORTED)
set_target_properties(mpds_gpac PROPERTIES
  IMPORTED_LOCATION "${GPAC_PREFIX}/lib/libgpac_static.a"
  INTERFACE_INCLUDE_DIRECTORIES "${GPAC_PREFIX}/include")
add_dependencies(mpds_gpac gpac_build)
target_link_libraries(mpds_core PRIVATE mpds_gpac)

if(EMSCRIPTEN)
  target_link_libraries(mpds_core PUBLIC m z)
  target_link_options(mpds_core INTERFACE
    "-sUSE_ZLIB=1" "-sUSE_LIBJPEG=1" "-sUSE_LIBPNG=1" -fexceptions)
  target_compile_options(mpds_core PRIVATE -fexceptions)
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(GSTREAMER REQUIRED IMPORTED_TARGET
    gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0 gstreamer-pbutils-1.0)
  target_compile_definitions(mpds_core PRIVATE MPDS_WITH_GSTREAMER=1)
  pkg_check_modules(GSTREAMER_CODEC_PARSERS REQUIRED IMPORTED_TARGET
    gstreamer-codecparsers-1.0>=1.22)
  target_compile_definitions(mpds_core PRIVATE GST_USE_UNSTABLE_API=1)
  target_link_libraries(mpds_core PRIVATE PkgConfig::GSTREAMER PkgConfig::GSTREAMER_CODEC_PARSERS)

  find_package(Threads REQUIRED)
  find_library(ZLIB_STATIC_LIBRARY NAMES libz.a REQUIRED)
  add_library(mpds_zlib STATIC IMPORTED)
  set_target_properties(mpds_zlib PROPERTIES IMPORTED_LOCATION "${ZLIB_STATIC_LIBRARY}")
  target_link_libraries(mpds_gpac INTERFACE
    mpds_zlib Threads::Threads ${CMAKE_DL_LIBS} m)

  option(MPDS_WITH_GSTREAMER_CUDA "Enable GStreamer CUDA context support" OFF)
  if(MPDS_WITH_GSTREAMER_CUDA)
    pkg_check_modules(GSTREAMER_CUDA REQUIRED IMPORTED_TARGET gstreamer-cuda-1.0)
    find_package(CUDAToolkit REQUIRED)
    list(PREPEND CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
    target_link_libraries(mpds_core PRIVATE PkgConfig::GSTREAMER_CUDA CUDA::cuda_driver)
    target_compile_definitions(mpds_core PRIVATE MPDS_HAS_GSTREAMER_CUDA=1)
  endif()

  if(APPLE)
    set(mpds_origin "@loader_path")
  else()
    set(mpds_origin "$ORIGIN")
  endif()
  set_target_properties(mpds_core PROPERTIES
    INSTALL_RPATH "${mpds_origin};${mpds_origin}/lib"
    INSTALL_REMOVE_ENVIRONMENT_RPATH TRUE)

  install(TARGETS mpds_core
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  install(DIRECTORY include/mpds thirdparty/jsoncons/include/jsoncons
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  install(FILES thirdparty/dlpack/include/dlpack/dlpack.h
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/dlpack")
  install(FILES LICENSE.txt DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/mpds-core")
  if(NOT BUILD_SHARED_LIBS)
    install(FILES "${GPAC_PREFIX}/lib/libgpac_static.a" "${ZLIB_STATIC_LIBRARY}"
      DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  endif()
endif()
