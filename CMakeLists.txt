# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.26)
project(mpds-core LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

file(GLOB_RECURSE MPDS_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
if(EMSCRIPTEN)
  list(FILTER MPDS_SOURCES EXCLUDE REGEX "/src/codecs/av_gstreamer/|/src/utils/executor\\.cpp$")
else()
  list(FILTER MPDS_SOURCES EXCLUDE REGEX "/src/codecs/av_webcodecs/")
endif()

add_library(mpds-core ${MPDS_SOURCES})
target_compile_features(mpds-core PUBLIC cxx_std_20)
target_compile_options(mpds-core PRIVATE -Wall -Wextra -Wpedantic)
find_package(nlohmann_json CONFIG REQUIRED)
find_path(MSGPACK_INCLUDE_DIR NAMES msgpack.hpp REQUIRED)
find_path(DLPACK_INCLUDE_DIR NAMES dlpack/dlpack.h REQUIRED)
find_path(GPAC_INCLUDE_DIR NAMES gpac/isomedia.h REQUIRED)
find_library(GPAC_STATIC_LIBRARY NAMES gpac_static REQUIRED)
target_include_directories(mpds-core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${DLPACK_INCLUDE_DIR}>
  $<INSTALL_INTERFACE:include>)
target_include_directories(mpds-core PRIVATE "${GPAC_INCLUDE_DIR}" "${MSGPACK_INCLUDE_DIR}")
target_compile_definitions(mpds-core PRIVATE MSGPACK_NO_BOOST)
target_link_libraries(mpds-core PUBLIC nlohmann_json::nlohmann_json)
target_link_libraries(mpds-core PRIVATE "${GPAC_STATIC_LIBRARY}")

if(EMSCRIPTEN)
  target_link_libraries(mpds-core PUBLIC m z)
  target_link_options(mpds-core INTERFACE
    "-sUSE_ZLIB=1" "-sUSE_LIBJPEG=1" "-sUSE_LIBPNG=1" -fexceptions)
  target_compile_options(mpds-core PRIVATE -fexceptions)
else()
  # Prefer the private MPDS GStreamer SDK when installed. Until mpds-gst
  # relocates into opt/, the existing prefix-level pkg-config files remain
  # discoverable through the active build environment.
  set(mpds_gst_pkgconfig_dir "${CMAKE_INSTALL_PREFIX}/opt/mpds-gst/lib/pkgconfig")
  if(EXISTS "${mpds_gst_pkgconfig_dir}")
    if(CMAKE_HOST_WIN32)
      set(mpds_path_separator ";")
    else()
      set(mpds_path_separator ":")
    endif()
    if(DEFINED ENV{PKG_CONFIG_PATH} AND NOT "$ENV{PKG_CONFIG_PATH}" STREQUAL "")
      set(ENV{PKG_CONFIG_PATH}
        "${mpds_gst_pkgconfig_dir}${mpds_path_separator}$ENV{PKG_CONFIG_PATH}")
    else()
      set(ENV{PKG_CONFIG_PATH} "${mpds_gst_pkgconfig_dir}")
    endif()
  endif()

  find_package(PkgConfig REQUIRED)
  pkg_check_modules(GSTREAMER REQUIRED IMPORTED_TARGET
    gstreamer-1.0>=1.16 gstreamer-app-1.0 gstreamer-video-1.0 gstreamer-pbutils-1.0)
  target_compile_definitions(mpds-core PRIVATE MPDS_WITH_GSTREAMER=1)
  target_link_libraries(mpds-core PRIVATE PkgConfig::GSTREAMER)

  find_package(Threads REQUIRED)
  find_library(ZLIB_STATIC_LIBRARY NAMES libz.a REQUIRED)
  target_link_libraries(mpds-core PRIVATE
    "${ZLIB_STATIC_LIBRARY}" Threads::Threads ${CMAKE_DL_LIBS} m)

  option(MPDS_WITH_GSTREAMER_CUDA "Enable GStreamer CUDA context support" OFF)
  if(MPDS_WITH_GSTREAMER_CUDA)
    pkg_check_modules(GSTREAMER_CUDA REQUIRED IMPORTED_TARGET gstreamer-cuda-1.0)
    find_package(CUDAToolkit REQUIRED)
    list(PREPEND CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
    target_link_libraries(mpds-core PRIVATE PkgConfig::GSTREAMER_CUDA CUDA::cuda_driver)
    target_compile_definitions(mpds-core PRIVATE MPDS_HAS_GSTREAMER_CUDA=1)
  endif()

  if(APPLE)
    set(mpds_origin "@loader_path")
  else()
    set(mpds_origin "$ORIGIN")
  endif()
  set_target_properties(mpds-core PROPERTIES
    INSTALL_RPATH "${mpds_origin}/../opt/mpds-gst/lib;${mpds_origin}"
    INSTALL_REMOVE_ENVIRONMENT_RPATH TRUE)

  install(TARGETS mpds-core EXPORT mpds-core-targets
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/mpds-core-config.cmake"
    CONTENT "include(CMakeFindDependencyMacro)
find_dependency(nlohmann_json ${nlohmann_json_VERSION} EXACT CONFIG)
include(\"\${CMAKE_CURRENT_LIST_DIR}/mpds-core-targets.cmake\")
")
  if(DEFINED ENV{PKG_VERSION})
    write_basic_package_version_file(
      "${CMAKE_CURRENT_BINARY_DIR}/mpds-core-config-version.cmake"
      VERSION "$ENV{PKG_VERSION}" COMPATIBILITY SameMajorVersion)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/mpds-core-config-version.cmake"
      DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/mpds-core")
  endif()
  install(EXPORT mpds-core-targets FILE mpds-core-targets.cmake
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/mpds-core")
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/mpds-core-config.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/mpds-core")
  install(DIRECTORY include/mpds DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  install(FILES LICENSE.txt DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/mpds-core")
  option(MPDS_BUILD_STATIC_LIBRARY "Also install a static MPDS core library" OFF)
  if(BUILD_SHARED_LIBS AND MPDS_BUILD_STATIC_LIBRARY)
    add_library(mpds-core-objects STATIC $<TARGET_OBJECTS:mpds-core>)
    set(static_archive "${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}mpds-core${CMAKE_STATIC_LIBRARY_SUFFIX}")
    set(archive_script "${CMAKE_CURRENT_BINARY_DIR}/mpds-core.mri")
    file(GENERATE OUTPUT "${archive_script}" CONTENT
"CREATE ${static_archive}
ADDLIB $<TARGET_FILE:mpds-core-objects>
ADDLIB ${GPAC_STATIC_LIBRARY}
ADDLIB ${ZLIB_STATIC_LIBRARY}
SAVE
END
")
    add_custom_command(OUTPUT "${static_archive}"
      COMMAND "${CMAKE_AR}" -M < "${archive_script}"
      DEPENDS mpds-core-objects "${GPAC_STATIC_LIBRARY}" "${ZLIB_STATIC_LIBRARY}" "${archive_script}"
      VERBATIM)
    add_custom_target(mpds-core-static ALL DEPENDS "${static_archive}")
    install(FILES "${static_archive}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  endif()
  if(NOT BUILD_SHARED_LIBS)
    install(FILES "${GPAC_STATIC_LIBRARY}" "${ZLIB_STATIC_LIBRARY}"
      DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  endif()
endif()
