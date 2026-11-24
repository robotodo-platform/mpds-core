# SPDX-License-Identifier: Apache-2.0
# Export one relocatable, language-independent native runtime from the original
# Cerbero runtime tarball and the matching MPDS core shared library.

foreach(name IN ITEMS CERBERO_RUNTIME MPDS_CORE_LIBRARY MPDS_LICENSE)
  if(NOT EXISTS "${${name}}")
    message(FATAL_ERROR "Missing ${name}: ${${name}}")
  endif()
endforeach()

get_filename_component(output_dir "${MPDS_RUNTIME_OUTPUT}" DIRECTORY)
file(MAKE_DIRECTORY "${output_dir}")
set(stage "${CMAKE_CURRENT_BINARY_DIR}/portable-runtime-stage")
file(REMOVE_RECURSE "${stage}")
file(MAKE_DIRECTORY "${stage}")
execute_process(
  COMMAND tar -xJf "${CERBERO_RUNTIME}" -C "${stage}"
  COMMAND_ERROR_IS_FATAL ANY)

file(MAKE_DIRECTORY "${stage}/lib" "${stage}/share/licenses/mpds-core")
file(COPY_FILE "${MPDS_CORE_LIBRARY}" "${stage}/lib/libmpds_core.so")
file(COPY_FILE "${MPDS_LICENSE}" "${stage}/share/licenses/mpds-core/LICENSE.txt")

# Python wheels are ZIP archives: convert Cerbero's native symlinks to real
# files at bundle creation, while preserving every original SONAME filename.
# No ELF patching, runtime dependency selection, or plugin filtering is done.
execute_process(
  COMMAND tar --dereference --sort=name --format=gnu -czf "${MPDS_RUNTIME_OUTPUT}" -C "${stage}" .
  COMMAND_ERROR_IS_FATAL ANY)
