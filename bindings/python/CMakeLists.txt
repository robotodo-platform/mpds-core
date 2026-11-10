if(EMSCRIPTEN OR NOT MPDS_WITH_GSTREAMER)
  message(FATAL_ERROR "Python Dataset bindings require native GStreamer")
endif()
find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind 2.15 CONFIG REQUIRED)
set_target_properties(mpds_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
nanobind_add_module(mpds_python module.cpp)
set_target_properties(mpds_python PROPERTIES
  OUTPUT_NAME mpds_core
  LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
target_link_libraries(mpds_python PRIVATE mpds::core)
if(MPDS_WITH_GSTREAMER_CUDA)
  target_include_directories(mpds_python PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(mpds_python PRIVATE CUDA::cuda_driver)
  target_compile_definitions(mpds_python PRIVATE MPDS_HAS_GSTREAMER_CUDA=1)
endif()
nanobind_add_stub(mpds_python_stubs MODULE mpds_core
  OUTPUT "${PROJECT_BINARY_DIR}/mpds_core.pyi"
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
install(FILES "${PROJECT_BINARY_DIR}/mpds_core.pyi"
        DESTINATION "${MPDS_PYTHON_SITEARCH}")
if(BUILD_TESTING)
  add_test(NAME mpds_python_dataset_demo
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/dataset_test.py"
            "${CMAKE_CURRENT_BINARY_DIR}/python-dataset-demo.mp4")
  set_tests_properties(mpds_python_dataset_demo PROPERTIES
    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:mpds_python>")
  add_test(NAME mpds_python_json_dataset_tests
    COMMAND "${Python_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/json_dataset_test.py"
      "${CMAKE_CURRENT_BINARY_DIR}/python-json-dataset.mp4")
  set_tests_properties(mpds_python_json_dataset_tests PROPERTIES
    ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:mpds_python>")
  if(MPDS_WITH_GSTREAMER_CUDA AND MPDS_TEST_NVIDIA)
    add_test(NAME mpds_python_cuda_interop_tests
      COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_interop_test.py"
              "${CMAKE_CURRENT_BINARY_DIR}/python-cuda-test.mp4")
    set_tests_properties(mpds_python_cuda_interop_tests PROPERTIES
      ENVIRONMENT_MODIFICATION "PYTHONPATH=path_list_prepend:$<TARGET_FILE_DIR:mpds_python>"
      ENVIRONMENT "G_DEBUG=fatal-criticals"
      SKIP_RETURN_CODE 77 TIMEOUT 120)
  endif()
endif()
