# Test registration. Two signatures share one implementation.
#
#   fall_n_add_test(TARGET <target> NAME <test> SOURCE <path from the project root>
#                   LIBS FULL|CORE|EIGEN|VTK|NONE LABEL unit|integration|slow [DOCTEST])
#     SOURCE is relative to the project root, as it was when the tests were registered in
#     the root CMakeLists.txt.
#
#   fall_n_test(<ns> <topic> [LIBS <tier>] [LABEL <label>] [LEGACY_MAIN]
#               [TARGET <target>] [NAME <test>] [SOURCE <file>])
#     For tests/<ns>/<topic>.cpp. Defaults: LIBS FULL, LABEL unit, the common doctest
#     main, TARGET test_<ns>_<topic>, NAME <ns>.<topic>; SOURCE is relative to the calling
#     directory. The test carries two labels, its level and <ns>. LEGACY_MAIN is for a test
#     that still defines its own main().
#
# Library tiers: FULL = MPI, PETSc, Eigen and VTK (with VTK autoinit); CORE = MPI, PETSc
# and Eigen; EIGEN = Eigen; VTK = VTK; NONE = headers only. OpenMP is linked on every tier
# but NONE when it is available. A doctest test links tests/support/main.cpp, which starts
# and finalizes PETSc on the FULL and CORE tiers; exit code 77 marks it as skipped.
#
# fall_n_all_tests builds every test; fall_n_<label>_tests builds the tests of one label,
# so CI builds exactly what `ctest -L <label>` runs. Tests run in the top build directory and
# write under test_output/<test name>/ there (tests/support/paths.hh). FALL_N_TEST_DATA holds
# the path of tests/data, the shipped inputs.

function(_fall_n_register_test target name source libs label doctest)
  add_executable(${target} ${source})
  if(doctest)
    if(libs STREQUAL "FULL" OR libs STREQUAL "CORE")
      target_link_libraries(${target} PRIVATE fall_n_test_main_petsc)
    else()
      target_link_libraries(${target} PRIVATE fall_n_test_main)
    endif()
  endif()
  add_dependencies(fall_n_all_tests ${target})
  if(label AND TARGET fall_n_${label}_tests)
    add_dependencies(fall_n_${label}_tests ${target})
  endif()
  target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR})

  if(libs STREQUAL "FULL" OR libs STREQUAL "CORE")
    target_link_libraries(${target} PRIVATE
      MPI::MPI_CXX  PkgConfig::PETSC  Eigen3::Eigen)
  elseif(libs STREQUAL "EIGEN")
    target_link_libraries(${target} PRIVATE Eigen3::Eigen)
  endif()

  if(libs STREQUAL "FULL" OR libs STREQUAL "VTK")
    target_link_libraries(${target} PRIVATE ${VTK_LIBRARIES})
    vtk_module_autoinit(TARGETS ${target} MODULES ${VTK_LIBRARIES})
  endif()

  if(OpenMP_CXX_FOUND AND NOT libs STREQUAL "NONE")
    target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
  endif()

  if(libs STREQUAL "FULL" OR libs STREQUAL "CORE")
    fall_n_enable_common_pch(${target})
  endif()

  add_test(NAME ${name} COMMAND ${target} WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
  set_property(TEST ${name} APPEND PROPERTY
    ENVIRONMENT "FALL_N_TEST_DATA=${PROJECT_SOURCE_DIR}/tests/data")
  if(label)
    set_tests_properties(${name} PROPERTIES LABELS "${label}")
  endif()
  if(doctest)
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endfunction()

function(fall_n_add_test)
  cmake_parse_arguments(ARG "DOCTEST" "TARGET;NAME;SOURCE;LIBS;LABEL" "" ${ARGN})
  if(IS_ABSOLUTE "${ARG_SOURCE}")
    set(_source "${ARG_SOURCE}")
  else()
    set(_source "${PROJECT_SOURCE_DIR}/${ARG_SOURCE}")
  endif()
  _fall_n_register_test("${ARG_TARGET}" "${ARG_NAME}" "${_source}" "${ARG_LIBS}"
                        "${ARG_LABEL}" ${ARG_DOCTEST})
endfunction()

function(fall_n_test ns topic)
  cmake_parse_arguments(ARG "LEGACY_MAIN" "TARGET;NAME;SOURCE;LIBS;LABEL" "" ${ARGN})
  if(NOT ARG_TARGET)
    set(ARG_TARGET test_${ns}_${topic})
  endif()
  if(NOT ARG_NAME)
    set(ARG_NAME ${ns}.${topic})
  endif()
  if(NOT ARG_SOURCE)
    set(ARG_SOURCE ${ns}/${topic}.cpp)
  endif()
  if(NOT IS_ABSOLUTE "${ARG_SOURCE}")
    set(ARG_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/${ARG_SOURCE}")
  endif()
  if(NOT ARG_LIBS)
    set(ARG_LIBS FULL)
  endif()
  if(NOT ARG_LABEL)
    set(ARG_LABEL unit)
  endif()
  if(ARG_LEGACY_MAIN)
    set(_doctest FALSE)
  else()
    set(_doctest TRUE)
  endif()
  _fall_n_register_test("${ARG_TARGET}" "${ARG_NAME}" "${ARG_SOURCE}" "${ARG_LIBS}"
                        "${ARG_LABEL}" ${_doctest})
  # A second label with the namespace, so that ctest -L <ns> runs the tests of one namespace.
  set_property(TEST ${ARG_NAME} APPEND PROPERTY LABELS ${ns})
endfunction()
