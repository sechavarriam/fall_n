# SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# Test registration. fall_n_add_test and fall_n_test share one implementation, and the
# compile checks fall_n_compile_fail and fall_n_compile_pass another.
#
#   fall_n_add_test(TARGET <target> NAME <test> SOURCE <path from the project root>
#                   LIBS FULL|CORE|EIGEN|VTK|NONE LABEL unit|integration|slow [DOCTEST])
#     SOURCE is relative to the project root, as it was when the tests were registered in
#     the root CMakeLists.txt.
#
#   fall_n_test(<ns> <topic> [LIBS <tier>] [LABEL <label>] [LEGACY_MAIN] [HEAVY]
#               [TARGET <target>] [NAME <test>] [SOURCE <file>])
#     For tests/<ns>/<topic>.cpp. Defaults: LIBS FULL, LABEL unit, the common doctest
#     main, TARGET test_<ns>_<topic>, NAME <ns>.<topic>; SOURCE is relative to the calling
#     directory. The test carries two labels, its level and <ns>. LEGACY_MAIN is for a test
#     that still defines its own main(). HEAVY is for a test that compiles a continuum local
#     model: with FALL_N_SANITIZE those tests are compiled one at a time (see fall_n_heavy
#     below).
#
#   fall_n_mpi_test(<ns> <topic> RANKS <n>...)
#     Runs the program of fall_n_test(<ns> <topic>) again on each number of ranks, as the test
#     <ns>.<topic>_np<n> with the label mpi, when mpiexec is available.
#
#   fall_n_compile_fail(<ns> <case> MATCH <regex> [OPTIONS <flag>...])
#   fall_n_compile_pass(<ns> <case> [OPTIONS <flag>...])
#     For tests/<ns>/rejects/<case>.cpp, a source that the library must reject at compile
#     time (fall_n_compile_fail) or accept (fall_n_compile_pass, the positive control of a
#     family). The source becomes the object library test_<ns>_rejects_<case>, compiled
#     against fall_n::fall_n without the precompiled header and with OPTIONS added. It stays
#     out of `all` and of fall_n_<label>_tests, whose builds must succeed; the test
#     <ns>.rejects_<case> builds it with `cmake --build`. A fall_n_compile_fail test passes
#     only when the build output matches <regex>, the expected diagnostic (the text of a
#     static_assert or the name of the unsatisfied concept), so that an unrelated error does
#     not count; a fall_n_compile_pass test passes when the build succeeds. Labels: compile,
#     <ns> and api. A positive control runs alone among the checks (RESOURCE_LOCK, see
#     _FALL_N_COMPILE_CHECK_LOCKS below).
#
# Library tiers: FULL = MPI, PETSc, Eigen and VTK (with VTK autoinit), and SLEPc when
# FALL_N_WITH_SLEPC is true; CORE = MPI, PETSc
# and Eigen; EIGEN = Eigen; VTK = VTK; NONE = headers only. OpenMP is linked on every tier
# but NONE when it is available. A doctest test links tests/support/main.cpp, which starts
# and finalizes PETSc on the FULL and CORE tiers; exit code 77 marks it as skipped.
#
# fall_n_all_tests builds every test; fall_n_<label>_tests builds the tests of one label,
# so CI builds exactly what `ctest -L <label>` runs. Tests run in the top build directory and
# write under test_output/<test name>/ there (tests/support/paths.hh). FALL_N_TEST_DATA holds
# the path of tests/data, the shipped inputs.

# With the address and undefined sanitizers one compiler process needs up to 10 GB for a test of
# a continuum local model, and two of them do not fit in the 16 GB of a CI runner. Ninja gives
# the heavy tests a pool with one job, and the other jobs go on with the light tests. The other
# generators ignore the pool.
if(FALL_N_SANITIZE)
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS fall_n_heavy=1)
endif()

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

  if(FALL_N_WITH_SLEPC AND libs STREQUAL "FULL")
    target_link_libraries(${target} PRIVATE PkgConfig::SLEPC)
    target_compile_definitions(${target} PRIVATE FALL_N_WITH_SLEPC)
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
  cmake_parse_arguments(ARG "LEGACY_MAIN;HEAVY" "TARGET;NAME;SOURCE;LIBS;LABEL" "" ${ARGN})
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
  if(ARG_HEAVY AND FALL_N_SANITIZE)
    set_target_properties(${ARG_TARGET} PROPERTIES JOB_POOL_COMPILE fall_n_heavy)
  endif()
  # A second label with the namespace, so that ctest -L <ns> runs the tests of one namespace.
  set_property(TEST ${ARG_NAME} APPEND PROPERTY LABELS ${ns})
endfunction()

function(fall_n_mpi_test ns topic)
  cmake_parse_arguments(ARG "" "" "RANKS" ${ARGN})
  if(NOT MPIEXEC_EXECUTABLE)
    return()
  endif()
  foreach(ranks IN LISTS ARG_RANKS)
    set(name ${ns}.${topic}_np${ranks})
    add_test(NAME ${name}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks} ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:test_${ns}_${topic}> ${MPIEXEC_POSTFLAGS}
             WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
    # Open MPI refuses more ranks than cores unless told otherwise: the first variable is that
    # of version 4 and the second that of version 5.
    set_tests_properties(${name} PROPERTIES
      LABELS mpi  TIMEOUT 300  PROCESSORS ${ranks}
      ENVIRONMENT "OMP_NUM_THREADS=1;OMPI_MCA_rmaps_base_oversubscribe=1;PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe")
  endforeach()
endfunction()

# Concurrent `cmake --build` runs in one tree share the dependency log of ninja (.ninja_deps).
# A compilation that succeeds appends to it, and a ninja that loads the log during that write
# truncates the record and warns in every later build of the tree until `ninja -t recompact`.
# A rejection fails to compile and writes nothing, so rejections run together, up to four at a
# time, each holding one of the locks below; a positive control holds all of them and runs
# alone among the checks.
set(_FALL_N_COMPILE_CHECK_LOCKS
    fall_n_compile_check_0 fall_n_compile_check_1
    fall_n_compile_check_2 fall_n_compile_check_3)

function(_fall_n_register_compile_check ns case_name match options)
  set(_target test_${ns}_rejects_${case_name})
  set(_name ${ns}.rejects_${case_name})
  string(LENGTH "${_name}" _length)
  if(_length GREATER 32)
    message(FATAL_ERROR "test name ${_name} is longer than 32 characters")
  endif()
  # An object library: the check is the compilation, there is nothing to link or run.
  add_library(${_target} OBJECT EXCLUDE_FROM_ALL
              "${CMAKE_CURRENT_SOURCE_DIR}/${ns}/rejects/${case_name}.cpp")
  target_link_libraries(${_target} PRIVATE fall_n::fall_n)
  set_target_properties(${_target} PROPERTIES DISABLE_PRECOMPILE_HEADERS ON)
  if(options)
    target_compile_options(${_target} PRIVATE ${options})
  endif()
  add_test(NAME ${_name}
           COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR}
                   --target ${_target} --config $<CONFIG>)
  set_tests_properties(${_name} PROPERTIES LABELS "compile;${ns};api")
  if(match)
    set_tests_properties(${_name} PROPERTIES PASS_REGULAR_EXPRESSION "${match}")
    # The rejections take the locks in turn.
    get_property(_count GLOBAL PROPERTY _FALL_N_COMPILE_FAIL_COUNT)
    if(NOT _count)
      set(_count 0)
    endif()
    list(LENGTH _FALL_N_COMPILE_CHECK_LOCKS _num_locks)
    math(EXPR _slot "${_count} % ${_num_locks}")
    list(GET _FALL_N_COMPILE_CHECK_LOCKS ${_slot} _locks)
    math(EXPR _count "${_count} + 1")
    set_property(GLOBAL PROPERTY _FALL_N_COMPILE_FAIL_COUNT ${_count})
  else()
    set(_locks ${_FALL_N_COMPILE_CHECK_LOCKS})
  endif()
  set_tests_properties(${_name} PROPERTIES RESOURCE_LOCK "${_locks}")
endfunction()

function(fall_n_compile_fail ns case_name)
  cmake_parse_arguments(ARG "" "MATCH" "OPTIONS" ${ARGN})
  if(NOT ARG_MATCH)
    message(FATAL_ERROR "fall_n_compile_fail(${ns} ${case_name}) needs MATCH <regex>")
  endif()
  _fall_n_register_compile_check(${ns} ${case_name} "${ARG_MATCH}" "${ARG_OPTIONS}")
endfunction()

function(fall_n_compile_pass ns case_name)
  cmake_parse_arguments(ARG "" "" "OPTIONS" ${ARGN})
  _fall_n_register_compile_check(${ns} ${case_name} "" "${ARG_OPTIONS}")
endfunction()
