# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# Programs built on fall_n::fall_n.
#
#   fall_n_example(<name>)  examples/<name>/main.cpp, target fall_n_example_<name>,
#                           registered as test example.<name> (label example) when
#                           BUILD_TESTING is ON
#   fall_n_bench(<name>)    bench/<name>/main.cpp, target fall_n_bench_<name>,
#                           registered as test bench.<name> (label bench) when
#                           BUILD_TESTING is ON; the test passes bench/<name>/reference.csv
#                           as the first argument

function(_fall_n_link_library target)
  target_link_libraries(${target} PRIVATE fall_n::fall_n)
  vtk_module_autoinit(TARGETS ${target} MODULES ${VTK_LIBRARIES})
endfunction()

function(fall_n_example name)
  set(_target fall_n_example_${name})
  add_executable(${_target} ${CMAKE_CURRENT_SOURCE_DIR}/${name}/main.cpp)
  _fall_n_link_library(${_target})
  if(BUILD_TESTING)
    add_test(NAME example.${name} COMMAND ${_target}
             WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(example.${name} PROPERTIES LABELS example)
  endif()
endfunction()

function(fall_n_bench name)
  set(_target fall_n_bench_${name})
  add_executable(${_target} ${CMAKE_CURRENT_SOURCE_DIR}/${name}/main.cpp)
  _fall_n_link_library(${_target})
  if(BUILD_TESTING)
    add_test(NAME bench.${name}
             COMMAND ${_target} ${CMAKE_CURRENT_SOURCE_DIR}/${name}/reference.csv
             WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(bench.${name} PROPERTIES LABELS bench)
  endif()
endfunction()
