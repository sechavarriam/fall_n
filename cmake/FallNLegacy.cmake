# Library tiers and helpers of the targets that do not link fall_n::fall_n yet: campaign
# drivers, the validation library, the tests and the performance probes. Each of them
# keeps the compile and link lines it had. This file goes away when they link
# fall_n::fall_n.

option(FALL_N_ENABLE_HEADER_FILES_DIAGNOSTICS
  "Emit compile-time messages for legacy header_files.hh includes" OFF)
if(FALL_N_ENABLE_HEADER_FILES_DIAGNOSTICS)
  add_compile_definitions(FALL_N_ENABLE_HEADER_FILES_DIAGNOSTICS=1)
endif()

# The published include root, for these targets too, once headers move into it.
if(IS_DIRECTORY "${PROJECT_SOURCE_DIR}/include")
  include_directories("${PROJECT_SOURCE_DIR}/include")
endif()

# Precompiled headers of the heavy targets. CMAKE_DISABLE_PRECOMPILE_HEADERS=ON turns
# every one of them off (the tooling preset does).
function(fall_n_enable_common_pch target_name)
  target_precompile_headers(${target_name} PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:${PROJECT_SOURCE_DIR}/src/fall_n_common_pch.hh>")
endfunction()

function(fall_n_enable_cyclic_validation_pch target_name)
  target_precompile_headers(${target_name} PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationPch.hh>")
endfunction()

function(fall_n_reduce_benchmark_debug_info target_name)
  if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${target_name} PRIVATE
      $<$<CONFIG:Debug>:-g0>
      $<$<CONFIG:Debug>:-fno-var-tracking-assignments>)
  endif()
endfunction()

# The FULL tier as an interface target, with the source directory definition.
add_library(fall_n_multiscale_api INTERFACE)
add_library(fall_n::multiscale_api ALIAS fall_n_multiscale_api)
target_include_directories(fall_n_multiscale_api INTERFACE ${PROJECT_SOURCE_DIR})
target_compile_definitions(fall_n_multiscale_api INTERFACE
  FALL_N_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_link_libraries(fall_n_multiscale_api INTERFACE
  MPI::MPI_CXX
  PkgConfig::PETSC
  Eigen3::Eigen
  ${VTK_LIBRARIES})
if(OpenMP_CXX_FOUND)
  target_link_libraries(fall_n_multiscale_api INTERFACE OpenMP::OpenMP_CXX)
endif()

function(fall_n_use_multiscale_api target_name)
  target_link_libraries(${target_name} PUBLIC fall_n::multiscale_api)
  target_include_directories(${target_name} PRIVATE ${PROJECT_SOURCE_DIR})
  vtk_module_autoinit(TARGETS ${target_name} MODULES ${VTK_LIBRARIES})
  fall_n_enable_common_pch(${target_name})
endfunction()
