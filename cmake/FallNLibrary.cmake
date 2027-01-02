# SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# fall_n::fall_n, the header-only library: usage requirements, no compiled sources.
add_library(fall_n_library INTERFACE)
add_library(fall_n::fall_n ALIAS fall_n_library)
set_target_properties(fall_n_library PROPERTIES EXPORT_NAME fall_n)
target_compile_features(fall_n_library INTERFACE cxx_std_23)

# include/ is the root of the published headers (#include <fall_n/...>). The build tree
# adds a second root with the generated fall_n/version.hh. The header set is the one
# installed and the one CMAKE_VERIFY_INTERFACE_HEADER_SETS compiles one by one. The glob
# below re-runs CMake when include/ gains a directory.
configure_file("${PROJECT_SOURCE_DIR}/cmake/version.hh.in"
               "${PROJECT_BINARY_DIR}/include/fall_n/version.hh" @ONLY)
file(GLOB _fall_n_include_roots CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/include/*")
file(GLOB_RECURSE _fall_n_headers CONFIGURE_DEPENDS
     "${PROJECT_SOURCE_DIR}/include/fall_n/*.hh")
# The headers that need SLEPc stop with an #error without it. They are a header set of their
# own, installed always and verified (CMAKE_VERIFY_INTERFACE_HEADER_SETS) when SLEPc is there.
set(_fall_n_slepc_headers
  "${PROJECT_SOURCE_DIR}/include/fall_n/BucklingAnalysis.hh"
  "${PROJECT_SOURCE_DIR}/include/fall_n/ModalAnalysis.hh"
  "${PROJECT_SOURCE_DIR}/include/fall_n/solve/detail/eigenpairs.hh")
list(REMOVE_ITEM _fall_n_headers ${_fall_n_slepc_headers})
target_sources(fall_n_library INTERFACE
  FILE_SET slepc_headers TYPE HEADERS
  BASE_DIRS "${PROJECT_SOURCE_DIR}/include"
  FILES ${_fall_n_slepc_headers})
if(NOT FALL_N_WITH_SLEPC)
  set_target_properties(fall_n_library PROPERTIES INTERFACE_HEADER_SETS_TO_VERIFY HEADERS)
endif()
target_sources(fall_n_library INTERFACE
  FILE_SET HEADERS
  BASE_DIRS "${PROJECT_SOURCE_DIR}/include" "${PROJECT_BINARY_DIR}/include"
  FILES ${_fall_n_headers} "${PROJECT_BINARY_DIR}/include/fall_n/version.hh")

target_link_libraries(fall_n_library INTERFACE
  MPI::MPI_CXX
  PkgConfig::PETSC
  Eigen3::Eigen
  ${VTK_LIBRARIES})
if(OpenMP_CXX_FOUND)
  target_link_libraries(fall_n_library INTERFACE OpenMP::OpenMP_CXX)
endif()

if(FALL_N_WITH_SLEPC)
  target_link_libraries(fall_n_library INTERFACE PkgConfig::SLEPC)
  target_compile_definitions(fall_n_library INTERFACE FALL_N_WITH_SLEPC)
endif()

# The MinGW-w64 GCC requirements of FallNPlatform.cmake, as interface requirements.
set(_fall_n_mingw_gcc "$<AND:$<PLATFORM_ID:Windows>,$<CXX_COMPILER_ID:GNU>>")
target_link_libraries(fall_n_library INTERFACE "$<${_fall_n_mingw_gcc}:stdc++exp>")
target_compile_options(fall_n_library INTERFACE "$<${_fall_n_mingw_gcc}:-Wa,-mbig-obj>")
target_compile_definitions(fall_n_library INTERFACE
  "$<${_fall_n_mingw_gcc}:VTK_AOS_DATA_ARRAY_TEMPLATE_EXTERN>"
  "$<${_fall_n_mingw_gcc}:VTK_GDA_TEMPLATE_EXTERN>")

# The PETSc fallbacks of FallNDependencies.cmake, as interface requirements.
if(NOT _HAVE_PETSC_FN_CXX)
  target_compile_definitions(fall_n_library INTERFACE
    PETSC_FUNCTION_NAME_CXX=__PRETTY_FUNCTION__)
endif()
if(NOT _HAVE_PETSC_CXX_RESTRICT)
  target_compile_definitions(fall_n_library INTERFACE PETSC_CXX_RESTRICT=__restrict__)
endif()
