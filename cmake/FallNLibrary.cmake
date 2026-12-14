# fall_n::fall_n, the header-only library: usage requirements, no compiled sources.
add_library(fall_n_library INTERFACE)
add_library(fall_n::fall_n ALIAS fall_n_library)
set_target_properties(fall_n_library PROPERTIES EXPORT_NAME fall_n)
target_compile_features(fall_n_library INTERFACE cxx_std_23)

# include/ is the root of the published headers (#include <fall_n/...>). The project root
# is a second, temporary include root while headers still live under src/ and are
# included as "src/...". The header set exists once include/fall_n/ does; its headers are
# the ones installed and the ones CMAKE_VERIFY_INTERFACE_HEADER_SETS compiles one by one.
# The glob below re-runs CMake when include/ appears or gains a directory.
file(GLOB _fall_n_include_roots CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/include/*")
if(IS_DIRECTORY "${PROJECT_SOURCE_DIR}/include/fall_n")
  file(GLOB_RECURSE _fall_n_headers CONFIGURE_DEPENDS
       "${PROJECT_SOURCE_DIR}/include/fall_n/*.hh")
  target_sources(fall_n_library INTERFACE
    FILE_SET HEADERS BASE_DIRS "${PROJECT_SOURCE_DIR}/include" FILES ${_fall_n_headers})
endif()
target_include_directories(fall_n_library INTERFACE "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>")

target_link_libraries(fall_n_library INTERFACE
  MPI::MPI_CXX
  PkgConfig::PETSC
  Eigen3::Eigen
  ${VTK_LIBRARIES})
if(OpenMP_CXX_FOUND)
  target_link_libraries(fall_n_library INTERFACE OpenMP::OpenMP_CXX)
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
