find_package(MPI REQUIRED)

# PETSc through pkg-config. PETSC_DIR and PETSC_ARCH, when set, point pkg-config at that
# installation. MSYS2 names the module petsc-dmo (double precision, MPI, optimised).
if(DEFINED ENV{PETSC_DIR} AND NOT "$ENV{PETSC_DIR}" STREQUAL "")
  set(PETSC $ENV{PETSC_DIR}/$ENV{PETSC_ARCH})
  set(ENV{PKG_CONFIG_PATH} ${PETSC}/lib/pkgconfig)
endif()
find_package(PkgConfig REQUIRED)
pkg_search_module(PETSC REQUIRED IMPORTED_TARGET PETSc petsc petsc-dmo petsc-dso)

# A PETSc built with PETSC_CLANGUAGE_C, as the MSYS2 one, lacks two C++ macros.
include(CheckSymbolExists)
set(CMAKE_REQUIRED_INCLUDES ${PETSC_INCLUDE_DIRS})
check_symbol_exists(PETSC_FUNCTION_NAME_CXX "petscconf.h" _HAVE_PETSC_FN_CXX)
if(NOT _HAVE_PETSC_FN_CXX)
  add_compile_definitions(PETSC_FUNCTION_NAME_CXX=__PRETTY_FUNCTION__)
endif()
check_symbol_exists(PETSC_CXX_RESTRICT "petscconf.h" _HAVE_PETSC_CXX_RESTRICT)
if(NOT _HAVE_PETSC_CXX_RESTRICT)
  add_compile_definitions(PETSC_CXX_RESTRICT=__restrict__)
endif()

find_package(Eigen3 REQUIRED)

find_package(VTK COMPONENTS
  CommonCore
  CommonDataModel
  CommonExecutionModel
  IOCore
  IOXML
  IOXMLParser
  IOLegacy
  FiltersCore
  FiltersGeneral
)
if(NOT VTK_FOUND)
  message(FATAL_ERROR "fall_n: VTK was not found")
endif()

find_package(OpenMP QUIET)
