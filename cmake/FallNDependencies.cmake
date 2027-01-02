# SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

find_package(MPI REQUIRED)

# PETSc through pkg-config. PETSC_DIR and PETSC_ARCH, when set, point pkg-config at that
# installation. MSYS2 names the module petsc-dmo (double precision, MPI, optimised).
if(DEFINED ENV{PETSC_DIR} AND NOT "$ENV{PETSC_DIR}" STREQUAL "")
  set(PETSC $ENV{PETSC_DIR}/$ENV{PETSC_ARCH})
  set(ENV{PKG_CONFIG_PATH} ${PETSC}/lib/pkgconfig)
endif()
find_package(PkgConfig REQUIRED)
pkg_search_module(PETSC REQUIRED IMPORTED_TARGET PETSc petsc petsc-dmo petsc-dso)

# PETSc 3.22 gave PETSC_DETERMINE and PETSC_UNLIMITED the meaning the solver profiles use
# for tolerances. Older releases read them differently, so they are rejected here.
if(PETSC_VERSION VERSION_LESS 3.22)
  message(FATAL_ERROR "fall_n needs PETSc 3.22 or newer; found ${PETSC_VERSION}")
endif()

# SLEPc is optional: the modal and buckling analyses need it. Its release must be the one of PETSc,
# major.minor. SLEPC_DIR, when set, points pkg-config at that installation.
set(FALL_N_WITH_SLEPC FALSE)
if(FALL_N_USE_SLEPC)
  if(DEFINED ENV{SLEPC_DIR} AND NOT "$ENV{SLEPC_DIR}" STREQUAL "")
    list(APPEND CMAKE_PREFIX_PATH $ENV{SLEPC_DIR}/$ENV{PETSC_ARCH} $ENV{SLEPC_DIR})
  endif()
  pkg_search_module(SLEPC IMPORTED_TARGET SLEPc slepc slepc-dmo slepc-dso)
  if(SLEPC_FOUND)
    string(REGEX MATCH "^[0-9]+\\.[0-9]+" _petsc_release "${PETSC_VERSION}")
    string(REGEX MATCH "^[0-9]+\\.[0-9]+" _slepc_release "${SLEPC_VERSION}")
    if(_petsc_release STREQUAL _slepc_release)
      set(FALL_N_WITH_SLEPC TRUE)
    else()
      message(WARNING "fall_n: SLEPc ${SLEPC_VERSION} does not match PETSc ${PETSC_VERSION}")
    endif()
  endif()
  message(STATUS "fall_n: SLEPc ${SLEPC_VERSION} (FALL_N_WITH_SLEPC=${FALL_N_WITH_SLEPC})")
endif()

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

# The VTK modules of the writers. fall_nConfig.cmake asks a consuming project for the same.
set(FALL_N_VTK_COMPONENT_LIST
  CommonCore
  CommonDataModel
  CommonExecutionModel
  IOCore
  IOXML
  IOXMLParser
  IOLegacy
  FiltersCore
  FiltersGeneral)
find_package(VTK COMPONENTS ${FALL_N_VTK_COMPONENT_LIST})
if(NOT VTK_FOUND)
  message(FATAL_ERROR "fall_n: VTK was not found")
endif()

find_package(OpenMP QUIET)
