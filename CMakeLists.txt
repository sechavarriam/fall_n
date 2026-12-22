# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

cmake_minimum_required(VERSION 3.25.0)
project(fall_n VERSION 0.1.0 LANGUAGES C CXX)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# ISO C++23 (-std=c++23 rather than -std=gnu++23), so that no GNU extension is relied on.
set(CMAKE_CXX_EXTENSIONS OFF)

# BUILD_TESTING and the CTest dashboard targets.
include(CTest)

# Options, warning flags, assertions, sanitizers and coverage.
include(FallNOptions)
# Output directories, compiler launcher and the MinGW-w64 requirements.
include(FallNPlatform)
# generated/fall_n_build_id.hh, the identity of the source tree a program was built from.
include(FallNBuildId)
# MPI, PETSc, Eigen, VTK and OpenMP.
include(FallNDependencies)
# fall_n::fall_n, the header-only library.
include(FallNLibrary)
# Installation of the headers, the exported target and the package files.
include(FallNInstall)
# Include roots of the tests and the performance probes, which do not link fall_n::fall_n,
# and the precompiled header of the tests.
include(FallNLegacy)
# fall_n_example() and fall_n_bench().
include(FallNTargets)

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

if(FALL_N_BUILD_PERF)
  add_subdirectory(perf)
endif()

if(FALL_N_BUILD_EXAMPLES AND EXISTS "${PROJECT_SOURCE_DIR}/examples/CMakeLists.txt")
  add_subdirectory(examples)
endif()

if(FALL_N_BUILD_BENCH AND EXISTS "${PROJECT_SOURCE_DIR}/bench/CMakeLists.txt")
  add_subdirectory(bench)
endif()

# The target docs: Doxygen and sphinx-build, when both are found.
if(FALL_N_BUILD_DOCS)
  add_subdirectory(docs)
endif()

set(CPACK_PROJECT_NAME ${PROJECT_NAME})
set(CPACK_PROJECT_VERSION ${PROJECT_VERSION})
include(CPack)
