# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# Build options. docs/reference/cmake.md lists them with their defaults.

option(FALL_N_BUILD_EXAMPLES "Build the examples in examples/" ${PROJECT_IS_TOP_LEVEL})
option(FALL_N_BUILD_BENCH "Build the reference benchmarks in bench/" ${PROJECT_IS_TOP_LEVEL})
option(FALL_N_BUILD_PERF "Build the performance probes in perf/" ${PROJECT_IS_TOP_LEVEL})
option(FALL_N_BUILD_DOCS "Add the target docs, which builds the documentation site" OFF)
option(FALL_N_USE_SLEPC "Use SLEPc, which ModalAnalysis and BucklingAnalysis need, when it is found" ON)
option(FALL_N_WERROR "Treat compiler warnings as errors" OFF)
option(FALL_N_COVERAGE "Instrument the build for gcov" OFF)
set(FALL_N_SANITIZE "" CACHE STRING
    "Sanitizers passed to -fsanitize=, for example address,undefined (empty: none)")

# Two options changed name. A build directory or a command line that still uses the old
# name keeps its meaning.
if(DEFINED FALL_N_ASSERTS_IN_RELEASE AND NOT DEFINED FALL_N_ASSERTS)
  message(DEPRECATION "FALL_N_ASSERTS_IN_RELEASE is now FALL_N_ASSERTS")
  set(FALL_N_ASSERTS "${FALL_N_ASSERTS_IN_RELEASE}" CACHE BOOL
      "Keep assert() live in Release and RelWithDebInfo builds")
endif()
if(DEFINED FALL_N_ENABLE_COMMON_PCH AND NOT FALL_N_ENABLE_COMMON_PCH)
  message(DEPRECATION
          "FALL_N_ENABLE_COMMON_PCH=OFF is now CMAKE_DISABLE_PRECOMPILE_HEADERS=ON")
  set(CMAKE_DISABLE_PRECOMPILE_HEADERS ON)
endif()

option(FALL_N_ASSERTS "Keep assert() live in Release and RelWithDebInfo builds" OFF)

# CMake's Release and RelWithDebInfo flags carry -DNDEBUG, which silences every assert().
# A lane that audits the tests keeps them live.
if(FALL_N_ASSERTS)
  foreach(_fall_n_cfg RELEASE RELWITHDEBINFO)
    foreach(_fall_n_lang C CXX)
      string(REPLACE "-DNDEBUG" "" CMAKE_${_fall_n_lang}_FLAGS_${_fall_n_cfg}
             "${CMAKE_${_fall_n_lang}_FLAGS_${_fall_n_cfg}}")
      string(REPLACE "/DNDEBUG" "" CMAKE_${_fall_n_lang}_FLAGS_${_fall_n_cfg}
             "${CMAKE_${_fall_n_lang}_FLAGS_${_fall_n_cfg}}")
    endforeach()
  endforeach()
  message(STATUS "fall_n: assert() kept live in optimized builds (FALL_N_ASSERTS=ON)")
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W4")
  if(FALL_N_WERROR)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /WX")
  endif()
else()
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wpedantic")
  # kin::Corotational is experimental (known limitation) and warns at every use through
  # [[deprecated]]. The warning stays visible and never stops a build with FALL_N_WERROR.
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-error=deprecated-declarations")
  # GCC 15 and newer emit false-positive array-bounds and maybe-uninitialized diagnostics
  # at -O3. The array-bounds ones left with GCC 16 are on virtual calls inlined for a type
  # that the object does not have and on vectorized loops over Eigen temporaries. The
  # sanitizer lane runs the same code without an access out of range. Both diagnostics stay
  # visible but are not fatal, so a configure with FALL_N_WERROR=ON still builds.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
     AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
    set(CMAKE_CXX_FLAGS
        "${CMAKE_CXX_FLAGS} -Wno-error=array-bounds -Wno-error=maybe-uninitialized")
  endif()
  if(FALL_N_WERROR)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Werror")
  endif()
  # Falling off the end of a non-void function is undefined behaviour, and at -O3 GCC
  # stops emitting the return: execution runs into the next block. A lambda with a
  # deduced return type and one unreachable `return 2;` is enough. This error does not
  # depend on FALL_N_WERROR. add_compile_options is directory-scoped and comes after
  # CMAKE_CXX_FLAGS_<CONFIG>, so a cache that appends -Wno-error to the Release flags
  # does not remove it.
  add_compile_options(-Werror=return-type)
endif()

# Sanitizers and coverage (GCC and Clang).
if(FALL_N_SANITIZE)
  add_compile_options(-fsanitize=${FALL_N_SANITIZE} -fno-omit-frame-pointer)
  add_link_options(-fsanitize=${FALL_N_SANITIZE})
endif()
# The counters are atomic because some tests run several threads. GCC does this by itself only
# with -pthread or -fopenmp, and a test that is built without them can leave a negative count,
# which gcovr refuses to read.
if(FALL_N_COVERAGE)
  add_compile_options(--coverage -fprofile-update=atomic)
  add_link_options(--coverage)
endif()
