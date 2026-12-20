# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# Every executable and archive lands in the top build directory, wherever its
# CMakeLists.txt lives, so scripts and test harnesses find a program at <build>/<name>.
foreach(_fall_n_kind RUNTIME ARCHIVE LIBRARY)
  if(NOT DEFINED CMAKE_${_fall_n_kind}_OUTPUT_DIRECTORY)
    set(CMAKE_${_fall_n_kind}_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
  endif()
endforeach()

set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
  set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
  message(STATUS "ccache found: ${CCACHE_PROGRAM}")
endif()

# MinGW-w64 GCC links -lstdc++exp for <print> and needs big-obj for the large
# template-heavy translation units. The MinGW VTK DLLs do not export inline template
# members such as SetValue, so the extern-template guards are predefined and the compiler
# instantiates them locally. fall_n::fall_n carries the same requirements as interface
# requirements; this directory-wide copy serves the targets that do not link it yet.
if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  link_libraries(stdc++exp)
  add_compile_options(-Wa,-mbig-obj)
  add_compile_definitions(
    VTK_AOS_DATA_ARRAY_TEMPLATE_EXTERN
    VTK_GDA_TEMPLATE_EXTERN
  )
endif()

# Lets programs and tests locate data/ at run time.
add_compile_definitions(FALL_N_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
