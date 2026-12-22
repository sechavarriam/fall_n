# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# Include roots of the targets that do not link fall_n::fall_n, and the precompiled header of
# the tests. Those targets are the test programs, which link their dependencies by the
# library tier of cmake/FallNTesting.cmake, and the performance probes, which name theirs in
# perf/CMakeLists.txt. The compile checks and the programs of examples/ and bench/ link
# fall_n::fall_n. This file goes away when the tests and the probes link it too.

# The published include root, for these targets too.
if(IS_DIRECTORY "${PROJECT_SOURCE_DIR}/include")
  include_directories("${PROJECT_SOURCE_DIR}/include")
endif()
# The root of the generated public headers (fall_n/version.hh).
include_directories("${PROJECT_BINARY_DIR}/include")

# Precompiled headers of the heavy targets. CMAKE_DISABLE_PRECOMPILE_HEADERS=ON turns
# every one of them off (the tooling preset does).
function(fall_n_enable_common_pch target_name)
  target_precompile_headers(${target_name} PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:${PROJECT_SOURCE_DIR}/tests/support/pch.hh>")
endfunction()
