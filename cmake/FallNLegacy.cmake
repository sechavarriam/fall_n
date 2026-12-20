# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# Library tiers and helpers of the targets that do not link fall_n::fall_n yet: the tests
# and the performance probes. Each of them keeps the compile and link lines it had. This
# file goes away when they link fall_n::fall_n.

# The published include root, for these targets too, once headers move into it.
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
