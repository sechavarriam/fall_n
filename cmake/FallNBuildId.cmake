# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# Identity of the binary, so that the manifest of a run says which code produced it. Two
# runs with the same configuration and seed are otherwise indistinguishable in the record.
find_package(Git QUIET)
set(FALL_N_BUILD_ID "nogit")
if(GIT_FOUND)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} rev-parse --short=12 HEAD
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    OUTPUT_VARIABLE FALL_N_GIT_SHA
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} status --porcelain --untracked-files=no
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    OUTPUT_VARIABLE FALL_N_GIT_DIRTY
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(FALL_N_GIT_SHA)
    set(FALL_N_BUILD_ID "${FALL_N_GIT_SHA}")
    # A tree with uncommitted changes is marked instead of letting the sha claim to
    # describe the binary on its own.
    if(FALL_N_GIT_DIRTY)
      set(FALL_N_BUILD_ID "${FALL_N_BUILD_ID}-dirty")
    endif()
  endif()
endif()
message(STATUS "fall_n build id: ${FALL_N_BUILD_ID}")
# configure_file rewrites the header only when the value changes, so a new commit
# recompiles the few units that print it, not the whole tree.
configure_file(${PROJECT_SOURCE_DIR}/cmake/fall_n_build_id.hh.in
               ${PROJECT_BINARY_DIR}/generated/fall_n_build_id.hh @ONLY)
include_directories(${PROJECT_BINARY_DIR}/generated)
