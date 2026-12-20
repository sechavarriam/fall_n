# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# The documentation site, read when FALL_N_BUILD_DOCS is ON. The target `docs` runs Doxygen
# in docs/, whose Doxyfile writes the XML of the API reference to docs/_doxygen/, and then
# sphinx-build with warnings as errors, as the docs job of CI does. The site lands in
# <build>/docs/html. The target is not part of `all`, and it exists only when both programs
# are found; the Python packages of sphinx-build are those of docs/requirements.txt.

find_package(Doxygen)
find_program(FALL_N_SPHINX_BUILD NAMES sphinx-build
             DOC "sphinx-build of the documentation site (docs/requirements.txt)")

if(NOT DOXYGEN_FOUND OR NOT FALL_N_SPHINX_BUILD)
  message(WARNING
          "FALL_N_BUILD_DOCS is ON, but Doxygen or sphinx-build was not found: no target docs")
  return()
endif()

add_custom_target(docs
  COMMAND Doxygen::doxygen Doxyfile
  COMMAND "${FALL_N_SPHINX_BUILD}" -W --keep-going -b html
          "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/html"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Building the documentation site in ${CMAKE_CURRENT_BINARY_DIR}/html"
  VERBATIM)
