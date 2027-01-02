# SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# Installation of fall_n: the headers of include/fall_n/, the exported target fall_n::fall_n
# and the package files that find_package(fall_n) reads. A project outside this tree then
# writes
#   find_package(fall_n 0.3 REQUIRED)
#   target_link_libraries(app PRIVATE fall_n::fall_n)
#   vtk_module_autoinit(TARGETS app MODULES ${VTK_LIBRARIES})
# The last line registers the VTK object factories that the VTK writers need.
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(FALL_N_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/fall_n"
    CACHE STRING "Directory, under the install prefix, of the fall_n package files")

install(TARGETS fall_n_library
        EXPORT fall_nTargets
        FILE_SET HEADERS DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILE_SET slepc_headers DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT fall_nTargets
        NAMESPACE fall_n::
        DESTINATION "${FALL_N_INSTALL_CMAKEDIR}")

# The configuration file repeats the dependency lookups of FallNDependencies.cmake.
string(REPLACE ";" " " FALL_N_VTK_COMPONENTS "${FALL_N_VTK_COMPONENT_LIST}")
if(OpenMP_CXX_FOUND)
  set(FALL_N_WITH_OPENMP TRUE)
else()
  set(FALL_N_WITH_OPENMP FALSE)
endif()
configure_package_config_file(
  "${PROJECT_SOURCE_DIR}/cmake/fall_nConfig.cmake.in"
  "${PROJECT_BINARY_DIR}/fall_nConfig.cmake"
  INSTALL_DESTINATION "${FALL_N_INSTALL_CMAKEDIR}")
# Releases 0.y keep their interface only within one minor version (SemVer for 0.y).
write_basic_package_version_file(
  "${PROJECT_BINARY_DIR}/fall_nConfigVersion.cmake"
  COMPATIBILITY SameMinorVersion
  ARCH_INDEPENDENT)
install(FILES
          "${PROJECT_BINARY_DIR}/fall_nConfig.cmake"
          "${PROJECT_BINARY_DIR}/fall_nConfigVersion.cmake"
        DESTINATION "${FALL_N_INSTALL_CMAKEDIR}")
