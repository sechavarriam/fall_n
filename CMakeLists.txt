cmake_minimum_required(VERSION 3.25.0)
project(fall_n VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(CTest)

# Assertions in optimized builds. CMake's default Release and RelWithDebInfo
# flags carry -DNDEBUG, which silences every assert(). A lane that audits the
# tests must keep them live:  cmake --preset release -DFALL_N_ASSERTS_IN_RELEASE=ON
option(FALL_N_ASSERTS_IN_RELEASE
       "Keep assert() live in Release and RelWithDebInfo builds" OFF)
if(FALL_N_ASSERTS_IN_RELEASE)
  foreach(_fall_n_cfg RELEASE RELWITHDEBINFO)
    foreach(_fall_n_lang C CXX)
      string(REPLACE "-DNDEBUG" "" CMAKE_${_fall_n_lang}_FLAGS_${_fall_n_cfg}
             "${CMAKE_${_fall_n_lang}_FLAGS_${_fall_n_cfg}}")
      string(REPLACE "/DNDEBUG" "" CMAKE_${_fall_n_lang}_FLAGS_${_fall_n_cfg}
             "${CMAKE_${_fall_n_lang}_FLAGS_${_fall_n_cfg}}")
    endforeach()
  endforeach()
  message(STATUS "fall_n: assert() kept live in optimized builds (FALL_N_ASSERTS_IN_RELEASE=ON)")
endif()

# Warnings-as-errors is ON by default (the development toolchain), but can be
# turned off so third-party compilers do not fail the build on their own
# diagnostics:  cmake -DFALL_N_WERROR=OFF ...
option(FALL_N_WERROR "Treat compiler warnings as errors" ON)
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W4")
  if(FALL_N_WERROR)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /WX")
  endif()
else()
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wpedantic")
  # GCC 15 emits false-positive array-bounds diagnostics on std::array and
  # maybe-uninitialized diagnostics on Eigen temporaries at -O3. Keep both
  # visible but not fatal, so a clean configure with FALL_N_WERROR=ON still
  # builds on that compiler.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
     AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
    set(CMAKE_CXX_FLAGS
        "${CMAKE_CXX_FLAGS} -Wno-error=array-bounds -Wno-error=maybe-uninitialized")
  endif()
  if(FALL_N_WERROR)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Werror")
  endif()
  #  -Wreturn-type NO es negociable, y esta aparte del -Werror general por una
  #  razon concreta. Caerse por el final de una funcion que no devuelve void es
  #  comportamiento indefinido en el camino caliente, y a -O3 GCC deja de
  #  emitir el `ret`: la ejecucion cae al bloque siguiente. El 2026-09-12 eso
  #  costo una tarde. Un `return 2;` inalcanzable dentro de un lambda con tipo
  #  de retorno DEDUCIDO le hizo deducir int, el camino normal quedo sin
  #  retorno, y el driver se puso a reentrar su propio bloque de sintonia con
  #  la configuracion corrompida (pop y gen leidos de registros sobrantes,
  #  semilla 2^63). El aviso SI se emitio y paso desapercibido.
  #
  #  add_compile_options va a ambito de directorio y se anade DESPUES de
  #  CMAKE_CXX_FLAGS_<CONFIG>, asi que sobrevive al `-Wno-error` que la cache
  #  de build-release lleva al final de sus flags de Release.
  add_compile_options(-Werror=return-type)
endif()
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wpedantic -Werror -fsanitize=address ")
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wpedantic -Werror -fsanitize=leak -fsanitize=address ")
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wpedantic -Werror -fsanitize=leak -fsanitize=address -static-libasan ")

# On MinGW-w64 with GCC, link -lstdc++exp for C++23 <print> support
# and enable big-obj for PE/COFF (large template-heavy translation units)
if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  link_libraries(stdc++exp)
  add_compile_options(-Wa,-mbig-obj)

  # MinGW VTK DLLs don't export inline template member functions (like SetValue).
  # Predefine the extern-template guards so the compiler instantiates them locally.
  add_compile_definitions(
    VTK_AOS_DATA_ARRAY_TEMPLATE_EXTERN
    VTK_GDA_TEMPLATE_EXTERN
  )
endif()

# Expose source directory to C++ so files can locate data/ at runtime
add_compile_definitions(FALL_N_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

# Identificador del binario, para que los manifiestos de las campanas digan
# que codigo los produjo. Dos corridas con la misma configuracion y la misma
# semilla son indistinguibles en el registro sin esto.
find_package(Git QUIET)
set(FALL_N_BUILD_ID "nogit")
if(GIT_FOUND)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} rev-parse --short=12 HEAD
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE FALL_N_GIT_SHA
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} status --porcelain --untracked-files=no
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE FALL_N_GIT_DIRTY
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(FALL_N_GIT_SHA)
    set(FALL_N_BUILD_ID "${FALL_N_GIT_SHA}")
    # El arbol sucio es la norma en una campana, asi que se marca en vez de
    # fingir que el sha describe el binario por si solo.
    if(FALL_N_GIT_DIRTY)
      set(FALL_N_BUILD_ID "${FALL_N_BUILD_ID}-dirty")
    endif()
  endif()
endif()
message(STATUS "fall_n build id: ${FALL_N_BUILD_ID}")
# The identifier goes into one generated header that configure_file rewrites only when the
# value changes, so a new commit recompiles the few units that print it, not the whole tree.
configure_file(${CMAKE_SOURCE_DIR}/cmake/fall_n_build_id.hh.in
               ${CMAKE_BINARY_DIR}/generated/fall_n_build_id.hh @ONLY)
include_directories(${CMAKE_BINARY_DIR}/generated)

add_executable(fall_n main.cpp)
add_executable(fall_n_seismic main_seismic.cpp)
add_executable(fall_n_multiscale main_multiscale.cpp)
add_executable(fall_n_multiscale_seismic main_multiscale_seismic.cpp)
enable_testing()


set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

# ===============================================================================
# ============== MPI ============================================================
# ===============================================================================

find_package(MPI REQUIRED) # https://stackoverflow.com/questions/23163075/how-to-compile-an-mpi-included-c-program-using-cmake
# add_definitions(-DOMPI_SKIP_MPICXX) # add this line only when you are using openmpi which has a different c++ bindings
target_link_libraries(fall_n PUBLIC MPI::MPI_CXX)


# ===============================================================================
# ============== PETSc ==========================================================
# ===============================================================================

if(DEFINED ENV{PETSC_DIR} AND NOT "$ENV{PETSC_DIR}" STREQUAL "")
  set(PETSC $ENV{PETSC_DIR}/$ENV{PETSC_ARCH})
  set(ENV{PKG_CONFIG_PATH} ${PETSC}/lib/pkgconfig)
endif()

find_package(PkgConfig REQUIRED)
# Try canonical name first, then MSYS2 variant (double-precision, MPI, optimised)
pkg_search_module(PETSC REQUIRED IMPORTED_TARGET PETSc petsc petsc-dmo petsc-dso)
target_link_libraries(fall_n PUBLIC PkgConfig::PETSC)

# MSYS2 PETSc may lack C++ macros (built with PETSC_CLANGUAGE_C) — provide fallbacks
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

# ===============================================================================
# ============== Eigen ==========================================================
# ===============================================================================

find_package(Eigen3 REQUIRED)
target_link_libraries(fall_n PUBLIC Eigen3::Eigen)


# ===============================================================================
# ============== VTK ============================================================
# ===============================================================================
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

set(VTK_USE_MPI ON)

if (NOT VTK_FOUND)
  message(FATAL_ERROR "CylinderExample: Unable to find the VTK build folder.")
endif()

target_link_libraries(fall_n PUBLIC ${VTK_LIBRARIES})

vtk_module_autoinit(
  TARGETS fall_n
  MODULES ${VTK_LIBRARIES}
)

# ==============================================================================
# ============== OpenMP ========================================================
# ==============================================================================

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(fall_n PUBLIC OpenMP::OpenMP_CXX)
  target_link_libraries(fall_n_seismic PUBLIC OpenMP::OpenMP_CXX)
endif()

# ==============================================================================
# ============== Precompiled headers ===========================================
# ==============================================================================

option(FALL_N_ENABLE_COMMON_PCH
  "Enable shared precompiled headers for heavy fall_n targets" ON)
option(FALL_N_ENABLE_HEADER_FILES_DIAGNOSTICS
  "Emit compile-time messages for legacy header_files.hh includes" OFF)

if(FALL_N_ENABLE_HEADER_FILES_DIAGNOSTICS)
  add_compile_definitions(FALL_N_ENABLE_HEADER_FILES_DIAGNOSTICS=1)
endif()

function(fall_n_enable_common_pch target_name)
  if(NOT FALL_N_ENABLE_COMMON_PCH)
    return()
  endif()

  target_precompile_headers(${target_name} PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:${CMAKE_SOURCE_DIR}/src/fall_n_common_pch.hh>")
endfunction()

function(fall_n_enable_cyclic_validation_pch target_name)
  if(NOT FALL_N_ENABLE_COMMON_PCH)
    return()
  endif()

  target_precompile_headers(${target_name} PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:${CMAKE_SOURCE_DIR}/src/validation/TableCyclicValidationPch.hh>")
endfunction()

function(fall_n_reduce_benchmark_debug_info target_name)
  if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${target_name} PRIVATE
      $<$<CONFIG:Debug>:-g0>
      $<$<CONFIG:Debug>:-fno-var-tracking-assignments>)
  endif()
endfunction()

# ==============================================================================
# ============== Public Multiscale API target ==================================
# ==============================================================================

add_library(fall_n_multiscale_api INTERFACE)
add_library(fall_n::multiscale_api ALIAS fall_n_multiscale_api)

target_include_directories(fall_n_multiscale_api INTERFACE ${CMAKE_SOURCE_DIR})
target_compile_definitions(fall_n_multiscale_api INTERFACE
  FALL_N_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(fall_n_multiscale_api INTERFACE
  MPI::MPI_CXX
  PkgConfig::PETSC
  Eigen3::Eigen
  ${VTK_LIBRARIES})
if(OpenMP_CXX_FOUND)
  target_link_libraries(fall_n_multiscale_api INTERFACE OpenMP::OpenMP_CXX)
endif()

function(fall_n_use_multiscale_api target_name)
  target_link_libraries(${target_name} PUBLIC fall_n::multiscale_api)
  target_include_directories(${target_name} PRIVATE ${CMAKE_SOURCE_DIR})
  vtk_module_autoinit(TARGETS ${target_name} MODULES ${VTK_LIBRARIES})
  fall_n_enable_common_pch(${target_name})
endfunction()

# ── Seismic executable links (same as fall_n) ────────────────────────────────
target_link_libraries(fall_n_seismic PUBLIC MPI::MPI_CXX PkgConfig::PETSC Eigen3::Eigen ${VTK_LIBRARIES})
vtk_module_autoinit(TARGETS fall_n_seismic MODULES ${VTK_LIBRARIES})
target_include_directories(fall_n_seismic PRIVATE ${CMAKE_SOURCE_DIR})
fall_n_enable_common_pch(fall_n)
fall_n_enable_common_pch(fall_n_seismic)

# ── Multiscale example (same library tier as fall_n_seismic) ─────────────────
fall_n_use_multiscale_api(fall_n_multiscale)

# ── Seismic multiscale example (fiber sections + Japan 2011) ─────────────────
fall_n_use_multiscale_api(fall_n_multiscale_seismic)

# ── L-shaped building multiscale seismic (3-component, Hex20, nonlinear) ─────
add_executable(fall_n_lshaped_multiscale main_lshaped_multiscale.cpp)
fall_n_use_multiscale_api(fall_n_lshaped_multiscale)

# ── L-shaped 16-story building, height-irregular, multiscale FE² ──────────────
add_executable(fall_n_lshaped_multiscale_16 main_lshaped_multiscale_16storey.cpp)
fall_n_use_multiscale_api(fall_n_lshaped_multiscale_16)

add_executable(fall_n_managed_xfem_site_replay main_managed_xfem_site_replay.cpp)
fall_n_use_multiscale_api(fall_n_managed_xfem_site_replay)

# ── L-shaped RC building, bidirectional seismic, reinforced multiscale ────────
add_executable(fall_n_lshaped_rc main_lshaped_rc.cpp)
target_link_libraries(fall_n_lshaped_rc PUBLIC MPI::MPI_CXX PkgConfig::PETSC Eigen3::Eigen ${VTK_LIBRARIES})
vtk_module_autoinit(TARGETS fall_n_lshaped_rc MODULES ${VTK_LIBRARIES})
target_include_directories(fall_n_lshaped_rc PRIVATE ${CMAKE_SOURCE_DIR})
target_compile_definitions(fall_n_lshaped_rc PRIVATE
        FALL_N_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
if(OpenMP_CXX_FOUND)
    target_link_libraries(fall_n_lshaped_rc PUBLIC OpenMP::OpenMP_CXX)
endif()
fall_n_enable_common_pch(fall_n_lshaped_rc)

# ── RC beam 3D validation (Ko-Bathe + rebar, imposed rotation) ────────────────
add_executable(fall_n_rc_beam_validation main_rc_beam_validation.cpp)
target_link_libraries(fall_n_rc_beam_validation PUBLIC MPI::MPI_CXX PkgConfig::PETSC Eigen3::Eigen ${VTK_LIBRARIES})
vtk_module_autoinit(TARGETS fall_n_rc_beam_validation MODULES ${VTK_LIBRARIES})
target_include_directories(fall_n_rc_beam_validation PRIVATE ${CMAKE_SOURCE_DIR})
target_compile_definitions(fall_n_rc_beam_validation PRIVATE
        FALL_N_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
if(OpenMP_CXX_FOUND)
    target_link_libraries(fall_n_rc_beam_validation PUBLIC OpenMP::OpenMP_CXX)
endif()
fall_n_enable_common_pch(fall_n_rc_beam_validation)

# ── 4-legged table, MITC16 shell slab, multiscale FE² + embedded rebar ───────
add_executable(fall_n_table_multiscale main_table_multiscale.cpp)
fall_n_use_multiscale_api(fall_n_table_multiscale)

# ── Single RC cantilever column, quasi-static cyclic FE² (hinge RVE) ─────────
add_executable(fall_n_rc_column_multiscale main_rc_column_multiscale.cpp)
fall_n_use_multiscale_api(fall_n_rc_column_multiscale)

# ── CA sobre los rasgos de acople FE² (std-only; lanza el driver por proceso) ─
add_executable(fall_n_ca_fe2_tuner main_ca_fe2_tuner.cpp)
target_include_directories(fall_n_ca_fe2_tuner PRIVATE ${CMAKE_SOURCE_DIR})

# ── Validation sources, compiled once and linked by the programs and tests
#    that use them ─────────────────────────────────────────────────────────
add_library(fall_n_validation STATIC
    src/validation/ComprehensiveCyclicValidation.cpp
    src/validation/ReducedRCColumnContinuumBaseline.cpp
    src/validation/ReducedRCColumnCyclicContinuationSensitivityStudy.cpp
    src/validation/ReducedRCColumnCyclicNodeRefinementStudy.cpp
    src/validation/ReducedRCColumnCyclicQuadratureSensitivityStudy.cpp
    src/validation/ReducedRCColumnMaterialBaseline.cpp
    src/validation/ReducedRCColumnMomentCurvatureClosure.cpp
    src/validation/ReducedRCColumnMomentCurvatureClosureMatrix.cpp
    src/validation/ReducedRCColumnNodeRefinementStudy.cpp
    src/validation/ReducedRCColumnQuadratureSensitivityStudy.cpp
    src/validation/ReducedRCColumnSectionBaseline.cpp
    src/validation/ReducedRCColumnStructuralBaseline.cpp
    src/validation/ReducedRCColumnTrussBaseline.cpp
    src/validation/TableCyclicValidationFE2.cpp
    src/validation/TableCyclicValidationFE2Recorders.cpp
    src/validation/TableCyclicValidationFE2Restart.cpp
    src/validation/TableCyclicValidationFE2Setup.cpp
    src/validation/TableCyclicValidationFE2StepPostprocess.cpp
    src/validation/TableCyclicValidationRuntimeIO.cpp
    src/validation/TableCyclicValidationStructural.cpp
    src/validation/TableCyclicValidationSubmodelFactories.cpp
    src/validation/TableCyclicValidationSupport.cpp)
fall_n_use_multiscale_api(fall_n_validation)

# ── Cyclic validation of FE² pipeline (progressive 5-case suite) ─────────────
add_executable(fall_n_table_cyclic_validation
    main_table_cyclic_validation.cpp)
target_link_libraries(fall_n_table_cyclic_validation PRIVATE fall_n_validation)
fall_n_use_multiscale_api(fall_n_table_cyclic_validation)
# Use a validation-specific PCH instead of the global umbrella so edits to the
# thin CLI or one implementation TU do not keep invalidating an oversized
# project-wide precompiled header.
fall_n_enable_cyclic_validation_pch(fall_n_table_cyclic_validation)
set_source_files_properties(main_table_cyclic_validation.cpp PROPERTIES
  SKIP_PRECOMPILE_HEADERS ON)
set_source_files_properties(
    src/validation/TableCyclicValidationStructural.cpp
    src/validation/TableCyclicValidationFE2Recorders.cpp
    src/validation/TableCyclicValidationFE2.cpp
    src/validation/TableCyclicValidationFE2Setup.cpp
    src/validation/TableCyclicValidationFE2Restart.cpp
    src/validation/TableCyclicValidationFE2StepPostprocess.cpp
    src/validation/ComprehensiveCyclicValidation.cpp
    PROPERTIES
    SKIP_PRECOMPILE_HEADERS ON)

# -- Reduced RC-column benchmark runner (fall_n vs external bridge)
add_executable(
    fall_n_reduced_rc_column_reference_benchmark
    main_reduced_rc_column_reference_benchmark.cpp)
target_link_libraries(fall_n_reduced_rc_column_reference_benchmark PRIVATE fall_n_validation)
fall_n_reduce_benchmark_debug_info(
    fall_n_reduced_rc_column_reference_benchmark)
target_include_directories(
    fall_n_reduced_rc_column_reference_benchmark PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_reduced_rc_column_reference_benchmark PUBLIC
    MPI::MPI_CXX
    PkgConfig::PETSC
    Eigen3::Eigen
    ${VTK_LIBRARIES})
vtk_module_autoinit(
  TARGETS fall_n_reduced_rc_column_reference_benchmark
  MODULES ${VTK_LIBRARIES})
if(OpenMP_CXX_FOUND)
  target_link_libraries(
      fall_n_reduced_rc_column_reference_benchmark PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(
    fall_n_reduced_rc_column_continuum_reference_benchmark
    main_reduced_rc_column_continuum_reference_benchmark.cpp)
target_link_libraries(fall_n_reduced_rc_column_continuum_reference_benchmark PRIVATE fall_n_validation)
fall_n_reduce_benchmark_debug_info(
    fall_n_reduced_rc_column_continuum_reference_benchmark)
target_include_directories(
    fall_n_reduced_rc_column_continuum_reference_benchmark PRIVATE
    ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_reduced_rc_column_continuum_reference_benchmark PUBLIC
    MPI::MPI_CXX
    PkgConfig::PETSC
    Eigen3::Eigen
    ${VTK_LIBRARIES})
vtk_module_autoinit(
  TARGETS fall_n_reduced_rc_column_continuum_reference_benchmark
  MODULES ${VTK_LIBRARIES})
if(OpenMP_CXX_FOUND)
  target_link_libraries(
      fall_n_reduced_rc_column_continuum_reference_benchmark PUBLIC
      OpenMP::OpenMP_CXX)
endif()

add_executable(
    fall_n_reduced_rc_column_section_reference_benchmark
    main_reduced_rc_column_section_reference_benchmark.cpp)
target_link_libraries(fall_n_reduced_rc_column_section_reference_benchmark PRIVATE fall_n_validation)
fall_n_reduce_benchmark_debug_info(
    fall_n_reduced_rc_column_section_reference_benchmark)
target_include_directories(
    fall_n_reduced_rc_column_section_reference_benchmark PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_reduced_rc_column_section_reference_benchmark PUBLIC
    PkgConfig::PETSC
    Eigen3::Eigen)

add_executable(
    fall_n_reduced_rc_material_reference_benchmark
    main_reduced_rc_material_reference_benchmark.cpp)
target_link_libraries(fall_n_reduced_rc_material_reference_benchmark PRIVATE fall_n_validation)
fall_n_reduce_benchmark_debug_info(
    fall_n_reduced_rc_material_reference_benchmark)
target_include_directories(
    fall_n_reduced_rc_material_reference_benchmark PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_reduced_rc_material_reference_benchmark PUBLIC
    MPI::MPI_CXX
    PkgConfig::PETSC
    Eigen3::Eigen)

add_executable(
    fall_n_reduced_rc_truss_reference_benchmark
    main_reduced_rc_truss_reference_benchmark.cpp)
target_link_libraries(fall_n_reduced_rc_truss_reference_benchmark PRIVATE fall_n_validation)
fall_n_reduce_benchmark_debug_info(
    fall_n_reduced_rc_truss_reference_benchmark)
target_include_directories(
    fall_n_reduced_rc_truss_reference_benchmark PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_reduced_rc_truss_reference_benchmark PUBLIC
    MPI::MPI_CXX
    PkgConfig::PETSC
    Eigen3::Eigen
    ${VTK_LIBRARIES})
vtk_module_autoinit(
  TARGETS fall_n_reduced_rc_truss_reference_benchmark
  MODULES ${VTK_LIBRARIES})
if(OpenMP_CXX_FOUND)
  target_link_libraries(
      fall_n_reduced_rc_truss_reference_benchmark PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(
    fall_n_reduced_rc_xfem_reference_benchmark
    main_reduced_rc_xfem_reference_benchmark.cpp)
fall_n_reduce_benchmark_debug_info(
    fall_n_reduced_rc_xfem_reference_benchmark)
target_include_directories(
    fall_n_reduced_rc_xfem_reference_benchmark PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_reduced_rc_xfem_reference_benchmark PUBLIC
    MPI::MPI_CXX
    PkgConfig::PETSC
    Eigen3::Eigen
    ${VTK_LIBRARIES})
vtk_module_autoinit(
  TARGETS fall_n_reduced_rc_xfem_reference_benchmark
  MODULES ${VTK_LIBRARIES})

add_executable(
    fall_n_reduced_rc_beam_three_point_benchmark
    main_reduced_rc_beam_three_point_benchmark.cpp)
fall_n_reduce_benchmark_debug_info(
    fall_n_reduced_rc_beam_three_point_benchmark)
target_include_directories(
    fall_n_reduced_rc_beam_three_point_benchmark PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_reduced_rc_beam_three_point_benchmark PUBLIC
    MPI::MPI_CXX
    PkgConfig::PETSC
    Eigen3::Eigen
    ${VTK_LIBRARIES})
vtk_module_autoinit(
  TARGETS fall_n_reduced_rc_beam_three_point_benchmark
  MODULES ${VTK_LIBRARIES})

# Plan v2 §Fase 4A — standalone multiscale one-way replay PLAN driver.
# Header-only; consumes any structural CSV and emits replay plan + runtime
# policy JSON without re-running the local solver.
add_executable(
    fall_n_multiscale_one_way_replay
    main_multiscale_one_way_replay.cpp)
target_include_directories(
    fall_n_multiscale_one_way_replay PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_multiscale_one_way_replay PRIVATE Eigen3::Eigen)

# Plan v2 §Fase 4B — multiscale local-site BATCH plan driver.
add_executable(
    fall_n_multiscale_local_site_batch
    main_local_site_batch.cpp)
target_include_directories(
    fall_n_multiscale_local_site_batch PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_multiscale_local_site_batch PRIVATE Eigen3::Eigen)

# Plan v2 §Fase 4C — multiscale ELASTIC FE² guarded smoke driver.
add_executable(
    fall_n_multiscale_elastic_fe2_smoke
    main_elastic_fe2_smoke.cpp)
target_include_directories(
    fall_n_multiscale_elastic_fe2_smoke PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_multiscale_elastic_fe2_smoke PRIVATE Eigen3::Eigen)

# Plan v2 §Fase 4D — multiscale ENRICHED FE² guarded one-step smoke driver.
add_executable(
    fall_n_multiscale_xfem_fe2_guarded_one_step
    main_xfem_fe2_guarded_one_step.cpp)
target_include_directories(
    fall_n_multiscale_xfem_fe2_guarded_one_step PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_multiscale_xfem_fe2_guarded_one_step PRIVATE Eigen3::Eigen)

# Plan v2 §Stage A — FE² ONE-WAY cyclic 200 mm column smoke driver.
add_executable(
    fall_n_fe2_column_cyclic_one_way
    main_fe2_column_cyclic_one_way.cpp)
target_include_directories(
    fall_n_fe2_column_cyclic_one_way PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_fe2_column_cyclic_one_way PRIVATE
    MPI::MPI_CXX PkgConfig::PETSC Eigen3::Eigen ${VTK_LIBRARIES})
vtk_module_autoinit(
    TARGETS fall_n_fe2_column_cyclic_one_way
    MODULES ${VTK_LIBRARIES})
if(OpenMP_CXX_FOUND)
    target_link_libraries(fall_n_fe2_column_cyclic_one_way PRIVATE OpenMP::OpenMP_CXX)
endif()

# Plan v2 §Stage B — FE² TWO-WAY cyclic 200 mm column smoke driver.
add_executable(
    fall_n_fe2_column_cyclic_two_way
    main_fe2_column_cyclic_two_way.cpp)
target_include_directories(
    fall_n_fe2_column_cyclic_two_way PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_fe2_column_cyclic_two_way PRIVATE
    MPI::MPI_CXX PkgConfig::PETSC Eigen3::Eigen ${VTK_LIBRARIES})
vtk_module_autoinit(
    TARGETS fall_n_fe2_column_cyclic_two_way
    MODULES ${VTK_LIBRARIES})
if(OpenMP_CXX_FOUND)
    target_link_libraries(fall_n_fe2_column_cyclic_two_way PRIVATE OpenMP::OpenMP_CXX)
endif()

# Plan v2 §Fase 6 — 16-storey L-shaped FE² seismic STAGING driver.
add_executable(
    fall_n_lshaped_multiscale_16storey_staging
    main_lshaped_multiscale_16storey_staging.cpp)
target_include_directories(
    fall_n_lshaped_multiscale_16storey_staging PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_lshaped_multiscale_16storey_staging PRIVATE Eigen3::Eigen)

# ==============================================================================
# ============== Compiler cache (ccache) =======================================
# ==============================================================================

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
  set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
  message(STATUS "ccache found: ${CCACHE_PROGRAM}")
endif()


# ==============================================================================
# ============== Test helper function ==========================================
# ==============================================================================
#
#  fall_n_add_test(
#    TARGET  <executable-name>         # CMake target (keeps backward compat)
#    NAME    <ctest-name>              # CTest test name
#    SOURCE  <path/to/source.cpp>      # Source file
#    LIBS    FULL | CORE | EIGEN | VTK | NONE
#    LABEL   unit | integration | slow
#    [DOCTEST]                         # doctest test cases; main from tests/support
#  )
#
#  A DOCTEST test links the common main (tests/support/main.cpp), which starts
#  and finalizes PETSc for the FULL and CORE tiers. Exit code 77 means skipped.
#
#  Library tiers:
#    FULL  = MPI + PETSc + Eigen + VTK (+ autoinit)
#    CORE  = MPI + PETSc + Eigen
#    EIGEN = Eigen only
#    VTK   = VTK only (+ autoinit)
#    NONE  = header-only (include dir only)
#
#  OpenMP is linked automatically on all tiers (except NONE) when available.
#
#  Aggregate targets: fall_n_all_tests builds every registered test
#  executable; fall_n_<label>_tests builds the tests of one label, so CI
#  can build exactly what `ctest -L <label>` will run.
add_custom_target(fall_n_all_tests)
add_custom_target(fall_n_unit_tests)
add_custom_target(fall_n_integration_tests)
add_custom_target(fall_n_slow_tests)

add_library(fall_n_test_main OBJECT tests/support/main.cpp)
target_include_directories(fall_n_test_main PUBLIC ${CMAKE_SOURCE_DIR}/tests/support)
add_library(fall_n_test_main_petsc OBJECT tests/support/main.cpp)
target_include_directories(fall_n_test_main_petsc PUBLIC ${CMAKE_SOURCE_DIR}/tests/support)
target_compile_definitions(fall_n_test_main_petsc PRIVATE FALL_N_TEST_PETSC)
target_link_libraries(fall_n_test_main_petsc PRIVATE MPI::MPI_CXX PkgConfig::PETSC)

function(fall_n_add_test)
    cmake_parse_arguments(ARG "DOCTEST" "TARGET;NAME;SOURCE;LIBS;LABEL" "" ${ARGN})

    add_executable(${ARG_TARGET} ${ARG_SOURCE})
    if(ARG_DOCTEST)
        if(ARG_LIBS STREQUAL "FULL" OR ARG_LIBS STREQUAL "CORE")
            target_link_libraries(${ARG_TARGET} PRIVATE fall_n_test_main_petsc)
        else()
            target_link_libraries(${ARG_TARGET} PRIVATE fall_n_test_main)
        endif()
    endif()
    add_dependencies(fall_n_all_tests ${ARG_TARGET})
    if(ARG_LABEL AND TARGET fall_n_${ARG_LABEL}_tests)
        add_dependencies(fall_n_${ARG_LABEL}_tests ${ARG_TARGET})
    endif()
    target_include_directories(${ARG_TARGET} PRIVATE ${CMAKE_SOURCE_DIR})

    # ── Link libraries by tier ──────────────────────────────────────────
    if(ARG_LIBS STREQUAL "FULL" OR ARG_LIBS STREQUAL "CORE")
        target_link_libraries(${ARG_TARGET} PRIVATE
            MPI::MPI_CXX  PkgConfig::PETSC  Eigen3::Eigen)
    elseif(ARG_LIBS STREQUAL "EIGEN")
        target_link_libraries(${ARG_TARGET} PRIVATE Eigen3::Eigen)
    endif()

    if(ARG_LIBS STREQUAL "FULL" OR ARG_LIBS STREQUAL "VTK")
        target_link_libraries(${ARG_TARGET} PRIVATE ${VTK_LIBRARIES})
        vtk_module_autoinit(TARGETS ${ARG_TARGET} MODULES ${VTK_LIBRARIES})
    endif()

    # OpenMP is harmless if unused; link everywhere if available
    if(OpenMP_CXX_FOUND AND NOT ARG_LIBS STREQUAL "NONE")
        target_link_libraries(${ARG_TARGET} PRIVATE OpenMP::OpenMP_CXX)
    endif()

    if(ARG_LIBS STREQUAL "FULL" OR ARG_LIBS STREQUAL "CORE")
        fall_n_enable_common_pch(${ARG_TARGET})
    endif()

    # ── Register CTest ──────────────────────────────────────────────────
    add_test(NAME ${ARG_NAME} COMMAND ${ARG_TARGET})
    if(ARG_LABEL)
        set_tests_properties(${ARG_NAME} PROPERTIES LABELS "${ARG_LABEL}")
    endif()
    if(ARG_DOCTEST)
        set_tests_properties(${ARG_NAME} PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endfunction()

fall_n_add_test(TARGET fall_n_test_support
    NAME test_support
    SOURCE tests/support/test_support.cpp
    LIBS EIGEN  LABEL unit  DOCTEST)


# ==============================================================================
# ============== Tests =========================================================
# ==============================================================================
#
#  Labels:   unit         (<3 s)   — fast feedback during development
#            integration  (3–30 s) — solver-level / MPI tests
#            slow         (>30 s)  — full nonlinear / dynamic analyses
#
#  Usage:    ctest -L unit                   # ~5 s   (35 tests)
#            ctest -L 'unit|integration'     # ~15 s  (38 tests)
#            ctest                           # ~3 min (45 tests, all)
# ==============================================================================

# ── unit tests ───────────────────────────────────────────────────────────────

fall_n_add_test(TARGET fall_n_tests
    NAME element_geometry  SOURCE tests/test_element_geometry.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_simplex_test
    NAME simplex_elements  SOURCE tests/test_simplex.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_test_petsc_guard
    NAME petsc_guard  SOURCE tests/test_petsc_guard.cpp
    LIBS CORE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_output_schema_test
    NAME output_schema  SOURCE tests/test_output_schema.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_elem_patch_test
    NAME elem_patch  SOURCE tests/test_elem_patch.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_mat_tangents_test
    NAME mat_tangents  SOURCE tests/test_mat_tangents.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_menegotto_steel02_test
    NAME menegotto_steel02  SOURCE tests/test_menegotto_steel02.cpp
    LIBS EIGEN  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_section_tangent_algebra_test
    NAME section_tangent_algebra  SOURCE tests/test_section_tangent_algebra.cpp
    LIBS EIGEN  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_fe2_consistency_test
    NAME fe2_consistency  SOURCE tests/test_fe2_consistency.cpp
    LIBS FULL  LABEL integration  DOCTEST)

fall_n_add_test(TARGET fall_n_petsc_element_matrix_test
    NAME petsc_element_matrix  SOURCE tests/test_petsc_element_matrix.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_gauss_exactness_test
    NAME gauss_exactness  SOURCE tests/test_gauss_exactness.cpp
    LIBS EIGEN  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_rc_section_test
    NAME rc_section  SOURCE tests/test_rc_section.cpp
    LIBS EIGEN  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_kin_finite_strain_test
    NAME kin_finite_strain  SOURCE tests/test_kin_finite_strain.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_mat_state_test
    NAME mat_state  SOURCE tests/test_mat_state.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_solve_time_order_test
    NAME solve_time_order  SOURCE tests/test_solve_time_order.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_solve_mms_test
    NAME solve_mms  SOURCE tests/test_solve_mms.cpp
    LIBS FULL  LABEL integration  DOCTEST)

fall_n_add_test(TARGET fall_n_elem_plate_test
    NAME elem_plate  SOURCE tests/test_elem_plate.cpp
    LIBS FULL  LABEL integration  DOCTEST)

fall_n_add_test(TARGET fall_n_beam_corotational_test
    NAME beam_corotational  SOURCE tests/test_beam_corotational.cpp
    LIBS EIGEN  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_elem_big_rotation_test
    NAME elem_big_rotation  SOURCE tests/test_elem_big_rotation.cpp
    LIBS FULL  LABEL integration  DOCTEST)

fall_n_add_test(TARGET fall_n_vtk_tensor_fields_test
    NAME vtk_tensor_field_derivatives  SOURCE tests/test_vtk_tensor_field_derivatives.cpp
    LIBS NONE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_test_algorithms_cultural_algorithm
    NAME algorithms_cultural_algorithm  SOURCE tests/test_algorithms_cultural_algorithm.cpp
    LIBS NONE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_test_algorithms_cmaes
    NAME algorithms_cmaes  SOURCE tests/test_algorithms_cmaes.cpp
    LIBS NONE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_test_regularized_newton_deflation
    NAME regularized_newton_deflation  SOURCE tests/test_regularized_newton_deflation.cpp
    LIBS CORE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_test_regularized_newton_energy_linesearch
    NAME regularized_newton_energy_linesearch
    SOURCE tests/test_regularized_newton_energy_linesearch.cpp
    LIBS CORE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_test_tao_energy_continuation
    NAME tao_energy_continuation  SOURCE tests/test_tao_energy_continuation.cpp
    LIBS CORE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_test_regularized_newton_ca_tuner
    NAME regularized_newton_ca_tuner  SOURCE tests/test_regularized_newton_ca_tuner.cpp
    LIBS CORE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_vtk_gauss_cloud_test
    NAME vtk_gauss_cloud_contract  SOURCE tests/test_vtk_gauss_cloud_contract.cpp
    LIBS VTK  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_material_curves_test
    NAME material_curves_vtk  SOURCE tests/test_material_curves_vtk.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_structural_reconstruction_test
    NAME structural_reconstruction  SOURCE tests/test_structural_reconstruction.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_structural_vtm_test
    NAME structural_vtm_export  SOURCE tests/test_structural_vtm_export.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_structural_mixed_vtm_test
    NAME structural_mixed_vtm_export  SOURCE tests/test_structural_mixed_vtm_export.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_mitc_shell_test
    NAME mitc_shell_elements  SOURCE tests/test_mitc_shell_elements.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_seismic_infra_test
    NAME seismic_infrastructure  SOURCE tests/test_seismic_infrastructure.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_ground_motion_parsers_test
    NAME ground_motion_parsers  SOURCE tests/test_ground_motion_parsers.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_l_shaped_building_test
    NAME l_shaped_building  SOURCE tests/test_l_shaped_building.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_linear_nl_transition_test
    NAME linear_nl_transition  SOURCE tests/test_linear_nl_transition.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_field_transfer_test
    NAME field_transfer  SOURCE tests/test_field_transfer.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_multiscale_coordinator_test
    NAME multiscale_coordinator  SOURCE tests/test_multiscale_coordinator.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_affine_section_subscale_model_test
    NAME affine_section_subscale_model
    SOURCE tests/test_affine_section_subscale_model.cpp
    LIBS FULL LABEL unit  DOCTEST)
set_target_properties(fall_n_affine_section_subscale_model_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)

fall_n_add_test(TARGET fall_n_micro_solve_executor_test
    NAME micro_solve_executor  SOURCE tests/test_micro_solve_executor.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_local_subproblem_runtime_test
    NAME local_subproblem_runtime
    SOURCE tests/test_local_subproblem_runtime.cpp
    LIBS FULL LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_strategy_test
    NAME material_strategy  SOURCE tests/test_material_strategy.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_plasticity_test
    NAME plasticity_composition  SOURCE tests/test_plasticity_composition.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_ko_bathe_concrete_test
    NAME ko_bathe_concrete  SOURCE tests/test_ko_bathe_concrete.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_ko_bathe_analytical_tangent_test
    NAME ko_bathe_analytical_tangent
    SOURCE tests/test_ko_bathe_analytical_tangent.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_tensile_crack_band_damage_concrete_proxy_3d_test
    NAME tensile_crack_band_damage_concrete_proxy_3d
    SOURCE tests/test_tensile_crack_band_damage_concrete_proxy_3d.cpp
    LIBS FULL LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_cyclic_crack_band_concrete_3d_test
    NAME cyclic_crack_band_concrete_3d
    SOURCE tests/test_cyclic_crack_band_concrete_3d.cpp
    LIBS FULL LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_fixed_crack_band_concrete_3d_test
    NAME fixed_crack_band_concrete_3d
    SOURCE tests/test_fixed_crack_band_concrete_3d.cpp
    LIBS FULL LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_crack_shear_transfer_law_test
    NAME crack_shear_transfer_law
    SOURCE tests/test_crack_shear_transfer_law.cpp
    LIBS NONE LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_componentwise_kent_park_concrete_3d_test
    NAME componentwise_kent_park_concrete_3d
    SOURCE tests/test_componentwise_kent_park_concrete_3d.cpp
    LIBS FULL LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_orthotropic_bilinear_concrete_proxy_test
    NAME orthotropic_bilinear_concrete_proxy
    SOURCE tests/test_orthotropic_bilinear_concrete_proxy.cpp
    LIBS FULL LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_state_injection_test
    NAME state_injection  SOURCE tests/test_state_injection.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_truss_element_test
    NAME truss_element  SOURCE tests/test_truss_element.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_reinforced_submodel_test
    NAME reinforced_submodel  SOURCE tests/test_reinforced_submodel.cpp
    LIBS FULL  LABEL integration  DOCTEST)

fall_n_add_test(TARGET fall_n_evolver_advanced_test
    NAME evolver_advanced  SOURCE tests/test_evolver_advanced.cpp
    LIBS FULL  LABEL integration  DOCTEST)

fall_n_add_test(TARGET fall_n_tangent_validation_benchmark_test
    NAME tangent_validation_benchmark
    SOURCE tests/test_tangent_validation_benchmark.cpp
    LIBS FULL  LABEL integration  DOCTEST)

fall_n_add_test(TARGET fall_n_condensed_tangent_length_scaling_test
    NAME condensed_tangent_length_scaling
    SOURCE tests/test_condensed_tangent_length_scaling.cpp
    LIBS FULL  LABEL integration  DOCTEST)

fall_n_add_test(TARGET fall_n_coupling_residual_benchmark_test
    NAME coupling_residual_benchmark
    SOURCE tests/test_coupling_residual_benchmark.cpp
    LIBS FULL  LABEL integration  DOCTEST)

fall_n_add_test(TARGET fall_n_penalty_coupling_law_test
    NAME penalty_coupling_law
    SOURCE tests/test_penalty_coupling_law.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_kobathe_kinematic_variants_test
    NAME kobathe_kinematic_variants
    SOURCE tests/test_kobathe_kinematic_variants.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_point_test
    NAME point_geometry  SOURCE tests/test_point.cpp
    LIBS CORE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_cyclic_protocol_test
    NAME cyclic_protocol  SOURCE tests/test_cyclic_protocol.cpp
    LIBS NONE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_cyclic_validation_api_test
    NAME cyclic_validation_api  SOURCE tests/test_cyclic_validation_api.cpp
    LIBS FULL  LABEL unit)
target_link_libraries(fall_n_cyclic_validation_api_test PRIVATE fall_n_validation)

fall_n_add_test(TARGET fall_n_case5_frontier_probe_test
    NAME case5_frontier_probe  SOURCE tests/test_case5_frontier_probe.cpp
    LIBS FULL  LABEL slow)
set_target_properties(fall_n_case5_frontier_probe_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)
target_link_libraries(fall_n_case5_frontier_probe_test PRIVATE fall_n_validation)

fall_n_add_test(TARGET fall_n_node_test
    NAME node_dof_storage  SOURCE tests/test_node_dof.cpp
    LIBS CORE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_domain_test
    NAME domain_vertex_refactor  SOURCE tests/test_domain_vertex.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_msh_reader_test
    NAME msh_reader  SOURCE tests/test_msh_reader.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_dmplex_mixed_test
    NAME dmplex_mixed_topology  SOURCE tests/test_dmplex_mixed_topology.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_condensation_test
    NAME static_condensation  SOURCE tests/test_condensation.cpp
    LIBS EIGEN  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_assembly_test
    NAME assembly_policy  SOURCE tests/test_assembly_policy.cpp
    LIBS EIGEN  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_section_test
    NAME section  SOURCE tests/test_section.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_integration_sites_test
    NAME integration_sites  SOURCE tests/test_integration_sites.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_element_concept_test
    NAME element_concept  SOURCE tests/test_finite_element_concept.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_beam_test
    NAME beam_element  SOURCE tests/test_beam_element.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_beam_axis_quadrature_test
    NAME beam_axis_quadrature  SOURCE tests/test_beam_axis_quadrature.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_beam_n_test
    NAME beam_n_element  SOURCE tests/test_timoshenko_beam_n.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_rc_fiber_frame_test
    NAME rc_fiber_frame_nonlinear  SOURCE tests/test_rc_fiber_frame_nonlinear.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_continuum_test
    NAME continuum_tensors  SOURCE tests/test_continuum_tensors.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_kinematic_test
    NAME kinematic_policy  SOURCE tests/test_kinematic_policy.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_hyperelastic_test
    NAME hyperelastic  SOURCE tests/test_hyperelastic.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_continuum_interface_test
    NAME continuum_constitutive_interface  SOURCE tests/test_continuum_constitutive_interface.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_continuum_local_problem_test
    NAME continuum_local_problem  SOURCE tests/test_continuum_local_problem.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_finite_strain_damage_test
    NAME finite_strain_damage  SOURCE tests/test_finite_strain_damage_relation.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_tl_integration_test
    NAME tl_integration  SOURCE tests/test_tl_integration.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_newton_test
    NAME newton_element  SOURCE tests/test_newton_element.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_ul_test
    NAME updated_lagrangian  SOURCE tests/test_updated_lagrangian.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_subentity_test
    NAME subentity_topology  SOURCE tests/test_subentity_topology.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_uniaxial_fiber_test
    NAME uniaxial_fiber  SOURCE tests/test_uniaxial_fiber.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_commit_chain_test
    NAME constitutive_commit_chain  SOURCE tests/test_constitutive_commit_chain.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_heterogeneity_test
    NAME element_heterogeneity  SOURCE tests/test_element_heterogeneity.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_incremental_control_test
    NAME incremental_control  SOURCE tests/test_incremental_control.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_steppable_dynamic_test
    NAME steppable_dynamic  SOURCE tests/test_steppable_dynamic.cpp
    LIBS FULL  LABEL integration  DOCTEST)

fall_n_add_test(TARGET fall_n_steppable_solver_test
    NAME steppable_solver  SOURCE tests/test_steppable_solver.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_computational_variational_slice_catalog_test
    NAME computational_variational_slice_catalog
    SOURCE tests/test_computational_variational_slice_catalog.cpp
    LIBS FULL  LABEL unit)

fall_n_add_test(TARGET fall_n_computational_claim_trace_catalog_test
    NAME computational_claim_trace_catalog
    SOURCE tests/test_computational_claim_trace_catalog.cpp
    LIBS FULL  LABEL unit)

fall_n_add_test(TARGET fall_n_computational_validation_readiness_catalog_test
    NAME computational_validation_readiness_catalog
    SOURCE tests/test_computational_validation_readiness_catalog.cpp
    LIBS FULL  LABEL unit)

fall_n_add_test(TARGET fall_n_validation_campaign_catalog_test
    NAME validation_campaign_catalog
    SOURCE tests/test_validation_campaign_catalog.cpp
    LIBS NONE  LABEL unit)

fall_n_add_test(TARGET fall_n_reduced_rc_column_structural_matrix_test
    NAME reduced_rc_column_structural_matrix
    SOURCE tests/test_reduced_rc_column_structural_matrix.cpp
    LIBS FULL  LABEL integration)
set_target_properties(fall_n_reduced_rc_column_structural_matrix_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)
target_link_libraries(fall_n_reduced_rc_column_structural_matrix_test PRIVATE fall_n_validation)

fall_n_add_test(TARGET fall_n_reduced_rc_column_section_baseline_test
    NAME reduced_rc_column_section_baseline
    SOURCE tests/test_reduced_rc_column_section_baseline.cpp
    LIBS FULL  LABEL integration)
set_target_properties(fall_n_reduced_rc_column_section_baseline_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)
target_link_libraries(fall_n_reduced_rc_column_section_baseline_test PRIVATE fall_n_validation)

fall_n_add_test(TARGET fall_n_reduced_rc_column_material_baseline_test
    NAME reduced_rc_column_material_baseline
    SOURCE tests/test_reduced_rc_column_material_baseline.cpp
    LIBS FULL  LABEL integration)
set_target_properties(fall_n_reduced_rc_column_material_baseline_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)
target_link_libraries(fall_n_reduced_rc_column_material_baseline_test PRIVATE fall_n_validation)

fall_n_add_test(TARGET fall_n_reduced_rc_column_continuum_baseline_test
    NAME reduced_rc_column_continuum_baseline
    SOURCE tests/test_reduced_rc_column_continuum_baseline.cpp
    LIBS FULL  LABEL integration)
set_target_properties(fall_n_reduced_rc_column_continuum_baseline_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)
target_link_libraries(fall_n_reduced_rc_column_continuum_baseline_test PRIVATE fall_n_validation)

fall_n_add_test(TARGET fall_n_reduced_rc_column_moment_curvature_closure_test
    NAME reduced_rc_column_moment_curvature_closure
    SOURCE tests/test_reduced_rc_column_moment_curvature_closure.cpp
    LIBS FULL  LABEL integration)
set_target_properties(fall_n_reduced_rc_column_moment_curvature_closure_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)
target_link_libraries(fall_n_reduced_rc_column_moment_curvature_closure_test PRIVATE fall_n_validation)

fall_n_add_test(TARGET fall_n_reduced_rc_column_moment_curvature_closure_matrix_test
    NAME reduced_rc_column_moment_curvature_closure_matrix
    SOURCE tests/test_reduced_rc_column_moment_curvature_closure_matrix.cpp
    LIBS FULL  LABEL integration)
set_target_properties(fall_n_reduced_rc_column_moment_curvature_closure_matrix_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)
target_link_libraries(fall_n_reduced_rc_column_moment_curvature_closure_matrix_test PRIVATE fall_n_validation)

fall_n_add_test(TARGET fall_n_reduced_rc_column_node_refinement_study_test
    NAME reduced_rc_column_node_refinement_study
    SOURCE tests/test_reduced_rc_column_node_refinement_study.cpp
    LIBS FULL  LABEL integration)
set_target_properties(fall_n_reduced_rc_column_node_refinement_study_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)
target_link_libraries(fall_n_reduced_rc_column_node_refinement_study_test PRIVATE fall_n_validation)

fall_n_add_test(TARGET fall_n_reduced_rc_column_cyclic_node_refinement_study_test
    NAME reduced_rc_column_cyclic_node_refinement_study
    SOURCE tests/test_reduced_rc_column_cyclic_node_refinement_study.cpp
    LIBS FULL  LABEL integration)
set_target_properties(fall_n_reduced_rc_column_cyclic_node_refinement_study_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)
target_link_libraries(fall_n_reduced_rc_column_cyclic_node_refinement_study_test PRIVATE fall_n_validation)

fall_n_add_test(TARGET fall_n_reduced_rc_column_cyclic_continuation_sensitivity_study_test
    NAME reduced_rc_column_cyclic_continuation_sensitivity_study
    SOURCE tests/test_reduced_rc_column_cyclic_continuation_sensitivity_study.cpp
    LIBS FULL  LABEL integration)
set_target_properties(fall_n_reduced_rc_column_cyclic_continuation_sensitivity_study_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)
target_link_libraries(fall_n_reduced_rc_column_cyclic_continuation_sensitivity_study_test PRIVATE fall_n_validation)

fall_n_add_test(TARGET fall_n_reduced_rc_column_quadrature_sensitivity_study_test
    NAME reduced_rc_column_quadrature_sensitivity_study
    SOURCE tests/test_reduced_rc_column_quadrature_sensitivity_study.cpp
    LIBS FULL  LABEL integration)
set_target_properties(fall_n_reduced_rc_column_quadrature_sensitivity_study_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)
target_link_libraries(fall_n_reduced_rc_column_quadrature_sensitivity_study_test PRIVATE fall_n_validation)

fall_n_add_test(TARGET fall_n_reduced_rc_column_cyclic_quadrature_sensitivity_study_test
    NAME reduced_rc_column_cyclic_quadrature_sensitivity_study
    SOURCE tests/test_reduced_rc_column_cyclic_quadrature_sensitivity_study.cpp
    LIBS FULL  LABEL integration)
set_target_properties(fall_n_reduced_rc_column_cyclic_quadrature_sensitivity_study_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)
target_link_libraries(fall_n_reduced_rc_column_cyclic_quadrature_sensitivity_study_test PRIVATE fall_n_validation)

fall_n_add_test(TARGET fall_n_reduced_rc_column_validation_claim_catalog_test
    NAME reduced_rc_column_validation_claim_catalog
    SOURCE tests/test_reduced_rc_column_validation_claim_catalog.cpp
    LIBS FULL  LABEL unit)
set_target_properties(fall_n_reduced_rc_column_validation_claim_catalog_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)

fall_n_add_test(TARGET fall_n_reduced_rc_column_benchmark_trace_catalog_test
    NAME reduced_rc_column_benchmark_trace_catalog
    SOURCE tests/test_reduced_rc_column_benchmark_trace_catalog.cpp
    LIBS EIGEN  LABEL unit)

fall_n_add_test(TARGET fall_n_reduced_rc_column_evidence_closure_catalog_test
    NAME reduced_rc_column_evidence_closure_catalog
    SOURCE tests/test_reduced_rc_column_evidence_closure_catalog.cpp
    LIBS EIGEN  LABEL unit)

fall_n_add_test(TARGET fall_n_reduced_rc_local_model_promotion_catalog_test
    NAME reduced_rc_local_model_promotion_catalog
    SOURCE tests/test_reduced_rc_local_model_promotion_catalog.cpp
    LIBS EIGEN  LABEL unit)

fall_n_add_test(TARGET fall_n_reduced_rc_local_mesh_scale_audit_test
    NAME reduced_rc_local_mesh_scale_audit
    SOURCE tests/test_reduced_rc_local_mesh_scale_audit.cpp
    LIBS EIGEN  LABEL unit)

fall_n_add_test(TARGET fall_n_reduced_rc_petsc_matrix_storage_audit_test
    NAME reduced_rc_petsc_matrix_storage_audit
    SOURCE tests/test_reduced_rc_petsc_matrix_storage_audit.cpp
    LIBS EIGEN  LABEL unit)

fall_n_add_test(TARGET fall_n_reduced_rc_multiscale_validation_start_catalog_test
    NAME reduced_rc_multiscale_validation_start_catalog
    SOURCE tests/test_reduced_rc_multiscale_validation_start_catalog.cpp
    LIBS EIGEN  LABEL unit)

fall_n_add_test(TARGET fall_n_reduced_rc_multiscale_replay_plan_test
    NAME reduced_rc_multiscale_replay_plan
    SOURCE tests/test_reduced_rc_multiscale_replay_plan.cpp
    LIBS EIGEN  LABEL unit)

fall_n_add_test(TARGET fall_n_reduced_rc_multiscale_runtime_policy_test
    NAME reduced_rc_multiscale_runtime_policy
    SOURCE tests/test_reduced_rc_multiscale_runtime_policy.cpp
    LIBS EIGEN  LABEL unit)

fall_n_add_test(TARGET fall_n_reduced_rc_local_site_batch_plan_test
    NAME reduced_rc_local_site_batch_plan
    SOURCE tests/test_reduced_rc_local_site_batch_plan.cpp
    LIBS EIGEN  LABEL unit)

fall_n_add_test(TARGET fall_n_reduced_rc_local_site_replay_runner_test
    NAME reduced_rc_local_site_replay_runner
    SOURCE tests/test_reduced_rc_local_site_replay_runner.cpp
    LIBS EIGEN  LABEL unit)

fall_n_add_test(TARGET fall_n_reduced_rc_managed_local_model_replay_test
    NAME reduced_rc_managed_local_model_replay
    SOURCE tests/test_reduced_rc_managed_local_model_replay.cpp
    LIBS EIGEN  LABEL unit)

fall_n_add_test(TARGET fall_n_reduced_rc_managed_xfem_local_model_adapter_test
    NAME reduced_rc_managed_xfem_local_model_adapter
    SOURCE tests/test_reduced_rc_managed_xfem_local_model_adapter.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_reduced_rc_macro_inferred_xfem_site_policy_test
    NAME reduced_rc_macro_inferred_xfem_site_policy
    SOURCE tests/test_reduced_rc_macro_inferred_xfem_site_policy.cpp
    LIBS EIGEN  LABEL unit)

fall_n_add_test(TARGET fall_n_managed_xfem_subscale_evolver_test
    NAME managed_xfem_subscale_evolver
    SOURCE tests/test_managed_xfem_subscale_evolver.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_multiscale_material_history_transfer_test
    NAME multiscale_material_history_transfer
    SOURCE tests/test_multiscale_material_history_transfer.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_reduced_rc_multiscale_readiness_gate_test
    NAME reduced_rc_multiscale_readiness_gate
    SOURCE tests/test_reduced_rc_multiscale_readiness_gate.cpp
    LIBS EIGEN  LABEL unit)

fall_n_add_test(TARGET fall_n_nonlinear_solve_policy_test
    NAME nonlinear_solve_policy
    SOURCE tests/test_nonlinear_solve_policy.cpp
    LIBS CORE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_reduced_rc_benchmark_surface_test
    NAME reduced_rc_benchmark_surface
    SOURCE tests/test_reduced_rc_benchmark_surface.cpp
    LIBS FULL  LABEL unit)
set_target_properties(fall_n_reduced_rc_benchmark_surface_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)

fall_n_add_test(TARGET fall_n_mixed_control_arc_length_test
    NAME mixed_control_arc_length
    SOURCE tests/test_mixed_control_arc_length.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_bordered_mixed_control_newton_test
    NAME bordered_mixed_control_newton
    SOURCE tests/test_bordered_mixed_control_newton.cpp
    LIBS EIGEN LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_petsc_bordered_mixed_control_newton_test
    NAME petsc_bordered_mixed_control_newton
    SOURCE tests/test_petsc_bordered_mixed_control_newton.cpp
    LIBS CORE LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_petsc_nonlinear_analysis_bordered_adapter_test
    NAME petsc_nonlinear_analysis_bordered_adapter
    SOURCE tests/test_petsc_nonlinear_analysis_bordered_adapter.cpp
    LIBS FULL LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_reduced_rc_column_truss_baseline_test
    NAME reduced_rc_column_truss_baseline
    SOURCE tests/test_reduced_rc_column_truss_baseline.cpp
    LIBS FULL  LABEL integration)
set_target_properties(fall_n_reduced_rc_column_truss_baseline_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)
target_link_libraries(fall_n_reduced_rc_column_truss_baseline_test PRIVATE fall_n_validation)

fall_n_add_test(TARGET fall_n_rc_section_layout_test
    NAME rc_section_layout
    SOURCE tests/test_rc_section_layout.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_xfem_enrichment_test
    NAME xfem_enrichment
    SOURCE tests/test_xfem_enrichment.cpp
    LIBS FULL LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_shifted_heaviside_kinematic_policy_test
    NAME shifted_heaviside_kinematic_policy
    SOURCE tests/test_shifted_heaviside_kinematic_policy.cpp
    LIBS EIGEN LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_analysis_director_test
    NAME analysis_director  SOURCE tests/test_analysis_director.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_phase4_hysteretic_test
    NAME phase4_hysteretic_cycles  SOURCE tests/test_phase4_hysteretic_cycles.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_sub_model_solver_test
    NAME sub_model_solver  SOURCE tests/test_sub_model_solver.cpp
    LIBS FULL  LABEL unit  DOCTEST)

# ── integration tests (3–30 s) ──────────────────────────────────────────────

fall_n_add_test(TARGET fall_n_snes_test
    NAME snes_hyperelastic  SOURCE tests/test_snes_hyperelastic.cpp
    LIBS FULL  LABEL integration  DOCTEST)

fall_n_add_test(TARGET fall_n_benchmark_test
    NAME benchmark  SOURCE tests/test_benchmark.cpp
    LIBS FULL  LABEL integration  DOCTEST)

fall_n_add_test(TARGET fall_n_phase6_mpi_test
    NAME phase6_mpi_scalability  SOURCE tests/test_phase6_mpi_scalability.cpp
    LIBS FULL  LABEL integration  DOCTEST)

# ── slow tests (>30 s) ──────────────────────────────────────────────────────

fall_n_add_test(TARGET fall_n_serendipity_test
    NAME serendipity_family  SOURCE tests/test_serendipity.cpp
    LIBS FULL  LABEL slow  DOCTEST)

fall_n_add_test(TARGET fall_n_dynamic_test
    NAME dynamic_analysis  SOURCE tests/test_dynamic_analysis.cpp
    LIBS FULL  LABEL slow  DOCTEST)

fall_n_add_test(TARGET fall_n_nl_validation_test
    NAME nonlinear_validation  SOURCE tests/test_nonlinear_validation.cpp
    LIBS FULL  LABEL slow  DOCTEST)

fall_n_add_test(TARGET fall_n_phase5_dynamic_test
    NAME phase5_dynamic_verification  SOURCE tests/test_phase5_dynamic_verification.cpp
    LIBS FULL  LABEL slow  DOCTEST)

fall_n_add_test(TARGET fall_n_vertical_slice_test
    NAME vertical_slice_gate  SOURCE tests/test_vertical_slice_gate.cpp
    LIBS FULL  LABEL slow  DOCTEST)

fall_n_add_test(TARGET fall_n_bc_test
    NAME boundary_conditions  SOURCE tests/test_boundary_conditions.cpp
    LIBS FULL  LABEL slow  DOCTEST)

# ── Plan v2 §Fase 1 / §Fase 2 — additive harnesses ─────────────────────────
# These verify the additive primitives delivered by the multiscale-v2 hot-path
# refactor and the LocalModelKind / serialization scaffolding. Both are
# header-only so they live in the `unit` lane.

fall_n_add_test(TARGET fall_n_state_variant_primitive_test
    NAME state_variant_primitive
    SOURCE tests/test_state_variant_primitive.cpp
    LIBS NONE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_bench_assembly
    NAME bench_assembly_smoke
    SOURCE tests/benchmarks/bench_assembly.cpp
    LIBS NONE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_phase3_xfem_closure_audit_test
    NAME phase3_xfem_closure_audit
    SOURCE tests/test_phase3_xfem_closure_audit.cpp
    LIBS FULL  LABEL unit)

fall_n_add_test(TARGET fall_n_multiscale_types_upscaling_result_test
    NAME multiscale_types_upscaling_result
    SOURCE tests/test_multiscale_types_upscaling_result.cpp
    LIBS EIGEN  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_enrichment_activation_policy_test
    NAME enrichment_activation_policy
    SOURCE tests/test_enrichment_activation_policy.cpp
    LIBS NONE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_crack_shear_transfer_stirrup_test
    NAME crack_shear_transfer_stirrup
    SOURCE tests/test_crack_shear_transfer_stirrup.cpp
    LIBS NONE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_crack_shear_transfer_strut_shield_test
    NAME crack_shear_transfer_strut_shield
    SOURCE tests/test_crack_shear_transfer_strut_shield.cpp
    LIBS NONE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_cyclic_crack_band_damage_driver_test
    NAME cyclic_crack_band_damage_driver
    SOURCE tests/test_cyclic_crack_band_damage_driver.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_phase3_xfem_vtk_field_coverage_test
    NAME phase3_xfem_vtk_field_coverage
    SOURCE tests/test_phase3_xfem_vtk_field_coverage.cpp
    LIBS FULL  LABEL unit)

fall_n_add_test(TARGET fall_n_phase4_multiscale_stage_manifest_emitter_test
    NAME phase4_multiscale_stage_manifest_emitter
    SOURCE tests/test_phase4_multiscale_stage_manifest_emitter.cpp
    LIBS FULL  LABEL unit)

fall_n_add_test(TARGET fall_n_phase4bis_schur_vs_bordered_diagnostic_test
    NAME phase4bis_schur_vs_bordered_diagnostic
    SOURCE tests/test_phase4bis_schur_vs_bordered_diagnostic.cpp
    LIBS EIGEN  LABEL unit  DOCTEST)

# Plan v2 §Fase 4A — multiscale one-way replay PLAN smoke (header-only).
fall_n_add_test(TARGET fall_n_multiscale_one_way_replay_plan_smoke_test
    NAME multiscale_one_way_replay_plan_smoke
    SOURCE tests/test_multiscale_one_way_replay_plan_smoke.cpp
    LIBS EIGEN  LABEL unit)

# Plan v2 §Fase 4 chain smoke — exercises 4A→4B→4C→4D in-memory.
fall_n_add_test(TARGET fall_n_multiscale_fase4_chain_smoke_test
    NAME multiscale_fase4_chain_smoke
    SOURCE tests/test_multiscale_fase4_chain_smoke.cpp
    LIBS EIGEN  LABEL unit)

# Plan v2 §Fase 5.3 stepping stone — multi-site replay smoke.
fall_n_add_test(TARGET fall_n_multiscale_multi_site_replay_smoke_test
    NAME multiscale_multi_site_replay_smoke
    SOURCE tests/test_multiscale_multi_site_replay_smoke.cpp
    LIBS EIGEN  LABEL unit)

# Plan v2 §Fase 5.3 multi-site chain smoke — 4A→4D with 3 cantilever sites.
fall_n_add_test(TARGET fall_n_multiscale_fase5_multi_site_chain_smoke_test
    NAME multiscale_fase5_multi_site_chain_smoke
    SOURCE tests/test_multiscale_fase5_multi_site_chain_smoke.cpp
    LIBS EIGEN  LABEL unit)

# Plan v2 §Fase 5.4 cyclic two-way large-amplitude smoke (144-sample protocol).
fall_n_add_test(TARGET fall_n_multiscale_fase5_cyclic_two_way_smoke_test
    NAME multiscale_fase5_cyclic_two_way_smoke
    SOURCE tests/test_multiscale_fase5_cyclic_two_way_smoke.cpp
    LIBS EIGEN  LABEL unit)

# Plan v2 §Fase 6 — 16-storey L-shape staging policy smoke.
fall_n_add_test(TARGET fall_n_lshaped_multiscale_16storey_staging_policy_smoke_test
    NAME lshaped_multiscale_16storey_staging_policy_smoke
    SOURCE tests/test_lshaped_multiscale_16storey_staging_policy_smoke.cpp
    LIBS EIGEN  LABEL unit)

# Plan v2 §Stage A — FirstInelasticFiberCriterion unit test.
fall_n_add_test(TARGET fall_n_first_inelastic_fiber_criterion_test
    NAME first_inelastic_fiber_criterion
    SOURCE tests/test_first_inelastic_fiber_criterion.cpp
    LIBS EIGEN  LABEL unit)

# Plan v2 §Stage A — FE² ONE-WAY cyclic 200 mm column smoke.
fall_n_add_test(TARGET fall_n_fe2_column_cyclic_one_way_smoke_test
    NAME fe2_column_cyclic_one_way_smoke
    SOURCE tests/test_fe2_column_cyclic_one_way_smoke.cpp
    LIBS EIGEN  LABEL unit)

# Plan v2 §Stage B — FE² TWO-WAY cyclic 200 mm column smoke.
fall_n_add_test(TARGET fall_n_fe2_column_cyclic_two_way_smoke_test
    NAME fe2_column_cyclic_two_way_smoke
    SOURCE tests/test_fe2_column_cyclic_two_way_smoke.cpp
    LIBS EIGEN  LABEL unit)

# Stage C -- 16-storey seismic FE2 campaign contract and synchronized VTK index.
fall_n_add_test(TARGET fall_n_seismic_fe2_validation_campaign_test
    NAME seismic_fe2_validation_campaign
    SOURCE tests/test_seismic_fe2_validation_campaign.cpp
    LIBS EIGEN  LABEL unit)

# ── Timeout guards for slow tests ───────────────────────────────────────────
set_tests_properties(
    serendipity_family  dynamic_analysis  nonlinear_validation
    phase5_dynamic_verification  vertical_slice_gate  boundary_conditions
    case5_frontier_probe
    PROPERTIES TIMEOUT 600)

# ── Long-running validation_reboot studies (Phase 3 sweeps) ──────────────────
# These are intentionally exhaustive (36-case structural matrix × cyclic +
# monotonic protocols × quadrature/node sweeps). They legitimately need >180 s
# headroom and are skipped from the default `unit` lane.
set_tests_properties(
    reduced_rc_column_moment_curvature_closure_matrix
    reduced_rc_column_node_refinement_study
    reduced_rc_column_cyclic_node_refinement_study
    reduced_rc_column_cyclic_continuation_sensitivity_study
    reduced_rc_column_quadrature_sensitivity_study
    reduced_rc_column_cyclic_quadrature_sensitivity_study
    PROPERTIES TIMEOUT 1800)

# ── Plan-v2 phase / workstream labels (additive, do not displace `unit`/`integration`/`slow`) ──
# These reflect the canonical workstream table in
# `src/validation/ValidationCampaignCatalog.hh` and the matrix axis frozen in
# `src/validation/ReducedRCColumnStructuralMatrixCatalog.hh`. They allow:
#   ctest -L validation_reboot          → full reboot suite
#   ctest -L phase3_structural_matrix   → 36-case 𝔅_phase3 sweep + matrix
#   ctest -L phaseN                     → tests gating workstream phase N

# validation_reboot : the whole reboot harness (catalogs + baselines + closures + studies)
set(_FN_VALIDATION_REBOOT_TESTS
    validation_campaign_catalog
    reduced_rc_column_structural_matrix
    reduced_rc_column_section_baseline
    reduced_rc_column_material_baseline
    reduced_rc_column_continuum_baseline
    reduced_rc_column_moment_curvature_closure
    reduced_rc_column_moment_curvature_closure_matrix
    reduced_rc_column_node_refinement_study
    reduced_rc_column_cyclic_node_refinement_study
    reduced_rc_column_cyclic_continuation_sensitivity_study
    reduced_rc_column_quadrature_sensitivity_study
    reduced_rc_column_cyclic_quadrature_sensitivity_study
    reduced_rc_column_validation_claim_catalog
    reduced_rc_column_benchmark_trace_catalog
    reduced_rc_column_evidence_closure_catalog
    reduced_rc_local_model_promotion_catalog
    reduced_rc_local_mesh_scale_audit
    reduced_rc_petsc_matrix_storage_audit
    reduced_rc_multiscale_validation_start_catalog
    reduced_rc_multiscale_replay_plan
    reduced_rc_multiscale_runtime_policy
    reduced_rc_local_site_batch_plan
    reduced_rc_local_site_replay_runner
    reduced_rc_multiscale_readiness_gate
    reduced_rc_benchmark_surface
    reduced_rc_column_truss_baseline)
foreach(_t IN LISTS _FN_VALIDATION_REBOOT_TESTS)
    set_property(TEST ${_t} APPEND PROPERTY LABELS validation_reboot)
endforeach()

# phase3_structural_matrix : 36-case 𝔅_phase3 + sweep studies
set(_FN_PHASE3_MATRIX_TESTS
    reduced_rc_column_structural_matrix
    reduced_rc_column_moment_curvature_closure_matrix
    reduced_rc_column_node_refinement_study
    reduced_rc_column_cyclic_node_refinement_study
    reduced_rc_column_cyclic_continuation_sensitivity_study
    reduced_rc_column_quadrature_sensitivity_study
    reduced_rc_column_cyclic_quadrature_sensitivity_study)
foreach(_t IN LISTS _FN_PHASE3_MATRIX_TESTS)
    set_property(TEST ${_t} APPEND PROPERTY LABELS phase3_structural_matrix)
endforeach()

# Per-phase labels (canonical workstream gating, plan v2 §Fase 0)
# Phase semantics follow `ValidationRebootPhaseKind` in
# `src/validation/ValidationCampaignCatalog.hh`:
#   phase0 = governance_and_legacy_quarantine
#   phase1 = formulation_and_solver_audit
#   phase2 = material_and_section_baseline
#   phase3 = reduced_order_rc_column (matrix + sweeps)
#   phase4 = continuum_rc_column
#   phase5 = cross_model_equivalence
#   phase6 = full_structure_escalation
set_property(TEST validation_campaign_catalog           APPEND PROPERTY LABELS phase0)
set_property(TEST reduced_rc_column_material_baseline   APPEND PROPERTY LABELS phase2)
set_property(TEST reduced_rc_column_section_baseline    APPEND PROPERTY LABELS phase2)
foreach(_t IN LISTS _FN_PHASE3_MATRIX_TESTS)
    set_property(TEST ${_t} APPEND PROPERTY LABELS phase3)
endforeach()
set_property(TEST reduced_rc_column_continuum_baseline  APPEND PROPERTY LABELS phase4)
set_property(TEST reduced_rc_column_truss_baseline      APPEND PROPERTY LABELS phase4)
set_property(TEST phase4_hysteretic_cycles              APPEND PROPERTY LABELS phase4)
set_property(TEST reduced_rc_column_moment_curvature_closure APPEND PROPERTY LABELS phase5)
set_property(TEST phase5_dynamic_verification           APPEND PROPERTY LABELS phase5)
set_property(TEST phase6_mpi_scalability                APPEND PROPERTY LABELS phase6)


set(CPACK_PROJECT_NAME ${PROJECT_NAME})
set(CPACK_PROJECT_VERSION ${PROJECT_VERSION})
include(CPack)

# -- Sonda de material aislado (1 punto de Gauss) para diagnostico de la rama
#    de fisuracion de KoBatheConcrete3D.  La herramienta existia en tools/ pero
#    nunca se habia declarado como target.
add_executable(kobathe_single_gp_probe tools/kobathe_single_gp_probe.cpp)
target_include_directories(kobathe_single_gp_probe PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(kobathe_single_gp_probe PUBLIC
    MPI::MPI_CXX
    PkgConfig::PETSC
    Eigen3::Eigen)
if(OpenMP_CXX_FOUND)
  target_link_libraries(kobathe_single_gp_probe PUBLIC OpenMP::OpenMP_CXX)
endif()

# Hot-path benchmark: where the time of a local sub-model assembly goes.
# Isolates shape-function derivatives, the geometric block (Jacobian, detJ, B)
# and the algebraic kernel B^T C B on one Hex27 cell, to size the gain of
# caching the geometry that is constant on a fixed small-strain mesh.
add_executable(fall_n_bench_hotpath bench_hotpath.cpp)
target_include_directories(fall_n_bench_hotpath PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_bench_hotpath PRIVATE
    MPI::MPI_CXX PkgConfig::PETSC Eigen3::Eigen ${VTK_LIBRARIES})
vtk_module_autoinit(
    TARGETS fall_n_bench_hotpath
    MODULES ${VTK_LIBRARIES})
if(OpenMP_CXX_FOUND)
    target_link_libraries(fall_n_bench_hotpath PRIVATE OpenMP::OpenMP_CXX)
endif()

# Allocation benchmark: heap traffic of the element assembly path.
add_executable(fall_n_bench_alloc bench_alloc.cpp)
target_include_directories(fall_n_bench_alloc PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_bench_alloc PRIVATE
    MPI::MPI_CXX PkgConfig::PETSC Eigen3::Eigen ${VTK_LIBRARIES})
vtk_module_autoinit(
    TARGETS fall_n_bench_alloc
    MODULES ${VTK_LIBRARIES})
if(OpenMP_CXX_FOUND)
    target_link_libraries(fall_n_bench_alloc PRIVATE OpenMP::OpenMP_CXX)
endif()
target_link_options(fall_n_bench_alloc PRIVATE
    -Wl,--wrap=malloc -Wl,--wrap=free -Wl,--wrap=calloc -Wl,--wrap=realloc)

# Kernel benchmark: variants of the element tangent product B^T C B.
add_executable(fall_n_bench_kernel bench_kernel.cpp)
target_include_directories(fall_n_bench_kernel PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(fall_n_bench_kernel PRIVATE Eigen3::Eigen)
