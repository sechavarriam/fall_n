# Programs of the validation campaigns, the validation library they share with some tests,
# and a single-point material probe. Their sources stay at the project root, in
# src/validation/ and in tools/; they leave the library together with this file.
# Each target keeps the declarations it had, grouped here by target.

add_executable(fall_n ${PROJECT_SOURCE_DIR}/main.cpp)
# add_definitions(-DOMPI_SKIP_MPICXX) # add this line only when you are using openmpi which has a different c++ bindings
target_link_libraries(fall_n PUBLIC MPI::MPI_CXX)
target_link_libraries(fall_n PUBLIC PkgConfig::PETSC)
target_link_libraries(fall_n PUBLIC Eigen3::Eigen)

target_link_libraries(fall_n PUBLIC ${VTK_LIBRARIES})

vtk_module_autoinit(
  TARGETS fall_n
  MODULES ${VTK_LIBRARIES}
)
if(OpenMP_CXX_FOUND)
  target_link_libraries(fall_n PUBLIC OpenMP::OpenMP_CXX)
endif()
fall_n_enable_common_pch(fall_n)

add_executable(fall_n_seismic ${PROJECT_SOURCE_DIR}/main_seismic.cpp)
if(OpenMP_CXX_FOUND)
  target_link_libraries(fall_n_seismic PUBLIC OpenMP::OpenMP_CXX)
endif()

# ── Seismic executable links (same as fall_n) ────────────────────────────────
target_link_libraries(fall_n_seismic PUBLIC MPI::MPI_CXX PkgConfig::PETSC Eigen3::Eigen ${VTK_LIBRARIES})
vtk_module_autoinit(TARGETS fall_n_seismic MODULES ${VTK_LIBRARIES})
target_include_directories(fall_n_seismic PRIVATE ${CMAKE_SOURCE_DIR})
fall_n_enable_common_pch(fall_n_seismic)

add_executable(fall_n_multiscale ${PROJECT_SOURCE_DIR}/main_multiscale.cpp)

# ── Multiscale example (same library tier as fall_n_seismic) ─────────────────
fall_n_use_multiscale_api(fall_n_multiscale)

add_executable(fall_n_multiscale_seismic ${PROJECT_SOURCE_DIR}/main_multiscale_seismic.cpp)

# ── Seismic multiscale example (fiber sections + Japan 2011) ─────────────────
fall_n_use_multiscale_api(fall_n_multiscale_seismic)

# ── L-shaped building multiscale seismic (3-component, Hex20, nonlinear) ─────
add_executable(fall_n_lshaped_multiscale ${PROJECT_SOURCE_DIR}/main_lshaped_multiscale.cpp)
fall_n_use_multiscale_api(fall_n_lshaped_multiscale)

# ── L-shaped 16-story building, height-irregular, multiscale FE² ──────────────
add_executable(fall_n_lshaped_multiscale_16 ${PROJECT_SOURCE_DIR}/main_lshaped_multiscale_16storey.cpp)
fall_n_use_multiscale_api(fall_n_lshaped_multiscale_16)

add_executable(fall_n_managed_xfem_site_replay ${PROJECT_SOURCE_DIR}/main_managed_xfem_site_replay.cpp)
fall_n_use_multiscale_api(fall_n_managed_xfem_site_replay)

# ── L-shaped RC building, bidirectional seismic, reinforced multiscale ────────
add_executable(fall_n_lshaped_rc ${PROJECT_SOURCE_DIR}/main_lshaped_rc.cpp)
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
add_executable(fall_n_rc_beam_validation ${PROJECT_SOURCE_DIR}/main_rc_beam_validation.cpp)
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
add_executable(fall_n_table_multiscale ${PROJECT_SOURCE_DIR}/main_table_multiscale.cpp)
fall_n_use_multiscale_api(fall_n_table_multiscale)

# ── Single RC cantilever column, quasi-static cyclic FE² (hinge RVE) ─────────
add_executable(fall_n_rc_column_multiscale ${PROJECT_SOURCE_DIR}/main_rc_column_multiscale.cpp)
fall_n_use_multiscale_api(fall_n_rc_column_multiscale)

# ── CA sobre los rasgos de acople FE² (std-only; lanza el driver por proceso) ─
add_executable(fall_n_ca_fe2_tuner ${PROJECT_SOURCE_DIR}/main_ca_fe2_tuner.cpp)
target_include_directories(fall_n_ca_fe2_tuner PRIVATE ${CMAKE_SOURCE_DIR})

# ── Validation sources, compiled once and linked by the programs and tests
#    that use them ─────────────────────────────────────────────────────────
add_library(fall_n_validation STATIC
    ${PROJECT_SOURCE_DIR}/src/validation/ComprehensiveCyclicValidation.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/ReducedRCColumnContinuumBaseline.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/ReducedRCColumnCyclicContinuationSensitivityStudy.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/ReducedRCColumnCyclicNodeRefinementStudy.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/ReducedRCColumnCyclicQuadratureSensitivityStudy.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/ReducedRCColumnMaterialBaseline.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/ReducedRCColumnMomentCurvatureClosure.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/ReducedRCColumnMomentCurvatureClosureMatrix.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/ReducedRCColumnNodeRefinementStudy.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/ReducedRCColumnQuadratureSensitivityStudy.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/ReducedRCColumnSectionBaseline.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/ReducedRCColumnStructuralBaseline.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/ReducedRCColumnTrussBaseline.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationFE2.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationFE2Recorders.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationFE2Restart.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationFE2Setup.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationFE2StepPostprocess.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationRuntimeIO.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationStructural.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationSubmodelFactories.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationSupport.cpp)
fall_n_use_multiscale_api(fall_n_validation)
set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationStructural.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationFE2Recorders.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationFE2.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationFE2Setup.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationFE2Restart.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/TableCyclicValidationFE2StepPostprocess.cpp
    ${PROJECT_SOURCE_DIR}/src/validation/ComprehensiveCyclicValidation.cpp
    PROPERTIES
    SKIP_PRECOMPILE_HEADERS ON)

# ── Cyclic validation of FE² pipeline (progressive 5-case suite) ─────────────
add_executable(fall_n_table_cyclic_validation
    ${PROJECT_SOURCE_DIR}/main_table_cyclic_validation.cpp)
target_link_libraries(fall_n_table_cyclic_validation PRIVATE fall_n_validation)
fall_n_use_multiscale_api(fall_n_table_cyclic_validation)
# Use a validation-specific PCH instead of the global umbrella so edits to the
# thin CLI or one implementation TU do not keep invalidating an oversized
# project-wide precompiled header.
fall_n_enable_cyclic_validation_pch(fall_n_table_cyclic_validation)
set_source_files_properties(${PROJECT_SOURCE_DIR}/main_table_cyclic_validation.cpp PROPERTIES
  SKIP_PRECOMPILE_HEADERS ON)

# -- Reduced RC-column benchmark runner (fall_n vs external bridge)
add_executable(
    fall_n_reduced_rc_column_reference_benchmark
    ${PROJECT_SOURCE_DIR}/main_reduced_rc_column_reference_benchmark.cpp)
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
    ${PROJECT_SOURCE_DIR}/main_reduced_rc_column_continuum_reference_benchmark.cpp)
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
    ${PROJECT_SOURCE_DIR}/main_reduced_rc_column_section_reference_benchmark.cpp)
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
    ${PROJECT_SOURCE_DIR}/main_reduced_rc_material_reference_benchmark.cpp)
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
    ${PROJECT_SOURCE_DIR}/main_reduced_rc_truss_reference_benchmark.cpp)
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
    ${PROJECT_SOURCE_DIR}/main_reduced_rc_xfem_reference_benchmark.cpp)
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
    ${PROJECT_SOURCE_DIR}/main_reduced_rc_beam_three_point_benchmark.cpp)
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
    ${PROJECT_SOURCE_DIR}/main_multiscale_one_way_replay.cpp)
target_include_directories(
    fall_n_multiscale_one_way_replay PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_multiscale_one_way_replay PRIVATE Eigen3::Eigen)

# Plan v2 §Fase 4B — multiscale local-site BATCH plan driver.
add_executable(
    fall_n_multiscale_local_site_batch
    ${PROJECT_SOURCE_DIR}/main_local_site_batch.cpp)
target_include_directories(
    fall_n_multiscale_local_site_batch PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_multiscale_local_site_batch PRIVATE Eigen3::Eigen)

# Plan v2 §Fase 4C — multiscale ELASTIC FE² guarded smoke driver.
add_executable(
    fall_n_multiscale_elastic_fe2_smoke
    ${PROJECT_SOURCE_DIR}/main_elastic_fe2_smoke.cpp)
target_include_directories(
    fall_n_multiscale_elastic_fe2_smoke PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_multiscale_elastic_fe2_smoke PRIVATE Eigen3::Eigen)

# Plan v2 §Fase 4D — multiscale ENRICHED FE² guarded one-step smoke driver.
add_executable(
    fall_n_multiscale_xfem_fe2_guarded_one_step
    ${PROJECT_SOURCE_DIR}/main_xfem_fe2_guarded_one_step.cpp)
target_include_directories(
    fall_n_multiscale_xfem_fe2_guarded_one_step PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_multiscale_xfem_fe2_guarded_one_step PRIVATE Eigen3::Eigen)

# Plan v2 §Stage A — FE² ONE-WAY cyclic 200 mm column smoke driver.
add_executable(
    fall_n_fe2_column_cyclic_one_way
    ${PROJECT_SOURCE_DIR}/main_fe2_column_cyclic_one_way.cpp)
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
    ${PROJECT_SOURCE_DIR}/main_fe2_column_cyclic_two_way.cpp)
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
    ${PROJECT_SOURCE_DIR}/main_lshaped_multiscale_16storey_staging.cpp)
target_include_directories(
    fall_n_lshaped_multiscale_16storey_staging PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_lshaped_multiscale_16storey_staging PRIVATE Eigen3::Eigen)

# -- Sonda de material aislado (1 punto de Gauss) para diagnostico de la rama
#    de fisuracion de KoBatheConcrete3D.  La herramienta existia en tools/ pero
#    nunca se habia declarado como target.
add_executable(kobathe_single_gp_probe ${PROJECT_SOURCE_DIR}/tools/kobathe_single_gp_probe.cpp)
target_include_directories(kobathe_single_gp_probe PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(kobathe_single_gp_probe PUBLIC
    MPI::MPI_CXX
    PkgConfig::PETSC
    Eigen3::Eigen)
if(OpenMP_CXX_FOUND)
  target_link_libraries(kobathe_single_gp_probe PUBLIC OpenMP::OpenMP_CXX)
endif()
