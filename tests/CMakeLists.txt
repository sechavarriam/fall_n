# Tests. cmake/FallNTesting.cmake documents fall_n_add_test and fall_n_test.
include(FallNTesting)

add_custom_target(fall_n_all_tests)
add_custom_target(fall_n_unit_tests)
add_custom_target(fall_n_integration_tests)
add_custom_target(fall_n_slow_tests)

add_library(fall_n_test_main OBJECT support/main.cpp)
target_include_directories(fall_n_test_main PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/support)
add_library(fall_n_test_main_petsc OBJECT support/main.cpp)
target_include_directories(fall_n_test_main_petsc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/support)
target_compile_definitions(fall_n_test_main_petsc PRIVATE FALL_N_TEST_PETSC)
target_link_libraries(fall_n_test_main_petsc PRIVATE MPI::MPI_CXX PkgConfig::PETSC)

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

fall_n_add_test(TARGET fall_n_voigt_vector_test
    NAME voigt_vector  SOURCE tests/test_voigt_vector.cpp
    LIBS EIGEN  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_gauss_field_record_test
    NAME gauss_field_record  SOURCE tests/test_gauss_field_record.cpp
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

fall_n_add_test(TARGET fall_n_structural_vtm_beam_section_displacement_test
    NAME structural_vtm_beam_section_displacement
    SOURCE tests/test_structural_vtm_beam_section_displacement.cpp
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

fall_n_add_test(TARGET fall_n_kent_park_tension_test
    NAME kent_park_tension  SOURCE tests/test_kent_park_tension.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_explicit_instantiation_test
    NAME explicit_instantiation  SOURCE tests/test_explicit_instantiation.cpp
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

fall_n_add_test(TARGET fall_n_crack_report_test
    NAME crack_report  SOURCE tests/test_crack_report.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_ko_bathe_compression_test
    NAME ko_bathe_compression  SOURCE tests/test_ko_bathe_compression.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_ko_bathe_fracture_test
    NAME ko_bathe_fracture  SOURCE tests/test_ko_bathe_fracture.cpp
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

# Downscaling wrapper of the local model (CAMP-F1.7, T1, T3 and T4). No
# precompiled header: the first include of the test is the new header.
fall_n_add_test(TARGET fall_n_conjugate_downscaling_local_model_test
    NAME conjugate_downscaling_local_model
    SOURCE tests/test_conjugate_downscaling_local_model.cpp
    LIBS FULL  LABEL unit)
set_target_properties(fall_n_conjugate_downscaling_local_model_test PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)

# Dual half of test T2: the same wrapper on the real evolver.
fall_n_add_test(TARGET fall_n_conjugate_downscaling_evolver_test
    NAME conjugate_downscaling_evolver
    SOURCE tests/test_conjugate_downscaling_evolver.cpp
    LIBS FULL  LABEL integration)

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

fall_n_add_test(TARGET fall_n_index_test
    NAME index  SOURCE tests/test_index.cpp
    LIBS NONE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_lagrange_interpolation_test
    NAME lagrange_interpolation  SOURCE tests/test_lagrange_interpolation.cpp
    LIBS NONE  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_rc_modulus_test
    NAME rc_modulus  SOURCE tests/test_rc_modulus.cpp
    LIBS NONE  LABEL unit  DOCTEST)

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

fall_n_add_test(TARGET fall_n_measures_history_test
    NAME measures_history  SOURCE tests/test_measures_history.cpp
    LIBS FULL  LABEL unit  DOCTEST)

fall_n_add_test(TARGET fall_n_initial_tangent_test
    NAME initial_tangent  SOURCE tests/test_initial_tangent.cpp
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
