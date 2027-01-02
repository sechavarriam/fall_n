# SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# Tests. cmake/FallNTesting.cmake documents fall_n_add_test, fall_n_test and the compile
# checks fall_n_compile_fail and fall_n_compile_pass.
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

fall_n_test(support self_test SOURCE support/test_support.cpp
    LIBS EIGEN  LABEL unit)

# Levels, by the time a test takes on its own in a Release build:
#   unit         under 3 s
#   integration  3 to 60 s
#   slow         over 60 s
# The levels follow the CTest JUnit timings; a test that moves across a bound changes level.
# Usage: ctest -L unit; ctest -L "unit|integration"; ctest -L "unit|integration|slow".
# A test that reads data the repository does not ship carries the label `data` as well and
# exits with code 77 (skipped) when the data are missing.

fall_n_test(mesh cell
    LIBS FULL  LABEL unit)

fall_n_test(mesh cell_gradients
    LIBS FULL  LABEL unit)

fall_n_test(mesh spectral
    LIBS FULL  LABEL unit)

fall_n_test(mesh simplex
    LIBS FULL  LABEL unit)

fall_n_test(mesh cell_size
    LIBS FULL  LABEL unit)

fall_n_test(petsc guard
    LIBS CORE  LABEL unit)

fall_n_test(petsc session
    LIBS CORE  LABEL unit  LEGACY_MAIN)
fall_n_mpi_test(petsc session RANKS 2)

fall_n_test(petsc vec
    LIBS FULL  LABEL unit)

fall_n_test(petsc field_pair
    LIBS CORE  LABEL unit)

fall_n_test(api version
    LIBS NONE  LABEL unit)

# The parts of a mesh on the ranks of a communicator.
fall_n_test(mesh distribution
    LIBS FULL  LABEL unit)
fall_n_mpi_test(mesh distribution RANKS 2 3)

# A model and its analyses on several ranks.
fall_n_test(solve ranks
    LIBS FULL  LABEL unit)
fall_n_mpi_test(solve ranks RANKS 2 3)

# The rigid motions of a model and the algebraic multigrid that uses them.
fall_n_test(solve multigrid
    LIBS FULL  LABEL unit)
fall_n_mpi_test(solve multigrid RANKS 2 3)

fall_n_test(io schema
    LIBS FULL  LABEL unit  HEAVY)

fall_n_test(elem node_blocks
    LIBS FULL  LABEL unit)

fall_n_test(elem patch
    LIBS FULL  LABEL unit)

fall_n_test(mat tangents
    LIBS FULL  LABEL unit)

fall_n_test(mat menegotto_pinto
    LIBS EIGEN  LABEL unit)

fall_n_test(mat options
    LIBS EIGEN  LABEL unit)

fall_n_test(mat voigt_vector
    LIBS EIGEN  LABEL unit)

fall_n_test(elem point_record
    LIBS EIGEN  LABEL unit)

fall_n_test(fe2 tangent_floor
    LIBS EIGEN  LABEL unit)

fall_n_test(fe2 consistency
    LIBS FULL  LABEL unit  HEAVY)

fall_n_test(petsc element_matrix
    LIBS FULL  LABEL unit)

fall_n_test(gauss exactness
    LIBS EIGEN  LABEL unit)

fall_n_test(rc section
    LIBS EIGEN  LABEL unit)

fall_n_test(kin finite_strain
    LIBS FULL  LABEL unit)

fall_n_test(mat state
    LIBS FULL  LABEL unit)

fall_n_test(solve time_order
    LIBS FULL  LABEL unit)

fall_n_test(solve mms
    LIBS FULL  LABEL integration)

fall_n_test(elem plate
    LIBS FULL  LABEL integration)

fall_n_test(kin beam_corotational
    LIBS EIGEN  LABEL unit)

fall_n_test(elem big_rotation
    LIBS FULL  LABEL unit)

fall_n_test(io vtk_invariants
    LIBS NONE  LABEL unit)

fall_n_test(optim cultural_algorithm
    LIBS NONE  LABEL unit)

fall_n_test(optim cma_es
    LIBS NONE  LABEL unit)

fall_n_test(solve regularized_deflation
    LIBS CORE  LABEL unit)

fall_n_test(solve regularized_energy
    LIBS CORE  LABEL unit)

fall_n_test(solve energy_minimizer
    LIBS CORE  LABEL unit)

fall_n_test(solve chained_runs
    LIBS FULL  LABEL unit)

fall_n_test(optim solver_tuning
    LIBS CORE  LABEL unit)

fall_n_test(io curve_writer
    LIBS FULL  LABEL unit)

fall_n_test(mat sample_curve
    LIBS EIGEN  LABEL unit)

fall_n_test(io reduction
    LIBS FULL  LABEL unit)

fall_n_test(io frame_exporter
    LIBS FULL  LABEL unit)

fall_n_test(io frame_displacement
    LIBS FULL  LABEL unit)

fall_n_test(io frame_exporter_mixed
    LIBS FULL  LABEL unit)

fall_n_test(io point_fields
    LIBS FULL  LABEL unit)

fall_n_test(io model_exporter
    LIBS FULL  LABEL unit)

fall_n_test(io unwritable
    LIBS FULL  LABEL unit)

# The readings and the files of a model on several ranks.
fall_n_test(io ranks
    LIBS FULL  LABEL unit)
fall_n_mpi_test(io ranks RANKS 2 3)

fall_n_test(io split_cell
    LIBS FULL  LABEL unit)

fall_n_test(io query
    LIBS FULL  LABEL unit)

fall_n_test(elem shell
    LIBS FULL  LABEL unit)

fall_n_test(elem frame_builder
    LIBS FULL  LABEL unit)

fall_n_test(bc accelerogram
    LIBS FULL  LABEL unit)

fall_n_test(elem section_snapshots
    LIBS FULL  LABEL unit)

fall_n_test(elem term
    LIBS FULL  LABEL unit)

fall_n_test(solve damage_criterion
    LIBS FULL  LABEL unit)

fall_n_test(solve point_demand
    LIBS FULL  LABEL unit)

fall_n_test(solve terms
    LIBS FULL  LABEL unit)

fall_n_test(solve element_demand
    LIBS FULL  LABEL unit)

fall_n_test(bc accelerogram_parsers
    LIBS FULL  LABEL unit)

# Recorded ground motions, read from FALL_N_DATA_DIR; skipped (exit code 77) without them.
fall_n_test(bc accelerogram_records
    LIBS FULL  LABEL unit)
set_property(TEST bc.accelerogram_records APPEND PROPERTY LABELS data)

fall_n_test(mat kent_park_tension
    LIBS FULL  LABEL unit)

fall_n_test(mat uniaxial_stress
    LIBS FULL  LABEL unit)

fall_n_test(api instantiation
    LIBS FULL  LABEL unit  HEAVY)

fall_n_test(mesh building
    LIBS FULL  LABEL unit)

fall_n_test(solve trigger
    LIBS FULL  LABEL unit)

fall_n_test(solve observer
    LIBS FULL  LABEL unit)

fall_n_test(fe2 section_kinematics
    LIBS FULL  LABEL unit)

fall_n_test(fe2 coordinator
    LIBS FULL  LABEL unit)

fall_n_test(fe2 affine_local
    LIBS FULL  LABEL unit)
set_target_properties(test_fe2_affine_local PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)

fall_n_test(fe2 executor
    LIBS FULL  LABEL unit)

# The local models of a two-scale analysis on several ranks.
fall_n_test(fe2 ranks
    LIBS FULL  LABEL unit  HEAVY)
fall_n_mpi_test(fe2 ranks RANKS 2 3)

fall_n_test(fe2 runtime
    LIBS FULL  LABEL unit)

fall_n_test(fe2 options
    LIBS FULL  LABEL unit)

fall_n_test(fe2 local_options
    LIBS FULL  LABEL unit  HEAVY)

fall_n_test(mat type_erasure
    LIBS FULL  LABEL unit)

fall_n_test(mat plasticity
    LIBS FULL  LABEL unit)

fall_n_test(mat ko_bathe
    LIBS FULL  LABEL unit)

fall_n_test(mat crack_report
    LIBS FULL  LABEL unit)

fall_n_test(mat ko_bathe_compression
    LIBS FULL  LABEL integration)

fall_n_test(mat ko_bathe_fracture
    LIBS FULL  LABEL unit)

fall_n_test(mat band_sources
    LIBS FULL  LABEL unit)

fall_n_test(mat point_criteria
    LIBS FULL  LABEL unit)

fall_n_test(mat ko_bathe_tangent
    LIBS FULL  LABEL unit)

fall_n_test(mat cyclic_crack_band
    LIBS FULL  LABEL unit)

fall_n_test(mat fixed_crack_band
    LIBS FULL  LABEL unit)

fall_n_test(mat shear_retention
    LIBS NONE  LABEL unit)

fall_n_test(mat state_injection
    LIBS FULL  LABEL unit)

fall_n_test(elem truss
    LIBS FULL  LABEL unit)

fall_n_test(elem truss_kinematics
    LIBS FULL  LABEL unit)

fall_n_test(elem mass_lumping
    LIBS FULL  LABEL unit)

fall_n_test(elem body_force
    LIBS FULL  LABEL unit)

fall_n_test(fe2 continuum_local
    LIBS FULL  LABEL unit  HEAVY)

fall_n_test(fe2 tangent_norms
    LIBS FULL  LABEL unit  HEAVY)

fall_n_test(fe2 tangent_length_scaling
    LIBS FULL  LABEL unit  HEAVY)

# Downscaling wrapper of the local model. No precompiled header: the first include of the
# test is the header under test.
fall_n_test(fe2 conjugate_local
    LIBS FULL  LABEL unit)
set_target_properties(test_fe2_conjugate_local PROPERTIES
    DISABLE_PRECOMPILE_HEADERS ON)

# The same wrapper on the continuum local model.
fall_n_test(fe2 conjugate_continuum
    LIBS FULL  LABEL unit  HEAVY)

# The same wrapper on a boundary-reaction local model whose tangent couples bending with shear.
fall_n_test(fe2 conjugate_reaction
    LIBS FULL  LABEL unit  HEAVY)

# Transverse restraint of the end faces of the continuum local model.
fall_n_test(fe2 face_restraint
    LIBS FULL  LABEL unit  HEAVY)

# Force-controlled translations of face B in the downscaling wrapper.
fall_n_test(fe2 mixed_downscaling
    LIBS FULL  LABEL unit  HEAVY)

# Start of the local solves in each exchange of a two-way step.
fall_n_test(fe2 exchange_start
    LIBS FULL  LABEL unit  HEAVY)

# Macro section that takes its moments alone from a local model.
fall_n_test(fe2 moment_feedback
    LIBS FULL  LABEL unit  HEAVY)

# Scales below which the gap between the two scales is absolute.
fall_n_test(fe2 force_scale
    LIBS FULL  LABEL unit)

# Part of a beam element that a local block takes.
fall_n_test(fe2 bridge_span
    LIBS FULL  LABEL unit)

# A local block under a beam that rotates as a rigid body.
fall_n_test(fe2 corotational_site
    LIBS FULL  LABEL unit  HEAVY)

fall_n_test(fe2 gap_norms
    LIBS FULL  LABEL unit  HEAVY)

fall_n_test(rc bond_slip
    LIBS FULL  LABEL unit)

fall_n_test(fe2 kinematic_variants
    LIBS FULL  LABEL unit)

fall_n_test(geom point
    LIBS FULL  LABEL unit)

fall_n_test(bc cyclic_displacement
    LIBS NONE  LABEL unit)

fall_n_test(mesh domain_vertices
    LIBS FULL  LABEL unit)

fall_n_test(mesh dof_map
    LIBS FULL  LABEL unit)

fall_n_test(mesh node
    LIBS FULL  LABEL unit)

fall_n_test(mesh matrix_pattern
    LIBS FULL  LABEL unit)

fall_n_test(mesh transfer_state
    LIBS FULL  LABEL unit)

fall_n_test(solve damping
    LIBS FULL  LABEL unit)

fall_n_test(mesh msh_reader
    LIBS FULL  LABEL unit)

fall_n_test(mesh plex
    LIBS FULL  LABEL unit)

fall_n_test(mesh model_life_cycle
    LIBS FULL  LABEL unit)

fall_n_test(mesh model_terms
    LIBS FULL  LABEL unit)

fall_n_test(mesh model_state
    LIBS FULL  LABEL unit)

fall_n_test(mesh model_operators
    LIBS FULL  LABEL unit)

fall_n_test(mesh model_threads
    LIBS FULL  LABEL unit)

fall_n_test(mesh model_blocks
    LIBS FULL  LABEL unit)

fall_n_test(mesh model_actions
    LIBS FULL  LABEL unit)

fall_n_test(mesh model_load_cases
    LIBS FULL  LABEL unit)

fall_n_test(mesh face_sides
    LIBS FULL  LABEL unit)

fall_n_test(math condense
    LIBS EIGEN  LABEL unit)

fall_n_test(geom section_shape
    LIBS FULL  LABEL unit)

fall_n_test(elem point_view
    LIBS FULL  LABEL unit)

fall_n_test(elem typed_points
    LIBS FULL  LABEL unit)

fall_n_test(elem typed_sections
    LIBS FULL  LABEL unit)

# Imposed response in which a section answers in part with its own law.
fall_n_test(elem law_share
    LIBS FULL  LABEL unit)

fall_n_test(elem typed_hosts
    LIBS FULL  LABEL unit)

fall_n_test(api extension
    LIBS FULL  LABEL unit)

fall_n_test(api element_concept
    LIBS FULL  LABEL unit)

# A term and an analysis of a program, which the guides add-term and add-analysis show.
fall_n_test(api own_analysis
    LIBS FULL  LABEL unit)

# A quadrature rule of a program, which the guide add-element shows.
fall_n_test(api own_rule
    LIBS FULL  LABEL unit)

fall_n_test(api deduction
    LIBS FULL  LABEL unit)

# Positive and negative cases of the capability concepts that the library tests.
fall_n_test(api concepts
    LIBS FULL  LABEL unit  HEAVY)

# Full names of six composite types (tools/naming/type_names.cpp). The program only prints
# them, for the naming record; it checks nothing.
fall_n_test(api type_names
    LIBS FULL  LABEL unit  LEGACY_MAIN
    TARGET tool_type_names  NAME tools.type_names
    SOURCE ${PROJECT_SOURCE_DIR}/tools/naming/type_names.cpp)

fall_n_test(elem beam
    LIBS FULL  LABEL unit)

fall_n_test(elem beam_quadrature
    LIBS FULL  LABEL unit)

fall_n_test(elem timoshenko_beam
    LIBS FULL  LABEL unit)

fall_n_test(elem fiber_beam
    LIBS FULL  LABEL unit)

fall_n_test(math tensors
    LIBS FULL  LABEL unit)

fall_n_test(util index
    LIBS NONE  LABEL unit)

fall_n_test(util log
    LIBS NONE  LABEL unit)

fall_n_test(util error
    LIBS CORE  LABEL unit)

fall_n_test(geom lagrange_basis
    LIBS NONE  LABEL unit)

fall_n_test(rc modulus
    LIBS NONE  LABEL unit)

fall_n_test(kin formulations
    LIBS FULL  LABEL unit)

fall_n_test(mat hyperelastic
    LIBS FULL  LABEL unit)

fall_n_test(kin formulation_forms
    LIBS FULL  LABEL unit)

fall_n_test(kin measures
    LIBS FULL  LABEL unit)

fall_n_test(mat continuum_problem
    LIBS FULL  LABEL unit)

fall_n_test(mat evaluation_routes
    LIBS FULL  LABEL unit)

fall_n_test(mat initial_tangent
    LIBS FULL  LABEL unit)

fall_n_test(elem linear_stiffness
    LIBS FULL  LABEL unit)

fall_n_test(xfem linear_stiffness
    LIBS FULL  LABEL unit)

fall_n_test(mat finite_strain_damage
    LIBS FULL  LABEL unit)

fall_n_test(kin total_lagrangian
    LIBS FULL  LABEL unit)

fall_n_test(kin newton_convergence
    LIBS FULL  LABEL unit)

fall_n_test(kin updated_lagrangian
    LIBS FULL  LABEL unit)

fall_n_test(kin experimental_warning
    LIBS FULL  LABEL unit)

fall_n_test(geom lagrange_cell
    LIBS FULL  LABEL unit)

fall_n_test(mat fiber_section
    LIBS FULL  LABEL unit)

fall_n_test(mat commit_chain
    LIBS FULL  LABEL unit)

fall_n_test(elem state_revert
    LIBS FULL  LABEL unit)

fall_n_test(elem saved_state
    LIBS FULL  LABEL unit)

fall_n_test(solve control
    LIBS FULL  LABEL unit)

fall_n_test(solve options
    LIBS FULL  LABEL unit)

fall_n_test(solve dynamic_stepping
    LIBS FULL  LABEL unit)

fall_n_test(solve steppable
    LIBS FULL  LABEL unit)

# The file from which an analysis goes on after a cut.
fall_n_test(solve restart
    LIBS FULL  LABEL unit)

fall_n_test(solve state_contract
    LIBS FULL  LABEL unit)

fall_n_test(solve load_cases
    LIBS FULL  LABEL unit)

fall_n_test(solve problem_handle
    LIBS FULL  LABEL unit)

fall_n_test(solve explicit_analysis
    LIBS FULL  LABEL unit)

fall_n_test(solve explicit_elements
    LIBS FULL  LABEL unit)

fall_n_test(solve support_motion
    LIBS FULL  LABEL unit)

# The modal and buckling analyses need SLEPc, an optional dependency.
if(FALL_N_WITH_SLEPC)
  fall_n_test(solve buckling_analysis
    LIBS FULL  LABEL unit)
  fall_n_test(solve modal_analysis
    LIBS FULL  LABEL unit)
  # Both on several ranks.
  fall_n_test(solve eigen_ranks
    LIBS FULL  LABEL unit)
  fall_n_mpi_test(solve eigen_ranks RANKS 2 3)
endif()

fall_n_test(solve prescribed_motion
    LIBS FULL  LABEL unit)

fall_n_test(fe2 xfem_patch
    LIBS FULL  LABEL unit  HEAVY)

fall_n_test(fe2 xfem_local
    LIBS FULL  LABEL unit  HEAVY)

fall_n_test(fe2 history_transfer
    LIBS FULL  LABEL unit)

fall_n_test(solve profile
    LIBS CORE  LABEL unit)

fall_n_test(solve user_options
    LIBS FULL  LABEL unit  HEAVY)

fall_n_test(solve adapt_steps
    LIBS FULL  LABEL unit)

fall_n_test(solve bordered_dense
    LIBS EIGEN  LABEL unit)

fall_n_test(solve bordered_newton
    LIBS CORE  LABEL unit)

fall_n_test(solve bordered_adapter
    LIBS FULL  LABEL unit)

fall_n_test(rc fiber_layout
    LIBS FULL  LABEL unit)

fall_n_test(rc options
    LIBS FULL  LABEL unit)

fall_n_test(xfem enrichment
    LIBS FULL  LABEL unit)

fall_n_test(xfem kinematics
    LIBS EIGEN  LABEL unit)

fall_n_test(xfem crack_surface
    LIBS FULL  LABEL unit)

fall_n_test(xfem rebar_tie
    LIBS FULL  LABEL unit)

fall_n_test(solve analysis_director
    LIBS FULL  LABEL unit)

fall_n_test(mat uniaxial_cycles
    LIBS FULL  LABEL unit)

fall_n_test(solve hyperelastic
    LIBS FULL  LABEL unit)

fall_n_test(util timer
    LIBS FULL  LABEL unit)

fall_n_test(petsc comm_world
    LIBS FULL  LABEL unit)

fall_n_test(mesh serendipity
    LIBS FULL  LABEL unit)

fall_n_test(solve dynamic_analysis
    LIBS FULL  LABEL unit)

fall_n_test(bc pattern
    LIBS CORE  LABEL unit)

fall_n_test(elem mass
    LIBS FULL  LABEL unit)

fall_n_test(io pvd_writer
    LIBS CORE  LABEL unit)

fall_n_test(solve nonlinear_cube
    LIBS FULL  LABEL integration)

fall_n_test(solve dynamic_response
    LIBS FULL  LABEL unit)

fall_n_test(solve dynamic_failure
    LIBS FULL  LABEL unit)

fall_n_test(solve arc_length
    LIBS FULL  LABEL unit)

fall_n_test(solve plastic_cube
    LIBS FULL  LABEL integration)

fall_n_test(bc constraints
    LIBS FULL  LABEL unit)

fall_n_test(solve linear_analysis
    LIBS FULL  LABEL unit)

fall_n_test(mat point_block
    LIBS EIGEN  LABEL unit)

fall_n_test(mat law_checks
    LIBS EIGEN  LABEL unit)

fall_n_test(mat law_contract
    LIBS EIGEN  LABEL unit)

fall_n_test(mat section_points
    LIBS EIGEN  LABEL unit)

fall_n_test(mat field_sink
    LIBS EIGEN  LABEL unit)

fall_n_test(mat material_points
    LIBS EIGEN  LABEL unit)

fall_n_test(mat serialize
    LIBS NONE  LABEL unit)

fall_n_test(mat history
    LIBS EIGEN  LABEL unit)

fall_n_test(util bytes
    LIBS NONE  LABEL unit)

fall_n_test(fe2 homogenized_response
    LIBS EIGEN  LABEL unit)

fall_n_test(fe2 activation
    LIBS NONE  LABEL unit)

fall_n_test(mat shear_retention_stirrup
    LIBS NONE  LABEL unit)

fall_n_test(mat shear_retention_strut
    LIBS NONE  LABEL unit)

fall_n_test(mat equivalent_strain
    LIBS FULL  LABEL unit)

# Compile-time rejections. Each fall_n_compile_fail source under tests/<ns>/rejects/ must fail
# to compile with the diagnostic that MATCH names, in the format of GCC, and each family has a
# fall_n_compile_pass source with the accepted combinations. A check takes the time of one
# compilation, from a few seconds to a minute, so the checks carry their own level, compile
# (ctest -L compile), with the labels api and their namespace.

# Element family against kinematic formulation.
fall_n_compile_fail(kin continuum_shell_kin
    MATCH "fall_n/kin/Formulation.hh:[0-9]+:[0-9]+:   required for the satisfaction of .Formulation<KinematicPolicy, ..(long )?long unsigned int.Space::dim.>. .with KinematicPolicy = fall_n::kin::shell::SmallRotation")
fall_n_compile_fail(kin beam_not_kin
    MATCH "fall_n/kin/beam/Formulation.hh:[0-9]+:[0-9]+:   required for the satisfaction of .Formulation<KinematicPolicy, Dim>. .with KinematicPolicy = .unnamed.::NotAFormulation")
fall_n_compile_fail(kin beam_continuum_kin
    MATCH "fall_n/kin/beam/Formulation.hh:[0-9]+:[0-9]+:   required for the satisfaction of .Formulation<KinematicPolicy, Dim>. .with KinematicPolicy = fall_n::kin::TotalLagrangian")
fall_n_compile_fail(kin shell_not_kin
    MATCH "fall_n/kin/shell/Formulation.hh:[0-9]+:[0-9]+:   required for the satisfaction of .Formulation<KinematicPolicy, static_cast<int>..6 . NNodes..>. .with KinematicPolicy = .unnamed.::NotAFormulation")
fall_n_compile_fail(kin shell_beam_kin
    MATCH "fall_n/kin/shell/Formulation.hh:[0-9]+:[0-9]+:   required for the satisfaction of .Formulation<KinematicPolicy, static_cast<int>..6 . NNodes..>. .with KinematicPolicy = fall_n::kin::beam::Corotational")
fall_n_compile_fail(kin shell_corotational
    MATCH "static assertion failed: kin::shell::Corotational is not available .see Known limitations in the documentation")
fall_n_compile_fail(kin xfem_beam_kin
    MATCH "fall_n/xfem/Formulation.hh:[0-9]+:[0-9]+:   required for the satisfaction of .Formulation<KinematicPolicy>. .with KinematicPolicy = fall_n::kin::beam::SmallRotation")
fall_n_compile_fail(kin corotational_warns
    MATCH "is deprecated: experimental: the continuum corotational formulation is not verified"
    OPTIONS -Werror=deprecated-declarations)
fall_n_compile_pass(kin continuum_ok
    OPTIONS -Werror=deprecated-declarations)
fall_n_compile_pass(kin beam_ok)
fall_n_compile_pass(kin shell_ok)
fall_n_compile_pass(kin xfem_ok)

# Line elements.
fall_n_compile_fail(elem truss_dim
    MATCH "static assertion failed: elem::Truss supports 2D or 3D space")
fall_n_compile_fail(elem truss_nodes
    MATCH "static assertion failed: elem::Truss supports 2-node and 3-node interpolation")
fall_n_compile_fail(elem truss_formulation
    MATCH "fall_n/kin/truss/Formulation.hh:[0-9]+:[0-9]+:   required for the satisfaction of .Formulation<KinematicPolicy>.")
fall_n_compile_fail(elem truss_linear
    MATCH "fall_n/kin/truss/Formulation.hh:[0-9]+:[0-9]+:   required for the satisfaction of .Formulation<KinematicPolicy>.")
fall_n_compile_fail(elem timoshenko_nodes
    MATCH "the expression .N >= 2 .with N = 1.. evaluated to .false")
fall_n_compile_pass(elem ok)

# FE2 coupling.
fall_n_compile_fail(fe2 openmp_local
    MATCH "static assertion failed: OpenMPExecutor runs local models concurrently and PETSc is not thread safe")
fall_n_compile_fail(fe2 two_way_solver
    MATCH "required for the satisfaction of .TrialControllable<Solver>. .with Solver = fall_n_test::MacroSolver.")
fall_n_compile_pass(fe2 ok)

# Quadrature rules.
fall_n_compile_fail(gauss legendre_order
    MATCH "static assertion failed: Gauss-Legendre nodes are implemented only for orders 1 through 20")
fall_n_compile_fail(gauss lobatto_order
    MATCH "static assertion failed: Gauss-Lobatto nodes are implemented only for orders 1 through 10")
fall_n_compile_fail(gauss radau_order
    MATCH "static assertion failed: Gauss-Radau nodes are implemented only for orders 1 through 10")
fall_n_compile_fail(gauss simplex_order
    MATCH "static assertion failed: No default simplex quadrature rule for this .Dim, Order. pair")
fall_n_compile_fail(gauss conical_dim
    MATCH "static assertion failed: Stroud conical product implemented for Dim = 1, 2, 3")
fall_n_compile_fail(gauss void_integrand
    MATCH "static assertion failed: Quadrature requires a callable that returns a value")
fall_n_compile_fail(gauss line_void
    MATCH "static assertion failed: Quadrature requires a callable that returns a value")
fall_n_compile_fail(gauss zero_points
    MATCH "static assertion failed: A Gauss-Lobatto or Gauss-Radau rule needs at least one point")
fall_n_compile_pass(gauss ok)

# VTK export of frames.
fall_n_compile_fail(io vtm_element
    MATCH "static assertion failed: io::vtk::FrameExporter supports 3D beam and shell elements only")
fall_n_compile_fail(io vtm_outline
    MATCH "static assertion failed: OutlineType must satisfy io::vtk::Outline")
fall_n_compile_fail(io vtm_thickness
    MATCH "static assertion failed: ThicknessType must satisfy io::vtk::Thickness")
fall_n_compile_fail(io thickness_samples
    MATCH "static assertion failed: ThicknessSamples needs at least two samples")
fall_n_compile_fail(io mixed_outline
    MATCH "static assertion failed: OutlineType must satisfy io::vtk::Outline")
fall_n_compile_fail(io mixed_thickness
    MATCH "static assertion failed: ThicknessType must satisfy io::vtk::Thickness")
fall_n_compile_pass(io ok)

# Control laws of the nonlinear analysis.
fall_n_compile_fail(solve control_run
    MATCH "static assertion failed: CS must satisfy solve::Control<CS, ModelType>")
fall_n_compile_fail(solve control_begin
    MATCH "static assertion failed: CS must satisfy solve::Control<CS, ModelType>")
# The analyses ask their problem for capabilities, and solve::Problem borrows its problem.
fall_n_compile_fail(solve dynamic_no_mass
    MATCH "fall_n/solve/capabilities.hh:[0-9]+:[0-9]+:   required for the satisfaction of .MassAssembling<ModelType>. .with ModelType = .unnamed.::Massless.")
fall_n_compile_fail(solve no_tangent
    MATCH "fall_n/solve/capabilities.hh:[0-9]+:[0-9]+:   required for the satisfaction of .TangentAssembling<ModelType>. .with ModelType = .unnamed.::ResidualOnly.")
fall_n_compile_fail(solve problem_temporary
    MATCH "use of deleted function .fall_n::solve::Problem::Problem.P&&. .with P = .anonymous.::Small.")
fall_n_compile_pass(solve ok)

# The two vector spaces of a model, petsc::Unknowns and petsc::DofField.
fall_n_compile_fail(petsc field_as_unknowns
    MATCH "use of deleted function .fall_n::petsc::Unknowns::Unknowns.const fall_n::petsc::DofField&.")
fall_n_compile_fail(petsc raw_vec_as_field
    MATCH "could not convert .raw. from .Vec. .aka ._p_Vec... to .fall_n::petsc::DofField.")
fall_n_compile_fail(petsc passage_backwards
    MATCH "could not convert .field. from .fall_n::petsc::DofField. to .fall_n::petsc::Unknowns.")
fall_n_compile_fail(petsc raw_term
    MATCH "fall_n/elem/Term.hh:[0-9]+:[0-9]+: note: the required expression .t.add_internal_force.u, f.. is invalid")
fall_n_compile_fail(petsc raw_gather
    MATCH "static assertion failed: a member of the element takes a raw Vec where fall_n 0.3 passes a petsc::DofField")
fall_n_compile_pass(petsc ok)

# Constitutive laws and material points.
fall_n_compile_fail(mat plasticity_plane
    MATCH "static assertion failed: Plasticity supports the three-dimensional space")
fall_n_compile_fail(mat radial_return
    MATCH "static assertion failed: ReturnPolicy cannot integrate this law")
fall_n_compile_fail(mat curve_commit
    MATCH "static assertion failed: commit_protocol_step requires a site with commit")
fall_n_compile_fail(mat make_strain
    MATCH "static assertion failed: StrainType must provide set_strain.v. or set_components.v.")
fall_n_compile_fail(mat newton_iterations
    MATCH "static assertion failed: Newton needs MaxIterations > 0")
fall_n_compile_pass(mat ok)

# Consumer project.
# A project outside this tree finds the installed package with find_package(fall_n 0.3),
# builds and runs (tests/consumer). consumer.install installs into the build tree and
# consumer.build configures, builds and runs the project against that installation.
set(_fall_n_consumer_prefix "${PROJECT_BINARY_DIR}/consumer-prefix")
add_test(NAME consumer.install
         COMMAND ${CMAKE_COMMAND} --install ${PROJECT_BINARY_DIR}
                 --prefix ${_fall_n_consumer_prefix})
add_test(NAME consumer.build
         COMMAND ${CMAKE_CTEST_COMMAND}
                 --build-and-test ${CMAKE_CURRENT_SOURCE_DIR}/consumer
                                  ${CMAKE_CURRENT_BINARY_DIR}/consumer
                 --build-generator ${CMAKE_GENERATOR}
                 --build-options -DCMAKE_PREFIX_PATH=${_fall_n_consumer_prefix}
                                 -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
                                 -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
                                 -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
                 --test-command consumer)
set_tests_properties(consumer.install PROPERTIES
    FIXTURES_SETUP fall_n_install LABELS consumer)
set_tests_properties(consumer.build PROPERTIES
    FIXTURES_REQUIRED fall_n_install LABELS consumer TIMEOUT 900)
