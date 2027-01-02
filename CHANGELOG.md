<!-- SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña -->
<!-- SPDX-License-Identifier: MPL-2.0 -->

# Changelog

This file lists the notable changes of each release of fall_n. Its format follows
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and the version numbers follow
[Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html). Within the 0.y series any
minor release may change the public interface.

An entry marked **Changes results** can change the numbers that a program computes or writes.

## [0.3.0] - Unreleased

The model becomes the discrete problem that the analyses solve, and the library opens to
contributions that are not finite elements. This is the first version made for release. The two
sections after it are development versions that were tagged and not released.

### Added

- Two types for the two vector spaces of a model, in `<fall_n/petsc/vec.hh>`: `petsc::Unknowns`,
  a vector with one entry per unknown, and `petsc::DofField`, a vector with one entry per
  degree of freedom, the constrained and the ghost ones included. Each is a handle built from a
  raw `Vec` only explicitly, which converts to `Vec` for the PETSc C API and is never built from
  a vector of the other space. `petsc::OwnedUnknowns` and `petsc::OwnedDofField` own one.
  `petsc::make_unknowns`, `petsc::make_dof_field` and `petsc::duplicate` create them, and
  `petsc::to_dof_field` and `petsc::to_unknowns` pass a vector from one space to the other.
- The state of a model in two slots. `Model::displacement()` is the accepted displacement,
  which only a commit writes. `Model::trial_displacement()` is the trial one: the field of the
  last evaluation through the unknowns, or the one that `Model::set_trial(u)` left. The forms of
  `Model::add_internal_force`, `Model::add_K_T` and `Model::commit` that take `petsc::Unknowns`
  evaluate and accept the model from the vector of a solver, and write the trial slot.
- `fall_n::DofMap`, the unknowns of a model on the nodes of its mesh, in `<fall_n/DofMap.hh>`.
  Each model owns one (`Model::dof_map()`), so any number of models share a domain. A node carries
  fields, and a field is a type that models `mesh::Field`: `elem::Displacement<dim>`,
  `elem::Rotation<dim>`, `xfem::EnrichedDisplacement<dim>` and those that a program adds. The PETSc
  section of the model names them. `Model::fix<Field>` and `Model::prescribe<Field>` constrain a
  field by name.
- `fall_n::Element<dim>`, one type-erased handle for the elements of any type in a dimension:
  continua, bars, beams and shells in the same model. It gives the records of the integration
  points, the snapshots of the sections and the demand of whichever element it holds, and
  `concrete_type()` and `as<T>()` give the held element back.
- `Model<E1, E2, ...>`, a model that lists its element types. `elem::ElementBlocks`, in
  `<fall_n/elem/ElementBlocks.hh>`, keeps each type in its own contiguous block and gives all the
  elements as one range of `elem::ElementRef`, or those of one type with `block<E>()`. The model
  calls its elements without a virtual function and gives the same bits as a model of
  `fall_n::Element<dim>`. An analysis that needs what one type of the list lacks does not compile.
  `Model::set_assembly_order(elem::AssemblyOrder::by_type)` adds the contributions one type after
  the other, which agrees with the default order to rounding.
- `Model::prescribe` takes several values of a node, by position,
  `prescribe(node, {0.0, 0.0, 0.01})`, and by field, `prescribe<elem::Displacement<3>>(node,
  {0.0, 0.0, 0.01})`. A list by field with another number of values than the components of the
  field does not compile. A selector of nodes takes the place of the node in both.
- `Model::node(id)` and `Model::nodes()`, the nodes of a model. A `fall_n::Node` is a view of a
  vertex of the domain with its unknowns in the model: `coord`, `num_dofs`, `dofs`, `dof(i)`, and
  `has<Field>` and `dofs<Field>` by name.
- `Domain::has_vertex(id)` and `Domain::vertex_plex_id(id)`.
- A model on several MPI ranks. `fall_n::Domain<dim> domain{PETSC_COMM_WORLD}` describes the mesh on
  every rank and `build()` keeps the cells of the rank, divided by `mesh::bisect_centers` or by
  `Domain::set_partition`. `mesh::make_box` and `mesh::make_building` take the communicator. The
  model, its matrices and the analyses then work on all the ranks, with ids of the whole mesh and
  the same calls on each: `Model::has_node(id)` and `Model::owns_node(id)` say which nodes a rank
  has and which it counts. The guide is `docs/guides/ranks.md`.
- `petsc::Scope`, whose part of a model on several ranks a reading covers. The queries of `io`, the
  recorders, the trackers, `solve::find_exceedance` and the VTK exporters give every rank the
  reading of the whole model, and that of the calling rank with `petsc::Scope::this_rank`. A
  director stops the analysis at the same step on every rank. The text files are written once and
  the VTK files in parts, with a `.pvd` that opens them as one (`io::vtk::part_filename`).
- `Model::global_element_index(i)`, the place of an element in the whole model.
- `fe2::AnalysisOptions::exchange_start`, an `fe2::ExchangeStart`: with `last_exchange` the local
  solves of a two-way step begin at the solution of the exchange before, for the local models that
  model `fe2::GuessKeeping` with `guess()` and `set_guess(guess)`, which are `fe2::ContinuumLocal`,
  `fe2::ConjugateLocal` and `fe2::LocalVariant`. A solve that does not converge from there starts
  over from the start of the step. The default, `step_start`, gives the bits of before.
- `fe2::MixedOptions::scale_floor`: a value below 1 gives each force that `fe2::Downscaling::mixed`
  controls a tolerance relative to its own value, bounded from below by that fraction of the
  largest one. The default, 1, is the test of before, relative to the largest force.
- `fe2::ConjugateOptions::upscaling`, an `fe2::Upscaling`: with `moments` the macro section takes
  its two bending moments and its torsion from a local model that `fe2::Downscaling::mixed` solves at
  the macro forces, and keeps its own law for the axial and shear forces. A local model of the user
  asks for it with `fe2::SectionResponse::upscaling`. The beams that can do it model
  `fe2::LawSharing`, with `override_law_share(gp, G)`, which gives the law of the section a share G
  of an imposed response (`elem::ImposedResponse::law_share`). The default, `section`, gives the
  bits of before.
- `fe2::Tolerances::force_scale` and `fe2::Tolerances::tangent_scale`, the force and the stiffness
  below which a gap between the two scales is measured in absolute terms, and
  `fe2::GapScales::floor` with the same meaning in `fe2::measure_gap`. The default, 1 in the units of
  the program, is the test of before.
- `fe2::RankExecutor`, which divides the local models of a two-scale analysis among the ranks of a
  communicator, with the whole macro model on each of them or divided too. A site whose local model
  lives on another rank enters with `fe2::CoupledModel::add(site)`, and `local(i)` gives the local
  model of a site or null. The ranks exchange the section laws after each pass. The guide is
  `docs/guides/ranks.md`.
- A run that was cut goes on from a restart file. `set_restart({.path = "run.ckpt", .every = 10})`
  of `NonlinearAnalysis`, `DynamicAnalysis`, `ExplicitAnalysis`, `solve::ArcLength` and
  `fe2::Analysis` writes the accepted state every few steps, and `resume(path)` in another run of the
  program goes on from it with the same bits, on several ranks when the linear solver repeats its
  own, which MUMPS does not. Nothing is written without the call, and the checkpoints with which an
  analysis undoes a step stay in memory. Each rank writes its own file.
  A file that was cut or changed, or that is of another analysis or model, is an error of kind `io`.
  The guide is `docs/guides/resume.md`.
- `elem::StateListing`, an element or a term that lists its accepted state in a member
  `each_variable(visit)`. The elements and the ties of the library do. `elem::SavedState` holds the
  state of a sequence of them as a value, in memory or as bytes, and `elem::StateReader` gives it
  back. One without the list is copied whole, as before, and cannot go to a restart file.
- `solve::ArchivableCheckpoint`, a checkpoint with a form as bytes (`unwritable_type`, `write`,
  `read`), and `solve::StateArchiving`, a problem or an analysis that makes one.
- `ExplicitAnalysis::checkpoint` and `restore`.
- `util::set_floor(level)` and `util::floor()`, a level below which no message passes whatever
  `util::set_level` asks for. `petsc::Session` leaves the progress messages to rank 0 with it.
- `petsc::set_factorization`, a direct solver on any number of ranks, MUMPS when PETSc has it, and
  `solve::Profile::newton_gmres_gamg()`, GMRES with algebraic multigrid.
- `Model::rigid_motions()`, the rigid translations and rotations of the model as vectors of
  unknowns, with the concept `solve::RigidMotionListing`. An analysis whose preconditioner is
  `PCGAMG`, by a profile or by the PETSc options, gives them to it, so its number of iterations
  depends little on the mesh and on the number of ranks.
- `elem::DofIndexing`, the capability of a term that reads the indices of its unknowns from the
  map of the model (`index_dofs(map)`).
- `elem::DofCoupling`, the capability of a term that lists the unknowns that it couples
  (`num_couplings()` and `dofs(i)`), so the matrices of the model have room for them. The ties of
  the library offer it.
- `petsc::Sparsity`, the nonzero pattern of a matrix of a DM built from lists of coupled degrees
  of freedom.
- `fall_n::transfer_state(from, to)`, in `<fall_n/transfer_state.hh>`, passes the accepted state
  of one model to another: the fields of the common nodes by name and tag, the load factors by
  name, the time, and the history of the elements on common cells. What only the second model
  has starts at zero. It returns a `TransferReport` with the counts. A crack plane that adds
  unknowns and a construction stage that adds elements use it.
- `elem::HistoryTaking`, the capability of an element that takes the accepted history of another
  element of its type (`take_history(source)`). Every element of the library offers it.
- `DofMap::fields()`, and `DofMap::dofs(node, name, tag)` for a caller that knows its fields at
  run time.
- `mesh::Cell::gradients(g, dN_dX)` writes the gradients ∂N/∂X of the shape functions at an
  integration point in the memory of the caller and returns the volume w |det J| of the point.
  The natural derivatives are computed once for each cell type and rule, for the bound cells that
  model the new concept `mesh::BasisMapped`. `elem::Continuum` and `xfem::Continuum` use it. The
  geometry of a Hex27 with 27 points takes 6.5 µs in place of 167 µs, with the same bits.
- The example `meshfree_efg`, a plane solid discretized by the element-free Galerkin method. It
  is a problem written with public interfaces only, without a `Domain` or a `Model`, which
  `LinearAnalysis` and `NonlinearAnalysis` solve with the laws of `mat`. The guide
  `docs/guides/add-problem.md` goes through it.
- The example `dg_interior_penalty`, an elastic solid discretized by a discontinuous Galerkin
  method. The cells are elements of the library that share no node, and the faces are one term of
  the program, registered with `Model::add_term`.
- The example `column_stability`, a slender column with its buckling load from `BucklingAnalysis`
  and its natural frequency under growing compression from `ModalAnalysis`, against the closed
  forms. It is built when the library has SLEPc.
- The example `pile_wave`, the stress wave of a hammer blow in a pile, by `ExplicitAnalysis` on
  spectral cells of degree four, against the solution of d'Alembert. It runs on one rank or on
  several.
- Tutorials for the four examples of this release: `docs/tutorials/column-stability.md`,
  `pile-wave.md`, `discontinuous-galerkin.md` and `meshfree-solid.md`.
- `LinearAnalysis::set_commit_rule`, `commit_rule` and `commit`, as in the other two analyses.
- The actions in time of a model. `Model::set_pattern` keeps a copy of a `bc::Pattern`, and
  `Model::set_force_function` and `Model::set_prescribed_function` take a callable.
  `Model::set_time` writes the trial time of the actions and evaluates the prescribed values at
  it, `Model::time()` is the accepted time and `Model::trial_time()` the trial one, in the two
  slots of the state. `Model::assemble_residual` subtracts the forces of the pattern at the
  trial time and adds the base excitations. `Model` models `solve::TimeDependent`.
- The physical damping of a model: `Model::set_damping`, `Model::has_damping`, and
  `Model::assemble_C` in two forms, `assemble_C(M, K_0, C)` with the matrices of the caller and
  `assemble_C(C)`, which assembles its own. `solve::OperatorDamped` is the concept of the first
  form, and `solve::assemble_damping(problem, M, K_0, C)` takes it when the problem offers it.
- `Model::prepare_excitation(M)`, which builds the influence vectors M ĝ of the base
  excitations from the mass matrix of the caller, with the concept `solve::MassExcited` and the
  function `solve::prepare_excitation(problem, M)`.
- The load factor λ of a model, in the two slots of its state. `Model::set_load_factor` writes
  the trial one, `Model::load_factor()` is the accepted one and `Model::trial_load_factor()` the
  trial one. A commit accepts it with the displacement and the history, a revert returns to the
  accepted one, and a checkpoint keeps it. `Model::reference_force(f)` writes the reference
  force f_ref, the loads of the model on its unknowns, and `Model::assemble_residual(u, r)` the
  finished residual f_int(u) − λ f_ref. With them `Model` models `solve::ResidualAssembling`,
  `solve::TangentAssembling` and `solve::LoadScalable`.
- `solve::ArcLength` is an analysis as the others, and no longer experimental. It follows the
  stepping protocol (`step`, `step_until`, `step_n`, `solve`, `checkpoint`, `restore`), with the
  length travelled, `path_length()`, as its position, and takes an observer, a director and a
  failure callback. A step that fails is split in halves of its arc length
  (`set_max_bisections`) and undone as a whole when it still fails. `set_combination` names the
  load cases that λ scales, the others stay at their accepted factor, and the path goes on from
  the accepted state of the model. `reverse()` turns it around. The convergence test includes
  the constraint, and a sphere without a real root fails the attempt. It asks its problem for
  `solve::TangentAssembling`, `StateCheckpointing` and `LoadScalable`, so it traces a problem
  without a mesh and one behind `solve::Problem`. The test `solve.arc_length` follows the closed
  form of a two-bar arch through its two limit points and back, and through a snap-back.
- `solve::Problem::load_factor(name)`, the accepted load factor of a load case.
- `fall_n::BucklingAnalysis`, in `<fall_n/BucklingAnalysis.hh>`: the linearized buckling loads of
  a problem, by SLEPc. `solve(n, combination)` finds the n smallest positive factors of a load
  combination, which `critical_factor` and `shape` read by the number of the mode.
  `set_geometric_stiffness(solve::GeometricStiffness::difference)` takes the geometric stiffness
  from the difference of two tangents in place of the elements.
- Body forces. `Model::add_body_force(b)` adds the consistent nodal forces of a uniform force
  per volume and `Model::add_self_weight(g)` those of ρ g with the density of each element, in
  the default case or in the case of a `Model::LoadCase`. `elem::BodyLoadable` is the concept
  of an element with `add_body_force(b, f)`, which `elem::Continuum`, `elem::Truss`,
  `elem::Beam`, `elem::TimoshenkoBeam` and the MITC shells have. A self weight without a
  density, or on an element that takes no body force, is a usage error.
- `Domain::face_sides(name, i)`, the cells that face i of a group bounds, each with the number
  that the face has in it, as `mesh::FaceSide`: one on the boundary and two inside the mesh.
- The geometric stiffness of the linear stress as a capability of the element.
  `elem::GeometricAssembling` is the concept of an element with `add_K_sigma(u, K)`, which
  `elem::Continuum`, `elem::Truss`, `elem::Beam` and the MITC shells have for every kinematic
  policy, and `Model::assemble_K_sigma(u, K)` sums the elements. The tangent stiffness of the
  elements does not change.
- `LinearAnalysis::solution()`, the solution of the last solve, and
  `LinearAnalysis::keep_stiffness(true)`, with which a list of load combinations costs one
  factorization.
- `fall_n::ModalAnalysis`, in `<fall_n/ModalAnalysis.hh>`: the modes of lowest frequency of a
  problem with a stiffness and a mass, by the Krylov-Schur method of SLEPc. `angular_frequency`,
  `frequency`, `period`, `eigenvalue` and `shape` take the number of the mode, and
  `participation_factor`, `effective_mass` and `total_mass` a global axis too.
  `set_stiffness(solve::Stiffness::tangent)` finds the modes at the accepted state of the model.
- SLEPc, an optional dependency of the release of PETSc, which the two analyses need. The option
  `FALL_N_USE_SLEPC`, `ON` by default, uses it when it is found. Without it
  their headers stop with an `#error` and `<fall_n/fall_n.hh>` leaves them out.
- `Model::set_time(t, step)`, which also takes the step of the differences that derive the rates
  of an imposed motion. The dynamic analysis calls it with its time step.
- `Model::rigid_translation(axis, g)`, the unit rigid translation of the model along a global
  axis, with the concept `solve::RigidMoving`. The base excitations of a pattern use it.
- `fall_n::ExplicitAnalysis`, in `<fall_n/ExplicitAnalysis.hh>`: the explicit dynamic analysis
  of a problem by central differences with a lumped mass, with one evaluation of the residual
  per step and no system to solve. It asks its problem for `solve::ResidualAssembling`,
  `HistoryCommitting`, `MassLumping` and `TimeDependent`, follows the stepping protocol of the
  other analyses (`step`, `step_until`, `step_n`, `solve`), and `critical_time_step()`
  estimates the stability bound 2/ω_max for a problem that assembles its tangent stiffness.
  A problem with a damping set, or with an unknown without mass, is rejected in its setup.
- The lumped mass as a capability of the element. `elem::MassLumping` is the concept of an
  element with `add_lumped_mass(m)`, which adds its diagonal mass into a field of the degrees
  of freedom, and `Model::lumped_mass(m)` sums the elements into a vector of unknowns without
  forming a matrix. `elem::Continuum` and `elem::Truss` lump by the row sums of their
  consistent mass where every one is positive, and by its scaled diagonal otherwise, as at
  the vertices of a serendipity cell and of a quadratic simplex. `elem::TimoshenkoBeam` and
  `elem::Beam` lump ρ A L on the translations of each node and the rotary inertia of its section,
  ρ I L, on the rotations, with the moments of area of the fibers for a section of fibers.
  `elem::Shell` lumps the mass of a node on its translations and m t²/12 on its rotations.
  `xfem::Continuum` lumps as `elem::Continuum` on the displacements, and gives each enriched
  unknown an equal share of the mass of the cut cell. The handle `fall_n::Element` forwards it.
- `Model::set_rotary_inertia(elem::RotaryInertia::scaled)`: a larger inertia of the bending
  rotations of beams and shells in the lumped mass, with which the stable step of an explicit
  analysis does not fall with the thickness. The default is the inertia of the section.
- `xfem::ContinuumOptions::enriched_mass`, the lumped mass of the enriched unknowns of a crack:
  `EnrichedMass::nodal_share`, the default, or `kinetic_energy`.
- `solve::Problem`, in `<fall_n/solve/Problem.hh>`: the type-erased handle of a discrete
  problem, for a program that chooses its problem at run time and for the boundary of an
  interpreter. It borrows the problem, has the operations of every capability with one
  virtual call each, and `offers(solve::Capability)` tells which optional ones the problem
  behind it has. An analysis over the handle asks for the ones it needs in its setup, and
  fails there with a usage error that names the missing one. `solve::Capability` lists them:
  `stiffness`, `mass`, `lumped_mass`, `damping`, `geometric`, `checkpoint`, `load` and `time`.
- A problem that is not a `Model` enters the analyses: `LinearAnalysis`, `NonlinearAnalysis`
  and `DynamicAnalysis` use the capabilities of `<fall_n/solve/capabilities.hh>` and nothing
  else. A problem without a `setup()` or without a `dm()` is solved with the vectors and the
  matrices that it makes.
- `Model::load_driven()`, true when the load cases are the only action of the model: no
  prescribed value other than zero, no force in time and no base excitation.
- `Model::unknowns(u)`, which writes the accepted unknowns, and `Model::initial_state(u, v)`,
  which writes the initial conditions of the pattern of the model, with the concept
  `solve::StateInitializing`.
- Load cases with a name. `Model::load_case(name)` gives the handle of a case,
  `Model::LoadCase`, and creates the case at the first call. The handle has the `add_load`
  and the `apply_surface_traction` of the model. A model keeps one vector of loads and one
  load factor per case, accepted and trial, and its external force is Σ λ_c f_c. A load added
  through the model itself enters the default case, as before. `Model::load_cases()`,
  `Model::has_load_case(name)` and `Model::loads(name)` read the cases, `set_load_factor`,
  `load_factor` and `trial_load_factor` take the name of a case, and
  `Model::external_force(f)` writes the external force at the trial factors.
- `bc::LoadCombination`, in `<fall_n/bc/LoadCombination.hh>`: load cases with their
  coefficients, such as 1.2 D + 1.6 L. `Model::set_load_factors(combination, p)` sets each of
  its cases to p times its coefficient and leaves the other cases as they are.
  `solve::LoadControl` and `solve::DisplacementControl` take one, and
  `LinearAnalysis::solve(combination)` solves the model under it alone, with every other case
  at 0.
- `Model::make_vector` and `Model::make_matrix`, which give a zero vector of unknowns and a
  matrix in the layouts of the model, and `Model::assemble_K` and `Model::assemble_K_T`, which
  write the finished linear and tangent stiffness: they zero the matrix, add every element and
  every term, and assemble it. The analyses take their vectors, matrices and operators from
  them.
- The capabilities of a discrete problem, one concept per operation, in
  `<fall_n/solve/capabilities.hh>`: `solve::ResidualAssembling`, `solve::TangentAssembling`,
  `solve::StiffnessAssembling`, `solve::MassAssembling`, `solve::MassLumping`,
  `solve::DampingAssembling`, `solve::GeometricAssembling`, `solve::HistoryCommitting`,
  `solve::StateCheckpointing`, `solve::LoadScalable` and `solve::TimeDependent`. Each analysis
  constrains its problem with the ones it uses.
- `elem::ResidualTerm`, the concept of an object that contributes to the residual and to the
  tangent of a model with `add_K`, `add_internal_force`, `add_K_T`, `commit` and `revert`, and
  `elem::Term`, its type-erased handle, in `<fall_n/elem/Term.hh>`.
- `DynamicAnalysis::set_max_bisections`, `max_bisections`, `set_failure_callback` and `report()`,
  with which a dynamic step that fails is treated as a static one: the profiles in their order,
  then halves of Δt, and the step undone as a whole if it still fails.
- `Model::add_internal_force(u_local, f_local)` and `Model::add_K_T(u_local, K)`, which add the
  internal force and the tangent stiffness of every element, evaluated in parallel and summed
  in element order. With `add_K`, `commit` and `revert` they make `Model` an
  `elem::ResidualTerm`: a model is the sum of its terms.
- `Model::add_term`, which registers a residual term that is not an element, such as a tie
  between two bodies. The model adds its share after the elements, commits and reverts it,
  and keeps its state in a checkpoint. `Model::terms` and `Model::num_terms` list them.
- Spectral cells, `mesh::Spectral<Dim, n...>`: tensor-product cells of 2 to 10 nodes per axis at
  the Gauss–Lobatto points. The rule of the cell has its points at the nodes, so the consistent
  mass of a continuum element is diagonal, and an explicit analysis of wave propagation takes
  cells of high degree with nothing lumped. `gauss::Lobatto<n...>` is a tensor-product rule with
  one count per axis, and `Lobatto<n>` is the line rule that it was.
- `mesh::make_box<C>(spec)` meshes a box with the cells of type `C`, any that models
  `mesh::BoxCell`: a hexahedron with the same number of nodes on every axis, such as
  `mesh::Spectral<3, 5, 5, 5>` or `mesh::Lagrange<3, 4, 4, 4>`.
- A program adds a family of cells through its reference cell. `geom::ReferenceCell` is the
  concept, and `mesh::BoundCell<Dim, Reference>` maps it into the space. Each cell type names the
  cells of its faces (`face_type<f>`, concept `mesh::FaceTyped`) and the rule of a cell when the
  program names none (`rule_type`), so `Domain::add_plane_faces` works with a family of a program.
- `mesh::Cell::lattice()`, the number of nodes along each axis of a tensor-product cell.
- `mat::History`, the accepted history of a set of material points as a value: the committed
  internal variables of each point and the variables and the demand of each of its failure
  criteria. `points.history()` gives it, for `mat::Block`, `mat::PointBlock`,
  `mat::CriterionPoints` and `mat::SectionPoints`, and `points.take_history(history)` puts it
  in the same points or in others, which keep their own law, limits and host context.
  `history(out)` uses the memory of `out` again, and `can_take_history` tells beforehand.
  `mat::MaterialPoint` has the same members, without the strain that the point keeps.
- `History::write(util::ByteWriter&)` and `History::read(util::ByteReader&)`, the history as
  bytes to resume a run with the same bits. `History::unwritable_law()` names a law whose variables
  have no form as bytes, and `read` refuses the bytes of other points.
- `each_variable(visit)`, an optional member of the internal variables of a law that lists their
  fields, for the variables that are not plain numbers, and the concept `mat::Archivable`. The
  variables of the Ko–Bathe, crack-band and plasticity laws have it. `mat::check_law` checks the
  list with a new rule, `mat::LawRule::archived`.
- `util::ByteWriter` and `util::ByteReader`, values as bytes in memory, and `util::type_name`. With
  GCC the padding of a struct is written as zeros, so equal values give equal bytes.
- The guides `docs/guides/add-term.md` and `docs/guides/add-analysis.md`. The test
  `api.own_analysis` compiles and runs what they show.

### Changed

- `Model::checkpoint` keeps the state that each element and term lists, the internal variables of
  its points and what else it keeps between steps, in place of a copy of the elements. It is
  `ModelCheckpoint<dim>`, and `elements` is an `elem::SavedState`. `Model::restore` puts back the
  state and leaves the law and the data of the elements, such as a density set after the copy.
- `fe2::ContinuumLocal::restore` puts back the number of steps, which names the VTK files, so the
  file of a step that was undone is written again in its place.
- `fe2::ContinuumLocal` repeats a step that does not converge in sub-steps from its start,
  `fe2::Substep::on_failure`. The default was `fe2::Substep::never`, with which the step failed. A run
  whose local steps converge does not change.
- A `Domain` lives on one rank by default, on `PETSC_COMM_SELF`, whatever the number of ranks of
  the program. It lived on `PETSC_COMM_WORLD`, and `build()` threw when that had more than one.
- `mesh::BoxGrid::hex` is a `std::optional`, empty for a box of another cell type.
- The faces of a cell come from `face_type<f>` of its type. A cell type written for 0.2 that gave
  `cell_type::faces_type` declares `face_type<f>` for `Domain::add_plane_faces` to build them.
- **Changes results.** `elem::Continuum` under small strain assembles its force and its stiffness
  by nodes, without the matrix B (`kin::NodewiseFormulation`). The sums run in another order, so
  the results of a small-strain continuum model change in the last bit. With J2 plasticity the
  force of a Hex27 takes 25 µs in place of 256 µs, and the tangent 203 µs in place of 635 µs.
- `kin::Formulation` accepts a formulation in one of two forms. `kin::GradientFormulation` is
  new: `b_matrix(dN_dX, ndof)`, `evaluate(dN_dX, ndof, u_e)` and
  `geometric_stiffness(dN_dX, ndof, S)`, on the gradients of the shape functions at the point.
  `kin::CellFormulation` is the form on a cell and a natural point, as before. An element takes
  the first when a formulation offers both, as those of the library do.
- **Breaking.** The unknowns of the nodes are of the model and not of the domain.
  `fall_n::FiniteElement` asks for `declare_dofs(map)` and `index_dofs(map)`, with the
  `fall_n::DofMap` of the model, in place of `declare_dofs()`. The indices `dofs()` of an element
  exist after `Model::setup()`, and asking for them before is a usage error.
- **Breaking.** `fall_n::Node` is a view that the model gives and no longer an object of the
  domain, which has vertices alone. `Domain::vertex(id)` and `Domain::vertices()` give the
  positions, read-only. The cells bind to vertices: their constructors take
  `const geom::Vertex<dim>*`.
- **Breaking.** `Model<ElementType>` has one parameter. The spatial dimension and the
  constitutive space are read from the element type. `fall_n::FrameModel<dim>` is the name of
  `Model<Element<dim>>`.
- **Breaking.** `fall_n::Element` takes its dimension as a parameter and holds what
  `elem::StructuralElement` held. Its constructor is explicit, so `push_back(element)` on a
  vector of handles becomes `emplace_back(element)`, and it asks for a const `gather`.
- **Breaking.** `solve::FailureCriterion` evaluates a `fall_n::Element<3>`. A model of another
  element type takes a criterion of its own type (`solve::ElementCriterion`), and
  `solve::pause_on_damage` and `io::DamageTracker` do not compile with a `FailureCriterion` on
  it. In 0.2 they copied each element into a handle at every step, and the pause never fired on
  elements without sections.
- **Changes behaviour.** `Model::prescribe(node, values)` by position reports more values than
  the node has unknowns as a usage error. It ignored the values in excess.
- **Changes behaviour.** `solve::PointDemand` reads the fibers of the sections and the points of
  every element. On the handle of a frame element it read the fibers alone. On a beam held by its
  own type it read the points alone and gave the fiber 0; it gives now the governing fiber.
- `Model::make_matrix` takes the nonzero pattern from the elements and the terms instead of the
  cells of the mesh. A tie between two bodies that lists its couplings costs no allocation when
  it enters a matrix. A solid keeps its pattern entry by entry. In a model that mixes elements
  with different unknowns the pattern is smaller, so a direct solver may order the unknowns in
  another way and the solution may differ in the last bits.
- **Breaking.** `dofs()` of an element is a const member (`elem::DofIndexed`), as in every
  element of the library.
- `solve::Rayleigh` accepts a mass and a stiffness with different nonzero patterns. Its
  documentation asked for equal ones, and with others it gave a wrong matrix without a warning.
- **Breaking.** `bc::apply_traction` takes the map of the unknowns of the model, and
  `solve::find_exceedance` takes the model in place of the domain.
- **Changes behaviour.** `Domain::vertex(id)` reports an id that no vertex has as a usage error.
  It read out of the range of its table. `Domain::is_built()` is true after `build()` alone, and
  false again after a new vertex or cell.
- **Changes results.** A node shared by elements with different unknowns carries the union of
  them. In 0.2 the last element that was created decided the number of unknowns of the node, so a
  beam that shared a node with a bar created after it read indices that did not exist.
- **Changes behaviour.** `xfem::EnrichedRebarTie` and `xfem::RebarBridge` act on the crack plane
  whose id they are given, 1 by default, and `xfem::Continuum` rejects two planes with the same
  id.
- **Changes behaviour.** A cell built from nodes that belong to no domain gives their ids in
  `node_id(a)`. It gave 0 for every node.
- **Breaking.** The actions of a dynamic analysis are of the model. `set_pattern`,
  `set_force_function`, `set_prescribed_function` and `set_damping` of `DynamicAnalysis` are
  removed: call them on the model. The model keeps a copy of the pattern, where the analysis
  kept a reference. A second `set_pattern` replaces the first pattern with its excitations,
  which added up.
- **Changes results.** `DynamicAnalysis` takes the residual of the model at the time of the
  evaluation, f_int − f_ext + Σ a_g M ĝ, and adds M ü and C u̇ to it. It added the inertia and
  the damping to the internal force and subtracted the external force last. The same terms
  are summed in another order, so a dynamic run differs in the last bits.
- **Changes behaviour.** `DynamicAnalysis::step()`, `step_until()`, `step_n()` and `solve()`
  return false for a step that fails, after the profiles and the halves of the step, with the
  analysis and the model at its start. They threw `petsc::Error` from the first failure, with the
  model at the failed state.
- **Breaking.** `solve::ArcLength::step()` returns whether the step was accepted, and
  `report()` gives its `solve::ArcReport`. `lambda()` is `load_factor()`, `set_variant` is
  `set_constraint`, and `solve_n_steps(n)`, which returned a vector of reports, is `solve(n)`.
  `ArcReport::num_iter` counts the corrections of the step. It counted the evaluations, with
  that of the predictor, one more.
- **Changes results.** `solve::ArcLength` uses by default the spherical constraint, with the
  root that keeps the smaller angle to the increment, and a load weight ψ = 0. It used the
  normal plane and ψ = 1, with which the length of a step depended on the unit of force. From
  the two roots of the sphere it took the one of smaller magnitude, which can turn the path
  back near a limit point, and a negative discriminant was set to zero.
- **Changes behaviour.** A dynamic analysis carries the loads of the model at the load factor
  that the model holds: 0 for a model that no static analysis loaded, as before, and the
  accepted level after one. It ignored `Model::loads()`.
- **Breaking.** A control law acts on the model: `solve::Control` asks for `apply(p, model)`,
  which sets the load factor and the prescribed values, and no longer for
  `apply(p, f_full, f_ext, model)`. `solve::LoadControl` sets the load factor of every load
  case to p, or those of its combination to p times their coefficients, and a callable given
  to `solve::make_control` takes `(p, model)`. `solve::LoadScalable` also asks for
  `trial_load_factor()`.
- **Changes results.** `solve::DisplacementControl` holds the accepted load. It moves its
  target degrees of freedom and leaves the load factors as the run before left them, so a
  run under displacement control that follows a loaded one keeps that load. It set the load
  to p · `load_scale`, 0 by default, and such a run lost the load. With a
  `bc::LoadCombination` it also moves those cases to p times their coefficients. Its
  parameter `load_scale` is removed.
- **Breaking.** `NonlinearAnalysis` has no external force of its own. Its residual is
  `Model::assemble_residual`, and `external_force()` and the member `external_force` of its
  checkpoint are removed. The reference load of every incremental run is `Model::loads()`; in a
  run that followed another one it was the external force that the first run had left, which
  was zero after a displacement control without load. `solve()` without an incremental run
  applies the whole load, every load case at λ = 1. `LinearAnalysis` leaves the load factors
  of its solve accepted with its solution: 1 in every case, or those of its combination.
- **Changes behaviour.** A load added to a model after an analysis was set up reaches the next
  control step. The analysis read `Model::loads()` once, in its setup.
- **Changes results.** The dynamic residual has the inertia and the damping of an imposed
  motion, M_fc ü_D + C_fc u̇_D. A structure moved by its prescribed degrees of freedom, such as
  by several supports with their own records, received the elastic force of the motion alone.
  `bc::Prescribed` takes the optional histories `velocity` and `acceleration`, and the model
  derives by central differences, with the time step of the analysis, the ones that are not
  given.
- **Changes results.** The load of a uniform base excitation has the mass that couples the
  unknowns with the supports, M_fc ĝ_c, besides M ĝ. A consistent mass left out a sixth of the
  mass of the elements next to the base, an error of first order in their size, and the same
  motion imposed as a displacement gave another answer. A lumped mass has no such coupling and
  its results do not change.
- **Changes results.** `Model::set_lumping` is not ignored. `elem::Continuum`, `elem::Truss` and
  `xfem::Continuum` give for a lumped form the diagonal mass of `add_lumped_mass`, and
  `elem::Beam` and `elem::Shell` the lumped mass on the translations, where the five gave the
  consistent one. An element of a program that has the consistent mass alone keeps it, and the
  model logs a warning with the number of such elements.
- **Changes results.** `Domain::add_plane_faces` adds a face once. On a plane inside the mesh
  it added the face of each of the two cells, and a traction on the group acted twice.
- **Changes results.** `elem::Continuum::lumped_mass()` follows the rule of `add_lumped_mass`:
  on a cell where a row sum of the consistent mass is not positive it returns the scaled
  diagonal. It returned the row sums, zero or negative entries included. On the Lagrange
  cells of order 1 and 2 and on the linear simplex it returns what it did.
- **Breaking.** The analyses are constrained by the capabilities of their problem.
  `LinearAnalysis` asks for `solve::ResidualAssembling`, `StiffnessAssembling`,
  `HistoryCommitting` and `LoadScalable`; `NonlinearAnalysis` for `TangentAssembling`,
  `StateCheckpointing` and `LoadScalable`; `DynamicAnalysis` for `TangentAssembling`,
  `MassAssembling`, `StateCheckpointing` and `TimeDependent`. A problem that lacks one does
  not compile with the analysis, and the message names the capability. `Model` offers them
  all, so a program that solves models compiles as before.
- **Breaking.** `solve::HistoryCommitting` asks for the four operations of a state in two
  slots: `set_trial(u)`, `commit(u)`, `revert()` and `unknowns(u)`. It asked for `commit` and
  `revert`.
- **Changes behaviour.** `LinearAnalysis` forms its right-hand side as minus the residual of
  its problem at zero unknowns, so it solves with the actions in time of a model at the time
  that the model holds, as `NonlinearAnalysis` does. It read the loads of the model and its
  prescribed values alone. The numbers of a model without a pattern do not change. A model
  whose load cases are its only action (`Model::load_driven`) still gives its external force
  without evaluating its elements.
- **Changes behaviour.** A dynamic analysis of a model starts from the initial conditions of
  the pattern that the model holds (`Model::set_pattern`), without a call.
  `set_initial_displacement` and `set_initial_velocity` replace them.
- **Changes behaviour.** `NonlinearAnalysis` has `set_notifications`, as `DynamicAnalysis`, and
  its commit rule does not silence the step callback nor the observer. A program that used
  `solve::CommitRule::manual` with a step callback or an observer is notified of every
  accepted step, with the step as the trial state of the model, unless it calls
  `set_notifications(solve::Notification::off)`. `fe2::Analysis` silences a macro solver of
  either kind while a coupled step stays a trial.
- **Breaking.** `Model::assemble_M` and `Model::assemble_C(C)` exist only for an element type
  that assembles a mass (`elem::MassAssembling`). A model of an element without `add_mass`
  delivered a zero mass matrix and modelled `solve::MassAssembling`. It does not model it,
  and an analysis that needs a mass does not compile with it.
- **Breaking.** `Model::add_K` adds the linear stiffness and does not assemble the matrix, as
  `Model::add_K_T` and as a residual term. It called the final assembly. A caller that wants the
  finished operator calls `Model::assemble_K`, and one that adds into its own matrix assembles
  it.
- **Breaking.** `Model::assemble_mass` is `Model::assemble_M`, the name of the operation of
  `solve::MassAssembling`.
- **Breaking.** The vector parameters of the library say their space. Elements, residual terms,
  element criteria (`solve::ElementCriterion`, `FailureCriterion`, `PointDemand`), the patterns of
  `bc` and the readers of `io` take `petsc::DofField` where they took a `Vec`. The analyses,
  `solve::RegularizedNewton`, `solve::EnergyMinimizer`, the bordered Newton solver, the control
  laws (`solve::Control`) and the monitors take `petsc::Unknowns`, and `make_vector` returns a
  `petsc::OwnedUnknowns`. `Model::displacement`, `Model::prescribed` and `Model::loads` return a
  `petsc::DofField`. The concepts ask for the member with the handle type: a term, an element,
  a criterion or a control law that kept a raw `Vec` no longer models them, and `Model` rejects
  with a message an element whose `gather`, `fields`, `material_points`, `sections` or
  `section_snapshots` kept one. A vector made by a raw PETSc call enters the library through an
  explicit `petsc::Unknowns{v}` or `petsc::DofField{v}`.
- **Breaking.** `Model::commit` accepts the displacement with the history: the form on a field,
  `commit(petsc::DofField)`, writes `Model::displacement()` too, and `Model::revert` discards
  the trial displacement. An analysis with `solve::CommitRule::manual` leaves its solution in
  `Model::trial_displacement()`, and `Model::displacement()` shows committed states only.
  `fe2::BeamBridge` reads the trial displacement of the macro model.
- **Changes results.** `LinearAnalysis` commits its solution in the model. With a law without
  memory nothing changes. A law with memory has its history committed at the linear solution,
  where the analysis left the displacement in the model and the history untouched.
  `set_commit_rule(solve::CommitRule::manual)` keeps the solution as the trial state.
- **Changes behaviour.** After a dynamic run that diverged, and after a failed
  `NonlinearAnalysis::solve()`, `Model::displacement()` shows the last accepted state. It showed
  the state at which the run stopped. The failure callback of `NonlinearAnalysis` reads the
  failed iterate in `Model::trial_displacement()`.
- `petsc::DMLocalVector` converts to `petsc::DofField`. The analyses borrow their local work
  vectors through it everywhere, so the vector goes back to the DM also when an element throws.
- `fall_n::FiniteElement` is defined as an `elem::ResidualTerm` with the topology of a cell and
  `declare_dofs`. The types that modelled it still do.
- `LinearAnalysis`, `NonlinearAnalysis`, `DynamicAnalysis` and `solve::ArcLength` assemble the
  internal force and the tangent stiffness through `Model::add_internal_force` and
  `Model::add_K_T`. The four copies of the element loop are one, in `Model`, and the results
  do not change. `solve::ArcLength` and the right-hand side of `LinearAnalysis` now evaluate
  the elements in parallel, as the other two already did.
- `fe2::ContinuumLocal` registers the ties of its bars as one term of its model instead of two
  hooks of its inner analysis. Its results do not change.
- `rc::RebarTie`, `rc::DofTie` and `xfem::EnrichedRebarTie` are residual terms
  (`elem::ResidualTerm`), registered with `Model::add_term`. `add_internal_force(u_local,
  f_local)` adds into a local vector, `add_tangent` is now `add_K_T(u_local, K)`, and `add_K(K)`,
  `commit` and `revert` complete the protocol. The DM is no longer an argument: a tie keeps the
  one of the domain given to its `setup`. A constrained degree of freedom now receives its tie
  force in the local vector, as it does from an element, and the scatter to a global vector
  leaves it out as before.
- `<fall_n/LinearAnalysis.hh>`, `<fall_n/NonlinearAnalysis.hh>` and `<fall_n/DynamicAnalysis.hh>`
  no longer include `<fall_n/Model.hh>`, which they did not use: an analysis sees its problem
  through the capabilities of `<fall_n/solve/capabilities.hh>`. A program that names
  `fall_n::Model` after including only one of them now includes `<fall_n/Model.hh>`.

### Removed

- `fe2::Communicators`, which nothing read. `fe2::RankExecutor` takes the communicator that divides
  the local models.
- `elem::StructuralElement`. `fall_n::Element<3>` holds the frame and shell elements with the
  same members.
- The parameters `Space` and `Ndof` of `Model`, and its member `ndof`. A node has the unknowns
  that its elements declare (`Model::node(id).num_dofs()`).
- The hook of the constructors of `Model` that edited the domain before the numbering, and its
  type `dof_hook_type`. A program that needs an unknown that no element declares calls
  `model.dof_map().declare<Field>(node)` before `Model::setup()`.
- `Domain::node`, `node_p`, `nodes`, `bind_nodes`, `vertex_p` and the functions that rebuilt their
  tables, `mesh::Cell::node` and `bind_node`, and the header `<fall_n/mesh/DofStorage.hh>` with
  `mesh::DofStorage`, `SmallDofs`, `InlineDofs` and `DynamicDofs`. A node stores no index.
- The header `<fall_n/xfem/DofLayout.hh>`, with `xfem::DofLayout`, `is_enriched`, `num_node_dofs` and
  `enriched_component`. `DofMap::has`, `num_dofs` and `position` answer the same questions for any
  field. `xfem::enrich` takes the map of the model.
- `rc::RebarTie::add_ghosted_force`. `add_internal_force` adds into a local vector, which is
  what it did through a global work vector.
- `DynamicAnalysis::set_initial_conditions`, `nodal_displacement` and `set_density`. An analysis
  names no pattern, node or element. The initial conditions are those of the pattern of the
  model, a nodal value is read from `Model::displacement()` (`io::nodal_dof_value`), and the
  densities are set on the model (`Model::set_density`).
- The member alias `element_type` of the three analyses, and `LinearAnalysis::has_imposed_values`.
  The element type of a model is `Model::element_type`.
- `solve::ArcLengthControl`. As a control law it acted as load control, since it never updated
  its increment. `solve::ArcLength` solves for the load factor.
- `solve::ArcLength::set_reference_force` and `reference_force`. The load factor scales the loads
  of the model.
- The parameter `load_scale` of `solve::DisplacementControl`. A law that grows a load with the
  displacement takes a `bc::LoadCombination` of the cases that grow.
- `Model::K()` and the global matrix that `Model::setup` allocated and no analysis used. Each
  analysis owns its matrices. A program that assembled into it takes one from
  `Model::make_matrix()`.
- The hooks of the analyses: `set_residual_hook`, `set_global_hook` and `set_jacobian_hook` of
  `NonlinearAnalysis` and of `solve::ArcLength`, and `set_residual_hook` and `set_jacobian_hook`
  of `DynamicAnalysis`. A contribution that is not an element is a term of the model:
  register an `elem::ResidualTerm` with `Model::add_term` and every analysis evaluates it with
  the elements. In `DynamicAnalysis` such a term now enters the Jacobian before the mass and
  the damping are added, and no longer after them.

### Fixed

- **Changes results.** A local model under a corotational beam receives the deformation of the beam
  along its own axes. `fe2::sample_section` gave it on the current axes of the beam, turned by the
  rotation of the chord θ with respect to the block, so the shortening under an axial force N
  entered in part as shear, and the section forces carried a shear force near 0.7 N θ in a short
  prism that the beam did not have. With θ above 4·10⁻⁵ rad a `fe2::FaceRestraint` other than rigid
  was refused too. A beam with `kin::beam::SmallRotation` and `elem::TimoshenkoBeam` give the same
  bits. The two beams gain `reference_rotation()`, which `fe2::BeamInterpolable` now asks for in
  place of `rotation()`.
- **Changes results.** A Newton solve that stops because its step is small next to the solution
  (`SNES_CONVERGED_SNORM_RELATIVE`) no longer counts as converged. A trust region that shrinks its
  step without reducing the residual ended that way, and `NonlinearAnalysis`, `DynamicAnalysis`
  and `fe2::ContinuumLocal` accepted a state far from equilibrium. Now the attempt fails and the next
  profile, the bisection or the sub-steps follow. `solve::ResidualAcceptance` admits such a stop
  below a limit of the residual with its new flag `step_size`. `fe2::NewtonLimits::step_rtol` is
  new, 10⁻¹² as in `solve::Profile`, where the local models had the 10⁻⁸ of PETSc.
- `Domain::add_cell` with a local node ordering takes the nodes to the order of the reference cell, so
  the position, the Jacobian and the output files of the cell agree. An ordering that is not a
  permutation is a usage error. The constructor of `mesh::Lagrange`, `mesh::Serendipity` and
  `mesh::Simplex` with an ordering is gone.
- `xfem::Continuum` rejects a cell that is not a hexahedron. It computed with the natural cube of one.
- The array `steel_stress_ratio` of the bar files of `fe2::ContinuumLocal` divides by
  `fe2::LocalSpec::rebar_fy`, which nothing read. It divided by 420, the default of that field.
- The `.pvd` collections of the cracks and the bars of `fe2::ContinuumLocal` and `fe2::XfemLocal` list
  the files of each time as its parts, with `io::vtk::PvdWriter::add_parts`. A reader showed one of
  them.
- The mesh file of a model with Lagrange cells of 4 or more nodes per axis, or with unequal counts,
  joined the wrong nodes. `io::vtk::ModelExporter` writes such a cell as the linear cells between
  its nodes.
- **Changes output.** `io::vtk::ModelExporter` keeps each value on its integration point in a model
  whose materials do not all report the same fields. The plastic strain, the damage, the cracks and
  the accumulated history were written one after another without the points that lack them, so they
  slid to other points of the file. A point without the field now holds 0, and 1 in the closure
  flag of a crack. A model of one law gives the same file.
- **Changes output.** `io::vtk::ModelExporter` writes the plastic strain of the Ko–Bathe plane-stress
  law as ε_xx, ε_yy and γ_xy. The law reports the six components of the solid, and the exporter
  wrote them all in an array of three, so the values of a point spread over its neighbors in the
  file and in the nodal fields.
- `io::vtk::ModelExporter` accepts a mesh whose node ids have gaps, as `Domain` allows. It took the
  id of a node as its position in the file.
- **Changes results.** A `DomainError` of a material inside a dynamic step does not change the
  time step of the run. PETSc answered it by itself with a quarter of Δt, up to ten times, and the
  steps after it kept that Δt.
- **Changes results.** `DynamicAnalysis::restore` puts back the acceleration too. It restarted
  the integrator, which estimated the acceleration again, so with numerical dissipation (a
  spectral radius below 1) the run after a restore was not the run that followed the
  checkpoint. A two-scale run is affected at every step: `fe2::Analysis` restores its macro
  analysis at each staggered iteration and at each cutback, and `solve::adapt_steps` restores
  the analysis at a cutback. With the default radius 1 the acceleration cancels in the method and
  the results do not change.
- **Changes output.** After `revert()`, a corotational `elem::Beam` and a corotational shell give in
  `rotation()` the frame of the accepted configuration, and the beam its `length()` too. They gave
  the frame of the rejected trial until the next evaluation, which `io::vtk::FrameExporter` and
  `fe2::BeamBridge` read.
- `Domain::add_plane_faces` works in a mesh of solids and bars. A bar that ended on the plane made
  the call fail, so the range had to leave the bars out.
- `DynamicAnalysis::solve` after `step()` integrates to its end. The single step left a budget of
  steps in the TS, and `solve` returned true at once without integrating.
- **Changes results.** The SNES driver of `fe2::ContinuumLocal` reads the current bond options of
  its bars. It kept a copy made when the model was built, so a later `set_options` reached the
  regularized driver and not this one. Both drivers now evaluate the model through
  `Model::assemble_residual` and `Model::assemble_K_T`. A program that never replaces the bond
  options after the first solve gets the same numbers.
- **Changes results.** `DynamicAnalysis` accepts a step with the prescribed values of the time
  of the step. The residual of a generalized-alpha integrator is evaluated at a stage time,
  the middle of the step for the default integrator, and the step was committed with the
  prescribed values that the last evaluation left: the accepted displacement, every output
  and the history of the materials held the prescribed degrees of freedom half a step back.
  Only a run with `set_prescribed_function` or a `bc::Pattern` with prescribed values that
  change in time is affected. A base excitation given as an acceleration is not.
- **Changes results.** `io::DamageTracker` gives its criterion `Model::displacement()`, the
  field of the degrees of freedom with the prescribed values in it. It gave the vector of
  unknowns of the step, which has another layout as soon as a degree of freedom is fixed, so a
  criterion that read the displacements or the strains of an element through that vector read
  other entries, some of them past its end. The ranking of `solve::PointDemand` does not
  change: its demand is part of the state of the points. `solve::pause_on_damage` already
  gave the displacement of the model. The two vector types do not let the mix compile.
- An output file that cannot be written is no longer lost in silence. Every writer of `io` creates
  the folder of its file and throws `fall_n::Error` of kind `io`, with the name of the file.
  `NodeRecorder::write_csv` and `FiberRecorder::write_hysteresis_csv` returned as if they had
  written, `io::vtk::write_grid` and the `.vtp` blocks did not look at the outcome, and
  `io::vtk::PvdWriter` logged an error. `io::vtk::write_point_fields` returned `false` and now
  returns nothing. What is written along a run logs a warning and does not stop it: the snapshots
  of `io::vtk::Recorder` and those of `fe2::ContinuumLocal`, whose `write_output` gives the reason
  in `fe2::VtkReport::status` with `written` false.

### Known limitations

The page "Known limitations" of the documentation has all those of this version. Of the ones of
0.1.0, these are gone:

- A model lives on one MPI rank.
- `Domain` stores each coordinate twice.
- `solve::ArcLength` is experimental.
- `xfem::EnrichedRebarTie` and `xfem::RebarBridge` act on the crack plane 0 only.
- A cell added with a local node ordering has a position that disagrees with its Jacobian.
- `xfem::Continuum` does not check that its cell is a hexahedron.
- The yield ratio of the bars in the VTK files of the local models divides by a fixed 420.
- The `.pvd` collections of the cracks and the bars of a local model show one of the files of each
  time.

These are new:

- A two-scale analysis with an `fe2::XfemLocal` writes no restart file.
- The diagonal mass of a cut `xfem::Continuum` moves a separated part with an inertia that is off by
  a fraction of the mass of the cut cells.
- `transfer_state` does not pass the variables that a failure criterion of a program keeps while its
  demand is zero.

## [0.2.0] - 2026-12-28

An internal version, the tag `v0.2.0`, with no release page.

The materials are rebuilt around the state of a material point: the pair of its strain and its
internal variables α. A law keeps no state, a `Material` is its law, and the points that a
material makes keep the state. The release has no compatibility aliases for the names of 0.1;
`docs/guides/migrate-materials.md` lists what a program and a law change. On the reference
toolchain the stresses, the tangents and the internal variables of every law of the library keep
the bits of 0.1.

### Added

- `mat::ConstitutiveLaw`, the concept of a law. A law declares its `space_type` and, when it has
  them, `variables_type`, `measures_type`, `trial_data_type` and `host_context_type`, and offers
  `respond(const mat::LawInput<Law>&, mat::LawOutput<Law>&) const`, which reads the strain and
  the committed variables, writes the stress, the next variables and, when asked, the tangent,
  and returns a `mat::LawStatus`. It writes only into its output. `mat::LinearizableLaw` adds
  `linearize`, which gives the tangent from the trial that `respond` solved.
- `mat::State<Space, Variables>`, the pair of a strain and the internal variables.
- `mat::MaterialPoint<Space, PointsType>`, a point of a material outside any element:
  `stress(k)`, `tangent(k)`, `commit(k)`, `revert()`, `strain()`, `set_strain`,
  `initial_tangent()`, `variables()`, `set_variables`, `takes_variables()` and
  `named_fields()`. `Material::point()` gives it over the set with the law erased, the
  default. `mat::LawMaterial::point()` and the `point()` of a section give it over their typed
  set, where `variables()` returns the internal variables by their type and `law()` the law.
- `mat::LawMaterial<Law>`, the material with the type of its law visible, and
  `mat::PointBlock<Law, StoragePolicy>`, its set of points, which evaluates the law without a
  virtual call. `mat::Block<Space>` is the set with the law erased. The concepts
  `mat::TypedMaterial` and `mat::MaterialPoints` describe them.
- The storage policies `mat::TwoSlots`, `mat::OneSlot` and `mat::NoSlots` of the internal
  variables of a point, with the concept `mat::StateStorage`, and `Material::with_storage` to
  choose one by hand.
- A law reads what lies outside its point through `host_context_type`. A source given next to
  the law computes it from a `mat::HostPoint` when the points are made, `Material{law, source}`,
  so an element knows nothing about contexts. The source is optional: a material without one
  gives every point the neutral context of its law.
- `mat::BandLength`, the width of the band over which a softening law spreads its fracture
  energy, as a host context. `mat::KoBathe3D`, `mat::KoBathePlaneStress`,
  `mat::CyclicCrackBand3D` and `mat::FixedCrackBand3D` read it, so one material serves a mesh
  with cells of several sizes. Without a source they use the band of their parameters, `lb_mm`
  and `band_width`, as before.
- The band sources `mat::LargestSideBand`, `mat::EquivalentSideBand` and `mat::AxisBand`, which
  measure the mesh cell of the point. Each takes the length of a length unit of the mesh in the
  length unit of the law, with no default.
- `mesh::largest_side`, `mesh::equivalent_side` and `mesh::extent_along`, lengths that describe
  the size of a cell.
- `mat::StrainLimit`, the criterion of a uniaxial point that measures its strain against a limit
  in tension and another in compression, and `mat::Envelope`, the criterion with memory that
  follows any other and keeps the largest demand that it gave at an accepted increment. The
  envelope is part of the state of the point, so a checkpoint keeps it.
- A criterion of a point may declare a name, a member `name`. `mat::criterion_name` reads it,
  the sets of points give `demand_name(i)` with `demand(i)`, and `mat::FiberSample` carries the
  demand of its fiber and the name of its criterion.
- `solve::PointDemand`, the criterion of an element that gathers the demand of the criteria of
  its fibers, with the name of the governing one as the trigger label. It also gathers the
  demand of the material points of every element that models `elem::DemandReporting`: a
  continuum element, a bar, a shell or a `fall_n::Element`, which forwards the demand of the
  element it holds with `demand(i)` and `demand_name(i)`.
- `solve::ElementCriterion`, the concept of a criterion of one element type, with `name()` and
  `evaluate(element, index, u_local)`. `solve::pause_on_damage` and `io::DamageTracker` take
  any such criterion of the element type of their model, so they serve a model of continuum
  elements, and a criterion of the user needs no base class.
- `rc::make_section(spec, rc::OnsetStrains)` for a column and for a beam: the section whose
  cover, core and bars carry the envelope of their strain demand.
- `mat::PointCriterion`, a failure criterion with variables of its own. `material.with(criterion)`
  gives the same material with the criterion at each of its points. Its variables advance on a
  commit and return with a checkpoint.
- `mat::check_law`, which checks along a strain path of the caller the rules of a law that the
  compiler cannot check, listed in `mat::LawRule`: the same input gives the same bits, the
  outputs do not depend on what they held, a commit gives one state whatever was evaluated
  before it, `linearize` gives the tangent of `respond`, the tangent is the derivative of the
  stress, and one law object gives the serial bits when several threads use it.
- `mat::FieldSink`. A law exports a field by writing it under a name in
  `fields(variables, sink)`. A name of the named record `mat::FieldSnapshot` writes that field,
  and any other name is free.
- `mat::SectionLayout<Space, Closure, Maps...>`, the fiber section as a material without state,
  built with `mat::make_section<Space>(closure, fibers...)`. A section holds one or more
  families of fibers. Each family has its map (`mat::AxialFibers` for the fibers of a beam), its
  fiber space and its fibers, `mat::SectionFiber<Map>` with `place`, `material` and `role`.
- `mat::ProblemLaw<Law, Problem, Solver>`, a law answered by solving a local problem.
- `elem::Continuum`, `elem::Truss`, `elem::Beam`, `elem::TimoshenkoBeam`, `elem::Shell` and
  `xfem::Continuum` take the type of the set that keeps their points as a last template
  parameter, `mat::Block` of their space by default. `Model{domain, law}` deduces elements whose
  points have the type of the law.
- `points()` of an element gives the set of its points, and `material_points(u)` a range of
  views of them at a displacement (`elem::HostedPoint`, `elem::HostedSection`).
- `fe2::ContinuumLocal::point_snapshots()`, the point snapshots of every element of a local
  model at its current solution.
- The bar `elem::Truss<Dim, NNodes, KinematicPolicy, PointsType>` takes a kinematic
  formulation, a `kin::truss::Formulation`. `kin::truss::SmallStrain` is the default and gives
  the results of 0.1. `kin::truss::Corotational`, `kin::truss::TotalLagrangian`,
  `kin::truss::Logarithmic` and `kin::truss::UpdatedLagrangian` follow the motion exactly, with
  the geometric stiffness, for space trusses, cables and snap-through. A formulation of another
  library is a struct with `is_linear` set to false and `measure(at)`, which takes the stretch
  of the axis as a `kin::truss::Stretch` and returns a `kin::truss::Measure`.
- A bar gives views of its material points, `material_points(u)`, and `cell()`.
  `Model{domain, material, area}` makes one bar per line cell, and the constructor behind it
  serves any element that takes arguments after its cell and its material.
- The example `examples/space_truss` and its tutorial: a truss of three bars followed with the
  corotational bar up to nine tenths of its limit load, against the closed form.
- `mat::KoBathe3DOptions::tangent`, the tangent that the Ko–Bathe laws give, and the constructor
  `mat::KoBathePlaneStress(f'c, options)` with the query `options()`.
- `docs/guides/migrate-materials.md`, and the decision records 0016 to 0021.

### Changed

- **Breaking.** `fall_n::Material<Space>` is the law without state: `point()`, `points(n)`,
  `points(n, host)`, `initial_tangent()`, `with(criterion)` and `operator==`. It no longer acts
  as one point. Two materials are the same material when one is a copy of the other.
- **Breaking.** The word state names the pair of strain and internal variables, and the internal
  variables are called variables. A law declares `variables_type`. The types of the laws are
  `mat::KentParkVariables`, `mat::MenegottoPintoVariables`, `mat::PlasticVariables`,
  `mat::J2Variables`, `mat::DamageVariables`, `mat::KoBatheVariables3D`,
  `mat::KoBatheVariables`, `mat::CyclicCrackBandVariables`, `mat::FixedCrackBandVariables` and
  `mat::IsotropicVariables`, and an element has `set_variables` and `takes_variables`. The
  histories of the interface laws of `xfem` follow: `xfem::CohesiveCrackVariables` and
  `xfem::SlipVariables`, the member `variables` of `xfem::CohesiveResponse` and
  `xfem::SlipResponse`, and `xfem::next_cohesive_variables`, which was
  `advance_cohesive_state`.
- **Breaking.** The ten laws of the library offer `respond`. Kent–Park, Menegotto–Pinto, the
  two crack-band laws, `mat::KoBathe3D` and the laws without internal variables also offer
  `linearize`, and `mat::KoBathe3D` keeps the data of its trial for it, so its tangent costs
  no second solution of the point. J2 plasticity, the finite-strain damage laws and
  `mat::KoBathePlaneStress` give their tangent through `respond`. The laws without internal
  variables keep `stress(k)`, `tangent(k)` and `tangent()`.
- **Breaking.** An element keeps the points of all its integration points in one set and stores
  no strain in them: the strain of a point is the kinematics of the displacement that the reader
  passes. `material_points(u)` replaces `material_points()`.
- **Breaking.** The constructors of the elements take a material, `mat::TypedMaterial`, by
  constant reference.
- **Breaking.** `rc::add_patch`, `rc::add_bars` and `rc::make_fibers` take materials, one per
  kind of fiber, and not factories. The fibers of a section that received the same material are
  evaluated together.
- **Breaking.** `mat::FieldSnapshot::plastic_strain` holds its components by value,
  `mat::VoigtComponents`, and `elem::PointRecord` gains `extra`, the fields of free names.
- **Breaking.** `xfem::Continuum::Checkpoint::points` is the set of points of the element, and
  a `Checkpoint` is not default constructible. `xfem::RebarBridge` keeps a
  `mat::MaterialPoint`.
- **Breaking.** `fe2::reconstruct_3d_stress` takes a set of sections and a station.
- `elem::Continuum::reported_stress_input` and `Element::point_snapshots` throw a usage error
  without a displacement, with every kinematic policy.
- A continuum element that commits at the displacement of its last evaluation accepts the
  trials of its points without evaluating kinematics or laws.
- `mat::KoBathe3D` gives its secant and consistent tangents from the trial that `respond`
  solved, without solving the point again.
- `mat::Plasticity::print_parameters` and `operator<<` of the Ko–Bathe laws print parameters
  only.
- **Changes results.** `strain()` of a point returns the strain of its last `commit` or
  `set_strain` for every law. In 0.1 a law without internal variables kept the strain of the
  last `set_strain`. No stress or tangent changes.

### Changed (output)

- **Changes results.** A bar is read as any other element. `Element::point_snapshots`,
  `Element::field_snapshots`, `Model::snapshot`, `fe2::ContinuumLocal::point_snapshots()` and
  the file of `io::vtk::write_point_fields` gain the points of the bars of a model, with the
  axial strain and stress in the first component. In 0.1 a bar gave none. The means of the
  report of a local model, `avg_stress`, `avg_strain`, `num_points`, `E_eff` and `G_eff`, stay
  on the points of the concrete, as they were.
- The cloud of `io::vtk::ModelExporter` and the file of `io::vtk::write_point_fields` hold one
  array per field that a law writes under a free name, called `qp_` and the name, with 0 at a
  point that does not write it. The exporter writes them with `FieldSet::full`, after the
  arrays that it already wrote, and does not project them to the nodes.

### Removed

- `solve::MaxStrain` and `solve::FirstNonlinearity`, the criteria that read the strains of the
  fibers by their role. The limits belong to the materials: `mat::StrainLimit` on each material
  and `solve::PointDemand` for the element give the same ratios, fiber by fiber.
  `solve::OnsetStrains` is `rc::OnsetStrains`. The trigger label of an element is the name of
  the criterion of its governing fiber, and no longer tells tension from compression.
- The envelope of `io::DamageTracker`: `peak_ranking()` is gone and `current_ranking()` is
  `ranking()`. The largest demand of a run is kept by the points whose material carries
  `mat::Envelope`, and `top_elements()` reads the ranking of the last evaluated step.
- `io::DamageTracker::criterion()`. The tracker keeps its criterion as the demand of one
  element, whatever its type, and no longer as a `solve::FailureCriterion`.
- The form of a law of 0.1: the members `stress(k, α)`, `tangent(k, α)` and `commit(α, k)`,
  their overloads on `kin::Measures`, the internal variables that a law kept for itself with
  `stress(k)`, `tangent(k)`, `commit(k)`, `state()` and `set_state`, and `state_type`.
- `<fall_n/mat/Law.hh>` with `mat::Law`, `mat::LinearLaw`, `mat::InelasticLaw`, `mat::DrivenLaw`,
  `mat::InjectableLaw`, `mat::ShareableLaw`, `mat::Stateful`, `mat::Committing`,
  `mat::InitialTangentLaw` and `mat::initial_tangent`. The concepts of a strain and its stress
  are in `<fall_n/mat/ConjugatePair.hh>`.
- `mat::DeformationLaw` and `mat::DrivenDeformationLaw`. `<fall_n/mat/DeformationLaw.hh>` is
  `<fall_n/mat/make_strain.hh>`.
- `mat::Instance` and its aliases (`mat::ElasticMaterial3D`, `mat::J2Material3D`,
  `mat::InelasticMaterial`, `mat::HistoryMaterial`, `mat::RingMaterial`,
  `mat::TimoshenkoMaterial2D`, `mat::TimoshenkoMaterial3D`, `mat::MindlinShellMaterial`), with
  `<fall_n/mat/Instance.hh>`.
- `mat::ElasticUpdate`, `mat::InelasticUpdate`, `mat::ProblemUpdate` and the concept
  `mat::StressUpdate`, with `<fall_n/mat/StressUpdate.hh>`.
- `<fall_n/mat/StrainStorage.hh>` with `mat::LastStrain`, `mat::TrialStrain`, `mat::StrainRing`,
  `mat::StrainHistory` and `mat::HistoryState`.
- `fall_n::MaterialRef` and `fall_n::MaterialConstRef`, and the alias `mat::StateRef` of
  `mat::AnyRef`, which the signatures now name.
- The verbs of a point on `Material`: `stress`, `tangent`, `commit`, `revert`, `strain`,
  `state`, `set_state`, `can_set_state` and `field_snapshot`. A point of the material has them.
- `mat::FiberSection`, `mat::FiberSection2D`, `mat::FiberSection3D`, `mat::Fiber`,
  `mat::FiberPosition`, `mat::SectionReport` and `mat::FiberSampledLaw`, with
  `<fall_n/mat/FiberSection.hh>`.
- `elem::MaterialPoint` and `elem::MaterialSection`, the points that owned their law, with their
  headers.
- `Model::update_strains`, `Element::update_strains` and the concept `elem::StrainUpdating`.
  An element of another library that stored strains in its points computes them when it is read.
- `Truss::material()` and `Truss::materials()`, and `xfem::Continuum::bind_points()`.
- `KoBathe3D::set_tangent_mode` and `KoBathePlaneStress::set_tangent_mode`: the tangent is
  chosen in the options given to the constructor. The field `tangent` of
  `rc::detail::KoBatheConcrete` is in its `options`.
- `mat::Plasticity::yield_stress()` and `hardening_modulus()` without the variables.

## [0.1.0] - Unreleased

The version of the release candidates `v0.1.0-rc.1` to `v0.1.0-rc.3`, which was not released.
This section compares it with the research snapshot tagged `campaigns-2026-09`, which the
frozen branch `master` also holds. Results computed with the snapshot are reproduced by building
that tag, not this version.

### Added

- The public headers live in `include/fall_n/`, with one directory and one umbrella header per
  namespace (`util`, `petsc`, `optim`, `math`, `gauss`, `geom`, `mesh`, `bc`, `kin`, `mat`,
  `rc`, `elem`, `xfem`, `solve`, `io`, `fe2`) and `fall_n/fall_n.hh`, which includes the root
  headers and every umbrella except those of `optim`, `rc`, `xfem` and `fe2`.
- An installable CMake package: `find_package(fall_n 0.1)` provides the header-only target
  `fall_n::fall_n`, which carries the MPI, PETSc, Eigen and VTK requirements.
- `fall_n/version.hh`, with the macros `FALL_N_VERSION*` and `fall_n::version()`.
- `fall_n/Error.hh`: `fall_n::Error`, derived from `std::runtime_error`, whose `kind()` is one
  of `fall_n::ErrorKind` (`input`, `usage`, `unsupported`, `io`, `petsc`, `domain`).
  `petsc::Error` and `fall_n::DomainError` derive from it.
- `util::log`, the message log of the library, at level `warning` on standard error by
  default.
- `petsc::Session`, which initializes PETSc for a program and finalizes it only if it
  initialized it.
- Class template argument deduction for a `Material` built from a law, for a `Model` built
  from its domain and a material, a law or elements, and for the beam bridge and the coupled
  model of `fe2`.
- `Model::commit(u)` and `Model::revert()`, which commit or revert the state of every element.
- `fe2::ConjugateLocal`, a local model that wraps another one and passes it either the macro
  face kinematics or a curvature inferred from the macro bending moment.
- `fe2::Downscaling::mixed` of `fe2::ConjugateLocal`, with `fe2::MixedOptions`: the macro axial
  force and shear forces are controlled through the translations of face B, whose rotations
  stay the macro ones. It is meant for one-way coupling.
- `fe2::FaceRestraint`, the field `restraint` of `fe2::ContinuumLocalOptions`: the end faces of
  the continuum block stay plane and are rigid along both transverse section axes (the
  default), along one of them or along none, so that a face need not restrain the lateral
  expansion of the block.
- `fe2::BeamBridge::set_span` with `fe2::BlockSpan`: a local block may take the part of a beam
  element between two stations instead of the whole element.
- `rc::aci_modulus`, `rc::nsr10_modulus` with `rc::Aggregate`, and `rc::bar_modulus_MPa`: the
  elastic modulus of concrete after ACI 318-19 and NSR-10 and that of reinforcing bars, next
  to `rc::kent_park_modulus`.
- A two-line softening branch of the XFEM cohesive law, `xfem::CohesiveSoftening::two_line`,
  by default the curve of Petersson (1981). The linear branch is unchanged.
- An option of `bc::Accelerogram::from_knet` that removes the constant offset of K-NET and
  KiK-net counts. By default the counts are read as they are.
- `NonlinearAnalysis(model, prefix)`, which gives the solver a PETSc options prefix.
- Output schemas: each output family carries `"schema": "fall_n.<family>/1"`, and its labels
  come from one table per enumeration.
- Programs in `examples/` that build a model in code, check the result against a reference
  and write a CSV file.
- Reference benchmarks in `bench/`: the solid patch test of MacNeal and Harder, a
  manufactured solution of 3D elasticity with the observed orders of Hex8, Hex20 and Hex27,
  and the simply supported plate of MITC4 and MITC9 against the Navier series. Each program
  prints its table, writes a CSV file and compares it with the `reference.csv` of its
  directory; with `FALL_N_BUILD_BENCH` and `BUILD_TESTING` on, CTest runs it as
  `bench.<name>` with the label `bench`.
- A CTest suite labeled by cost (`unit`, `integration`, `slow`) and by namespace, and compile
  checks of the combinations that the library rejects.
- The documentation site, built with Doxygen and Sphinx, and the CMake target `docs` that
  builds it when `FALL_N_BUILD_DOCS` is `ON` and both programs are found.
- `io::reaction(model, node)`, the internal force assembled at the degrees of freedom of a
  node, which reads a support reaction without the order of the degrees of freedom of an
  element. The examples `rc_column_cyclic`, `fe2_column` and `xfem_notched_beam` read their
  base shear and plate load with it.
- `rc::FaceBars` and `rc::place_bars(const FaceBars&)`: bars spaced evenly along the faces of
  a rectangular section, a given number on each face with the corners counted on both. The
  example `fiber_section` places its eight bars with it.
- `mat::KentParkParameters::ft = 0`, concrete without tension: zero stress and the residual
  tangent at every positive strain, also with a softening length or a rounded peak. The
  example `fiber_section` passes it instead of f_t = 10⁻⁶ f'c.
- A cycle count per amplitude level in `bc::cyclic_displacement`, `bc::cyclic_segment_count`
  and `bc::cyclic_step_count`, one by default. The example `rc_column_cyclic` drives its two
  cycles per drift level with it.
- `solve::Start` and a third argument of `NonlinearAnalysis::begin_incremental` and
  `solve_incremental`: `solve::Start::converged` starts an incremental run from the
  displacement that the model holds, so a run continues a preload from its equilibrium;
  `solve::Start::zero`, the default, keeps u = 0. The example `rc_column_cyclic` applies its
  axial load in a first run and its drift cycles in a second one.
- `mat::uniaxial_stress`, which loads a 3D material point in uniaxial stress along x: it
  solves the five other strain components that make their stresses vanish by Newton's method
  on the tangent of the point and returns the strain, σ_xx and the condensed tangent
  dσ_xx/dε_xx in a `mat::UniaxialReport`. The example `material_point` drives its Ko–Bathe point
  with it.
- `mat::Instance::set_state(α)` and `mat::Instance::revert()`, and `state()` on `Material`,
  `MaterialConstRef`, `MaterialRef` and `elem::MaterialPoint`, which returns the committed
  internal variables as the `mat::StateRef` that `set_state` takes. An instance of a driven law
  accepts an injected state whether or not the law has a `set_state` of its own.
- `mat::CrackRecord::area` and `mat::CrackRecord::max_separation`: the crack area that an XFEM
  surface point stands for and its history κ' = max(κ, δ_eff), filled by
  `xfem::Continuum::crack_records`. `xfem::cohesive_dissipation(p, kappa)` gives the energy per
  unit area that the cohesive envelope has dissipated at the history κ. The example
  `xfem_notched_beam` sums its dissipated energy with them.

### Changed

- Every namespace, type, function and member follows one naming norm
  (`docs/dev/style.md`). The snapshot names have no compatibility aliases.
- Programs include `<fall_n/...>`. The headers of the snapshot under `src/` are gone.
- An element accepts a kinematic formulation through a concept that checks the members the
  element calls: `kin::Formulation`, `kin::beam::Formulation` and `kin::shell::Formulation`.
- Every exception that the library throws is a `fall_n::Error`, and its message starts with
  the qualified name of the function or class that throws. Code that caught
  `std::invalid_argument`, `std::logic_error` or `std::out_of_range` from the library catches
  `fall_n::Error` or `std::runtime_error` instead.
- Laws are built from their parameter structures, such as `mat::KoBatheParameters` from
  `mat::KoBatheSpec`. Their default constructors are gone.
- `mat::KoBathe3D` reads its numerical settings from `mat::KoBathe3DOptions` instead of
  environment variables and macros. A build that defines the macros of the snapshot fails on
  purpose.
- `Model::setup()` runs once, and a later call does nothing. `LinearAnalysis::solve`,
  `NonlinearAnalysis::setup`, `DynamicAnalysis::setup` and `set_initial_*`, and
  `solve::ArcLength::setup` call it. A load added before `setup()` is queued, and `setup()`
  adds the queued loads in the order of the calls.
- `fix(node)`, `fix(where)` and `prescribe(where, values)` replace the constraint functions of
  the snapshot, a plane is selected with `bc::OnPlane`, and `bc::Pattern::fill_initial` sets
  the initial conditions. After `setup()`, `fix` and `prescribe` change values only.
- The PETSc options of the user (command line, `PETSC_OPTIONS`, `.petscrc`) apply on top of
  the primary solver profile of `NonlinearAnalysis` and `DynamicAnalysis`. Fallback profiles
  are written without them. The library no longer writes the global options database, except
  that with PETSc 3.24 or later it stages the ASM subdomain settings of a profile there during
  the setup that creates the subdomain solvers and restores the database afterwards. The inner
  solvers carry prefixes: `local_` for local models and `predictor_` for the tangent
  predictor.
- `NonlinearAnalysis` and `DynamicAnalysis` share one step-size interface, `time_step()` and
  `set_time_step()`. A two-way FE² step over `DynamicAnalysis` cuts the macro step when a
  local model fails, as it does over `NonlinearAnalysis`. **Changes results** only when a local
  step fails.
- `elem::FrameBuilder` builds `elem::MITC4` shells by default. Their stiffness agrees with that
  of the shell they replace to 1e-10.
- Analysis objects cannot be moved. A local model can.
- `mat::Plasticity` accepts only the compositions that its closed forms cover: the von Mises
  criterion, associated flow and a yield function with unit slopes. `mat::FiberSection`
  accepts beam spaces only. Other compositions fail to compile.
- An inelastic law is shared between instances only when no commit can change it. A shared
  law whose internal variables live in the law fails to compile.
- `bc::Accelerogram::from_knet` takes its options in `bc::KnetOptions`. The scale keeps the
  default of the snapshot, 0.01, which turns the gal of a K-NET file into m/s², and
  `from_knet(path, scale)` takes the scale alone. A header value that is not a number throws
  a `fall_n::Error` of kind `input` instead of the exception of `std::stod`.
- `Domain::build()` throws when `PETSC_COMM_WORLD` has more than one rank. The snapshot
  assembled the whole model on every rank.
- The consistency Newton solve of the plastic return converges relative to the yield stress,
  so its iteration count no longer depends on the stress unit.
- The data members of `mesh::Lagrange`, `mesh::Serendipity`, `mesh::Simplex` and
  `mat::StateRef` are private. Their accessors (`id()`, `coords()`, `as<T>()` and the others)
  remain.
- `mat::Instance::law()` is read-only and `set_state` is the one way to replace the internal
  variables of an instance. `instance.law().set_state(α)`, which changed nothing that the
  instance reads, no longer compiles.
- `mat::KoBathe3DOptions` holds two groups, `crack` and `stabilization`. The second takes the
  fields of the former `mat::CrackStabilization`, and the threshold angle of multi-directional
  cracking is the `std::optional` `crack.angle_deg`. `mat::KoBathe3D` and
  `mat::KoBathePlaneStress` take the whole options, `KoBathe3DOptions::paper()` by default for
  the plane law, as before.
- The bases `geom::LagrangeBasis` and `geom::SimplexBasis` evaluate `shape_function(i, ξ)` and
  `shape_derivative(i, j, ξ)` at a point, as `geom::SerendipityBasis` and the cells do, instead
  of returning a callable.
- The linear solver of `solve::bordered::NewtonOptions` is the group `ksp` (`type`, `pc_type`,
  `rtol`, `atol`, `max_iter`, `reuse_pc`).
- `fe2::ContinuumLocal` takes the directory of its VTK files from `fe2::VtkOptions::directory`,
  `"."` by default, instead of a constructor argument.
- `fe2::RuntimeOptions` holds the seed cache in `seeds`, a `std::optional<fe2::SeedCache>` set
  by default, and adaptive activation in `activation`, a `std::optional<fe2::ActivationRule>`
  empty by default whose thresholds are `std::optional` values.
- `xfem::SurfaceTangent` is declared in `xfem`, no longer inside `xfem::ContinuumOptions`.
- The template parameters that receive a policy are named after their role:
  `mat::Instance<LawType, StoragePolicy>`, `KinematicPolicy` of the shell elements and
  `CriterionPolicy`, `HardeningPolicy`, `FlowPolicy`, `YieldPolicy` and `ReturnPolicy` of
  `mat::Plasticity`. The Doxygen pages group the policy classes by family.
- Renamed: `solve::AdaptiveSteps` to `solve::StepSizing` (with `set_step_sizing` and
  `step_sizing()` of `NonlinearAnalysis`), `xfem::RebarTie` to `xfem::EnrichedRebarTie`, the
  query `material_tangent_mode()` of `mat::KoBathe3D` and `mat::CyclicCrackBand3D` to
  `tangent_mode()`, the fields `sigma_o_max` and `tau_o_max` of `elem::PointSnapshot` to
  `peak_normal` and `peak_shear`, and the DMPlex point of `petsc::local_dof`,
  `petsc::global_dof` and `rc::DofPair` to `plex_id`, `anchor_plex_id` and `slave_plex_id`.
- `xfem::Continuum::crack_records` and `xfem::Continuum::gather` are `const`. `crack_records`
  reads the stored cohesive states and creates none, a point without a state reading the virgin
  history κ = 0, `gather` reads the DOF indices from the nodes at every call, and `cut_report`
  computes the sampled side volumes of a plane once.
- **Changes results.** In `rc::make_section`, `rc::ConcreteTension::ft_ratio = 0` gives concrete
  without tension (f_t = 0 to `mat::KentParkParameters`), and a negative ratio throws a
  `fall_n::Error` of kind `input`. In the snapshot a ratio of 0 or less selected the Kent–Park
  default f_t = 0.10 f'c; only programs that passed such a ratio compute other numbers.

### Changed (output)

- Output labels are `snake_case`, with one fallback label, `unknown`, and integers that
  encode a choice are written as labels. In particular the VTK profiles of local models are
  `full` and `compact` instead of `debug` and `minimal`, the keys of the XFEM manifest use
  underscores instead of hyphens, a crack plane without a declared origin is written
  `unspecified` instead of `legacy`, the traction measures are `nominal` and `dual_work`
  instead of `reference_nominal` and `audit_dual`, and nodal columns are named
  `node_<n>_<ux…rz>` instead of `node<n>_dof<d>`.
- The Kent–Park branch code in `history_state_code` is 0, 1, 2 or 3, with 3 for tension
  instead of 4.
- The solution mode of `mat::KoBathe3D` before any update is `mat::KoBatheMode::virgin`,
  written `virgin` instead of `predictor_only`, like `mat::KentParkBranch::virgin`.
- The library prints nothing by itself. Diagnostics go through `util::log` in the format
  `fall_n <level> [<source>]: <text>`, and the functions that print on purpose take a
  `std::ostream&`, `std::cout` by default. The step traces and the final reports of the
  analyses, trackers and recorders appear with `util::set_level(util::Level::info)`.
- `Model::setup` logs one warning for a model that holds an element with the corotational
  continuum formulation. `util::set_level(util::Level::error)` silences it.
- The step report reads the SNES, line search, KSP and PC types and the SNES tolerances back
  from PETSc. For a profile without a line search it shows the type that the SNES stores
  instead of an empty string.
- The field snapshots of the Ko–Bathe laws no longer carry the five `no_flow` diagnostics,
  which nothing produced, and the tables of the local models lose their five `no_flow`
  columns.
- Messages and printed descriptions name the classes of the release: the start and end lines
  of `io::Progress`, `io::FiberRecorder`, `io::PeakTracker` and `io::vtk::Recorder`, the
  first line that `operator<<` writes for `mat::KoBathe3D` and `mat::KoBathePlaneStress`, and
  the heading of `mat::Plasticity::print_parameters`. So do the `static_assert` texts of
  `elem::Truss`, `io::vtk::FrameExporter` and the other classes that check their template
  arguments.
- The labels of `fe2::Station`, `fe2::DualForm` and `fe2::LocalFamily` are `snake_case`:
  `face_b`, `total_secant`, `managed_xfem`, `continuum_kobathe_hex20` and
  `continuum_kobathe_hex27` instead of `face-b`, `total-secant`, `managed-xfem`,
  `continuum-kobathe-hex20` and `continuum-kobathe-hex27`. They and the labels of
  `fe2::Downscaling`, `fe2::DualAnchor` and `fe2::CellKinematics` come from label tables that
  `tests/data/schema.txt` lists. `fe2::history::Direction::both` is written `bidirectional`
  instead of `bidirectional_audit`.
- The CSV files that `fe2::XfemPatch` writes have the layouts `fall_n.csv.xfem_cells/1` and
  `fall_n.csv.xfem_planes/1`, whose columns `tests/data/schema.txt` lists. Three columns of
  the cell volumes are renamed: `sampled_positive_volume`, `sampled_negative_volume` and
  `positive_volume_error` instead of `reference_positive_volume`,
  `reference_negative_volume` and `positive_volume_relative_error`.
- The VTK files of the local models of `fe2` start with `local_` instead of `nlsub_`:
  `local_<site>_step_<n>` for the files of a step and
  `local_<site>_{mesh,gauss,cracks,rebar}.pvd` for the collections.
- The messages of `fe2::ContinuumLocal` name the `local model` of an element instead of a
  `SubModel`, and two error messages of `fe2` say local model instead of sub-model.
- The profile `solve::Profile::newton_gmres_asm` gives its KSP the options prefix `asm_`
  instead of `fall_n_asm_`, so its subdomain options are `-asm_sub_ksp_type`,
  `-asm_sub_pc_type` and the like. The PC holds the subdomain settings under the name
  `asm_subdomain_options` instead of `fall_n_asm_subdomain_settings`, and a subdomain solver
  that received them carries `asm_subdomain_configured` instead of
  `fall_n_asm_subdomain_configured`.

### Removed

- Members that repeated another one or that nothing used: `mat::Instance::C()` and
  `shared_relation_handle()`, `mat::KoBathe3D::consistent_tangent()` and
  `crack_stabilization()`, `mat::CyclicCrackBand3D::uses_consistent_tangent()`,
  `Model::ImposedValueUpdate`, `solve::PredictorOptions::enabled` (the kind `Predictor::none`
  is the switch), and `fe2::Analysis::last_converged()` and `local_subproblem_runtime()`.
- The public `mat::Instance::algorithmic_state()`; `state()` reads the internal variables and
  `set_state` writes them. The concept `mat::RevertingSite`, which no law modeled.
- The concepts `bc::NodeSelector` and `mat::MemoryPolicyFor`, which constrained nothing.
  `Model::fix` and `Model::prescribe` check a selector with `std::predicate`, and
  `mat::MemoryPolicyFor` was another name of `mat::StrainStorage`.
- `ModelState::NodeValues::velocity`, which `Model::snapshot()` never filled: a model holds no
  velocity.
- `kin::shell::Corotational` as a formulation of the public surface: a shell element that names
  it fails to compile (see Known limitations).
- The observers `io::ElementRecorder` and `io::EnergyRecorder`. The first recorded the elastic
  properties of a section, which do not follow its state, and the second wrote an external work
  that was always zero.
- The support tables, route records and taxonomy of formulations and analyses, their maturity
  and evidence enumerations, the element family tags and the assembly policies
  (`DirectAssembly`, `CondensedAssembly`).
- The laws `OrthotropicBimodularConcreteProxy`, `OrthotropicBilinearConcreteProxy`,
  `TensileCrackBandDamageConcreteProxy3D` and `ComponentwiseKentParkConcrete3D`, with their
  instance aliases.
- `solver_config`, which wrote the global PETSc options database.
- The CMake target `fall_n::multiscale_api`. The target is `fall_n::fall_n`.
- `header_files.hh` and every include path under `src/`.
- The four-node shell element of the snapshot, `ShellElement`. `elem::MITC4` replaces it.
- `fe2::SubModelSolver`, with `fe2::PenaltyOptions` and `fe2::PenaltyMode`: a one-shot solve
  of a local domain under end-face displacements, which rebuilt its model at every call and
  no coupling analysis used. The persistent local models, such as `fe2::ContinuumLocal`,
  replace it.
- The aliases `ConstitutiveHandle` of `Material` and `mat::ConstitutiveSite` of
  `mat::Instance`. Programs name `Material` and `mat::Instance`.
- The Green–Lagrange option of the truss element, which no path reached. The truss element is
  small-strain.
- The factories of the trust-region, nonlinear GMRES, quasi-Newton, nonlinear conjugate
  gradient, Richardson and Anderson profiles. Such a profile is written as a `solve::Profile`
  aggregate.
- The Ko–Bathe options `Softening::constant_slope`, `anchor_ft` and `anchor_cap_ratio`, which
  the solution process of the source model does not have.
- The research drivers, studies and scripts, with their environment variables. They remain in
  the tag `campaigns-2026-09` and the branch `master`.
- `tools/gen_data.py`, which wrote a synthetic accelerogram under the name of a recorded one.
  The ground-motion tests read the synthetic records of `tests/data/records/` or generate
  their signal at run time.
- `fe2::SiteSample` loses `rotation_y`, `rotation_z` and `top_rotation`, which the patch never
  imposed (the loaded face rotates by L κ from the curvatures). `fe2::LocalVariant` stored
  curvatures in them, and in the snapshot the patch interpolated them without reading them.
- `fe2::PatchSpec` loses the fields that nothing read: `boundary_mode` (with
  `fe2::BoundaryMode`), `z_over_l`, `warm_start_required`, `output.section_point` and
  `output.xi`. `fe2::XfemPatch` always imposes the affine section map on the loaded face.
- `fe2::LocalVariant::Checkpoint` loses `patch` and `transition`. For the continuum
  alternatives `patch()` and `last_transition()` return a default `fe2::PatchSpec` and
  `fe2::Transition`, which only a restore could change.

### Fixed

- **Changes results.** A continuum element evaluates its law (Ko–Bathe 3D, plane Ko–Bathe,
  J2) with the history that its instance committed. The snapshot evaluated it from the virgin
  state at every step.
- **Changes results.** `Material::tangent()` without a strain,
  `mat::FiberSection::initial_tangent()` and the initial stiffness K_0 of beams, shells and XFEM
  elements are those of the virgin point. This moves Rayleigh damping built on K_0.
- **Changes results.** The Ko–Bathe laws follow the solution process of their source: the
  secant moduli, the compression coordinates, a crack decided on the integrated stress, one
  crack per direction, the crack as an added strain and a continuous stress. The plane law
  condenses the 3D law. Uniaxial compression now peaks at f'c (the snapshot had no peak and
  reached 1.7 to 2.9 f'c at a strain of −0.006), and tension peaks at f_t after any
  compression (up to 5.9 f_t before).
- **Changes results.** The hydrostatic return of Ko–Bathe 3D is solved in z = e_p^(1−s).
  Results move by about 1e-8 relative.
- **Changes results.** The plane Ko–Bathe law returns the secant tangent below its peak. Only
  the iterations change.
- **Changes results.** In the mode `mat::Tangent::central_fd`, `mat::KoBathePlaneStress`
  condenses the central differences of the 3D stress before it symmetrizes them, so its
  tangent is the symmetric part of the derivative of the plane stress. The snapshot condensed
  the symmetrized 3D differences, which departs from it by up to 1.4 % past the peak, where the
  3D derivative is not symmetric. Only this mode changes, not the default secant tangent, and
  only the iterations.
- **Changes results.** The modes `mat::Tangent::forward_fd` and `central_fallback` of
  `mat::KoBathePlaneStress` also condense the differences of the 3D stress before they
  symmetrize them, as `central_fd` does. The snapshot condensed the symmetrized 3D differences,
  which in the forward mode departs from the symmetric part of the plane-stress derivative by up
  to 1.4 % past the peak. The fallback mode changes only where it keeps the difference columns,
  where it now equals `central_fd`. Neither mode is the default, and only the iterations change.
- **Changes results.** A local Newton solve of a material that reaches its iteration limit
  with a large correction raises `fall_n::DomainError`, so the global solver cuts the step
  instead of accepting the point. The return of the plane Ko–Bathe law uses a bracketed Newton
  method that also converges on softening branches steeper than the elastic line.
- **Changes results.** The plastic return of a cracked point of the Ko–Bathe laws repeats until
  it settles. It stopped after 50 repetitions, which refused strains that the return reaches
  with more of them, among them the strain of an accepted state: the local model of `fe2`, the
  VTK export and `Model::snapshot` then raised `fall_n::DomainError` on a converged step. A
  strain that settled within 50 repetitions keeps its result bit for bit.
- **Changes results.** The plastic strain of a step of a cracked point of the Ko–Bathe laws is
  solved together with its cracks. The return repeated on the excess that each pass left and
  kept the multiplier of every pass, so the flow of a pass stayed when a later one relieved the
  concrete between the cracks, as a crack that opens or closes does. The point then ended
  inside its surfaces, with more plastic strain than one return from the state that starts the
  step gives, and the stress depended on the order of the passes. The multipliers are now
  those of one return from that state: a step that flows leaves the point on its surfaces, and
  a continuation of the step keeps flowing. A point without cracks keeps its result bit for
  bit. Where the solve finds no solution, which a trial strain far from the state of the step
  can be, the return repeats as before.
- **Changes results.** The plastic return of the Ko–Bathe laws keeps the flow that a step
  gathers before the hydrostatic plastic strain reaches the onset of the confinement of the
  uniaxial or the biaxial failure curve. The fits of the source start at the onset with an
  unbounded slope, and the stress of a trial strain jumped by several MPa where a point
  crossed it, so that the Newton iteration of a model alternated between the two sides. A
  step that does not cross an onset keeps its result. The plane-stress law takes up to 400
  evaluations, before 100, to find its normal strain.
- **Changes results.** The cracks of a point of the Ko–Bathe laws are solved together. A crack
  is open or closed by the traction that the other cracks leave on its plane, where before
  each crack was released after the ones that formed earlier and by the traction of the
  concrete without it. The stress no longer depends on the order of the cracks, which moved
  it by up to f_t, and no longer jumps where one crack of several closes. The shear across a
  crack follows its opening along the whole closure instead of rising within a strain window
  of 4·10⁻⁵ around it; `stabilization.closure_strain` is now the least width of that ramp. A
  point with one crack keeps its normal response.
- **Changes results.** Kent–Park concrete in tension unloads and reloads an open crack along
  the chord to the origin, carries no stress while the crack is open, and keeps f_t at the
  rounded peak.
- **Changes results.** Menegotto–Pinto steel measures the excursion ξ = |ε_pl − ε_0| / ε_y as
  Filippou et al. (1983) do. At a material point the tangent after reversals is up to 7 %
  lower and the dissipated energy 16 % lower.
- **Changes results.** The virgin branch of Menegotto–Pinto steel follows the curve from the
  origin. The snapshot stayed elastic up to f_y and jumped by 3.4 % of f_y at first yield.
- Menegotto–Pinto steel stays finite with a2 = 0, and every parameter of a default-constructed
  law starts at zero.
- **Changes results.** `mat::FixedCrackBand3D` turns the history of the uncracked axes with the
  second crack.
- **Changes results.** The shear gate of `mat::CyclicCrackBand3D` reads the crack normal by
  the same rule at evaluation and at commit, so committing a converged state no longer changes
  its shear stress.
- **Changes results.** J2 plasticity in the uniaxial space is solved in uniaxial stress, and
  the plane space, which it did not handle, fails to compile.
- **Changes results.** The plastic strain of J2 plasticity in 3D stores engineering shear
  strains.
- **Changes results.** `mat::RadialReturn` gave a stress off the yield surface for a
  hardening modulus that varies. It accepts linear hardening only, and `mat::NewtonReturn`
  handles the other laws.
- **Changes results.** The backtracking line search of the local Newton solvers of the
  materials applies the Armijo sufficient-decrease test and never returns an untested step.
- **Changes results.** The finite-difference Jacobian of the plastic return scales its step
  with the multiplier and never evaluates a negative multiplier.
- **Changes results.** The finite-strain damage law returns the damage that the evaluated
  strain produces. The snapshot returned the stress one step behind.
- **Changes results.** A damage driver that receives a strain object sees the deformation
  gradient F = (I + 2E)^(1/2) instead of F = I.
- The damage problem records the history of a step in which the damage does not grow.
- `mat::Plasticity` and the hyperelastic models built with `from_E_nu` reject elastic
  constants and hardening moduli that give no response (ν outside (−1, 1/2), E ≤ 0,
  3G + H ≤ 0) when they are built.
- **Changes results.** `math::Tensor4::contract` takes the engineering shear of the strain.
  It returned every shear stress halved.
- Two instances built from one shared inelastic law no longer share its history.
- `MaterialRef` assignment no longer swaps raw bytes, `MaterialRef::cref()` views the same
  instance instead of a destroyed copy, and a copied Gauss field record views its own plastic
  strain.
- `elem::Truss::fields` copies the plastic strain of the law into `PointRecord::plastic_strain`
  and points the view of the record at the copy, as `elem::Continuum` does, so the record of a
  bar outlives the bar. It viewed the state of the law.
- `mat::FiberSection` with the Euler–Bernoulli 2D space integrates its bending moment.
- **Changes results.** Rectangular sections use one torsion constant, that of Roark's
  formulas, everywhere. G·J of square reinforced-concrete sections grows by 14.2 %.
- **Changes results.** The two-node corotational beam, the default of `elem::FrameBuilder`,
  uses the consistent formulation of Crisfield in 2D, with a rotation that stays continuous
  past π, and that of Battini and Pacoste in 3D, with incremental triads, deformational
  rotations from the logarithm map and the full tangent. The snapshot did not divide its
  P-delta stiffness by the length, had the wrong sign of the 2D chord rotation and lacked terms
  of the tangent.
- **Changes results.** Element matrices enter PETSc in row order. The snapshot added every
  matrix of the parallel assemblers and of the stiffness injectors, except the XFEM ones,
  transposed. Newton iterates and step cuts change where an element tangent is not symmetric,
  and converged solutions do not.
- **Changes results.** The transverse shear of the MITC shells is correct on elements that are
  not rectangles (two indices of the Jacobian were transposed).
- **Changes results.** The internal force of the MITC shells includes the drilling penalty
  that their stiffness includes.
- The consistent mass of `elem::Beam` and of `elem::Truss` uses a Gauss–Legendre rule that
  integrates NᵀN exactly when the rule of the cell has fewer points than that, so a reduced
  stiffness rule no longer gives a singular mass. **Changes results** only for such a cell.
  `elem::Truss::consistent_mass()` returns the mass of the bar.
- **Changes results.** The drilling spring of the MITC shells is a fraction of the largest
  diagonal entry of the in-plane rotations, so it scales with the units like the rotational
  stiffness it is. The largest diagonal entry of all degrees of freedom mixed translations
  [F/L] with rotations [F·L], and the spring depended on the unit of length.
- **Changes results.** The assumed-shear weights of the MITC9 shell are indexed like its tying
  points. Four of six were crossed.
- **Changes results.** The MITC16 shell ties its transverse shear at the 4-point Gauss
  positions across its direction, as Bucalem and Bathe (1993), instead of at ±1 and ±1/3.
- **Changes results.** The corotational continuum and its XFEM route build B from the rotated
  gradients R ∂N/∂X, so the nodal force is ∫ R σ̂ ∂N_I/∂X dV. The snapshot computed
  ∫ R σ̂ Rᵀ ∂N_I/∂X dV.
- **Changes results.** The stress that a continuum with the updated Lagrangian formulation
  reports (model state, Gauss point VTK, element snapshots) is σ of the current
  configuration. The snapshot evaluated the law at the Almansi strain read as Green–Lagrange,
  which gave NaN with neo-Hookean laws.
- **Changes results.** The Gauss–Radau weights for 6, 8, 9 and 10 points and nodes for 10
  points, and the Gauss–Lobatto nodes for 10 points, hold their exact values rounded to double.
  The differences are up to 2.1e-15.
- **Changes results.** A surface traction loads only the translations of each node. On nodes
  with rotations or enriched coefficients the snapshot read past the force vector.
- **Changes results.** Nodal loads and initial conditions set only the translations of a node
  that also carries rotations. A piecewise-linear time function keeps the order of points with
  the same time.
- **Changes results.** The condensed section tangent that a continuum local model returns to
  the macro scale carries the length of the local span. The snapshot returned it divided by
  that length, which was exact only for spans of unit length.
- **Changes results.** The condensed section tangent of a local model with bond-slip
  reinforcement uses the tangent of the bond-slip law.
- **Changes results.** The tangent of an `rc::DofTie` tie whose anchor or slave DOF is
  constrained adds α on the diagonal of the free DOF, the derivative of the force α g that the
  tie adds there. The snapshot added no tangent for such a tie. Only the Newton iterations
  change, not the converged solutions.
- **Changes results.** `rc::RebarTie::setup` takes the cell kind of the host from `grid.hex`
  and no longer has the parameter `order`. Its default, hex27, tied the bars of a hex20 grid
  with the triquadratic basis, whose face- and body-centre nodes have no DOFs there, so the
  ties did not follow a rigid motion of the host.
- **Changes results.** The symmetric part and the spectral floor of the section tangent are
  evaluated into new matrices. The snapshot read a matrix while overwriting it.
- **Changes results.** The floors of the two-way FE² tangent regularization
  (`fe2::Regularizer::spectral_floor`, `blend_spectral` and `secant_column`) act on the
  tangent scaled by the initial stiffness of each component, D^(−1/2) T D^(−1/2), and so do
  not depend on the units. The snapshot compared EA with EI and GJ against an absolute minimum
  of 1.
- **Changes results.** The spectral floor counts as zero every eigenvalue of the scaled
  symmetric part below 64 ε times its scale and raises it to the floor whatever its sign. The
  snapshot raised an exact zero or not depending on the rounding of the eigenvalue solver.
- **Changes results.** With `fe2::DualAnchor::applied_strain` at `fe2::Station::face_b`,
  `fe2::ConjugateLocal` shifts the resultants by the face-B tangent times the whole motion of
  face B that the remap takes away, its rotation and its translation, g (D_B,1 − (L/2) D_B,4)
  by columns. A shift of g D_B,1 alone left the moment of a boundary-reaction local model off
  by g (L²/4) kGA and its shear off by g (L/2) kGA.
- **Changes results.** With `fe2::DualAnchor::applied_strain`, `fe2::ConjugateLocal::resultants`
  returns the forces of `response`, the anchor shift included. It returned the resultants before
  the shift, so the two calls disagreed.
- `fe2::ConjugateLocal` no longer passes a section of 0 × 0 to the wrapped model when it reads
  the local moment itself. Without a positive `ConjugateOptions::width` and `height`, the inner
  corrections of `fe2::DualForm::incremental` with `max_solves > 1` throw a `fall_n::Error` of
  kind `usage` at construction, and so does a `commit()` of the dual operator that no
  `response()` preceded.
- The checkpoint of `fe2::ConjugateLocal` holds its commit rule, and `restore` sets that rule on
  the wrapper and on the wrapped model when it differs from the rule in force. The inner
  corrections of `fe2::DualForm::incremental` applied a stale rule to the wrapped model after
  such a restore. **Changes results** only after a restore that changes the commit rule.
  `ConjugateLocal::commit_rule()` reads the rule.
- **Changes results.** The tangent of the active set of the XFEM cohesive law includes the
  stirrup shear floor that its traction includes.
- **Changes results.** `xfem::Continuum` places the quadrature points of a crack surface in its
  cell with tolerances relative to the size of the cell instead of absolute lengths, so a cell
  far from the origin or in a large unit of length keeps all of them. A point that still cannot
  be placed is counted by `xfem::Continuum::dropped_surface_points` and reported once through
  `util::log`. Such points were dropped with their weight and no trace, and the crack area came
  out short.
- **Changes results.** The tangent of `xfem::Continuum` under `kin::TotalLagrangian` and
  `kin::UpdatedLagrangian` includes the initial-stress stiffness, in the standard and in the
  enriched columns, as that of `elem::Continuum` does. Only the iterations change, not the
  converged solutions.
- **Changes results.** The force cap of the bounded-slip law of `xfem::RebarBridge`
  (`xfem::evaluate_slip_law`) is a perfectly plastic limit whose history follows the capped
  force, so an unloading leaves the cap along the elastic stiffness. The history kept the slip
  of the uncapped return mapping, and the force stayed at the cap through part of the
  unloading.
- **Changes results.** The step of the finite-difference cohesive tangent of `xfem::Continuum`
  (`ContinuumOptions::SurfaceTangent::fd`) scales with the root mean square |u_e|/√n of the
  element DOFs and keeps `min_h` as its only absolute floor. The snapshot floored that scale at
  1, so the step was at least `h_rel` = 10⁻⁶ in the unit of length, which in metres is
  comparable to the separation at peak traction of concrete and crossed the peak of the law.
- **Changes results.** The sampled side volumes of a cut cell of `xfem::Continuum`, which
  correct its Gauss weights and fill `CutCellReport::reference_volume`, count a sample in the
  band |φ| ≤ `ContinuumOptions::cut_atol` half to each side, as the Gauss points do. The
  snapshot counted every sample with φ ≥ 0 on the positive side, so a plane through a layer
  of samples gave that whole layer to the positive side.
- `xfem::EnrichedRebarTie::setup_longitudinal_bars` takes the half-width `cut_atol` of the band of the
  plane, 10⁻¹² by default, and gives it to the Heaviside values of the bar and host nodes.
  Passing the `ContinuumOptions::cut_atol` of the host elements puts a bar node near the plane
  on the side that the host gives it. The snapshot used the band 10⁻¹² whatever the band of
  the host.
- `xfem::Continuum::restore` throws a `fall_n::Error` of kind `usage` for a checkpoint with
  another number of bulk material points, such as one of an element with another integration
  rule, and leaves the element as it was. The snapshot kept the bulk points of the element in
  silence and took the cohesive states of the checkpoint.
- The finite-difference cohesive tangent of `xfem::Continuum` falls back to the frozen tangent
  only on a `fall_n::DomainError`. The snapshot caught every exception, which hid PETSc and
  usage errors.
- **Changes results.** The continuation engines commit converged steps only. The snapshot
  committed a step that did not converge and was not retried.
- **Changes results.** The line search of the bordered Newton solvers applies the Armijo
  sufficient-decrease test.
- **Changes results.** `LinearAnalysis` moves nonzero prescribed displacements to the
  right-hand side, so they are imposed, and solves with a direct LU factorization by default.
- `LinearAnalysis` keeps one set of PETSc objects across solves and does not commit a linear
  solve that did not converge.
- **Changes results.** Fixing a node that already had some of its degrees of freedom
  constrained fixes all of them.
- A second call of `Model::setup()` no longer adds the constraints again. Constraining another
  degree of freedom after `setup()` throws, instead of being recorded and ignored by the
  solution. `set_prescribed` and `queue_prescribed` throw before `setup()` and on a degree of
  freedom without a constraint, instead of reading out of bounds or writing to a free degree.
- A `Model` built on a domain that is not built, and a continuum element (`elem::Continuum` or
  `xfem::Continuum`) whose cell has no integration point, throw instead of reading out of
  bounds.
- The MSH reader rejects missing mandatory sections, unsupported cell types and malformed
  numbers.
- `override_tangent`, `override_forces`, `clear_overrides` and `has_override` of `elem::Beam`
  and `elem::TimoshenkoBeam` throw a `fall_n::Error` of kind `usage` for a section index past
  the end of the element. They threw `std::out_of_range`, and the `noexcept` members
  `clear_overrides` of both elements and `has_override` of `elem::Beam` ended the program.
- `elem::Beam`, `elem::TimoshenkoBeam` and `elem::Shell` check the topological dimension and the
  number of nodes of their cell when they are built and throw a `fall_n::Error` of kind `usage`
  for a cell that does not fit, as `elem::Truss` does. They read past the nodes of the cell.
- An exception thrown inside a PETSc callback is reported to PETSc as an error instead of
  crossing C code. Every PETSc return code of the library is checked in every build type,
  except in destructors and move assignments, which discard it, and in `petsc::local_dof`,
  `petsc::global_dof` and `petsc::Session::running`, which return −1 or false when a call
  fails. The snapshot dropped the codes of many calls, in `solve::ArcLength`,
  `NonlinearAnalysis` and the continuum local model of `fe2` among others.
- `fe2::Analysis` accepts `OpenMPExecutor` only for local models declared thread safe
  (`fe2::thread_safe_local`). Local models that build PETSc objects raced on PETSc.
- A local pass of `fe2::Analysis` under `OpenMPExecutor` has no data race of its own. The
  restore of a seed no longer advances a counter shared by the sites, and one thread at a time
  reads the macro model, whose sections store their last evaluation. The seeds that
  `fe2::SeedCache::capacity` evicts are those of the serial run.
- The crack report fills `max_current_opening`, the largest current opening, which was 0, and
  keeps it apart from the largest opening reached. The continuum and XFEM use one criterion.
- The structural VTK exporter writes the displacement of the surface and section blocks of
  `elem::TimoshenkoBeam`, which held unrelated values.
- Fiber section snapshots carry the section modulus E = Σ E_f A_f / Σ A_f and the shear
  factors, which were 0. This fills the VTK array `elastic_stress_xx` of the `surface` and
  `sections` blocks of fiber sections.
- **Changes results.** `fe2::XfemLocal::revert()` returns to the committed state: the patch
  takes back its displacements and cohesive histories of the last commit, and the boundary
  sample, response, material history, crack summary and driving data become those of the
  commit. In the snapshot it put the current state back onto itself and changed nothing.
- **Changes results.** The check that `fe2::XfemLocal` reports with its finite-difference
  tangent compares the diagonal secant of the patch with the differences. In the snapshot it
  compared the finite-difference tangent with itself, so its gaps were zero and its verdict
  always accepted.
- **Changes results.** The loaded face of the patch of `fe2::XfemLocal` moves along the patch
  axis by ε₀ L, the axial strain of the control times the patch length, so the axial strain of
  the patch is the strain of its response and the finite-difference tangent has an axial
  column. In the snapshot the face took the relative axial translation of the two element
  ends: a perturbation of ε₀ did not move it, the axial column was zero and the completion
  put E·A in its place.
- **Changes results.** The default cohesive fracture energy of `fe2::XfemPatch`, in MN and m,
  is 1.0e-4 MN/m (0.10 N/mm), so the linear softening ends at an opening of 0.067 mm. In the
  snapshot it was 0.10 MN/m, a thousand times the fracture energy of concrete, with a final
  opening of 67 mm.
- **Changes results.** In the shear compliance modes of `fe2::XfemPatch` (`shear_dual` and
  `resultant_dual`) driven by `fe2::XfemLocal`, the lateral translation of the loaded face
  follows the sign of the macro shear: `SiteSample::base_shear` holds −V_z, the shear along
  the patch x axis. In the snapshot it held the magnitude √(V_y² + V_z²), so the translation
  did not reverse in cyclic loading.
- **Changes results.** `fe2::XfemLocal` takes the relative translation of the element ends to
  the patch frame through the axes of the element (x = −z, y = y and z = x of the beam),
  whatever the VTK placement. In the snapshot the mechanical boundary read the output flag
  `PatchSpec::output.global`: it used the axes of the VTK placement when the flag was set and
  the global axes otherwise.
- **Changes results.** `fe2::XfemPatch::solve_sample(sample)` solves for `sample`, which
  becomes the pending boundary until a solve converges. In the snapshot, once any sample had
  been applied, the solve went to the sample of the last `apply_sample` while the response
  and the report were built from `sample`.
- `fe2::XfemPatch::restore`, and through it `fe2::XfemLocal::restore`, throw a
  `fall_n::Error` of kind `unsupported` for a checkpoint of another build of the patch model,
  such as one taken before a crack-plane activation, and leave the patch as it was. In the
  snapshot such a restore copied elements that pointed into the destroyed domain and vectors
  of the former numbering (a PETSc size error and a crash).
- `fe2::XfemPatch::restore` throws a `fall_n::Error` of kind `unsupported` for a checkpoint
  with a model part when the patch has no model, and leaves the patch as it was. In the
  snapshot it rebuilt the model with a virgin bulk and crack state, so the displacements and
  cohesive histories of the checkpoint were lost while the flags said initialized and
  accepted.
- **Changes results.** The material-history key of a section sample of `fe2::XfemLocal`
  holds ξ = 2 z/L − 1 of the station, the section centroid y = z = 0 and the point index 0.
  In the snapshot it held z/L in `xi` and in `z` and the site index in `site_index`, against
  the definitions of `fe2::history::Key`, which a history transfer compares by position.
- **Changes results.** `fe2::XfemLocal::crack_report()` is the crack summary of the patch. In
  the snapshot, when the patch had no crack, it reported one crack, with the curvature damage
  proxy min(1, max|κ|/0.010) as its damage, whenever that proxy was positive.
- **Changes results.** A seed crack plane of `fe2::XfemPatch` that falls on a node level of
  the mesh moves to the middle of the next cell, with the levels of the grid. In the snapshot
  the test assumed uniform levels k/nz: on a graded mesh (`bias_power` > 1) a plane on a
  level stayed there, and a plane at r nz integer off the levels moved by 0.5/nz.
- The VTK snapshot of `fe2::XfemPatch` and `fe2::XfemLocal` writes no observation bars at the
  minimal output level, which promises the mesh only; its report counts the visible crack
  records in `num_visible`, which stayed 0, and lists the current-configuration mesh and
  points of `Placement::both` in the new `VtkReport::current_mesh_path` and
  `current_gauss_path`.
- The observation bars of the VTK output of `fe2::XfemPatch` carry the strain imposed on the
  patch, (ū_z / L, κ_y, κ_z) of the last boundary written on the loaded face. In the snapshot
  the moment-controlled modes recomputed the curvature after the solve with the updated
  secant, so the bars did not show the imposed curvature.
- **Changes results.** The torsion entry of the section tangent of `fe2::XfemLocal` is G J,
  with J the St-Venant torsion constant of the rectangle that the other rectangular sections
  use (`geom::Rectangle`), instead of G (I_y + I_z). A retried patch solve reports the
  severity of its own control increment; in the snapshot it reported that of the previous
  step.
- `mat::LinearElastic3D` throws a `fall_n::Error` of kind `input` for a Poisson's ratio outside
  (−1, ½), from its constructor and from both `build_tangent` overloads, as J2 and the
  hyperelastic laws do. In the snapshot it built D without the check and divided by zero at
  ν = ½.
- **Changes results.** `Element::point_snapshots` places the integration points of a plane
  element at z = 0 and puts their shear σ_xy and γ_xy in the last Voigt entry, and so does the
  point cloud that `io::vtk::write_point_fields` writes from it. In the snapshot it read a
  third coordinate past the end of the two-dimensional point and wrote the shear as σ_zz.
- `Model::apply_surface_traction` called before `setup()` waits with the nodal loads, and
  `setup()` adds it in call order, so `loads()` holds what the same calls after `setup()` give.
  `Model::snapshot()` throws a `fall_n::Error` of kind `usage` before `setup()`. In the
  snapshot both read or wrote the vectors that `setup()` creates and crashed.
- `elem::Truss::internal_force` and `K_T` throw a `fall_n::Error` of kind `usage` for an element
  vector of the wrong size, as `commit` does; in the snapshot they returned an empty result,
  which an assembly added as nothing. `elem::Continuum::can_set_state` is true only when every
  material point accepts `set_state`; it asked the first point alone.
- `Model::set_density` and `DynamicAnalysis::set_density` with a density map throw a
  `fall_n::Error` of kind `usage` when the elements do not name the physical group of their
  cell (`elem::Grouped`), and `elem::Beam` names it through `group()`. In the snapshot such
  elements, `elem::Beam` among them, took the default density without notice.
- `elem::MaterialPoint::integration_point()` is null before `bind`. In the snapshot the pointer
  had no initializer and held whatever the storage held.
- `elem::Continuum`, `elem::Beam`, `elem::TimoshenkoBeam`, `elem::Shell` and `elem::Truss`
  read their DOF indices from the nodes at every call. In the snapshot they kept the indices
  of their first query, so a query made before `Model::setup()` had numbered the degrees of
  freedom, `dofs()` for example, left the element on unnumbered indices, and the first `gather`
  wrote that cache from a const member, a race between concurrent first calls.
- `NonlinearAnalysis` and `DynamicAnalysis` assemble an element held by `fall_n::Element` or
  `elem::StructuralElement` that lacks the local kernel (`gather`, `internal_force`, `K_T`,
  `dofs`) through its `add_internal_force` and `add_K_T`; the new `evaluates_kernel()` of the
  handles, and `elem::evaluates_kernel`, tell which elements have it. In the snapshot the
  handles answered the kernel calls of such an element with empty results, and the element
  added no force and no stiffness.
- **Changes results.** A model of `fall_n::Element` handles recomputes the strains of the
  material points behind them (`Model::update_strains`, which the analyses and `restore` call),
  and `Model::snapshot()` reports those points through `Element::point_snapshots`. In the
  snapshot both skipped the handles, so the stored strains kept their last commit and the
  state held no material points. Among the outputs that move are the point means of the solve
  reports of `fe2::ContinuumLocal` (`avg_stress`, `avg_strain`, `max_von_mises`, `E_eff`,
  `G_eff`), its volume-average comparison operator and the point fields of its local models,
  read after a solve and before the commit.
- `math::LagrangeBasis1D` and `geom::SerendipityBasis::shape_derivative` state their index
  preconditions to the optimizer with `std::unreachable()`; the values they return do not
  change. In the snapshot GCC 15 reported `-Warray-bounds` at -O3 in every program that
  evaluates the shape derivatives of a Lagrange cell or of the three-node serendipity line, on
  code paths that only an index out of range reaches. `mesh::Lagrange::shape`,
  `mesh::Lagrange::node_point`, the points that `mesh::Cell` passes to its cell type and the
  finite-difference tangent of `mat::KoBathe3D` state theirs where GCC 16 reports the warning.

### Known limitations

- **Corotational shell.** The geometric stiffness of `kin::shell::Corotational` is a
  tension-only heuristic whose units do not match the element tangent. A shell element that
  names it fails to compile; use `kin::shell::SmallRotation`. A consistent linearization is
  planned for 0.2.
- **Corotational continuum.** `kin::Corotational` is experimental and unverified. Each use
  warns at compile time, and `Model::setup` logs a warning for a model that holds such an
  element.
- `solve::ArcLength` is experimental and has a minimal test.
- `xfem::Continuum` beyond small strain is experimental.
- `xfem::EnrichedRebarTie` and `xfem::RebarBridge` act on the enriched degrees of freedom of plane 0
  only. In an element with several crack planes a bar is tied to, or bridges, the first plane.
- `xfem::Continuum` supports hexahedral cells only: the sampling of the side volumes of a cut
  cell and the inverse map of its crack surface work in the natural cube [−1, 1]³. The cell
  kind is not checked.
- A model lives on one MPI rank: the DMPlex is not distributed, and `Domain::build()` throws
  with more than one rank. Distribution is planned for 0.2.
- `Domain` stores each coordinate twice.
- The degree-of-freedom section spans the whole DMPlex chart, cells included, to work around a
  defect of `PetscSectionSetConstraintIndices` in PETSc up to 3.24, which indexes its storage
  with the point instead of its offset from the start of the chart.
- The section tangent that a continuum local model returns to the macro scale is the
  condensed stiffness in chord coordinates (face B relative to face A, over the span length),
  not the derivative of the section forces with respect to the Timoshenko section strains. It
  changes the iteration path of two-way FE², and in the elastic case not the converged
  solution.
- The yield ratio of the reinforcement in the VTK output of continuum local models divides |σ|
  by a fixed 420. It is a yield ratio only for f_y = 420 MPa with stresses in MPa.
- `elem::Continuum` with the uniaxial space `mat::Uniaxial` does not compile its internal
  force. Its interpolation and mass work. A one-dimensional model uses the truss element.
- A checkpoint of `fe2::XfemPatch` or `fe2::XfemLocal` is restored only into the patch it was
  taken from and in the same build: not after a crack-plane activation, which rebuilds the
  patch domain and numbers its degrees of freedom again, and not into another or a new patch.
  Such a restore throws.
- In the `resultant_dual` mode of `fe2::XfemPatch`, κ_z follows M_z through the elastic
  stiffness E I_z of the gross section, while κ_y follows M_y through the bounded secant of the
  last response.
- In the crack files of the VTK output of `fe2::XfemPatch`, the point array `displacement`
  holds the jump ⟦u⟧ across the crack, plus the offset of the global placement, not the
  displacement of the point. `crack_opening_max` holds the magnitude of the current normal
  opening, because the XFEM crack records carry no largest normal opening
  (`mat::CrackRecord::max_separation` is the largest effective separation of the cohesive
  law).
- The `.pvd` collections `managed_xfem_cracks` and `managed_xfem_rebar_tubes` of
  `fe2::XfemLocal` list two to four files at the same time without a part attribute, so a
  reader shows one of them at each time.
- `fe2::XfemLocal` imposes the relative lateral translation of the two element ends on the
  loaded face of the patch (the `tip_drift` mode and `XfemPatchOptions::prescribe_top_y`),
  which is consistent only for a patch as long as the host element.
- `elem::TimoshenkoBeam` computes its frame once at the element center. For a curved cell it
  takes the strains in that single frame, so the split into axial and transverse components
  is exact only where the axis is parallel to the first axis of the frame.
- With one crack, `mat::FixedCrackBand3D` completes its crack basis with a global axis (x, or
  y when |n · x| > 0.75 for the crack normal n) made orthogonal to the normal, not with a
  principal direction of the strain. The two axes of the crack plane carry their own softening
  history and shear retention, so the response depends on the orientation of the global axes
  and not only on the crack normal and the strain.
- The overload of `Domain::add_cell` with a local node ordering has no caller in the library;
  the mesh readers permute their node ids instead. `position()` and `coords()` of
  `mesh::Lagrange`, `mesh::Serendipity` and `mesh::Simplex` ignore that ordering, which
  `shape()`, `shape_derivative()` and `jacobian()` apply, so a cell added with a non-identity
  ordering has a position that disagrees with its shape functions and its Jacobian.
- **State verbs.** `mat::Instance`, `Material` and `elem::MaterialPoint` offer `commit`,
  `revert`, `state` and `set_state`. The rest of the verbs waits for 0.2. No law has
  `revert(α)`, so a revert drops only a pending trial strain, and `DynamicAnalysis` has no
  `revert`. `elem::MaterialSection` has neither `state()` nor `set_state`, and a law that keeps
  its internal variables inside itself without a `set_state` of its own, such as
  `mat::FiberSection`, accepts no injected state. The elements other than `xfem::Continuum` have
  no checkpoint, and `fe2::Analysis` and `fe2::XfemPatch` do not expose `commit` and `revert`.
  Two names carry a verb with another meaning: `mat::FiberSection::state()` returns the
  `mat::SectionReport` that `mat::InelasticLaw` asks for, and `mat::commit_protocol_step`
  commits one step of a strain path.
- `mat::FiberSection` and the type-erased `Material` of a beam space have no named accessor
  for the section rigidities, unlike `mat::ElasticSection3D::bending_stiffness_y()`. A
  rigidity is read as an entry of the tangent, for example `tangent()(1, 1)` for EI_y, whose
  index follows the order of the generalized strains of `mat::BeamStrain`,
  (ε, κ_y, κ_z, γ_y, γ_z, θ′) in `mat::Timoshenko3D`.
- Class template argument deduction of `Model` covers a domain with a material or a law of a
  continuum space, and a domain with a vector of elements. No guide takes the
  degree-of-freedom hook or a map of materials by physical group, so such a model names its
  type, for example `Model<elem::Continuum<mat::Solid3D, kin::SmallStrain>>`.
- `elem::Beam` has no `set_lumping`: it always assembles the consistent mass, and
  `Model::set_lumping` leaves it so. `elem::TimoshenkoBeam` is the beam with row-sum and nodal
  lumped masses.
- With PETSc 3.24 or later, the first setup of an ASM preconditioner whose profile has
  subdomain settings writes them to the global options database and restores the database
  once the subdomain solvers have read them. Two solvers set up at the same time on different
  threads could see each other's staged options.
- `solve::LevenbergMarquardt::start`, the shift μ₀ at the start of every step of
  `solve::RegularizedNewton`, is absolute, in the units of the stiffness, while
  `RegularizedOptions::shift_cap` is relative to ‖diag K_T‖₂. The default 10⁻² does not scale
  with the model and, for a structural model in N–mm or MN–m, the shift can stay negligible
  against K_T until the stall rule stops the step. Choose `start` from the stiffness of the
  model.

[0.1.0]: https://github.com/sechavarriam/fall_n/compare/campaigns-2026-09...v0.1.0-rc.3
[0.2.0]: https://github.com/sechavarriam/fall_n/compare/v0.1.0-rc.3...v0.2.0
