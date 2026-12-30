# Migrate models and analyses from 0.2 to 0.3

Version 0.3 makes the model the discrete problem that an analysis solves. A vector says which
of two spaces it lives in, the model keeps its displacement in two slots, as a material point
keeps its variables, and a contribution that is not an element is a term of the model. The
release has no compatibility aliases for the names of 0.2. A program, an element or a
criterion written for 0.2 is ported with the tables below. {doc}`../explanation/state`
describes the state of a model, and the decision records
{doc}`../adr/0022-a-model-is-the-sum-of-its-residual-terms`,
{doc}`../adr/0023-two-types-for-the-two-vector-spaces` and
{doc}`../adr/0024-the-state-of-a-model-in-two-slots` give the reasons.

## The two vector types

A model has two vector spaces, and 0.2 passed both as a raw `Vec`.

| Type | One entry per | What lives in it |
|---|---|---|
| `petsc::Unknowns` | unknown, the layout of the global vectors of the DM | the unknowns u of a solver, a residual, an increment, an external force |
| `petsc::DofField` | degree of freedom, the constrained ones included, the layout of the local vectors of the DM | the displacement that an element reads, the internal force that it adds, the prescribed values, the nodal loads |

Each is a handle that owns nothing, and `petsc::OwnedUnknowns` and `petsc::OwnedDofField` own
one. A handle converts to `Vec`, so every call of the PETSc C API takes it as before. It is
built from a `Vec` only explicitly, and never from a vector of the other space: an element
given the vector of a solver does not compile, where in 0.2 it read values at the wrong
indices without an error.

| 0.2 | 0.3 |
|---|---|
| `Vec u; DMCreateGlobalVector(model.dm(), &u);` | `auto u = model.make_vector();`, a `petsc::OwnedUnknowns` set to zero. `petsc::make_unknowns(dm)` does the same from a DM |
| `DMCreateLocalVector(dm, &v)` | `petsc::make_dof_field(dm)`, a `petsc::OwnedDofField` set to zero |
| `VecDuplicate(u, &w)` | `petsc::duplicate(u)`, which keeps the type and copies no value |
| `DMGlobalToLocal(dm, u, INSERT_VALUES, u_local)` | `petsc::to_dof_field(dm, u, INSERT_VALUES, u_local)` |
| `DMLocalToGlobal(dm, f_local, ADD_VALUES, r)` | `petsc::to_unknowns(dm, f_local, ADD_VALUES, r)` |
| a `Vec` that a PETSc callback hands to the program | `petsc::Unknowns{v}` or `petsc::DofField{v}`, said once where the vector enters |
| `Vec u = model.displacement();` | `petsc::DofField u = model.displacement();`. `Model::prescribed()` and `Model::loads()` return one too |
| `DMCreateMatrix(model.dm(), &K)` and `MatSetOption(K, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE)` | `auto K = model.make_matrix();` |

## The unknowns of the nodes

The unknowns are of the model, in `model.dof_map()`, and a node carries fields with a name
({doc}`../adr/0026-the-unknowns-belong-to-the-model`).

| 0.2 | 0.3 |
|---|---|
| an element with `void declare_dofs()` that calls `node.set_num_dof(n)` | `void declare_dofs(DofMap& map) const` that calls `map.declare<elem::Displacement<3>>(node_id)`, and `void index_dofs(const DofMap& map)` that keeps `map.dofs<elem::Displacement<3>>(node_id)` |
| `domain.node(id)` and `domain.nodes()`, for a position | `domain.vertex(id)` and `domain.vertices()` |
| `domain.node(id).dofs()`, `num_dofs()` | `model.node(id).dofs()`, `num_dofs()`. A node is a view of a vertex with its unknowns in one model, passed by value |
| `for (const auto& node : domain.nodes())` that reads indices | `for (const auto& node : model.nodes())` |
| `domain.node(id).plex_id.value()` | `domain.vertex_plex_id(id)`, or `model.node(id).plex_id()` |
| `cell.node(a)`, `cell.bind_node(a, &node)` | `cell.node_point(a)` and `cell.node_id(a)`, `cell.bind_point(a, &vertex)` |
| `Node<3> n0{0, 0.0, 0.0, 0.0}` for a cell on its own | `geom::Vertex<3> n0{0, 0.0, 0.0, 0.0}`. The constructor of a cell takes `std::array<const geom::Vertex<3>*, num_nodes>` |
| `bc::apply_traction(faces, traction, f)` | `bc::apply_traction(faces, traction, model.dof_map(), f)`. `Model::apply_surface_traction` does not change |
| `solve::find_exceedance(domain, u, threshold)` | `solve::find_exceedance(model, u, threshold)` |
| `Model model{domain, material, hook}`, with a hook that raised the unknowns of some nodes | `Model model{domain, material};` and `model.dof_map().declare<Field>(node)` before `model.setup()` |
| `xfem::enrich(domain, mask)` | `xfem::enrich<3>(model.dof_map(), mask, plane)` |
| `xfem::is_enriched(node, 3)` | `map.has<xfem::EnrichedDisplacement<3>>(node, plane)` |
| `xfem::enriched_component(...)`, `xfem::num_node_dofs(...)` | `map.position<xfem::EnrichedDisplacement<3>>(node, plane)`, `map.num_dofs(node)` |
| `element.dofs()` before `model.setup()` | a usage error. The indices exist after it |
| a term that looked for the indices of its nodes when it was built | the term offers `index_dofs(const DofMap& map)`, which the model calls (`elem::DofIndexing`) |
| an element with a `dofs()` that is not const | the same member, const. The handles reject the other one with a message |

## The type of a model and of a mixed element

{doc}`../adr/0027-one-handle-for-any-element` gives the reasons.

| 0.2 | 0.3 |
|---|---|
| `Model<ElementType, Space, Ndof>` | `Model<ElementType>`. The element type gives its space and its dimension |
| `Model<ElementType, Space, Ndof>::ndof` | removed. `model.node(id).num_dofs()` gives the unknowns of one node |
| `Model<fall_n::Element, mat::Solid3D, 3>` | `Model<fall_n::Element<3>>` |
| `fall_n::FrameModel` | `fall_n::FrameModel<3>`, the same type as `Model<fall_n::Element<3>>` |
| `fall_n::Element` | `fall_n::Element<dim>` |
| `elem::StructuralElement` | `fall_n::Element<3>`, with the same members |
| `elements.push_back(beam)` on a vector of handles, or a function that returns `beam` as a handle | `elements.emplace_back(beam)`, `return fall_n::Element<3>{beam};`. The constructor is explicit |
| an element with a `gather(u_local)` that is not const, behind a handle | the same member, const. The handle rejects the other one with a message |
| `evaluate(const elem::StructuralElement& element, ...)` of a class that inherits `solve::FailureCriterion` | `evaluate(const fall_n::Element<3>& element, ...)` |
| a `solve::FailureCriterion` or a `solve::CustomCriterion` given to `pause_on_damage` or `io::DamageTracker` on a model of another element type, such as `Model<elem::Beam<mat::Timoshenko3D, 3>>` | does not compile. In 0.2 each element was copied into a handle at every step, and an element without sections gave nothing. Store the elements as `fall_n::Element<3>`, or write a class with `name()` and `evaluate(element, index, u_local)` for that element type. A plane frame takes the class |
| `model.prescribe(node, {ux, uy, uz, 0.0, 0.0, 0.0})` on a node with three unknowns | a usage error. Give as many values as the node has unknowns, or fewer, or name the field: `model.prescribe<elem::Displacement<3>>(node, {ux, uy, uz})` |

## A program that builds and solves models

| 0.2 | 0.3 |
|---|---|
| `model.K()` | removed. `model.make_matrix()` gives a matrix and `model.assemble_K(K)` writes the linear stiffness into it |
| `model.assemble_mass(M)` | `model.assemble_M(M)` |
| `analysis.set_commit_rule(solve::CommitRule::manual)` on a `NonlinearAnalysis`, to keep its step callback and its observer silent | also `analysis.set_notifications(solve::Notification::off)`. The commit rule decides who commits and nothing else |
| `model.assemble_M(M)` of a model whose element type has no `add_mass`, which gave a zero matrix | does not compile. Give the element an `add_mass(Mat)`, or do not ask the model for its mass |
| `model.add_K(K)` followed by a use of K | `model.assemble_K(K)`, which zeroes K, adds and assembles. `add_K` adds only, and its caller assembles |
| the solution of a `LinearAnalysis` in `model.displacement()`, with the history untouched | the same displacement, committed: the history of a law with memory is committed at it. `analysis.set_commit_rule(solve::CommitRule::manual)` leaves the solution in `model.trial_displacement()` |
| the solution of a step with `solve::CommitRule::manual` in `model.displacement()` | `model.trial_displacement()`. `model.displacement()` shows committed states only |
| the failed iterate in `model.displacement()` inside a failure callback | `model.trial_displacement()` |
| `model.displacement()` after a failed `NonlinearAnalysis::solve()` or a dynamic run that diverged, as the state where the run stopped | the last accepted state |
| `analysis.set_residual_hook(f)`, `set_jacobian_hook(f)`, `set_global_hook(f)` | removed. An object with the five members of `elem::ResidualTerm` registered with `model.add_term(term)`, which every analysis evaluates with the elements |
| `tie.add_ghosted_force(...)` and `tie.add_tangent(...)` called from two hooks | `model.add_term(tie)`. A tie is a residual term with `add_internal_force(u_local, f_local)` and `add_K_T(u_local, K)` |
| a control law `void(double p, Vec f_full, Vec f_ext, Model* model)` that scaled the reference force, `VecCopy(f_full, f_ext); VecScale(f_ext, s);` | `void(double p, Model* model)` with `model->set_load_factor(s)`. The model holds the load factor and forms λ f_ref from its loads |
| `analysis.external_force()` of `NonlinearAnalysis`, and the member `external_force` of its checkpoint | removed. `model.reference_force(f)` writes f_ref, and `model.trial_load_factor()` and `model.load_factor()` give λ. The checkpoint of the model keeps the accepted factor |
| a second incremental run whose reference load was the external force that the first run left | the reference load of every run is `Model::loads()`. A law that held the load of a first run at full level sets `model->set_load_factor(1.0)` |
| `solve::DisplacementControl{targets, s}` with a load scale s | `solve::DisplacementControl{targets, bc::LoadCombination{{"", s}}}`, which grows the loads of the default case to s, or the name of the case that grows. Without a combination the law holds the accepted load |
| a custom law that only held the load of a first run while a displacement moved | `solve::DisplacementControl{targets}`, or the same custom law without its `set_load_factor` |
| `arc.set_reference_force(f)` and `arc.reference_force()` of `solve::ArcLength` | removed. λ scales the loads of the model, or the cases of `arc.set_combination(combination)` |
| `const solve::ArcReport r = arc.step()` | `arc.step()` returns true when the step was accepted, and `arc.report()` gives the report |
| `arc.solve_n_steps(n)`, a vector of reports | `arc.solve(n)`, false when a step failed. An observer collects what the program needs of each step |
| `arc.lambda()` and `arc.set_variant(constraint)` | `arc.load_factor()` and `arc.set_constraint(constraint)` |
| `solve::ArcLengthControl` | removed. `solve::ArcLength` is the arc-length analysis |
| `dynamics.set_initial_conditions(pattern)` | `model.set_pattern(pattern)`. The analysis starts from the initial conditions of the pattern of its model. A pattern that is already in the model needs no other call |
| `dynamics.nodal_displacement(node)` | `io::nodal_dof_value(model, model.displacement(), node, dof)`, one degree of freedom at a time, on the accepted displacement |
| `dynamics.set_density(rho)` | `model.set_density(rho)` |
| `Analysis<M>::element_type` | `M::element_type`, or `Analysis<M>::model_type::element_type` |
| `dynamics.set_pattern(pattern)`, with the pattern kept alive by the program | `model.set_pattern(pattern)`. The model keeps a copy |
| `dynamics.set_damping(damping)` | `model.set_damping(damping)` |
| `dynamics.set_force_function(f)`, `dynamics.set_prescribed_function(f)` | `model.set_force_function(f)`, `model.set_prescribed_function(f)` |
| a monitor `void(PetscInt step, double t, Vec u, Vec v)` of `DynamicAnalysis` | `void(PetscInt step, double t, petsc::Unknowns u, petsc::Unknowns v)` |
| `event.displacement` and `event.velocity` of a `solve::StepEvent` as `Vec` | `petsc::Unknowns`. An observer that needs the field of the degrees of freedom reads `model.displacement()` |
| `analysis.make_vector()` returning a `petsc::OwnedVec` | a `petsc::OwnedUnknowns` |

A term adds into the objects of its caller and assembles nothing. The model calls it after
the elements, commits and reverts it with them, and keeps a copy of it in a checkpoint.

```cpp
struct Spring {
    PetscInt dof;
    double k;
    void add_K(Mat K) const;
    void add_internal_force(petsc::DofField u_local, petsc::DofField f_local) const;
    void add_K_T(petsc::DofField u_local, Mat K) const;
    void commit(petsc::DofField u_local) const;
    void revert() const;
};

model.add_term(Spring{.dof = 12, .k = 3.0e4});
```

## A checkpoint

| 0.2 | 0.3 |
|---|---|
| `ModelCheckpoint<dim, Container>` | `ModelCheckpoint<dim>`, or `Model::checkpoint_type` |
| `checkpoint.elements`, an optional container with copies of the elements | an `elem::SavedState`, the state that the elements list. `elem::StateReader` gives it back to elements of the same types. An element read from a checkpoint is a copy that the program makes of its own |

## A problem of your own

A type that an analysis of 0.2 could solve had to look like a `Model`. In 0.3 it offers the
capabilities that the analysis asks for and nothing else ({doc}`add-problem`).

| 0.2 | 0.3 |
|---|---|
| a type with `commit(u)` and `revert()` as `solve::HistoryCommitting` | also `set_trial(u)`, which leaves u as the trial state, and `unknowns(u)` on a const problem, which writes the accepted unknowns |
| a type that had to offer `setup()`, `dm()`, `prescribed()` or `domain()` to enter an analysis | none of them is asked. `setup()` is called when it exists, and `dm()` is lent to the PETSc solver when it exists |
| choosing between problem types at run time by a `std::variant` of analyses | `solve::Problem problem{model};` and `NonlinearAnalysis<solve::Problem>`. The handle borrows the problem, which must outlive it |

## An element, a criterion or a term of your own

The concepts ask for the member with the handle type, so a member that kept a raw `Vec` does
not model them.

| 0.2 | 0.3 |
|---|---|
| `add_internal_force(Vec u, Vec f)`, `add_K_T(Vec u, Mat K)`, `commit(Vec u)` of an element | the same members with `petsc::DofField` |
| `gather(Vec u)`, `fields(Vec u)`, `material_points(Vec u)`, `sections(Vec u)`, `section_snapshots(Vec u)` | the same members with `petsc::DofField`. `Model` rejects with a message an element type that kept a raw `Vec` in one of them |
| `ElementDemand evaluate(const E& element, std::size_t index, Vec u_local) const` of a criterion | `ElementDemand evaluate(const E& element, std::size_t index, petsc::DofField u_local) const` |
| `cell_type::faces_type` of a cell type of your own, read by `Domain::add_plane_faces` | `face_type<f>` of the cell type, the bound cell of face f with its `rule_type`. `mesh::BoundCell` gives both from a reference cell |
| `mesh::BoxGrid::hex`, a `mesh::Hex` | a `std::optional<mesh::Hex>`, always set by `mesh::make_box(spec)` |
| `add_tangent(...)` of a tie written after `rc::RebarTie` | `add_K_T(petsc::DofField u_local, Mat K)`, with `add_K`, `commit` and `revert` to complete `elem::ResidualTerm` |

## Behavior to check

On the reference toolchain the recorded traces of the library have the bits of 0.2 on one
rank. These readings changed.

- A node shared by elements with different unknowns has all of them, whatever the order of the
  elements. A model that mixes beams and bars, and created the bars last, had too few unknowns
  at the shared nodes in 0.2.
- The model holds its load factor λ, in two slots as its displacement. `LinearAnalysis` and
  `NonlinearAnalysis::solve()` apply the whole load and leave λ = 1 accepted, and an
  incremental run leaves the λ of its last accepted step. A load added to the model after an
  analysis was set up reaches the next step, where 0.2 read the loads once.
- `LinearAnalysis` takes the finished residual of its model, so a model with a pattern of loads
  in time, or with a force function, is solved under them at the time that the model holds. In
  0.2 a linear analysis read `Model::loads()` and the prescribed values alone. A model with a
  base excitation needs its influence vectors (`Model::prepare_excitation`), as a nonlinear
  static analysis of it does.
- A base excitation of a model with a consistent mass has the mass that couples the unknowns
  with the supports, which 0.2 left out. The results change by the order of the size of the
  elements next to the base.
- `Model::set_lumping` with a lumped form changes the mass matrix of every element of the
  library. In 0.2 it changed `elem::TimoshenkoBeam` alone and left the others consistent without
  notice. An element of a program without `set_lumping` stays consistent, and the model logs a
  warning.
- `DynamicAnalysis::step()` and `solve()` return false when a step fails, where 0.2 threw
  `petsc::Error`. Check the value, or turn `TSSetErrorIfStepFails(dynamics.ts(), PETSC_TRUE)` on
  after `setup()` to have the exception back. Before that the analysis tries the rest of the
  profiles and splits the step in up to 16 parts; `set_max_bisections(0)` turns the halves off.
- A dynamic step with a `DomainError` of a material went on in 0.2 with a quarter of Δt, which
  the rest of the run kept. It is now split in halves and Δt does not change.
- A dynamic run with a spectral radius below 1 that restores a checkpoint, or that a cutback
  undoes, goes on with the acceleration of the checkpoint. 0.2 estimated it again.
- `solve::ArcLength` measures the arc length in displacements alone (ψ = 0) on the sphere of
  Crisfield. In 0.2 it had ψ = 1 and the normal plane, which `set_psi(1.0)` and
  `set_constraint(solve::ArcConstraint::normal_plane)` give. A step that fails is split in
  halves of its length, and one that still fails is undone.
- `fe2::ContinuumLocal` repeats a step that does not converge in sub-steps from its start. In
  0.2 it failed, unless the program asked for the sub-steps. `fe2::Substep::never` in
  `fe2::SubstepOptions::when` gives that back.
- A cell added with a local node ordering has its nodes in the order of the reference cell. Its
  node i is not the i-th id that the program gave, and `mesh::Lagrange`, `mesh::Serendipity` and
  `mesh::Simplex` have no constructor with an ordering.
- `Domain::add_plane_faces` on a plane inside the mesh adds each face once, so a traction on
  that group is half of what 0.2 applied. Remove a factor that made up for it.
- A dynamic run with prescribed values that change in time has the inertia and the damping of
  that motion, which 0.2 left out, so its results change. Give the velocity and the
  acceleration of a measured record in `bc::Prescribed`: without them the model takes central
  differences of the displacement, and a history with kinks, such as a piecewise linear one,
  gives peaks of acceleration. A callable of `set_prescribed_function` is called three times
  per evaluation, at t − Δt, t + Δt and t, so it must depend on its argument alone.
- A dynamic analysis starts from the initial conditions of the pattern of its model. In 0.2
  they applied only after `set_initial_conditions(pattern)`. The analysis takes them in its
  `setup()`, which the stepping and solve members call, so `solution()` and `velocity()` hold
  the initial state after it. A program that read them before the first step calls
  `setup()` first.
- `solve::DisplacementControl` leaves the load factors as the run before left them. In 0.2 it
  set the external force to p · `load_scale` of the reference force, 0 by default, so a run
  under displacement control that followed a loaded run dropped that load, and it now keeps
  it. A run on a model that no analysis loaded is as it was.
- `LinearAnalysis` commits its solution. A model with a law without memory is as it was. A
  model with a law with memory has its history committed at the linear solution, where 0.2
  left the displacement in the model and the history untouched.
- `Model::displacement()` shows committed states only. A program that read there the solution
  of a step under `solve::CommitRule::manual`, or the state at which a failed run stopped,
  reads `Model::trial_displacement()`.
- A dynamic analysis carries the loads of the model at the load factor that the model holds.
  A model that no static analysis loaded holds 0, as in 0.2, where a dynamic analysis ignored
  `Model::loads()`. After a static analysis on the same model the dynamic one keeps the load
  that it left accepted, so a gravity preload need not be declared again as a pattern.
- `DynamicAnalysis` adds the inertia and the damping to the residual of the model, where 0.2
  subtracted the external force after them. The same terms are summed in another order, so
  the results of a dynamic run differ from those of 0.2 in the last bits.
- A second `set_pattern` replaces the first pattern with its base excitations. In 0.2 the
  excitations of the two patterns added up.
- `DynamicAnalysis` accepts a step with the prescribed values of the time of the step. In 0.2,
  with the default integrator, the accepted displacement held the values of the middle of the
  step in a run with `set_prescribed_function` or with a pattern whose prescribed values
  change in time.
- `io::DamageTracker` evaluates its criterion at `Model::displacement()`. In 0.2 it passed the
  vector of unknowns of the step event where the criterion reads a field of the degrees of
  freedom, so a criterion that reads its vector got values at other indices in a model with
  constrained degrees of freedom. The ranking of `solve::PointDemand` is as it was.
- In `DynamicAnalysis` a term of the model enters the Jacobian before the mass and the damping
  are added. A hook of 0.2 added after them.
- A constrained degree of freedom receives the force of a tie in the field of the internal
  force, as it does from an element. The passage to the unknowns leaves it out as before.
