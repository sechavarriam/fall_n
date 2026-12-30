# Migrate from the snapshot names

The research snapshot is the tag `campaigns-2026-09`, which the frozen branch `master` also
holds. A program written against it is ported to the names of 0.1.0 with this guide, not kept
compiling, and from there to this version with {doc}`migrate-materials` (0.2) and
{doc}`migrate-model` (0.3). No version has compatibility aliases for the snapshot names, as
decision record {doc}`../adr/0015-conventions-of-v0-1-0` explains. Numbers computed with the
snapshot are reproduced by building that tag, because several fixes of 0.1.0 change results.

Porting a program takes four passes: the includes and the CMake target, the names, the
behavior changes that the compiler does not catch, and the output that other programs read.

## Includes and target

The headers moved from `src/` to `include/fall_n/`, one directory per namespace, and a
program includes them as `<fall_n/...>`. `header_files.hh` and every include path under
`src/` are gone. Each namespace has an umbrella header, such as `<fall_n/mat.hh>`, and
`<fall_n/fall_n.hh>` includes the root types and the umbrellas of the core namespaces
({doc}`cmake`). `tools/naming/destinations.csv` maps each header of `src/` (column
`current_file`, relative to `src/`) to its header under `include/fall_n/` (column `new_file`).

| Snapshot header | 0.1.0 header |
|---|---|
| `src/domain/Domain.hh` | `<fall_n/Domain.hh>` |
| `src/model/Model.hh` | `<fall_n/Model.hh>` |
| `src/elements/ContinuumElement.hh` | `<fall_n/elem/Continuum.hh>` |
| `src/analysis/LinearAnalysis.hh` | `<fall_n/LinearAnalysis.hh>` |
| `src/analysis/NLAnalysis.hh` | `<fall_n/NonlinearAnalysis.hh>` |
| `src/analysis/MultiscaleAnalysis.hh` | `<fall_n/fe2/Analysis.hh>` |

The CMake target `fall_n::multiscale_api` is gone. A project links `fall_n::fall_n`, from the
build tree or from an installed package found with `find_package(fall_n 0.3)`.

## Names

Every namespace, type, function and member follows the naming norm of {doc}`../dev/style`.
All public code lives in `fall_n` and in one namespace of a closed list (`mesh`, `mat`, `elem`,
`solve`, `io`, `fe2` and the others). {doc}`../reference/name-map` lists every renamed entity
with its 0.1.0 name. It is generated from `tools/naming/renames.csv`, which records for each
renaming the kind of entity, the old and the new name, and the scope (the namespace, or the
class of a member).

The skeleton of a typical program maps as follows. The rows come from `renames.csv`.

| Snapshot | 0.1.0 |
|---|---|
| `Domain` | `fall_n::Domain` |
| `ElementGeometry` | `fall_n::mesh::Cell` |
| `LagrangeElement` | `fall_n::mesh::Lagrange` |
| `GaussLegendreCellIntegrator` | `fall_n::gauss::Legendre` |
| `make_prismatic_domain` | `fall_n::mesh::make_box` |
| `Domain::assemble_sieve` | `Domain::build` |
| `Domain::make_element` | `Domain::add_cell` |
| `Domain::create_boundary_from_plane` | `Domain::add_plane_faces` |
| `Domain::preallocate_node_capacity` | `Domain::reserve_nodes` |
| `ThreeDimensionalMaterial` | `fall_n::mat::Solid3D` |
| `UniaxialMaterial` | `fall_n::mat::Uniaxial` |
| `ContinuumIsotropicRelation` | `fall_n::mat::LinearElastic3D` |
| `ContinuumIsotropicElasticMaterial` | `fall_n::mat::ElasticMaterial3D` |
| `MaterialInstance` | `fall_n::mat::Instance` |
| `PlasticityRelation` | `fall_n::mat::Plasticity` |
| `KoBatheConcrete3D` | `fall_n::mat::KoBathe3D` |
| `KentParkConcrete` | `fall_n::mat::KentPark` |
| `MenegottoPintoSteel` | `fall_n::mat::MenegottoPinto` |
| `ContinuumElement` | `fall_n::elem::Continuum` |
| `TrussElement` | `fall_n::elem::Truss` |
| `BeamElement` | `fall_n::elem::Beam` |
| `TimoshenkoBeamN` | `fall_n::elem::TimoshenkoBeam` |
| `MITCShellElement` | `fall_n::elem::Shell` |
| `MITC4Shell` | `fall_n::elem::MITC4` |
| `FEM_Element` | `fall_n::Element<dim>` |
| `commit_material_state`, `revert_material_state` (elements) | `commit`, `revert` |
| `get_dof_indices` (elements) | `dofs` |
| `Model::constrain_dof`, `Model::constrain_node` | `Model::prescribe`, or `Model::fix` for a zero value |
| `Model::apply_node_force` | `Model::add_load` |
| `Model::capture_checkpoint`, `Model::restore_checkpoint` | `Model::checkpoint`, `Model::restore` |
| `Model::update_elements_state` | `Model::update_strains` |
| `Model::get_domain` | `Model::domain` |
| `NodalForceBC` | `fall_n::bc::NodalLoad` |
| `GroundMotionRecord` | `fall_n::bc::Accelerogram` |
| `NonlinearSolveProfile` | `fall_n::solve::Profile` |
| `NonlinearAnalysis::set_solve_profiles` | `NonlinearAnalysis::set_profiles` |
| `NonlinearAnalysis::last_increment_step_diagnostics` | `NonlinearAnalysis::report` |
| `NonlinearAnalysis::set_increment_predictor` | `NonlinearAnalysis::set_predictor` |
| `NonlinearAnalysis::set_increment_size` | `NonlinearAnalysis::set_time_step` |
| `NonlinearAnalysis::set_auto_commit` | `NonlinearAnalysis::set_commit_rule` |
| `NonlinearAnalysis::step_to` | `NonlinearAnalysis::step_until` |
| `DynamicAnalysis::set_nonlinear_solve_profiles` | `DynamicAnalysis::set_profiles` |
| `DynamicAnalysis::setup_ground_motion_influence` | `DynamicAnalysis::setup_excitation` |
| `ArcLengthSolver` | `fall_n::solve::ArcLength` |
| `LoadControl` | `fall_n::solve::LoadControl` |
| `MultiscaleAnalysis` | `fall_n::fe2::Analysis` |
| `VTKModelExporter` | `fall_n::io::vtk::ModelExporter` |
| `StructuralVTMExporter` | `fall_n::io::vtk::FrameExporter` |
| `PVDWriter` | `fall_n::io::vtk::PvdWriter` |

`fall_n::LinearAnalysis`, `fall_n::NonlinearAnalysis` and `fall_n::DynamicAnalysis` keep their
names. Each analysis takes its model by reference and deduces its template argument from it.
A `fall_n::Model` deduces its element type from a domain and a material, and a
`fall_n::Material` deduces its space and stress update from a law. The program of
{doc}`../tutorials/first-model` shows the resulting skeleton.

A renamed entity sometimes changed its interface as well, for example a boolean that became an
enumeration such as `solve::CommitRule`. The compiler reports these, and the API reference of
each namespace ({doc}`../reference/api/index`) gives the declaration.

## Behavior to check

The changelog ({doc}`../reference/changelog`) lists in its sections **Changed** and **Removed**
the changes that a ported program must take into account. The ones that a renamed program
meets most often:

- **Constraints.** `fix(node)`, `fix(where)` and `prescribe(where, values)` replace the
  constraint functions of the snapshot, and `bc::OnPlane` selects the nodes of a plane.
  `bc::Pattern::fill_initial` sets the initial conditions. After `setup()`, `fix` and
  `prescribe` change values only, and constraining another degree of freedom throws.
- **`Model::setup()` once.** A second call does nothing. `LinearAnalysis::solve`,
  `NonlinearAnalysis::setup`, `DynamicAnalysis::setup` and `set_initial_*`, and
  `solve::ArcLength::setup` call it. A nodal load or a surface traction added before `setup()`
  is queued, and `setup()` adds the queued loads in the order of the calls.
- **PETSc options.** The options of the user (command line, `PETSC_OPTIONS`, `.petscrc`) apply
  on top of the primary solver profile only, and the inner solvers read the options with the
  prefixes `local_` and `predictor_`. The library writes the global options database only for
  the ASM subdomain settings of a profile, during one setup with PETSc 3.24 or later, and
  restores it afterwards. `solver_config` is gone. {doc}`solver-options` gives the rules and
  the prefixes.
- **Ko–Bathe options.** `mat::KoBathe3D` reads its numerical switches from
  `mat::KoBathe3DOptions`. The library reads no environment variable, and a build that defines
  one of the two macros stops with an error that names the field to set.
- **Errors.** Every exception that the library throws is a `fall_n::Error`, derived from
  `std::runtime_error`, whose `kind()` is one of `fall_n::ErrorKind`. Code that caught
  `std::invalid_argument`, `std::logic_error` or `std::out_of_range` from the library catches
  `fall_n::Error` or `std::runtime_error`.
- **Construction.** Laws are built from their parameter structures, such as
  `mat::KoBatheParameters` from `mat::KoBatheSpec`, and have no default constructors. The
  analyses cannot be moved.
- **Ranks.** A `Domain` lives on one rank unless it is given a communicator with more
  ({doc}`ranks`).

| Ko–Bathe switch of the snapshot | Field of `mat::KoBathe3DOptions` |
|---|---|
| macro `KOBATHE_MULTI_CRACK` | `crack.angle_deg` (set it to turn the rule on) |
| macro `KOBATHE_CRACK_ANGLE_DEG` | `crack.angle_deg` |
| environment variable `KOBATHE_CLOSURE_STIFF_FRAC` | `crack.closure_stiffness` |
| environment variable `KOBATHE_VISCOUS_RATCHET_BETA` | `crack.viscous_ratchet_beta` |

The section **Removed** lists what has no replacement under another name: the support tables,
route records and taxonomy of formulations and analyses, four concrete laws, the four-node shell `ShellElement` (use
`elem::MITC4`), the shell formulation `kin::shell::Corotational` on the public surface, the
Green–Lagrange option of the truss, the factories of the trust-region and other non-Newton
profiles (write a `solve::Profile` aggregate), three Ko–Bathe softening options, and the
research drivers with their environment variables.

## Output to check

A program or script that reads files written by the snapshot checks the section **Changed
(output)** of the changelog. Labels are `snake_case`, with one fallback `unknown`, and an
integer that encodes a choice is written as a label. Some of the changes that scripts meet:

| Snapshot output | 0.1.0 output |
|---|---|
| nodal columns `node<n>_dof<d>` | `node_<n>_<ux…rz>` |
| VTK profiles of local models `debug`, `minimal` | `full`, `compact` |
| traction measures `reference_nominal`, `audit_dual` | `nominal`, `dual_work` |
| crack plane without a declared origin `legacy` | `unspecified` |
| keys of the XFEM manifest with hyphens | the same keys with underscores |
| Kent–Park tension branch in `history_state_code` 4 | 3 |
| five `no_flow` fields and columns of the Ko–Bathe laws and local models | none |

Each output family carries a `schema` key `fall_n.<family>/1`. {doc}`results` and
{doc}`../reference/formats` describe the files and their columns. The library prints nothing
by itself. Its diagnostics go through `util::log`, and the step traces and final reports
appear with `util::set_level(util::Level::info)`.
