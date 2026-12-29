# Known limitations

What this version of fall_n does not do or does not verify. Each entry says what to use instead
where there is an alternative. The section "Known limitations" of a release in the
{doc}`../reference/changelog` says which entries came or went with it.

## Experimental parts

These parts compile and run, and the release does not claim them as verified
({doc}`verification`).

- **Corotational continuum.** `kin::Corotational` is experimental and unverified. Each use
  warns at compile time through `[[deprecated]]`, and `Model::setup` logs a warning for a
  model that holds such an element. `util::set_level(util::Level::error)` silences the log
  message.
- **XFEM beyond small strain.** `xfem::Continuum` with a finite-strain formulation is
  experimental.

## Parts the release rejects

- **Corotational shell.** The geometric stiffness of `kin::shell::Corotational` is a
  tension-only heuristic whose units do not match the element tangent. A shell element that
  names it fails to compile. Use `kin::shell::SmallRotation`.
- **Continuum elements in one dimension.** `elem::Continuum` with the uniaxial space
  `mat::Uniaxial` does not compile its internal force. Its interpolation and mass work. A
  one-dimensional model uses the truss element `elem::Truss`.

## Building a model

- **Cell node ordering.** The overload of `Domain::add_cell` with a local node ordering has no
  caller in the library, and the mesh readers permute their node ids instead. `position()`
  and `coords()` of `mesh::Lagrange`, `mesh::Serendipity` and `mesh::Simplex` ignore that
  ordering, which `shape()`, `shape_derivative()` and `jacobian()` apply. A cell added with a
  non-identity ordering has a position that disagrees with its shape functions and its
  Jacobian.
- **Deduction of the model type.** Class template argument deduction of `Model` covers a
  domain with a material or a law of a continuum space, with a uniaxial material and the area of
  its bars, with a vector of elements, and with `elem::ElementBlocks`. No guide takes a map of
  materials by physical group, so such a model names its type, for example
  `Model<elem::Continuum<mat::Solid3D, kin::SmallStrain>>`.
- **History of a failure criterion between two models.** `transfer_state` passes the variables of
  a failure criterion with its point when the criterion has a demand. A criterion of a program
  that keeps variables while its demand is zero starts virgin in the second model
  ({doc}`state`). `mat::StrainLimit` and `mat::Envelope` keep none.

## Elements

- **Curved Timoshenko beams.** `elem::TimoshenkoBeam` computes its frame once at the element
  center. For a curved cell it takes the strains in that single frame, so the split into
  axial and transverse components is exact only where the axis is parallel to the first axis
  of the frame ({doc}`elements`).
- **Lumped mass of a crack.** The diagonal mass of `xfem::Continuum` leaves out the coupling
  between the displacements and the enriched degrees of freedom. The inertia of a part that a
  crack has separated is off by a fraction of the mass of the cut cells, a quarter of it too much
  when the crack cuts them in half, or a twelfth with `EnrichedMass::kinetic_energy`. The
  consistent mass, the default of `DynamicAnalysis`, has no such error ({doc}`elements`).

## Materials

- **Fixed crack with one crack.** `mat::FixedCrackBand3D` completes the crack basis of a
  single crack with a global axis (x, or y when |n · x| > 0.75 for the crack normal n) made
  orthogonal to the normal, not with a principal direction of the strain. The two axes of the
  crack plane carry their own softening history and shear retention, so the response depends
  on the orientation of the global axes and not only on the crack normal and the strain
  ({doc}`materials`).
- **State verbs.** The material points offer `commit`, `revert`, `variables` and
  `set_variables`. The state of a fiber section is the state of its fibers, read fiber by fiber,
  and the points of a section accept no injected variables as a whole. The checkpoint belongs to
  the model and covers its elements, and `xfem::Continuum` is the only element with one of its
  own. `DynamicAnalysis` has no `revert`, which its model has, and `fe2::Analysis` and
  `fe2::XfemPatch` do not expose `commit` and `revert`. One name carries a verb with another
  meaning:
  `mat::commit_protocol_step` commits one step of a strain path.
- **Section rigidities by index.** `mat::SectionLayout` and the type-erased `Material` of a beam
  space have no named accessor for the section rigidities, unlike
  `mat::ElasticSection3D::bending_stiffness_y()`. A rigidity is read as an entry of the
  tangent, for example `tangent()(1, 1)` for EI_y, whose index follows the order of the
  generalized strains of `mat::BeamStrain`, (ε, κ_y, κ_z, γ_y, γ_z, θ′) in
  `mat::Timoshenko3D` ({doc}`materials`).

## Solvers

- **Branches of an equilibrium path.** `solve::ArcLength` stays on its branch at a bifurcation
  point, and it cannot start exactly at a limit point, where the tangent is singular. An
  imperfection of the geometry or of the load leads it to a secondary branch.
- **Initial shift of the regularized engine.** `solve::LevenbergMarquardt::start`, the shift
  μ₀ at the start of every step of `solve::RegularizedNewton`, is absolute, in the units of
  the stiffness, while `RegularizedOptions::shift_cap` is relative to ‖diag K_T‖₂. The default
  10⁻² does not scale with the model and, for a structural model in N–mm or MN–m, the shift
  can stay negligible against K_T until the stall rule stops the step. Choose `start` from the
  stiffness of the model ({doc}`../guides/solver-options`).
- **ASM settings in the options database.** With PETSc 3.24 or later, the first setup of an
  ASM preconditioner whose profile has subdomain settings writes them to the global options
  database and restores the database once the subdomain solvers have read them
  ({doc}`../guides/solver-options`). Two solvers set up at the same time on different threads
  could see each other's staged options.

## Parallel execution and storage

- **Several MPI ranks.** A mesh is divided among the ranks of its communicator
  ({doc}`../guides/ranks`). Every rank reads the description of the whole mesh before it keeps its
  part. A two-scale analysis runs on one rank. Threads work inside one rank, for example the local
  models of a two-scale analysis with `fe2::OpenMPExecutor` ({doc}`two-scales`).
- **Degree-of-freedom section.** The section of the degrees of freedom spans the whole DMPlex
  chart, cells included. This works around a defect of `PetscSectionSetConstraintIndices` in
  PETSc up to 3.24, which indexes its storage with the point instead of its offset from the
  start of the chart.

## Two-scale analysis

- **Section tangent.** The section tangent that a continuum local model returns to the macro
  scale is the condensed stiffness in chord coordinates (face B relative to face A, over the
  span length). It is not the derivative of the section forces with respect to the
  Timoshenko section strains. It changes the iteration path of two-way FE², and in the
  elastic case not the converged solution ({doc}`two-scales`).
- **Checkpoints of the XFEM local model.** A checkpoint of `fe2::XfemPatch` or
  `fe2::XfemLocal` is restored only into the patch it was taken from and in the same build. A
  crack-plane activation rebuilds the patch domain and numbers its degrees of freedom again,
  so restoring a checkpoint taken before an activation throws, and so does restoring a
  checkpoint into another or a new patch.
- **Moment control of the XFEM patch.** In the `resultant_dual` mode of `fe2::XfemPatch`, κ_z
  follows M_z through the elastic stiffness E I_z of the gross section, while κ_y follows M_y
  through the bounded secant of the last response.
- **Lateral translation of the XFEM patch.** `fe2::XfemLocal` imposes the relative lateral
  translation of the two element ends on the loaded face of the patch (the `tip_drift` mode
  and `XfemPatchOptions::prescribe_top_y`). This is consistent only for a patch as long as the
  host element.

## XFEM

- **One plane for a bar.** An `xfem::EnrichedRebarTie` and an `xfem::RebarBridge` each act on the
  enriched unknowns of one crack plane, named by its id (1 by default). In an element with
  several crack planes a bar takes one tie or one bridge per plane, and a tie does not see the
  jumps of the other planes.
- **Hexahedral cells.** The sampling of the side volumes of a cut cell of `xfem::Continuum`
  and the inverse map that places the quadrature points of its crack surface work in the
  natural cube [−1, 1]³, so the element supports hexahedral cells only (not checked).

## Output

- **Yield ratio of the bars.** The yield ratio of the reinforcement in the VTK output of the
  continuum local models divides |σ| by a fixed 420. It is a yield ratio only for
  f_y = 420 MPa with stresses in MPa ({doc}`../reference/units`).
- **Crack files of the XFEM patch.** In the crack files of the VTK output of
  `fe2::XfemPatch`, the point array `displacement` holds the jump ⟦u⟧ across the crack, plus
  the offset of the global placement, not the displacement of the point. `crack_opening_max`
  holds the magnitude of the current normal opening, because the XFEM crack records carry no
  largest normal opening (`mat::CrackRecord::max_separation` is the largest effective
  separation of the cohesive law).
- **Collections of the XFEM local model.** The `.pvd` collections `managed_xfem_cracks` and
  `managed_xfem_rebar_tubes` of `fe2::XfemLocal` list two to four files at the same time
  without a part attribute, so a reader shows one of them at each time.
