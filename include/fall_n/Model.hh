#pragma once

#include <cstddef>
#include <optional>

#include "src/petsc/PetscRaii.hh"
#include <array>
#include <vector>
#include <concepts>
#include <functional>
#include <map>
#include <memory>
#include <type_traits>
#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/elem/Continuum.hh>
#include "src/elements/ElementPolicy.hh"
#include <fall_n/bc/traction.hh>
#include <fall_n/elem/Mass.hh>
#include <fall_n/kin.hh>
#include <fall_n/elem/MaterialPoint.hh>
#include <fall_n/bc/Selector.hh>

namespace fall_n {

template <std::size_t dim, typename ElementContainerT>
struct ModelCheckpoint {
    fall_n::petsc::OwnedVec displacement{};
    fall_n::petsc::OwnedVec prescribed{};
    fall_n::petsc::OwnedVec loads{};
    std::optional<ElementContainerT> elements{};

    [[nodiscard]] bool valid() const noexcept {
        return static_cast<bool>(displacement)
            && static_cast<bool>(prescribed);
    }
};

}  // namespace fall_n

// ═══════════════════════════════════════════════════════════════════════════════
//  ModelState.hh — PETSc-independent snapshot of a model's solved state
// ═══════════════════════════════════════════════════════════════════════════════
//
//  Captures the complete post-solve state of a Model in a pure C++ data
//  structure (no PETSc handles, no Eigen types).  This enables:
//
//    1. State transfer between models (staged construction, restart).
//    2. Serialization / deserialization (future: HDF5/JSON).
//    3. Initial condition specification for a new analysis from a
//       previously converged solution.
//
//  ─── Design Rationale ───────────────────────────────────────────────────
//
//  • Pure value type — copyable, movable, no resource ownership.
//    Decoupled from Model<> template parameters so the same ModelState<3>
//    can travel between Model<ElasticPolicy,...> and Model<PlasticPolicy,...>.
//
//  • Stress/strain at Gauss points stored in Voigt notation (plain arrays).
//    This avoids Eigen or MaterialPolicy dependency.
//
//  • Velocity field stored optionally — populated only from DynamicAnalysis.
//
//  ─── Continuation Workflow ──────────────────────────────────────────────
//
//    // Phase 1: solve under gravity
//    Model<...> M1{domain, mat};
//    M1.fix_x(0.0); M1.setup();
//    LinearAnalysis<...> A1{&M1}; A1.solve();
//    auto state = M1.capture_state();
//
//    // Phase 2: apply new loads starting from gravity equilibrium
//    Model<...> M2{domain, mat};
//    M2.apply_initial_state(state);   // u₀ = previous displacement
//    M2.fix_x(0.0); M2.setup();
//    NonlinearAnalysis<...> A2{&M2}; A2.solve();
//
// ═══════════════════════════════════════════════════════════════════════════════


namespace fall_n {

template <std::size_t dim>
struct ModelState {

    static constexpr std::size_t nvoigt = dim * (dim + 1) / 2;

    // ── Per-node data ────────────────────────────────────────────────────

    struct NodalData {
        std::size_t node_id{};
        std::array<double, dim> displacement{};
        std::array<double, dim> velocity{};         // zero for static analyses
    };

    // ── Per-Gauss-point data ─────────────────────────────────────────────

    struct GaussPointData {
        std::array<double, nvoigt> stress{};
        std::array<double, nvoigt> strain{};
    };

    // ── Per-element data ─────────────────────────────────────────────────

    struct ElementData {
        std::size_t element_index{};
        std::vector<GaussPointData> gauss_points;
    };

    // ── Storage ──────────────────────────────────────────────────────────

    std::vector<NodalData>   nodes;
    std::vector<ElementData> elements;

    // ── Queries ──────────────────────────────────────────────────────────

    [[nodiscard]] bool empty() const noexcept {
        return nodes.empty() && elements.empty();
    }

    [[nodiscard]] bool has_element_data() const noexcept {
        return !elements.empty();
    }

    [[nodiscard]] std::size_t num_nodes() const noexcept {
        return nodes.size();
    }

    [[nodiscard]] std::size_t num_elements() const noexcept {
        return elements.size();
    }
};

}  // namespace fall_n


// https://www.dealii.org/current/doxygen/deal.II/namespacePETScWrappers.html
// https://stackoverflow.com/questions/872675/policy-based-design-and-best-practices-c

//using LinealElastic3D = ElasticRelation<ThreeDimensionalMaterial>;
//using LinealElastic2D = ElasticRelation<PlaneMaterial>;
//using LinealElastic1D = ElasticRelation<UniaxialMaterial>;

namespace fall_n {

// The MaterialPolicy defines the constitutive relation and the number of dimensions.
// The KinematicPolicy selects the kinematic formulation (SmallStrain by default).
template <
    typename MaterialPolicy,
    typename KinematicPolicy = fall_n::kin::SmallStrain,
    std::size_t ndofs = MaterialPolicy::dim, //Default: Solid Model with "dim" displacements per node.
    typename ElemPolicy = SingleElementPolicy<elem::Continuum<MaterialPolicy, ndofs, KinematicPolicy>>
    >
class Model{

public:    
    using space_type = MaterialPolicy;
    using kinematics_type = KinematicPolicy;
    using element_policy_type  = ElemPolicy;
    using material_type         = fall_n::Material<MaterialPolicy>;
    using element_type      = typename ElemPolicy::element_type;
    using container_type    = typename ElemPolicy::container_type;
    using constraints_type = std::map<PetscInt, std::pair<std::vector<PetscInt>, std::vector<PetscScalar>>>; 
    
    static constexpr std::size_t dim{MaterialPolicy::dim};
    using dof_hook_type     = std::function<void(fall_n::Domain<dim>&)>;
    static constexpr fall_n::kin::ElementFamilyKind element_family_kind =
        element_type::element_family_kind;
    static constexpr fall_n::kin::FormulationKind formulation_kind =
        element_type::formulation_kind;
    static constexpr fall_n::kin::FamilyFormulationAuditScope family_formulation_audit_scope =
        element_type::family_formulation_audit_scope;
    using checkpoint_type   = ModelCheckpoint<dim, container_type>;

    // ── Explicitly non-copyable, movable ─────────────────────────────
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&)                 = default;
    Model& operator=(Model&&)      = default;

private:
    fall_n::Domain<dim>*      domain_;
    constraints_type constraints_; 

    // ── PETSc resources (RAII-managed) ───────────────────────────────
    fall_n::petsc::OwnedSection  dof_section_{};

    container_type elements_;

    fall_n::petsc::OwnedVec loads_{};
    fall_n::petsc::OwnedVec prescribed_{};
    fall_n::petsc::OwnedVec state_{};

    fall_n::petsc::OwnedMat K_{};

    // Snapshot helpers for capture/restore_checkpoint: clone_vec_ duplicates
    // and deep-copies a source vector into a fresh destination; copy_if_both_
    // copies into an existing destination.  Both are no-ops on null handles.
    static void clone(const fall_n::petsc::OwnedVec& src, fall_n::petsc::OwnedVec& dst) {
        if (src) {
            FALL_N_PETSC_CHECK(VecDuplicate(src.get(), dst.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(src.get(), dst.get()));
        }
    }
    static void copy_into(const fall_n::petsc::OwnedVec& src,
                              const fall_n::petsc::OwnedVec& dst) {
        if (src && dst) {
            FALL_N_PETSC_CHECK(VecCopy(src.get(), dst.get()));
        }
    }

public:

    struct ImposedValueUpdate {
        std::size_t node_idx;
        std::size_t local_dof;
        double value;
    };

    // ── Element access ───────────────────────────────────────────────
    const container_type& elements() const noexcept { return elements_; }
          container_type& elements()       noexcept { return elements_; }

    std::size_t num_elements() const noexcept { return elements_.size(); }

    // ── PETSc handle access (non-owning views) ──────────────────────
    Vec  displacement()        const noexcept { return state_.get(); }
    Vec  prescribed()    const noexcept { return prescribed_.get(); }
    Vec  loads()        const noexcept { return loads_.get(); }
    Mat  K()    const noexcept { return K_.get(); }

    auto& domain()       { return *domain_; }
    const auto& domain() const { return *domain_; }
    auto  dm()         { return domain_->plex.dm; };

    [[nodiscard]] checkpoint_type checkpoint() const {
        checkpoint_type checkpoint;

        clone(state_, checkpoint.displacement);
        clone(prescribed_, checkpoint.prescribed);
        clone(loads_, checkpoint.loads);

        checkpoint.elements = elements_;

        return checkpoint;
    }

    void restore(const checkpoint_type& checkpoint) {
        if (checkpoint.elements) {
            elements_ = *checkpoint.elements;
        }

        copy_into(checkpoint.displacement, state_);
        copy_into(checkpoint.prescribed, prescribed_);
        copy_into(checkpoint.loads, loads_);

        update_strains();
    }

private:

    void declare_dofs(){ for (auto &element : elements_) element.declare_dofs();}

    void run_hook(const dof_hook_type& dof_layout_hook)
    {
        if (dof_layout_hook) {
            dof_layout_hook(*domain_);
        }
    }

    void index_dofs(){
        PetscSection local_section;
        PetscInt ndof, offset;

        DMGetLocalSection(domain_->plex.dm, &local_section);
        for (auto &node : domain_->nodes()){

            PetscSectionGetDof   (local_section, node.plex_id.value(), &ndof  );
            PetscSectionGetOffset(local_section, node.plex_id.value(), &offset);

            node.set_dof_index(std::ranges::iota_view{offset, offset + ndof});//Esto podría ser otro RANGE con los índices óptimos luego de un reordenamiento tipo Cuthill-McKee.
        }
    };

public:

    void create_dof_section (){ // Current contract: non-interpolated cell-vertex DMPlex.
                              // Mixed 1D/2D/3D cells are allowed; analysis DOFs
                              // still live only on depth-0 vertices.

        PetscInt pStart, pEnd;

        FALL_N_PETSC_CHECK(PetscSectionCreate(PETSC_COMM_WORLD, dof_section_.ptr()));

        FALL_N_PETSC_CHECK(DMPlexGetChart(domain_->plex.dm, &pStart, &pEnd));

        // Use the full DM chart [pStart, pEnd) instead of [vStart, vEnd).
        // Workaround: PETSc ≤3.24 PetscSectionSetConstraintIndices()
        // accesses atlasDof[point] instead of atlasDof[point - pStart],
        // causing out-of-bounds reads when pStart > 0 and pStart > (pEnd-pStart).
        // Setting pStart = 0 makes the raw index coincide with the adjusted one.
        // Elements simply keep 0 DOFs.
        FALL_N_PETSC_CHECK(PetscSectionSetChart(dof_section_.get(), pStart, pEnd));
        for (auto &node: domain_->nodes()) {
            FALL_N_PETSC_CHECK(PetscSectionSetDof(dof_section_.get(), node.plex_id.value(), node.num_dofs())); 
            }
    };

    void setup_constraints(){
        for (auto it = constraints_.begin(); it != constraints_.end(); ) {
            PetscInt point_dof = 0;
            FALL_N_PETSC_CHECK(
                PetscSectionGetDof(dof_section_.get(), it->first, &point_dof));

            auto& [dof_indices, values] = it->second;
            std::vector<PetscInt> filtered_dofs;
            std::vector<PetscScalar> filtered_values;
            filtered_dofs.reserve(dof_indices.size());
            filtered_values.reserve(values.size());
            for (std::size_t i = 0; i < dof_indices.size(); ++i) {
                if (dof_indices[i] >= 0 && dof_indices[i] < point_dof) {
                    filtered_dofs.push_back(dof_indices[i]);
                    filtered_values.push_back(i < values.size()
                        ? values[i]
                        : PetscScalar{0.0});
                }
            }

            if (filtered_dofs.empty()) {
                it = constraints_.erase(it);
            } else {
                dof_indices = std::move(filtered_dofs);
                values = std::move(filtered_values);
                ++it;
            }
        }

        for (auto &[plex_id, idx] : constraints_){
            FALL_N_PETSC_CHECK(PetscSectionAddConstraintDof(dof_section_.get(), plex_id,static_cast<PetscInt>(idx.first.size())));
        }

        FALL_N_PETSC_CHECK(PetscSectionSetUp(dof_section_.get()));
        
        for (const auto &[plex_id, idx] : constraints_){
            FALL_N_PETSC_CHECK(PetscSectionSetConstraintIndices(dof_section_.get(), plex_id, idx.first.data()));
            }

        FALL_N_PETSC_CHECK(DMSetLocalSection(domain_->plex.dm, dof_section_.get()));
        FALL_N_PETSC_CHECK(DMSetUp(domain_->plex.dm));

        index_dofs(); // Set the dof index for each node in the domain IN EACH NODE OBJECT.
    }

    void create_vectors(){
        FALL_N_PETSC_CHECK(DMCreateLocalVector(domain_->plex.dm, loads_.ptr()));
        FALL_N_PETSC_CHECK(DMCreateLocalVector(domain_->plex.dm, prescribed_.ptr()));
        FALL_N_PETSC_CHECK(VecDuplicate(prescribed_.get(), state_.ptr()));

        FALL_N_PETSC_CHECK(VecSet(loads_.get()           , 0.0));
        FALL_N_PETSC_CHECK(VecSet(prescribed_.get(), 0.0));
        FALL_N_PETSC_CHECK(VecSet(state_.get()          , 0.0));
    };

    void create_matrix(){
        FALL_N_PETSC_CHECK(DMCreateMatrix(domain_->plex.dm, K_.ptr()));
        // Allow dynamic allocation for entries missed by DMPlex preallocation
        // (unstructured simplex meshes may have adjacency underestimates).
        FALL_N_PETSC_CHECK(MatSetOption(K_.get(), MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
        FALL_N_PETSC_CHECK(MatZeroEntries(K_.get()));
    };

    // ── Fill imposed solution from non-zero constraint values ────────
    //
    //  After setup_boundary_conditions() assigns DOF indices and
    //  setup_vectors() creates the PETSc vectors, this method populates
    //  global_imposed_solution_ with any non-zero prescribed displacement
    //  values stored in constraints_.
    //
    //  For homogeneous Dirichlet (all values = 0), this is a no-op.
    //  For non-zero Dirichlet (imposed displacements), the values are
    //  placed in the correct local DOF slots.
    //
    //  NonlinearAnalysis and DynamicAnalysis evaluate internal forces with
    //  the full u, imposed values included. LinearAnalysis moves the
    //  coupling K_fc u_c to its right-hand side.

    void fill_prescribed(){
        bool has_nonzero = false;

        for (const auto& node : domain_->nodes()) {
            auto plex_id = node.plex_id.value();
            auto it = constraints_.find(plex_id);
            if (it == constraints_.end()) continue;

            const auto& [dof_indices, values] = it->second;
            auto all_dofs = node.dofs();

            for (std::size_t i = 0; i < dof_indices.size(); ++i) {
                if (values[i] != 0.0) {
                    VecSetValueLocal(prescribed_.get(),
                                     all_dofs[dof_indices[i]],
                                     values[i], INSERT_VALUES);
                    has_nonzero = true;
                }
            }
        }

        if (has_nonzero) {
            VecAssemblyBegin(prescribed_.get());
            VecAssemblyEnd(prescribed_.get());
        }
    }

    void setup(){
        setup_constraints();
        create_vectors();
        fill_prescribed();
        create_matrix();
    };

    // ═══════════════════════════════════════════════════════════════════
    //  Per-DOF Constraint API
    // ═══════════════════════════════════════════════════════════════════
    //
    //  These methods provide fine-grained control over Dirichlet BCs.
    //  Constraint indices within each node are kept sorted (PETSc
    //  requirement for PetscSectionSetConstraintIndices).

    /// Constrain a single DOF of a node.  value = prescribed displacement.
    /// Multiple calls for the same (node, dof) update the value.
    void prescribe(std::size_t node_idx, std::size_t local_dof,
                       double value = 0.0) noexcept
    {
        auto& node    = domain_->node(node_idx);
        auto  plex_id = node.plex_id.value();
        auto  dof     = static_cast<PetscInt>(local_dof);

        auto& [dof_indices, values] = constraints_[plex_id];

        // Insert in sorted order (PETSc requires sorted constraint indices)
        auto it = std::lower_bound(dof_indices.begin(), dof_indices.end(), dof);
        if (it != dof_indices.end() && *it == dof) {
            // Update existing
            auto idx = static_cast<std::size_t>(std::distance(dof_indices.begin(), it));
            values[idx] = static_cast<PetscScalar>(value);
        } else {
            // Insert new
            auto idx = static_cast<std::size_t>(std::distance(dof_indices.begin(), it));
            dof_indices.insert(it, dof);
            values.insert(values.begin() + static_cast<std::ptrdiff_t>(idx),
                          static_cast<PetscScalar>(value));
        }
    }

    /// Update only the VALUE of an already-constrained DOF in both the
    /// in-memory map and the PETSc imposed-solution vector.
    ///
    /// Precondition: the DOF must have been constrained (via constrain_dof
    /// or fix_node) BEFORE setup() was called, so that the DM section
    /// already accounts for it.  This method never mutates the section.
    ///
    /// Safe convenience wrapper for one prescribed DOF edit inside an
    /// incremental stepping loop. Batches with exactly one entry and
    /// finalizes the PETSc local vector immediately.
    void set_prescribed(std::size_t node_idx, std::size_t local_dof,
                              double value) noexcept
    {
        queue_prescribed(node_idx, local_dof, value);
        flush_prescribed();
    }

    /// Queue one imposed-value edit without assembling the PETSc vector yet.
    ///
    /// This is the low-level path for incremental-control policies that touch
    /// several constrained DOFs inside one runtime step. Call
    /// finalize_imposed_solution() once after batching all edits.
    void queue_prescribed(std::size_t node_idx,
                                       std::size_t local_dof,
                                       double value) noexcept
    {
        prescribe(node_idx, local_dof, value);

        auto& node = domain_->node(node_idx);
        auto all_dofs = node.dofs();
        VecSetValueLocal(prescribed_.get(),
                         all_dofs[local_dof],
                         static_cast<PetscScalar>(value),
                         INSERT_VALUES);
    }

    /// Finalize imposed-solution edits so PETSc residual/Jacobian callbacks
    /// always see an assembled local vector.
    void flush_prescribed() noexcept
    {
        if (!prescribed_) {
            return;
        }
        VecAssemblyBegin(prescribed_.get());
        VecAssemblyEnd(prescribed_.get());
    }

    /// Constrain ALL DOFs of a node to zero. Replaces any earlier
    /// constraint on that node, partial or not.
    void fix_node(std::size_t node_idx) noexcept {
        auto& node = domain_->node(node_idx);
        auto  num_dofs = node.num_dofs();
        auto  plex_id  = node.plex_id.value();

        auto dofs_idx = std::vector<PetscInt>(num_dofs);
        std::iota(dofs_idx.begin(), dofs_idx.end(), 0);

        constraints_[plex_id] = {std::move(dofs_idx),
                                 std::vector<PetscScalar>(num_dofs, 0.0)};
    }

    /// Constrain ALL DOFs of a node with prescribed values.
    void prescribe(std::size_t node_idx,
                        const std::array<double, ndofs>& values) noexcept
    {
        auto& node    = domain_->node(node_idx);
        auto  plex_id = node.plex_id.value();

        auto dofs_idx = std::vector<PetscInt>(ndofs);
        std::iota(dofs_idx.begin(), dofs_idx.end(), 0);

        auto vals = std::vector<PetscScalar>(values.begin(), values.end());
        constraints_[plex_id] = {std::move(dofs_idx), std::move(vals)};
    }

    // ═══════════════════════════════════════════════════════════════════
    //  Selector-based Constraint API
    // ═══════════════════════════════════════════════════════════════════
    //
    //  Apply constraints to all nodes matching a compile-time predicate.
    //  Selectors are any callable  f(const Node<dim>&) → bool.
    //  See NodeSelector.hh for built-in selectors and combinators.

    /// Constrain a single DOF for all nodes matching the selector.
    ///
    /// The constraint on Selector keeps this template out of overload resolution when the
    /// first argument is a node id.
    template <typename Selector>
        requires std::predicate<Selector&, const fall_n::Node<dim>&>
    void prescribe(Selector&& sel, std::size_t local_dof,
                             double value = 0.0) noexcept
    {
        for (const auto& node : domain_->nodes()) {
            if (sel(node)) {
                prescribe(node.id(), local_dof, value);
            }
        }
    }

    /// Constrain ALL DOFs (homogeneous) for all nodes matching the selector.
    template <typename Selector>
        requires std::predicate<Selector&, const fall_n::Node<dim>&>
    void constrain_where(Selector&& sel) noexcept
    {
        for (const auto& node : domain_->nodes()) {
            if (sel(node)) {
                fix_node(node.id());
            }
        }
    }

    /// Constrain ALL DOFs with prescribed values for all matching nodes.
    template <typename Selector>
        requires std::predicate<Selector&, const fall_n::Node<dim>&>
    void constrain_where(Selector&& sel,
                         const std::array<double, ndofs>& values) noexcept
    {
        for (const auto& node : domain_->nodes()) {
            if (sel(node)) {
                prescribe(node.id(), values);
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    //  Legacy API (backward compatibility)
    // ═══════════════════════════════════════════════════════════════════
    //
    //  fix_x and fix_z fix ALL DOFs of nodes on a coordinate plane.
    //  For single-direction roller BCs, use constrain_dof_where instead:
    //
    //    M.constrain_dof_where(fn::PlaneSelector{0, 0.0}, 0);  // fix u_x only
    //    M.fix_x(0.0);  // fixes u_x, u_y, u_z (clamped)

    void fix_x(const double val, const double tol = 1.0e-6) noexcept { constrain_where(fall_n::bc::PlaneSelector{0, val, tol}); }
    void fix_z(const double val, const double tol = 1.0e-6) noexcept { constrain_where(fall_n::bc::PlaneSelector{2, val, tol}); }

    void add_load(std::size_t node_idx, auto... force_components)
    requires (std::is_convertible_v<decltype(force_components), PetscScalar> && ...){
        
        const PetscScalar force[] = {static_cast<PetscScalar>(force_components)...};

        PetscSection local_section = nullptr;
        PetscInt num_dofs = 0;
        PetscInt offset   = 0;
        const auto plex_id = domain_->node(node_idx).plex_id.value();

        DMGetLocalSection(domain_->plex.dm, &local_section);
        PetscSectionGetDof(local_section, plex_id, &num_dofs);

        if (sizeof...(force_components) != static_cast<std::size_t>(num_dofs))
            throw std::runtime_error("Force components size mismatch.");

        PetscSectionGetOffset(local_section, plex_id, &offset);

        std::array<PetscInt, sizeof...(force_components)> dofs{};
        for (PetscInt i = 0; i < num_dofs; ++i) {
            dofs[static_cast<std::size_t>(i)] = offset + i;
        }

        VecSetValuesLocal(loads_.get(), num_dofs, dofs.data(), force, ADD_VALUES);

        VecAssemblyBegin (loads_.get());
        VecAssemblyEnd   (loads_.get());
    }   

    // ── Consistent surface traction (proper Neumann BC) ─────────────────
    //
    //  Applies uniform traction  t ∈ ℝ^dim  on a boundary surface group.
    //  The consistent nodal forces  f_I = ∫_Γ N_I t dA  are computed by
    //  Gauss quadrature over each surface element and assembled into the
    //  PETSc local nodal_forces vector.
    //
    //  group_name: physical group name from the Gmsh mesh (e.g., "Load")
    //
    void apply_surface_traction(const std::string& group_name, auto... traction_components)
    requires (sizeof...(traction_components) == dim
              && (std::is_convertible_v<decltype(traction_components), double> && ...))
    {
        auto surf_elems = domain_->faces(group_name);
        if (surf_elems.empty()) {
            std::cerr << "Warning: No boundary elements found for group '" 
                      << group_name << "'\n";
            return;
        }

        std::array<double, dim> traction = {static_cast<double>(traction_components)...};
        fall_n::bc::apply_traction<dim>(surf_elems, traction, loads_.get());
    }

    // ═══════════════════════════════════════════════════════════════════
    //  State Capture / Restore  (for analysis continuation)
    // ═══════════════════════════════════════════════════════════════════
    //
    //  capture_state():  Extracts the current solved state (nodal
    //  displacements + GP stress/strain) into a PETSc-independent
    //  ModelState<dim>.  Call AFTER a successful solve.

    [[nodiscard]] ModelState<dim> capture_state() const {
        ModelState<dim> state;

        // ── Nodal displacements ──────────────────────────────────────
        const PetscScalar* u_arr;
        VecGetArrayRead(state_.get(), &u_arr);

        state.nodes.reserve(domain_->nodes().size());
        for (const auto& node : domain_->nodes()) {
            typename ModelState<dim>::NodalData nd;
            nd.node_id = node.id();
            auto dofs = node.dofs();
            for (std::size_t d = 0; d < dim && d < dofs.size(); ++d)
                nd.displacement[d] = u_arr[dofs[d]];
            state.nodes.push_back(nd);
        }

        VecRestoreArrayRead(state_.get(), &u_arr);

        // ── Element Gauss-point stress/strain ────────────────────────
        if constexpr (requires { elements_.front().material_points(); }) {
            state.elements.reserve(elements_.size());
            for (std::size_t e = 0; e < elements_.size(); ++e) {
                typename ModelState<dim>::ElementData ed;
                ed.element_index = e;
                const auto& mps = elements_[e].material_points();
                ed.gauss_points.reserve(mps.size());
                // Elements that know their reported stress (the updated Lagrangian
                // continuum reports σ from the current configuration) read it from the
                // element displacements; the others evaluate the law at the stored strain.
                constexpr bool reports = requires(const Eigen::VectorXd& u) {
                    elements_[e].reported_stress(std::size_t{0}, u);
                };
                Eigen::VectorXd u_e;
                if constexpr (reports)
                    u_e = elements_[e].reported_stress_input(state_.get());
                std::size_t gp = 0;
                for (const auto& mp : mps) {
                    typename ModelState<dim>::GaussPointData gpd;
                    const auto& strain_state = mp.strain();
                    // Copy strain (Voigt) — num_components is a compile-time constant
                    constexpr std::size_t nc = std::remove_cvref_t<
                        decltype(strain_state)>::num_components;
                    for (std::size_t v = 0;
                         v < ModelState<dim>::nvoigt && v < nc; ++v)
                        gpd.strain[v] = strain_state[v];
                    // Compute and copy stress
                    auto copy_stress = [&gpd](const auto& stress) {
                        constexpr std::size_t sc = std::remove_cvref_t<
                            decltype(stress)>::num_components;
                        for (std::size_t v = 0;
                             v < ModelState<dim>::nvoigt && v < sc; ++v)
                            gpd.stress[v] = stress[v];
                    };
                    if constexpr (reports)
                        copy_stress(elements_[e].reported_stress(gp, u_e));
                    else
                        copy_stress(mp.stress(strain_state));
                    ++gp;
                    ed.gauss_points.push_back(gpd);
                }
                state.elements.push_back(std::move(ed));
            }
        }

        return state;
    }

    /// Number of constrained DOFs across all nodes.
    [[nodiscard]] std::size_t num_constraints() const noexcept {
        std::size_t n = 0;
        for (const auto& [plex_id, info] : constraints_)
            n += info.first.size();
        return n;
    }

    /// Query: is a specific node constrained?
    [[nodiscard]] bool is_constrained(std::size_t node_idx) const noexcept {
        auto plex_id = domain_->node(node_idx).plex_id.value();
        return constraints_.find(plex_id) != constraints_.end();
    }

    /// Query: is a specific DOF of a node constrained?
    [[nodiscard]] bool is_constrained(std::size_t node_idx,
                                          std::size_t local_dof) const noexcept
    {
        auto plex_id = domain_->node(node_idx).plex_id.value();
        auto it = constraints_.find(plex_id);
        if (it == constraints_.end()) return false;
        auto dof = static_cast<PetscInt>(local_dof);
        return std::binary_search(it->second.first.begin(),
                                  it->second.first.end(), dof);
    }

    /// Get the prescribed value for a constrained DOF (0.0 if not constrained).
    [[nodiscard]] double prescribed_value(std::size_t node_idx,
                                          std::size_t local_dof) const noexcept
    {
        auto plex_id = domain_->node(node_idx).plex_id.value();
        auto it = constraints_.find(plex_id);
        if (it == constraints_.end()) return 0.0;
        const auto& [dof_indices, values] = it->second;
        auto dof = static_cast<PetscInt>(local_dof);
        auto dit = std::lower_bound(dof_indices.begin(), dof_indices.end(), dof);
        if (dit != dof_indices.end() && *dit == dof) {
            auto idx = static_cast<std::size_t>(std::distance(dof_indices.begin(), dit));
            return static_cast<double>(values[idx]);
        }
        return 0.0;
    }       

    void add_K(Mat analysis_K){
        for (auto &element : elements_) element.add_K(analysis_K);

        FALL_N_PETSC_CHECK(MatAssemblyBegin(analysis_K, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd  (analysis_K, MAT_FINAL_ASSEMBLY));
    }

    // ── Mass matrix assembly (for dynamics) ──────────────────────────
    //
    //  Assembles the global consistent mass matrix M by summing
    //  element-level contributions:  M = Σ_e M_e
    //
    //  Elements must have had their density set (via set_density)
    //  before calling this.

    void assemble_mass(Mat M) {
        FALL_N_PETSC_CHECK(MatZeroEntries(M));
        for (auto& element : elements_) {
            if constexpr (requires { element.add_mass(M); }) {
                element.add_mass(M);
            }
        }
        FALL_N_PETSC_CHECK(MatAssemblyBegin(M, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(M, MAT_FINAL_ASSEMBLY));
    }

    // ── Set density on all elements ──────────────────────────────────

    void set_density(double rho) {
        for (auto& element : elements_) {
            if constexpr (requires { element.set_density(rho); }) {
                element.set_density(rho);
            }
        }
    }

    // ── Set density per physical group ───────────────────────────────

    void set_density(const std::map<std::string, double>& density_map,
                     double default_density = 0.0)
    {
        for (auto& element : elements_) {
            double rho = default_density;
            if constexpr (requires { element.group(); }) {
                if (element.has_group()) {
                    auto it = density_map.find(element.group());
                    if (it != density_map.end()) rho = it->second;
                }
            }
            if constexpr (requires { element.set_density(rho); }) {
                element.set_density(rho);
            }
        }
    }

    void set_lumping(elem::Lumping policy) {
        for (auto& element : elements_) {
            if constexpr (requires { element.set_lumping(policy); }) {
                element.set_lumping(policy);
            }
        }
    }

    void update_strains(){
        if constexpr (requires(element_type e, Model& m) { e.set_material_point_state(m); }) {
            for (auto &element : elements_) {
                element.set_material_point_state(*this);
            }
        }
        // For structural elements, commit_material_state already handles state update.
    }

    // Constructors

    // Constructor 1: auto-creates elements from domain geometries + material.
    //   Works for ContinuumElement, BeamElement, or any concrete element type
    //   constructible from (ElementGeometry<dim>*, MaterialT).
    Model(fall_n::Domain<dim> &domain,
          material_type default_mat,
          dof_hook_type dof_layout_hook = {})
        requires (std::constructible_from<element_type, fall_n::mesh::Cell<dim>*, material_type>)
        : domain_(std::addressof(domain))
    {
        elements_.reserve(domain_->num_cells()); // El dominio ya debe tener TODOS LOS ELEMENTOS GEOMETRICOS CREADOS!

        // GEOMETRIC ELEMENT WRAPPING        
        for (auto &element : domain_->cells()){ //By now all elements are ContinuumElements
            elements_.emplace_back(element_type{std::addressof(element), default_mat}); //By default, all elements have the same material
        }

        // PETSC SETUP
        DMSetVecType(domain_->plex.dm, VECSTANDARD);        
        DMSetDimension(domain_->plex.dm, static_cast<PetscInt>(domain_->plex_dim()));
        DMSetBasicAdjacency(domain_->plex.dm, PETSC_FALSE, PETSC_TRUE); // Set the adjacency information for the FEM mesh.

        declare_dofs(); // 1. Set standard element DOFs.
        run_hook(dof_layout_hook); // 1b. Optional family-specific DOF extensions.
        create_dof_section();         // 2. Set the sieve layout for the mesh
    }

    // Constructor 2: takes pre-built elements (for type-erased wrappers
    //   like StructuralElement, or any case where element construction
    //   differs from the simple (geometry*, material) pattern).
    Model(fall_n::Domain<dim> &domain,
          container_type pre_built,
          dof_hook_type dof_layout_hook = {})
        : domain_(std::addressof(domain)),
          elements_(std::move(pre_built))
    {
        // PETSC SETUP
        DMSetVecType(domain_->plex.dm, VECSTANDARD);        
        DMSetDimension(domain_->plex.dm, static_cast<PetscInt>(domain_->plex_dim()));
        DMSetBasicAdjacency(domain_->plex.dm, PETSC_FALSE, PETSC_TRUE);

        declare_dofs();
        run_hook(dof_layout_hook);
        create_dof_section();
    }

    // Constructor 3: multi-material — assigns material per physical group.
    //
    //   material_map: physical group name → material instance.
    //   Each element's geometry must carry a physical_group() set by the
    //   mesh builder; elements whose group is not in the map receive
    //   default_mat (if provided) or trigger an error.
    //
    //   Usage:
    //     std::map<std::string, MaterialT> mats{
    //         {"Steel",    Material<...>{...}},
    //         {"Concrete", Material<...>{...}},
    //     };
    //     Model M{domain, mats};
    //
    Model(fall_n::Domain<dim> &domain,
          const std::map<std::string, material_type>& material_map,
          std::optional<material_type> default_mat = std::nullopt,
          dof_hook_type dof_layout_hook = {})
        requires (std::constructible_from<element_type, fall_n::mesh::Cell<dim>*, material_type>)
        : domain_(std::addressof(domain))
    {
        elements_.reserve(domain_->num_cells());

        for (auto &geom : domain_->cells()) {
            const auto& group = geom.group();

            if (auto it = material_map.find(group); it != material_map.end()) {
                elements_.emplace_back(element_type{std::addressof(geom), it->second});
            } else if (default_mat.has_value()) {
                elements_.emplace_back(element_type{std::addressof(geom), *default_mat});
            } else {
                throw std::runtime_error(
                    "Model: no material for physical group '" + group
                    + "' and no default material provided.");
            }
        }

        // PETSC SETUP
        DMSetVecType(domain_->plex.dm, VECSTANDARD);
        DMSetDimension(domain_->plex.dm, static_cast<PetscInt>(domain_->plex_dim()));
        DMSetBasicAdjacency(domain_->plex.dm, PETSC_FALSE, PETSC_TRUE);

        declare_dofs();
        run_hook(dof_layout_hook);
        create_dof_section();
    }

    Model() = delete;

    // ── Destructor: RAII does the work ───────────────────────────────
    //
    //  All PETSc resources are owned by petsc::Owned{Vec,Mat,Section}
    //  members whose destructors call the appropriate PETSc Destroy
    //  function.  No manual cleanup needed.
    ~Model() = default;

};

}  // namespace fall_n
