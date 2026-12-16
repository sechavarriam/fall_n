#ifndef FALL_N_BEAM_ELEMENT_HH
#define FALL_N_BEAM_ELEMENT_HH

// =============================================================================
//  BeamElement<BeamPolicy, Dim, AsmPolicy>
// =============================================================================
//
//  Timoshenko beam finite element satisfying the FiniteElement concept.
//
//  Template parameters:
//    BeamPolicy  — BeamMaterial<N, Dim>  (e.g. TimoshenkoBeam2D, TimoshenkoBeam3D)
//    Dim         — spatial dimension (2 or 3)
//    AsmPolicy   — assembly::DirectAssembly or assembly::CondensedAssembly
//
//  Kinematics (2-node linear, LOCAL coordinates):
//
//    2D Timoshenko beam (3 DOFs/node: u, v, θ):
//      ε  = du/ds          — axial strain
//      κ  = dθ/ds          — curvature
//      γ  = dv/ds − θ      — shear strain
//
//    3D Timoshenko beam (6 DOFs/node: u,v,w,θx,θy,θz):
//      ε   = du_x/ds       — axial strain
//      κ_y = dθ_y/ds       — curvature about y
//      κ_z = dθ_z/ds       — curvature about z
//      γ_y = du_y/ds − θ_z — shear strain y
//      γ_z = du_z/ds + θ_y — shear strain z
//      φ'  = dθ_x/ds       — twist rate
//
//  The element:
//    1. Computes the local frame R from node coordinates
//    2. Transforms global DOFs → local DOFs via T = blkdiag(R, R, …)
//    3. Applies B operator in local coordinates
//    4. Assembles K_global = Tᵀ · K_local · T into PETSc
//
//  Satisfies FiniteElement for use with Model and NLAnalysis.
//
// =============================================================================

#include <array>
#include <cstddef>
#include <cmath>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/mesh/Cell.hh>
#include "section/MaterialSection.hh"
#include <fall_n/geom/SectionShape.hh>
#include "assembly/AssemblyPolicy.hh"
#include "FiniteElementConcept.hh"
#include <fall_n/kin.hh>

#include <fall_n/Material.hh>


namespace fall_n::elem {

template <typename BeamPolicy,
          std::size_t Dim = BeamPolicy::dim,
          typename KinematicPolicy = fall_n::kin::beam::SmallRotation,
          typename AsmPolicy = assembly::DirectAssembly>
    requires fall_n::kin::beam::Formulation<KinematicPolicy> &&
             fall_n::kin::FamilyNormativelySupportedKinematicPolicy<
                 fall_n::kin::ElementFamilyKind::beam_1d,
                 KinematicPolicy>
class BeamElement {

    // ========================= Types =========================================

public:
    using kinematic_policy_type = KinematicPolicy;
    static constexpr fall_n::kin::ElementFamilyKind element_family_kind =
        fall_n::kin::ElementFamilyKind::beam_1d;
    static constexpr fall_n::kin::FormulationKind formulation_kind =
        fall_n::kin::beam::BeamKinematicFormulationTraits<KinematicPolicy>::formulation_kind;
    static constexpr fall_n::kin::FamilyFormulationAuditScope family_formulation_audit_scope =
        fall_n::kin::beam::BeamKinematicFormulationTraits<KinematicPolicy>::audit_scope;

private:
    static constexpr auto dim          = Dim;
    static constexpr auto num_strains  = BeamPolicy::strain_type::num_components;
    static constexpr auto topological_dim = 1; // beam = 1D topology

    using StateVariableT  = typename BeamPolicy::StateVariableT;
    using MaterialT       = fall_n::Material<BeamPolicy>;
    using MaterialSectionT = MaterialSection<BeamPolicy, Dim>;

    // DOFs per node: in 2D = 3 (u,v,θ), in 3D = 6 (u,v,w,θx,θy,θz)
    static constexpr std::size_t dofs_per_node = (Dim == 2) ? 3 : 6;
    static constexpr std::size_t total_dofs    = dofs_per_node * 2; // always 2-node

    using BMatrixT = Eigen::Matrix<double, num_strains, total_dofs>;
    using KMatrixT = Eigen::Matrix<double, total_dofs,  total_dofs>;
    using TMatrixT = Eigen::Matrix<double, total_dofs,  total_dofs>;

    // ========================= Data ==========================================

    fall_n::mesh::Cell<Dim>*          geometry_;
    std::vector<MaterialSectionT>  sections_{};

    [[no_unique_address]] AsmPolicy assembly_;

    double density_{0.0};  ///< Mass density ρ [force·s²/length⁴] for dynamics

    // Element frame (rotation matrix: local → global is Rᵀ)
    fall_n::kin::beam::Axes<Dim> frame0_{};  ///< Reference-configuration frame
    fall_n::kin::beam::Axes<Dim> frame_n_{}; ///< Frame of the last evaluated configuration

    using KinematicsT = typename KinematicPolicy::template Kinematics<Dim>;
    using LocalVectorT = Eigen::Vector<double, total_dofs>;

    /// History of the kinematic policy (committed nodal rotations of the 3D
    /// corotational beam); copied with the element by model checkpoints.
    typename KinematicPolicy::template State<Dim> kinematic_state_{};

    // ── DOF index cache ─────────────────────────────────────────────────
    mutable std::vector<PetscInt> dof_indices_;
    mutable bool                  dofs_cached_{false};

    void ensure_dof_cache() const noexcept {
        if (dofs_cached_) return;
        collect_dof_indices();
    }

    void collect_dof_indices() const noexcept {
        const auto total = dofs_per_node * num_nodes();
        dof_indices_.clear();
        dof_indices_.reserve(total);
        for (std::size_t i = 0; i < num_nodes(); ++i)
            for (const auto idx : geometry_->node(i).dofs())
                dof_indices_.push_back(idx);
        dofs_cached_ = true;
    }

    void invalidate_dof_cache() noexcept { dofs_cached_ = false; }

    // ── Element-level computations ──────────────────────────────────────

    // Reference-configuration node coordinates.
    auto node_coords() const {
        const auto& x0_ref = geometry_->node_point(0).coord();
        const auto& x1_ref = geometry_->node_point(1).coord();

        Eigen::Vector<double, Dim> x0, x1;
        for (std::size_t i = 0; i < Dim; ++i) {
            x0[i] = x0_ref[i];
            x1[i] = x1_ref[i];
        }
        return std::make_pair(x0, x1);
    }

    // Compute element frame from reference configuration.
    void compute_frame() noexcept {
        auto [x0, x1] = node_coords();
        frame0_ = KinematicPolicy::template make_axes<Dim>(x0, x1);
        frame_n_ = frame0_;
    }

    // Kinematics for the global element DOFs u_e: current frame and local DOFs
    // of the linear element on the reference length.
    KinematicsT kinematics_of(const Eigen::VectorXd& u_e) const {
        auto [x0, x1] = node_coords();
        const LocalVectorT u = u_e.template head<total_dofs>();
        return KinematicPolicy::template evaluate<Dim>(frame0_, kinematic_state_, x0, x1, u);
    }

    // As kinematics_of, also keeping the current frame for rotation_matrix().
    KinematicsT kinematics(const Eigen::VectorXd& u_e) {
        auto k = kinematics_of(u_e);
        frame_n_ = k.frame;
        return k;
    }

    // Local internal force f = ∫ Bᵀ σ ds for local DOFs u_loc.
    LocalVectorT local_force(const LocalVectorT& u_loc) {
        LocalVectorT f = LocalVectorT::Zero();
        const auto ngp = geometry_->num_points();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double w  = geometry_->weight(gp);
            const double dm = geometry_->measure_density(xi_view);
            const auto B_gp = B_local(xi_view[0]);
            StateVariableT strain;
            strain.set_components(B_gp * u_loc);
            const auto sigma = sections_[gp].stress(strain);
            f += w * dm * (B_gp.transpose() * sigma.components());
        }
        return f;
    }

    // Local tangent ∫ Bᵀ C_t B ds and, for geometrically nonlinear kinematics,
    // the local internal force the global tangent needs.
    std::pair<KMatrixT, LocalVectorT> local_tangent(const LocalVectorT& u_loc) {
        KMatrixT K = KMatrixT::Zero();
        LocalVectorT f = LocalVectorT::Zero();
        const auto ngp = geometry_->num_points();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double w  = geometry_->weight(gp);
            const double dm = geometry_->measure_density(xi_view);
            const auto B_gp = B_local(xi_view[0]);
            StateVariableT strain;
            strain.set_components(B_gp * u_loc);
            K += w * dm * (B_gp.transpose() * sections_[gp].tangent(strain) * B_gp);
            if constexpr (!KinematicPolicy::is_linear) {
                const auto sigma = sections_[gp].stress(strain);
                f += w * dm * (B_gp.transpose() * sigma.components());
            }
        }
        return {K, f};
    }

    // 1D shape functions on [-1, 1].
    // N₁(ξ) = (1−ξ)/2,  N₂(ξ) = (1+ξ)/2
    static double N1(double xi) { return 0.5 * (1.0 - xi); }
    static double N2(double xi) { return 0.5 * (1.0 + xi); }

    // dN/dξ
    static constexpr double dN1_dxi() { return -0.5; }
    static constexpr double dN2_dxi() { return  0.5; }

    // dN/ds = (dN/dξ) / (ds/dξ) = (dN/dξ) · (2/L₀): the local linear element is
    // defined on the reference length, also in the corotational formulation.
    double dN1_ds() const { return dN1_dxi() * 2.0 / frame0_.length; }
    double dN2_ds() const { return dN2_dxi() * 2.0 / frame0_.length; }


    // ── B matrix (LOCAL coordinates) ────────────────────────────────────
    //
    // Maps local DOFs → generalized strains at parametric coordinate ξ.
    //
    // 2D (3 strains × 6 DOFs):
    //   [ dN₁/ds    0      0    dN₂/ds    0      0   ]  ε  = du/ds
    //   [   0        0    dN₁/ds   0       0    dN₂/ds]  κ  = dθ/ds
    //   [   0      dN₁/ds  -N₁    0     dN₂/ds  -N₂  ]  γ  = dv/ds − θ
    //
    // 3D (6 strains × 12 DOFs):
    //     ux₁  uy₁  uz₁  θx₁   θy₁   θz₁  ux₂  uy₂  uz₂  θx₂   θy₂   θz₂
    // ε : dN₁   0    0    0     0     0      dN₂   0    0    0     0     0
    // κy:  0    0    0    0    dN₁    0       0    0    0    0    dN₂    0
    // κz:  0    0    0    0     0    dN₁      0    0    0    0     0    dN₂
    // γy:  0   dN₁   0    0     0   -N₁      0   dN₂   0    0     0   -N₂
    // γz:  0    0   dN₁   0    N₁    0       0    0   dN₂   0    N₂    0
    // φ':  0    0    0   dN₁    0     0       0    0    0   dN₂    0     0

    BMatrixT B_local(double xi) const {
        BMatrixT B = BMatrixT::Zero();

        const double n1  = N1(xi),        n2  = N2(xi);
        const double dn1 = dN1_ds(),      dn2 = dN2_ds();

        if constexpr (Dim == 2) {
            // Node 1 block (cols 0..2)
            B(0, 0) = dn1;                  // ε  = du/ds
            B(1, 2) = dn1;                  // κ  = dθ/ds
            B(2, 1) = dn1;  B(2, 2) = -n1; // γ  = dv/ds − θ

            // Node 2 block (cols 3..5)
            B(0, 3) = dn2;
            B(1, 5) = dn2;
            B(2, 4) = dn2;  B(2, 5) = -n2;
        }
        else if constexpr (Dim == 3) {
            // Node 1 block (cols 0..5)
            B(0, 0) = dn1;                             // ε   = du_x/ds
            B(1, 4) = dn1;                             // κ_y = dθ_y/ds
            B(2, 5) = dn1;                             // κ_z = dθ_z/ds
            B(3, 1) = dn1;  B(3, 5) = -n1;            // γ_y = du_y/ds − θ_z
            B(4, 2) = dn1;  B(4, 4) =  n1;            // γ_z = du_z/ds + θ_y
            B(5, 3) = dn1;                             // φ'  = dθ_x/ds

            // Node 2 block (cols 6..11)
            B(0, 6)  = dn2;
            B(1, 10) = dn2;
            B(2, 11) = dn2;
            B(3, 7)  = dn2;  B(3, 11) = -n2;
            B(4, 8)  = dn2;  B(4, 10) =  n2;
            B(5, 9)  = dn2;
        }
        return B;
    }

public:

    // ── Extract element DOFs from PETSc vector ──────────────────────────

    Eigen::VectorXd extract_element_dofs(Vec u_local) const {
        ensure_dof_cache();
        const auto n = static_cast<PetscInt>(dof_indices_.size());
        Eigen::VectorXd u_e(n);
        VecGetValues(u_local, n, dof_indices_.data(), u_e.data());
        return u_e;
    }

    // ── Topology queries (FiniteElement interface) ───────────────────────

    constexpr auto num_nodes()              const noexcept { return geometry_->num_nodes(); }
    constexpr auto num_integration_points() const noexcept -> std::size_t { return geometry_->num_points(); }
    constexpr auto sieve_id()               const noexcept { return geometry_->plex_id(); }

    constexpr void set_num_dof_in_nodes() noexcept {
        for (std::size_t i = 0; i < num_nodes(); ++i)
            geometry_->node(i).set_num_dof(dofs_per_node);
    }

    // ── Section access ──────────────────────────────────────────────────

    auto& sections() noexcept { return sections_; }
    const auto& sections() const noexcept { return sections_; }
    const auto& geometry() const noexcept { return *geometry_; }

    double element_length() const noexcept { return frame_n_.length; }
    const auto& rotation_matrix() const noexcept { return frame_n_.R; }
    const auto& reference_frame() const noexcept { return frame0_; }
    const auto& current_frame()   const noexcept { return frame_n_; }

    // ── FE² coupling: homogenized tangent injection ─────────────────

    /// Override a single section integration point tangent.
    void set_homogenized_tangent_at_gp(
        std::size_t gp,
        const Eigen::Matrix<double, num_strains, num_strains>& D_hom)
    {
        sections_.at(gp).set_tangent_override(D_hom);
    }

    /// Override section forces at a single integration point with reference strain.
    void set_homogenized_forces_at_gp(
        std::size_t gp,
        const Eigen::Vector<double, num_strains>& f_hom,
        const Eigen::Vector<double, num_strains>& strain_ref)
    {
        sections_.at(gp).set_force_override(f_hom, strain_ref);
    }

    void clear_homogenized_override_at_gp(std::size_t gp) noexcept {
        sections_.at(gp).clear_overrides();
    }

    [[nodiscard]] bool has_homogenized_override_at_gp(std::size_t gp) const noexcept {
        return sections_.at(gp).has_override();
    }

    [[nodiscard]] double section_gp_xi(std::size_t gp) const {
        return geometry_->xi(gp)[0];
    }

    /// Average generalized strain (midpoint ξ=0) from global DOF vector.
    [[nodiscard]] Eigen::Vector<double, num_strains>
    midpoint_strain(Vec u_local) const {
        auto u_loc = local_state_vector(u_local);
        auto sv = sample_generalized_strain_local(0.0, u_loc);
        return sv.components();
    }

    // Local DOFs of the configuration in u_local (the frame is computed from
    // it, so the result does not depend on the last evaluation).
    LocalVectorT local_state_vector(Vec u_local) const {
        return kinematics_of(extract_element_dofs(u_local)).local;
    }

    StateVariableT sample_generalized_strain_local(
        double xi,
        const Eigen::Vector<double, total_dofs>& u_loc) const
    {
        StateVariableT strain;
        strain.set_components(B_local(xi) * u_loc);
        return strain;
    }

    StateVariableT sample_generalized_strain_at_gp(
        std::size_t gp,
        const Eigen::Vector<double, total_dofs>& u_loc) const
    {
        const auto xi = geometry_->xi(gp);
        return sample_generalized_strain_local(xi[0], u_loc);
    }

    auto sample_resultants_at_gp(
        std::size_t gp,
        const Eigen::Vector<double, total_dofs>& u_loc) const
    {
        return sections_[gp].stress(sample_generalized_strain_at_gp(gp, u_loc));
    }

    Eigen::Vector<double, Dim> sample_centerline_translation_local(
        double xi,
        const Eigen::Vector<double, total_dofs>& u_loc) const
    {
        Eigen::Vector<double, Dim> u = Eigen::Vector<double, Dim>::Zero();
        const double n1 = N1(xi);
        const double n2 = N2(xi);

        if constexpr (Dim == 2) {
            u[0] = n1 * u_loc[0] + n2 * u_loc[3];
            u[1] = n1 * u_loc[1] + n2 * u_loc[4];
        } else {
            u[0] = n1 * u_loc[0] + n2 * u_loc[6];
            u[1] = n1 * u_loc[1] + n2 * u_loc[7];
            u[2] = n1 * u_loc[2] + n2 * u_loc[8];
        }

        return u;
    }

    /// Global displacement at parametric coordinate xi.
    ///
    /// For small-rotation kinematic policy this equals R^T · u_local(xi).
    /// For corotational policy this reconstructs the total displacement
    /// (rigid + deformational) from the global element DOFs stored in
    /// the PETSc local vector, so that elements remain connected in VTK
    /// warp visualization.
    Eigen::Vector3d sample_displacement_global(
        double xi,
        Vec u_petsc_local) const
    {
        Eigen::VectorXd u_e = extract_element_dofs(u_petsc_local);
        const double n1 = N1(xi);
        const double n2 = N2(xi);
        Eigen::Vector3d u_glob = Eigen::Vector3d::Zero();
        if constexpr (Dim == 2) {
            u_glob[0] = n1 * u_e[0] + n2 * u_e[3];
            u_glob[1] = n1 * u_e[1] + n2 * u_e[4];
        } else {
            u_glob[0] = n1 * u_e[0] + n2 * u_e[6];
            u_glob[1] = n1 * u_e[1] + n2 * u_e[7];
            u_glob[2] = n1 * u_e[2] + n2 * u_e[8];
        }
        return u_glob;
    }

    Eigen::Vector3d sample_rotation_vector_local(
        double xi,
        const Eigen::Vector<double, total_dofs>& u_loc) const
    {
        Eigen::Vector3d theta = Eigen::Vector3d::Zero();
        const double n1 = N1(xi);
        const double n2 = N2(xi);

        if constexpr (Dim == 2) {
            theta[2] = n1 * u_loc[2] + n2 * u_loc[5];
        } else {
            theta[0] = n1 * u_loc[3] + n2 * u_loc[9];
            theta[1] = n1 * u_loc[4] + n2 * u_loc[10];
            theta[2] = n1 * u_loc[5] + n2 * u_loc[11];
        }

        return theta;
    }

    // ── Element stiffness matrix (elastic) ──────────────────────────────
    //
    //  K = ∫ Bᵀ C B ds in the local frame, mapped to global by the kinematic
    //  policy at the reference configuration (u = 0). C is the tangent of the
    //  virgin sections, and the nodal rotations of earlier commits do not enter.

    KMatrixT K() {
        const auto [x0, x1] = node_coords();
        const auto k = KinematicPolicy::template evaluate<Dim>(
            frame0_, typename KinematicPolicy::template State<Dim>{}, x0, x1,
            LocalVectorT::Zero().eval());
        KMatrixT K_loc = KMatrixT::Zero();
        const auto ngp = geometry_->num_points();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double w  = geometry_->weight(gp);
            const double dm = geometry_->measure_density(xi_view);
            const auto B_gp = B_local(xi_view[0]);
            K_loc += w * dm * (B_gp.transpose() * sections_[gp].tangent() * B_gp);
        }
        return KinematicPolicy::template global_tangent<Dim>(k, K_loc, LocalVectorT::Zero());
    }

    void inject_K(Mat& model_K) {
        ensure_dof_cache();
        auto K_e = K();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(model_K, dof_indices_, K_e));
    }

    // ── Standalone-vector interface (for DynamicAnalysis parallel assembly) ──

    const std::vector<PetscInt>& get_dof_indices() {
        ensure_dof_cache();
        return dof_indices_;
    }

    Eigen::VectorXd compute_internal_force_vector(const Eigen::VectorXd& u_e) {
        const auto k = kinematics(u_e);
        return KinematicPolicy::template global_force<Dim>(k, local_force(k.local));
    }

    Eigen::MatrixXd compute_tangent_stiffness_matrix(const Eigen::VectorXd& u_e) {
        const auto k = kinematics(u_e);
        const auto [K_loc, f_loc] = local_tangent(k.local);
        return KinematicPolicy::template global_tangent<Dim>(k, K_loc, f_loc);
    }

    // ── Nonlinear element operations ────────────────────────────────────

    void compute_internal_forces(Vec u_local, Vec f_local) {
        const LocalVectorT f = compute_internal_force_vector(extract_element_dofs(u_local));
        ensure_dof_cache();
        FALL_N_PETSC_CHECK(VecSetValues(f_local, static_cast<PetscInt>(dof_indices_.size()),
                                        dof_indices_.data(), f.data(), ADD_VALUES));
    }

    void inject_tangent_stiffness(Vec u_local, Mat J_mat) {
        const KMatrixT K_e = compute_tangent_stiffness_matrix(extract_element_dofs(u_local));
        ensure_dof_cache();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(J_mat, dof_indices_, K_e));
    }

    // Commits the section states at the converged configuration and then the
    // history of the kinematic policy.
    void commit_material_state(Vec u_local) {
        const Eigen::VectorXd u_e = extract_element_dofs(u_local);
        const auto k = kinematics(u_e);
        const auto ngp = geometry_->num_points();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            const auto xi_view = geometry_->xi(gp);
            StateVariableT strain;
            strain.set_components(B_local(xi_view[0]) * k.local);
            sections_[gp].commit(strain);
            sections_[gp].set_strain(strain);
        }
        const LocalVectorT u = u_e.template head<total_dofs>();
        KinematicPolicy::template commit<Dim>(kinematic_state_, u);
    }

    void revert_material_state() {
        for (auto& section : sections_) {
            section.revert();
        }
    }

    // ── Mass matrix (for dynamic analysis) ───────────────────────────

    void set_density(double rho) noexcept { density_ = rho; }
    [[nodiscard]] double density() const noexcept { return density_; }

    /// Consistent mass matrix for a 2-node beam.
    /// M_e = ρA·L · ∫₀¹ Nᵀ N ds  (translational DOFs)
    ///     + ρI·L · ∫₀¹ Nᵀ N ds  (rotational DOFs, lumped as ρA·L·r²)
    ///
    /// Simplified: lumped translational mass (1/2 ρAL per node) with
    /// a consistent interpolation for off-diagonal coupling.
    KMatrixT compute_consistent_mass_matrix() const {
        KMatrixT M_e = KMatrixT::Zero();
        if (density_ <= 0.0) return M_e;

        // Cross-section area from the section constitutive model
        const auto snap = sections_[0].section_snapshot();
        const double A = snap.beam ? snap.beam->area : 0.0;
        if (A <= 0.0) return M_e;

        const auto ngp = geometry_->num_points();

        for (std::size_t gp = 0; gp < ngp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double xi = xi_view[0];
            const double w  = geometry_->weight(gp);
            const double dm = geometry_->measure_density(xi_view);

            const double n1 = N1(xi);
            const double n2 = N2(xi);

            // Build N matrix: maps nodal DOFs to translational velocities
            // For beam mass, we consider translational inertia only.
            Eigen::Matrix<double, Dim, total_dofs> N_mat =
                Eigen::Matrix<double, Dim, total_dofs>::Zero();

            if constexpr (Dim == 2) {
                N_mat(0, 0) = n1;  N_mat(0, 3) = n2;  // u
                N_mat(1, 1) = n1;  N_mat(1, 4) = n2;  // v
            } else {
                N_mat(0, 0) = n1;  N_mat(0, 6) = n2;  // u
                N_mat(1, 1) = n1;  N_mat(1, 7) = n2;  // v
                N_mat(2, 2) = n1;  N_mat(2, 8) = n2;  // w
            }

            M_e += density_ * A * w * dm * (N_mat.transpose() * N_mat);
        }

        // Transform to global coordinates
        auto T = fall_n::kin::beam::SmallRotation::transformation<Dim>(frame0_.R);
        return T.transpose() * M_e * T;
    }

    void inject_mass(Mat M) {
        ensure_dof_cache();
        auto M_e = compute_consistent_mass_matrix();
        if (M_e.isZero()) return;
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(M, dof_indices_, M_e));
    }

    // ── Constructors ────────────────────────────────────────────────────

    BeamElement() = delete;

    BeamElement(fall_n::mesh::Cell<Dim>* geometry, MaterialT section_material)
        : geometry_{geometry}
    {
        const auto ngp = geometry_->num_points();
        if (geometry_->integration_points().size() != ngp) {
            geometry_->setup_integration_points(0);
        }
        sections_.reserve(ngp);
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            sections_.emplace_back(MaterialSectionT{section_material});
            sections_.back().bind_integration_point(geometry_->integration_points()[gp]);
        }

        compute_frame();
    }

    ~BeamElement() = default;

}; // BeamElement


// ── FiniteElement concept verification ──────────────────────────────────────

// 2D Timoshenko beam
static_assert(FiniteElement<BeamElement<fall_n::mat::Timoshenko2D, 2>>,
    "BeamElement<TimoshenkoBeam2D, 2> must satisfy FiniteElement");

// 3D Timoshenko beam
static_assert(FiniteElement<BeamElement<fall_n::mat::Timoshenko3D, 3>>,
    "BeamElement<TimoshenkoBeam3D, 3> must satisfy FiniteElement");

}  // namespace fall_n::elem


#endif // FALL_N_BEAM_ELEMENT_HH
