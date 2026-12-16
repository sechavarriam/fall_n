#ifndef FALL_N_TIMOSHENKO_BEAM_N_HH
#define FALL_N_TIMOSHENKO_BEAM_N_HH

// =============================================================================
//  TimoshenkoBeamN<N, BeamPolicy, AsmPolicy>  — N-node Timoshenko beam
// =============================================================================
//
//  N-node isoparametric Timoshenko beam with mixed interpolation:
//  the transverse shear strains are interpolated with a REDUCED Lagrange
//  basis (order p-1) evaluated at the (N-1) section stations supplied by the
//  bound 1D quadrature rule, while
//  all other generalized strains (axial, bending, torsion) use the FULL
//  N-node Lagrange basis (order p = N-1).
//
//  This is the 1D analogue of MITC for shells (Bathe, Finite Element
//  Procedures, §5.4.2): the assumed-strain field for shear avoids locking
//  as the element becomes slender.
//
//  Template parameters:
//    N           — number of element nodes (≥ 2)
//    BeamPolicy  — TimoshenkoBeam3D  (BeamMaterial<6, 3>)
//    AsmPolicy   — assembly::DirectAssembly or assembly::CondensedAssembly
//
//  Geometry:
//    - Supports curved beams: the isoparametric mapping and Jacobian come
//      from ElementGeometry<3> with LagrangeElement<3, N>.
//    - Integration: (N-1) beam-axis stations supplied by the geometry
//      quadrature. The current reference path uses Gauss-Legendre, but
//      Lobatto and Radau families are admissible as long as the geometry
//      exposes exactly N-1 stations.
//
//  DOFs per node: 6  (u, v, w, θx, θy, θz) — always 3D.
//
//  Generalized strains (6 components, LOCAL coordinates):
//    [0]  ε    = du_x/ds        — axial strain
//    [1]  κ_y  = dθ_y/ds        — curvature about local y
//    [2]  κ_z  = dθ_z/ds        — curvature about local z
//    [3]  γ_y  = du_y/ds − θ_z  — shear strain y  (REDUCED interpolation)
//    [4]  γ_z  = du_z/ds + θ_y  — shear strain z  (REDUCED interpolation)
//    [5]  φ'   = dθ_x/ds        — twist rate
//
//  Mixed interpolation strategy:
//    - ε, κ_y, κ_z, φ' : standard N-node shape functions h_i(ξ)
//       → dh_i/ds = (dh_i/dξ) / (ds/dξ)    where ds/dξ = ‖J(ξ)‖
//    - γ_y, γ_z : evaluated at the (N-1) tying points delivered by the
//      active beam-axis quadrature, then
//       interpolated using the reduced (N-2)-order Lagrange basis h̄_j(ξ)
//       built on those station coordinates.
//
//  The element satisfies the FiniteElement concept for Model and NLAnalysis.
//
// =============================================================================

#include <array>
#include <cstddef>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/mesh/Cell.hh>
#include "section/MaterialSection.hh"
#include "assembly/AssemblyPolicy.hh"
#include "StructuralMassPolicy.hh"
#include "FiniteElementConcept.hh"

#include <fall_n/Material.hh>
#include <fall_n/geom/LagrangeBasis.hh>


namespace fall_n::elem {

template <std::size_t N,
          typename BeamPolicy  = fall_n::mat::Timoshenko3D,
          typename AsmPolicy   = assembly::DirectAssembly>
    requires (N >= 2)
class TimoshenkoBeam {

    // ========================= Constants & Types =============================

    static constexpr std::size_t dim           = 3; // always 3D
    static constexpr std::size_t num_components   = BeamPolicy::strain_type::num_components; // 6
    static constexpr std::size_t ndof = 6;
    static constexpr std::size_t n_nodes       = N;
    static constexpr std::size_t num_dofs    = ndof * N;
    static constexpr std::size_t n_gp          = N - 1; // section stations / tying points

    using strain_type   = typename BeamPolicy::StateVariableT;
    using material_type        = fall_n::Material<BeamPolicy>;
    using section_type = MaterialSection<BeamPolicy, dim>;

    using BMatrixT = Eigen::Matrix<double, num_components, num_dofs>;
    using KMatrixT = Eigen::Matrix<double, num_dofs,  num_dofs>;
    using TMatrixT = Eigen::Matrix<double, num_dofs,  num_dofs>;

    // Reduced Lagrange basis for transverse shear — (N-1) points, order (N-2)
    using ShearBasis = fall_n::math::LagrangeBasis1D<n_gp>;

    // ========================= Data ==========================================

    fall_n::mesh::Cell<dim>*          geometry_;
    std::vector<section_type>  sections_{};

    [[no_unique_address]] AsmPolicy assembly_;

    // Element local frame (rotation matrix: rows = e₁, e₂, e₃)
    Eigen::Matrix3d R_ = Eigen::Matrix3d::Identity();

    // Reduced basis for transverse shear (built on the active section stations)
    ShearBasis shear_basis_{};

    // ── DOF index cache ─────────────────────────────────────────────────

    mutable std::vector<PetscInt> dof_indices_;
    mutable bool                  dofs_cached_{false};
    double                        density_{0.0};
    Lumping  lumping_{Lumping::consistent};

    void ensure_dof_cache() const noexcept {
        if (dofs_cached_) return;
        collect_dof_indices();
    }

    void collect_dof_indices() const noexcept {
        dof_indices_.clear();
        dof_indices_.reserve(num_dofs);
        for (std::size_t i = 0; i < num_nodes(); ++i)
            for (const auto idx : geometry_->node(i).dofs())
                dof_indices_.push_back(idx);
        dofs_cached_ = true;
    }

    void invalidate_dof_cache() noexcept { dofs_cached_ = false; }

    // ========================= Local frame ===================================
    //
    // For curved beams, the local frame is computed at the element center
    // (ξ = 0). The tangent e₁ follows the curve, e₃ is chosen from a
    // reference direction, and e₂ completes the right-hand triad.

    void compute_frame() noexcept {
        const std::array<double, 1> center = {0.0};
        auto J = geometry_->jacobian(center); // 3×1

        Eigen::Vector3d e1 = J.col(0).normalized();

        // Reference vector: global Z unless beam is nearly vertical
        Eigen::Vector3d ref_vec = Eigen::Vector3d::UnitZ();
        if (std::abs(e1.dot(ref_vec)) > 0.99)
            ref_vec = Eigen::Vector3d::UnitX();

        Eigen::Vector3d e2 = ref_vec.cross(e1).normalized();
        Eigen::Vector3d e3 = e1.cross(e2);

        R_.row(0) = e1.transpose();
        R_.row(1) = e2.transpose();
        R_.row(2) = e3.transpose();
    }

    // ========================= Transformation matrix =========================
    //
    //  T = blkdiag(T_node, T_node, …, T_node)   (N blocks)
    //  T_node = blkdiag(R, R)  (6×6: translations + rotations)

    TMatrixT transformation_matrix() const {
        TMatrixT T = TMatrixT::Zero();

        Eigen::Matrix<double, ndof, ndof> T_node =
            Eigen::Matrix<double, ndof, ndof>::Zero();

        T_node.template topLeftCorner<3, 3>()     = R_;
        T_node.template bottomRightCorner<3, 3>() = R_;

        for (std::size_t nd = 0; nd < N; ++nd) {
            const auto off = nd * ndof;
            T.block(off, off, ndof, ndof) = T_node;
        }
        return T;
    }

    // ========================= B matrix ======================================
    //
    //  6 × (6·N) matrix at parametric coordinate ξ.
    //
    //  Rows 0 (ε), 1 (κ_y), 2 (κ_z), 5 (φ'):
    //    use FULL basis dh_i/ds = geometry_->dH_dx(i, 0, ξ) / ds_dxi
    //
    //  Rows 3 (γ_y), 4 (γ_z):
    //    use REDUCED basis — the shear strain at ξ is interpolated from
    //    values at Gauss tying points:
    //      γ_y(ξ) = Σ_j  h̄_j(ξ) · γ_y(ξ_j)
    //    where γ_y(ξ_j) = Σ_i [ dh_i/ds(ξ_j) · u_y_i  −  h_i(ξ_j) · θ_z_i ]
    //
    //    So the B matrix rows for shear at ξ are:
    //      B_shear_y(c+1) = Σ_j h̄_j(ξ) · dh_i/ds(ξ_j)     (u_y)
    //      B_shear_y(c+5) = Σ_j h̄_j(ξ) · (−h_i(ξ_j))      (θ_z)
    //
    //    Similarly for γ_z.

    BMatrixT B_local(double xi, double ds_dxi) const {
        BMatrixT B = BMatrixT::Zero();

        const std::array<double, 1> xi_arr = {xi};
        const double inv_J = 1.0 / ds_dxi;  // 1 / (ds/dξ)

        // ── Full-basis rows (axial, bending, torsion) ────────────────────

        for (std::size_t I = 0; I < N; ++I) {
            const auto c = I * ndof;
            const double dh_ds = geometry_->shape_derivative(I, 0, xi_arr) * inv_J;
            const double h_I   = geometry_->shape(I, xi_arr);

            // [0] ε   = du_x/ds
            B(0, c + 0) = dh_ds;
            // [1] κ_y = dθ_y/ds
            B(1, c + 4) = dh_ds;
            // [2] κ_z = dθ_z/ds
            B(2, c + 5) = dh_ds;
            // [5] φ'  = dθ_x/ds
            B(5, c + 3) = dh_ds;

            // For the full-basis part of shear, we also need h_I for the
            // rotation coupling terms — but these are assembled below via
            // the reduced interpolation.
            (void)h_I; // used below
        }

        // ── Reduced-basis rows (transverse shear) ────────────────────────
        //
        // γ_y(ξ) = Σ_j h̄_j(ξ) · [Σ_I (dh_I/ds(ξ_j)·u_y_I − h_I(ξ_j)·θ_z_I)]
        // γ_z(ξ) = Σ_j h̄_j(ξ) · [Σ_I (dh_I/ds(ξ_j)·u_z_I + h_I(ξ_j)·θ_y_I)]

        for (std::size_t j = 0; j < n_gp; ++j) {
            const double h_bar_j = shear_basis_[j](xi);  // reduced basis at ξ

            auto xi_j_view = geometry_->xi(j);
            const double xi_j = xi_j_view[0];
            const double ds_dxi_j = geometry_->measure_density(xi_j_view);
            const double inv_J_j = 1.0 / ds_dxi_j;

            const std::array<double, 1> xi_j_arr = {xi_j};

            for (std::size_t I = 0; I < N; ++I) {
                const auto c = I * ndof;
                const double dh_I_ds_j = geometry_->shape_derivative(I, 0, xi_j_arr) * inv_J_j;
                const double h_I_j     = geometry_->shape(I, xi_j_arr);

                // [3] γ_y = du_y/ds − θ_z
                B(3, c + 1) += h_bar_j * dh_I_ds_j;       // u_y contribution
                B(3, c + 5) += h_bar_j * (-h_I_j);        // −θ_z contribution

                // [4] γ_z = du_z/ds + θ_y
                B(4, c + 2) += h_bar_j * dh_I_ds_j;       // u_z contribution
                B(4, c + 4) += h_bar_j * h_I_j;           // +θ_y contribution
            }
        }

        return B;
    }

public:

    // ── Extract element DOFs from PETSc vector ──────────────────────────

    Eigen::VectorXd gather(Vec u_local) const {
        ensure_dof_cache();
        const auto n = static_cast<PetscInt>(dof_indices_.size());
        Eigen::VectorXd u_e(n);
        VecGetValues(u_local, n, dof_indices_.data(), u_e.data());
        return u_e;
    }

    // ── Topology queries (FiniteElement interface) ───────────────────────

    constexpr auto num_nodes()              const noexcept { return geometry_->num_nodes(); }
    constexpr auto num_points() const noexcept -> std::size_t { return n_gp; }
    constexpr auto plex_id()               const noexcept { return geometry_->plex_id(); }

    constexpr void declare_dofs() noexcept {
        for (std::size_t i = 0; i < num_nodes(); ++i)
            geometry_->node(i).set_num_dof(ndof);
    }

    // ── Section access ──────────────────────────────────────────────────

    auto& sections() noexcept { return sections_; }
    const auto& sections() const noexcept { return sections_; }
    const auto& geometry() const noexcept { return *geometry_; }

    const auto& rotation() const noexcept { return R_; }
    const auto& shear_basis() const noexcept { return shear_basis_; }

    void override_tangent(
        std::size_t gp,
        const Eigen::Matrix<double, num_components, num_components>& D_hom)
    {
        sections_.at(gp).override_tangent(D_hom);
    }

    void override_forces(
        std::size_t gp,
        const Eigen::Vector<double, num_components>& f_hom,
        const Eigen::Vector<double, num_components>& strain_ref)
    {
        sections_.at(gp).override_forces(f_hom, strain_ref);
    }

    void clear_overrides(std::size_t gp) noexcept {
        sections_.at(gp).clear_overrides();
    }

    [[nodiscard]] bool has_override(std::size_t gp) const {
        return sections_.at(gp).has_override();
    }

    [[nodiscard]] double xi(std::size_t gp) const {
        return geometry_->xi(gp)[0];
    }

    auto local_dofs(Vec u_local) const {
        Eigen::VectorXd u_e = gather(u_local);
        auto T = transformation_matrix();
        return (T * u_e).eval();
    }

    strain_type strain_at(
        double xi,
        const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        const std::array<double, 1> xi_arr = {xi};
        const double ds_dxi = geometry_->measure_density(xi_arr);
        strain_type strain;
        strain.set_components(B_local(xi, ds_dxi) * u_loc);
        return strain;
    }

    strain_type point_strain(
        std::size_t gp,
        const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        const auto xi = geometry_->xi(gp);
        return strain_at(xi[0], u_loc);
    }

    auto point_resultants(
        std::size_t gp,
        const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        return sections_[gp].stress(point_strain(gp, u_loc));
    }

    Eigen::Vector3d local_translation(
        double xi,
        const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        const std::array<double, 1> xi_arr = {xi};
        Eigen::Vector3d u = Eigen::Vector3d::Zero();
        for (std::size_t i = 0; i < N; ++i) {
            const auto base = i * ndof;
            const double h = geometry_->shape(i, xi_arr);
            u[0] += h * u_loc[base + 0];
            u[1] += h * u_loc[base + 1];
            u[2] += h * u_loc[base + 2];
        }
        return u;
    }

    Eigen::Vector3d local_rotation(
        double xi,
        const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        const std::array<double, 1> xi_arr = {xi};
        Eigen::Vector3d theta = Eigen::Vector3d::Zero();
        for (std::size_t i = 0; i < N; ++i) {
            const auto base = i * ndof;
            const double h = geometry_->shape(i, xi_arr);
            theta[0] += h * u_loc[base + 3];
            theta[1] += h * u_loc[base + 4];
            theta[2] += h * u_loc[base + 5];
        }
        return theta;
    }

    // ── Element stiffness matrix ─────────────────────────────────────────
    //
    //  K_local = Σ_gp w · ‖J(ξ)‖ · Bᵀ(ξ) · D · B(ξ)
    //  K_global = Tᵀ · K_local · T

    KMatrixT K() {
        KMatrixT K_loc = KMatrixT::Zero();

        for (std::size_t gp = 0; gp < n_gp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double w     = geometry_->weight(gp);
            const double ds_dx = geometry_->measure_density(xi_view);

            auto B_gp = B_local(xi_view[0], ds_dx);
            auto C    = sections_[gp].tangent();

            K_loc += w * ds_dx * (B_gp.transpose() * C * B_gp);
        }

        auto T = transformation_matrix();
        return T.transpose() * K_loc * T;
    }

    void add_K(Mat& model_K) {
        ensure_dof_cache();
        auto K_e = K();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(model_K, dof_indices_, K_e));
    }

    // ── Nonlinear element operations ─────────────────────────────────────

    // ── Standalone-vector interface (parallel assembly in NLAnalysis) ───

    Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e) const {
        auto T = transformation_matrix();
        Eigen::Vector<double, num_dofs> u_loc = T * u_e;

        Eigen::Vector<double, num_dofs> f_loc = Eigen::Vector<double, num_dofs>::Zero();

        for (std::size_t gp = 0; gp < n_gp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double w     = geometry_->weight(gp);
            const double ds_dx = geometry_->measure_density(xi_view);

            auto B_gp = B_local(xi_view[0], ds_dx);

            strain_type strain;
            strain.set_components(B_gp * u_loc);

            auto sigma = sections_[gp].stress(strain);
            f_loc += w * ds_dx * (B_gp.transpose() * sigma.components());
        }

        return (T.transpose() * f_loc).eval();
    }

    Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e) const {
        assert(u_e.size() == num_dofs && "compute_tangent_stiffness_matrix: u_e size mismatch");
        auto T = transformation_matrix();
        Eigen::Vector<double, num_dofs> u_loc = T * u_e;

        KMatrixT K_loc = KMatrixT::Zero();

        for (std::size_t gp = 0; gp < n_gp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double w     = geometry_->weight(gp);
            const double ds_dx = geometry_->measure_density(xi_view);

            auto B_gp = B_local(xi_view[0], ds_dx);

            strain_type strain;
            strain.set_components(B_gp * u_loc);

            auto C_t = sections_[gp].tangent(strain);
            K_loc += w * ds_dx * (B_gp.transpose() * C_t * B_gp);
        }

        return (T.transpose() * K_loc * T).eval();
    }

    const std::vector<PetscInt>& dofs() {
        ensure_dof_cache();
        return dof_indices_;
    }

    // ── PETSc-vector interface (direct assembly) ────────────────────────

    void add_internal_force(Vec u_local, Vec f_local) {
        Eigen::VectorXd u_e = gather(u_local);
        Eigen::VectorXd f_glob = internal_force(u_e);

        ensure_dof_cache();
        VecSetValues(f_local, static_cast<PetscInt>(dof_indices_.size()),
                     dof_indices_.data(), f_glob.data(), ADD_VALUES);
    }

    void add_K_T(Vec u_local, Mat J_mat) {
        Eigen::VectorXd u_e = gather(u_local);
        Eigen::MatrixXd K_glob = K_T(u_e);

        ensure_dof_cache();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(J_mat, dof_indices_, K_glob));
    }

    void commit(Vec u_local) {
        Eigen::VectorXd u_e = gather(u_local);
        auto T = transformation_matrix();
        Eigen::VectorXd u_loc = T * u_e;

        for (std::size_t gp = 0; gp < n_gp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double ds_dx = geometry_->measure_density(xi_view);

            auto B_gp = B_local(xi_view[0], ds_dx);

            strain_type strain;
            strain.set_components(B_gp * u_loc);

            sections_[gp].commit(strain);
            sections_[gp].set_strain(strain);
        }
    }

    void revert() {
        for (auto& section : sections_) {
            section.revert();
        }
    }

    // ── Constructors ────────────────────────────────────────────────────

    void set_density(double rho) noexcept { density_ = rho; }
    [[nodiscard]] double density() const noexcept { return density_; }

    void set_lumping(Lumping policy) noexcept
    {
        lumping_ = policy;
    }

    [[nodiscard]] Lumping lumping() const noexcept
    {
        return lumping_;
    }

    [[nodiscard]] KMatrixT consistent_mass() const {
        KMatrixT M_loc = KMatrixT::Zero();
        if (!(density_ > 0.0) || sections_.empty()) {
            return M_loc;
        }

        const auto snap = sections_.front().snapshot();
        const double area = snap.beam ? snap.beam->area : 0.0;
        if (!(area > 0.0)) {
            return M_loc;
        }

        for (std::size_t gp = 0; gp < n_gp; ++gp) {
            const auto xi_view = geometry_->xi(gp);
            const double w = geometry_->weight(gp);
            const double ds = geometry_->measure_density(xi_view);

            Eigen::Matrix<double, dim, num_dofs> Nmat =
                Eigen::Matrix<double, dim, num_dofs>::Zero();
            for (std::size_t I = 0; I < N; ++I) {
                const auto c = I * ndof;
                const double h = geometry_->shape(I, xi_view);
                Nmat(0, c + 0) = h;
                Nmat(1, c + 1) = h;
                Nmat(2, c + 2) = h;
            }
            M_loc += density_ * area * w * ds * (Nmat.transpose() * Nmat);
        }

        const auto T = transformation_matrix();
        return T.transpose() * M_loc * T;
    }

    [[nodiscard]] KMatrixT row_sum_mass() const
    {
        const KMatrixT M_consistent = consistent_mass();
        KMatrixT M_lumped = KMatrixT::Zero();
        for (std::size_t i = 0; i < num_dofs; ++i) {
            M_lumped(i, i) = M_consistent.row(static_cast<Eigen::Index>(i)).sum();
        }
        return M_lumped;
    }

    [[nodiscard]] KMatrixT nodal_mass() const
    {
        KMatrixT M_lumped = KMatrixT::Zero();
        if (!(density_ > 0.0) || sections_.empty()) {
            return M_lumped;
        }

        const auto snap = sections_.front().snapshot();
        const double area = snap.beam ? snap.beam->area : 0.0;
        if (!(area > 0.0)) {
            return M_lumped;
        }

        double length = 0.0;
        for (std::size_t gp = 0; gp < n_gp; ++gp) {
            const auto xi_view = geometry_->xi(gp);
            length += geometry_->weight(gp) * geometry_->measure_density(xi_view);
        }
        const double total_mass = density_ * area * length;
        if (!(total_mass > 0.0)) {
            return M_lumped;
        }

        std::array<double, N> weights{};
        if constexpr (N == 2) {
            weights[0] = 0.5;
            weights[1] = 0.5;
        } else {
            constexpr double h = 2.0 / static_cast<double>(N - 1);
            weights[0] = 0.5 * h / 2.0;
            weights[N - 1] = 0.5 * h / 2.0;
            for (std::size_t i = 1; i + 1 < N; ++i) {
                weights[i] = h / 2.0;
            }
        }

        double norm = 0.0;
        for (double w : weights) {
            norm += w;
        }
        if (!(norm > 0.0)) {
            return M_lumped;
        }

        for (std::size_t node = 0; node < N; ++node) {
            const double nodal_mass = total_mass * weights[node] / norm;
            const auto c = node * ndof;
            for (std::size_t d = 0; d < dim; ++d) {
                M_lumped(c + d, c + d) = nodal_mass;
            }
        }

        return M_lumped;
    }

    [[nodiscard]] KMatrixT mass_matrix() const
    {
        switch (lumping_) {
        case Lumping::consistent:
            return consistent_mass();
        case Lumping::row_sum:
            return row_sum_mass();
        case Lumping::nodal:
            return nodal_mass();
        }
        return consistent_mass();
    }

    void add_mass(Mat M) {
        ensure_dof_cache();
        const auto M_e = mass_matrix();
        if (M_e.isZero()) {
            return;
        }
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(M, dof_indices_, M_e));
    }

    TimoshenkoBeam() = delete;

    TimoshenkoBeam(fall_n::mesh::Cell<dim>* geometry, material_type section_material)
        : geometry_{geometry}
    {
        if (geometry_->num_points() != n_gp) {
            throw std::invalid_argument(
                "TimoshenkoBeamN: geometry quadrature must use exactly N-1 integration points.");
        }

        // Build reduced basis from the active beam-axis station coordinates.
        std::array<double, n_gp> gp_coords;
        for (std::size_t j = 0; j < n_gp; ++j)
            gp_coords[j] = geometry_->xi(j)[0];

        shear_basis_ = ShearBasis{gp_coords};

        // Create one material section per active beam-axis station.
        if (geometry_->integration_points().size() != n_gp) {
            geometry_->setup_integration_points(0);
        }
        sections_.reserve(n_gp);
        for (std::size_t gp = 0; gp < n_gp; ++gp) {
            sections_.emplace_back(section_type{section_material});
            sections_.back().bind(geometry_->integration_points()[gp]);
        }

        compute_frame();
    }

    ~TimoshenkoBeam() = default;

}; // TimoshenkoBeamN


// ── FiniteElement concept verification ──────────────────────────────────────

static_assert(FiniteElement<TimoshenkoBeam<2>>,
    "TimoshenkoBeamN<2> must satisfy FiniteElement");

static_assert(FiniteElement<TimoshenkoBeam<3>>,
    "TimoshenkoBeamN<3> must satisfy FiniteElement");

static_assert(FiniteElement<TimoshenkoBeam<4>>,
    "TimoshenkoBeamN<4> must satisfy FiniteElement");

}  // namespace fall_n::elem


#endif // FALL_N_TIMOSHENKO_BEAM_N_HH
