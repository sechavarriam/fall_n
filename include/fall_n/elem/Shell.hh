// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::Shell, the flat Mindlin–Reissner shell element with 4, 9 or 16 nodes, assumed transverse
/// shear of the MITC family (Dvorkin and Bathe 1984, Bathe and Dvorkin 1986, Bucalem and Bathe
/// 1993) [bathe2014_FiniteElementProcedures], a drilling penalty and one MaterialSection per
/// integration point, with the aliases MITC4, MITC9 and MITC16.

#include <array>
#include <cstddef>
#include <cmath>
#include <format>
#include <utility>
#include <vector>
#include <concepts>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/elem/MaterialSection.hh>
#include <fall_n/FiniteElement.hh>
#include <fall_n/kin.hh>
#include <fall_n/Material.hh>

namespace fall_n::elem {

/// Flat Mindlin–Reissner shell element with NNodes nodes and MITC transverse shear; models
/// FiniteElement.
///
/// The element works in its frame R (rows e₁, e₂ in the plane and the normal e₃), which
/// KinematicPolicy builds at the center of the cell. Every node has the global DOFs
/// (u_x, u_y, u_z, θ_x, θ_y, θ_z) and, in the frame, (u₁, u₂, u₃, θ₁, θ₂, θ₃). With the
/// rotations of the director β₁ = θ₂, β₂ = −θ₁ and the local Cartesian coordinates x₁, x₂,
/// the eight generalized strains are
///     membrane:          ε₁₁ = ∂u₁/∂x₁,  ε₂₂ = ∂u₂/∂x₂,  γ₁₂ = ∂u₁/∂x₂ + ∂u₂/∂x₁
///     bending:           κ₁₁ = ∂β₁/∂x₁,  κ₂₂ = ∂β₂/∂x₂,  κ₁₂ = ∂β₁/∂x₂ + ∂β₂/∂x₁
///     transverse shear:  γ₁₃, γ₂₃ from the assumed covariant strains of MITCPolicy,
/// so membrane and bending are uncoupled. With det J = ‖J₁ × J₂‖ the area density of the cell,
///     f   = Tᵀ (Σ_g w_g det J_g B_gᵀ s_g + f_drill),
///     K_T = Tᵀ (Σ_g w_g det J_g B_gᵀ D_g B_g + K_drill) T.
/// The drilling rotation θ₃ has no stiffness in the theory; a linear spring on θ₃ of every node
/// (see drill_factor) removes the zero pivot. Mindlin–Reissner sections [zienkiewicz2],
/// [Oñate2013_StructuralFEM2]; MITC interpolation, see the kin::shell MITC policies.
///
/// \tparam NNodes           number of nodes, 4, 9 or 16, the node count of the cell and of
///                          MITCPolicy
/// \tparam Space      section constitutive space with eight generalized strains, such as
///                          mat::Shell3D
/// \tparam MITCPolicy       assumed transverse shear interpolation with compute_assumed_shear:
///                          kin::shell::MITC4Shear, MITC9Shear or MITC16Shear
/// \tparam KinematicPolicy  shell formulation that models kin::shell::Formulation for 6·NNodes
///                          DOFs (default kin::shell::SmallRotation), other than the tag
///                          kin::shell::Corotational, which a static_assert rejects (known
///                          limitation)
template <std::size_t NNodes,
          typename Space,
          typename MITCPolicy,
          typename KinematicPolicy = fall_n::kin::shell::SmallRotation>
    requires fall_n::kin::shell::Formulation<KinematicPolicy, static_cast<int>(6 * NNodes)>
class Shell {

    // The public tag kin::shell::Corotational is rejected (known limitation); the
    // implementation kin::shell::detail::Corotational stays usable for tests.
    static_assert(
        !std::same_as<KinematicPolicy, fall_n::kin::shell::Corotational>,
        "kin::shell::Corotational is not available in fall_n 0.1 (see Known limitations in "
        "CHANGELOG.md): its tension stiffness is a tension-only heuristic whose "
        "units do not match the element tangent; use kin::shell::SmallRotation");

    // ========================= Constants & Types =============================

public:
    /// Constitutive space of the sections, Space.
    using space_type = Space;
    /// DOFs per node, 6: three translations and three rotations.
    static constexpr std::size_t ndof = 6;
    /// Kinematic formulation of the element, KinematicPolicy.
    using kinematics_type = KinematicPolicy;

private:
    /// Spatial dimension, always 3.
    static constexpr std::size_t dim = 3;
    /// Generalized strain components per section, 8.
    static constexpr std::size_t num_components = Space::strain_type::num_components;

    /// Generalized strain (ε₁₁, ε₂₂, γ₁₂, κ₁₁, κ₂₂, κ₁₂, γ₁₃, γ₂₃) of the section.
    using strain_type = typename Space::strain_type;
    /// Owning type-erased section law.
    using material_type = fall_n::Material<Space>;
    /// Constitutive site of one integration point.
    using section_type = MaterialSection<Space, dim>;

    /// Number of nodes NNodes.
    static constexpr std::size_t n_nodes = NNodes;

public:
    /// DOFs of the element, 6 · NNodes.
    static constexpr std::size_t num_dofs = ndof * n_nodes;

private:
    /// Strain–displacement matrix B, 8 × num_dofs.
    using strain_matrix_type = Eigen::Matrix<double, num_components, num_dofs>;
    /// Element stiffness or mass matrix, num_dofs × num_dofs.
    using matrix_type = Eigen::Matrix<double, num_dofs, num_dofs>;
    /// Element transformation matrix T, num_dofs × num_dofs.
    using transform_type = Eigen::Matrix<double, num_dofs, num_dofs>;
    /// Element force vector, num_dofs entries.
    using vector_type = Eigen::Vector<double, num_dofs>;
    /// Rows of B for the transverse shear strains γ₁₃ and γ₂₃, 2 × num_dofs.
    using shear_matrix_type = Eigen::Matrix<double, 2, num_dofs>;

    // ========================= Data ==========================================

    /// Cell of the element (a surface with NNodes nodes): nodes, DOFs and quadrature rule.
    /// Non-owning.
    fall_n::mesh::Cell<dim>* geometry_;
    /// One constitutive site per integration point of the cell, in rule order.
    std::vector<section_type> sections_{};

    /// Mass density ρ of the shell material [F·T²/L⁴]; zero means that the element has no
    /// mass.
    double density_{0.0};

    /// Reference frame R₀; its rows are e₁, e₂, e₃ in global components.
    Eigen::Matrix3d R_ref_ = Eigen::Matrix3d::Identity();
    /// Frame of the last evaluation; equal to R_ref_ for a linear policy.
    Eigen::Matrix3d R_ = Eigen::Matrix3d::Identity();

    /// Ratio α of the drilling stiffness to the largest diagonal entry of the in-plane rotations
    /// θ₁ and θ₂ in the reference local stiffness, a small fraction so that the spring removes
    /// the zero pivot of θ₃ with little effect on the response [-].
    static constexpr double drill_factor = 1.0e-3;

    /// Drilling spring stiffness k_drill, fixed at construction from the reference
    /// elastic stiffness. Being a constant linear spring on the local θ₃, the same
    /// value enters K(), the tangent and the internal force.
    double k_drill_{0.0};

    /// Global DOF indices of the element in node order, as dofs() last read them from the
    /// nodes.
    std::vector<PetscInt> dof_indices_;

    /// The DOF indices of every node, in node order.
    ///
    /// They are read from the nodes at every call, so they follow the numbering of
    /// Model::setup() whenever the call comes, and concurrent calls share no state.
    [[nodiscard]] std::vector<PetscInt> collect_dof_indices() const
    {
        std::vector<PetscInt> indices;
        indices.reserve(ndof * num_nodes());
        for (std::size_t i = 0; i < num_nodes(); ++i)
            for (const auto idx : geometry_->node(i).dofs())
                indices.push_back(idx);
        return indices;
    }

    /// Throws unless the cell is a surface with NNodes nodes. The element evaluates the shape
    /// functions 0 to NNodes − 1 at two natural coordinates, and the cell checks neither.
    ///
    /// \throws fall_n::Error of kind usage when the cell is another one
    void check_cell() const
    {
        if (geometry_->tdim() != 2 || geometry_->num_nodes() != NNodes) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::elem::Shell: requires a surface cell with {} nodes; "
                                    "the cell has topological dimension {} and {} nodes",
                                    NNodes, geometry_->tdim(), geometry_->num_nodes())};
        }
    }

    // ========================= Local frame ===================================

    /// Builds the reference frame R₀ from the cell with KinematicPolicy::make_axes and copies
    /// it to R_.
    void compute_frame() noexcept
    {
        R_ref_ = KinematicPolicy::make_axes(geometry_);
        R_ = R_ref_;
    }

    /// Rebuilds R_ from the global element DOFs under a nonlinear policy; no effect under a
    /// linear one.
    void update_frame(const Eigen::VectorXd& u_global)
    {
        if constexpr (!KinematicPolicy::is_linear) {
            R_ = KinematicPolicy::update_frame(R_ref_, geometry_, u_global);
        }
    }

    // ========================= Local DOF extraction ==========================

    /// Local DOFs of the global element DOFs u_e: T u_e under a linear policy, and the
    /// deformational DOFs with the rigid motion removed (from R_ and R₀) under a nonlinear one.
    Eigen::Vector<double, num_dofs> extract_local(const Eigen::Vector<double, num_dofs>& u_e,
                                                  const transform_type& T) const
    {
        if constexpr (!KinematicPolicy::is_linear) {
            return KinematicPolicy::template extract_local_dofs<num_dofs>(u_e, T, R_, R_ref_,
                                                                          geometry_);
        } else {
            return KinematicPolicy::template extract_local_dofs<num_dofs>(u_e, T);
        }
    }

    // ========================= Transformation matrix =========================

    /// Transformation T built from the frame R_ of the last evaluation.
    transform_type transformation_matrix() const { return transformation(R_); }

    /// Transformation T = blkdiag(T_node, ..., T_node) with T_node = blkdiag(R, R), so that
    /// u_loc = T u for translations and rotations.
    transform_type transformation(const Eigen::Matrix3d& R) const
    {
        transform_type T = transform_type::Zero();

        Eigen::Matrix<double, ndof, ndof> T_node = Eigen::Matrix<double, ndof, ndof>::Zero();

        T_node.template topLeftCorner<3, 3>() = R;
        T_node.template bottomRightCorner<3, 3>() = R;

        for (std::size_t nd = 0; nd < n_nodes; ++nd) {
            const auto off = nd * ndof;
            T.block(off, off, ndof, ndof) = T_node;
        }
        return T;
    }

    // ========================= Shape function derivatives ====================

    /// Shape functions and their derivatives in the local Cartesian coordinates at one point.
    struct ShapeDerivs {
        /// Shape functions N_I [-].
        std::array<double, n_nodes> N;
        /// ∂N_I/∂x₁ [1/L].
        std::array<double, n_nodes> dN_dx1;
        /// ∂N_I/∂x₂ [1/L].
        std::array<double, n_nodes> dN_dx2;
    };

    /// Shape functions and local derivatives at (ξ, η): with the in-plane Jacobian
    /// j = [e₁, e₂]ᵀ J (2 × 2), ∂N/∂x = j⁻ᵀ ∂N/∂ξ.
    ShapeDerivs compute_shape_derivs(double xi, double eta) const
    {
        ShapeDerivs sd{};
        const std::array<double, 2> pt = {xi, eta};

        // Shape functions of the cell.
        for (std::size_t I = 0; I < n_nodes; ++I) {
            sd.N[I] = geometry_->shape(I, pt);
        }

        // In-plane Jacobian: j₂ₓ₂ = [e₁, e₂]ᵀ · J₃ₓ₂
        auto J = geometry_->jacobian(pt); // 3×2

        Eigen::Matrix<double, 2, 3> T_proj;
        T_proj.row(0) = R_.row(0);
        T_proj.row(1) = R_.row(1);
        Eigen::Matrix2d j = T_proj * J;
        Eigen::Matrix2d j_inv = j.inverse();

        // ∂N/∂x_local = j⁻ᵀ · ∂N/∂ξ
        for (std::size_t I = 0; I < n_nodes; ++I) {
            double dN_dxi = geometry_->shape_derivative(I, 0, pt);
            double dN_deta = geometry_->shape_derivative(I, 1, pt);

            sd.dN_dx1[I] = j_inv(0, 0) * dN_dxi + j_inv(1, 0) * dN_deta;
            sd.dN_dx2[I] = j_inv(0, 1) * dN_dxi + j_inv(1, 1) * dN_deta;
        }

        return sd;
    }

    // ========================= B matrix ======================================

    /// Local strain–displacement matrix B(ξ, η), 8 × num_dofs: membrane rows 0–2 and bending
    /// rows 3–5 from the displacement interpolation, transverse shear rows 6–7 from MITCPolicy.
    strain_matrix_type B_local(double xi, double eta) const
    {
        strain_matrix_type B = strain_matrix_type::Zero();
        auto sd = compute_shape_derivs(xi, eta);

        for (std::size_t I = 0; I < n_nodes; ++I) {
            const auto c = I * ndof;

            // --- Membrane (rows 0..2) ---
            B(0, c + 0) = sd.dN_dx1[I]; // ε₁₁ = ∂u₁/∂x₁
            B(1, c + 1) = sd.dN_dx2[I]; // ε₂₂ = ∂u₂/∂x₂
            B(2, c + 0) = sd.dN_dx2[I]; // γ₁₂ = ∂u₁/∂x₂ + ∂u₂/∂x₁
            B(2, c + 1) = sd.dN_dx1[I];

            // --- Bending (rows 3..5) ---
            B(3, c + 4) = sd.dN_dx1[I];  // κ₁₁ = ∂β₁/∂x₁ = ∂θ₂/∂x₁
            B(4, c + 3) = -sd.dN_dx2[I]; // κ₂₂ = ∂β₂/∂x₂ = −∂θ₁/∂x₂
            B(5, c + 3) = -sd.dN_dx1[I]; // κ₁₂ = ∂β₁/∂x₂ + ∂β₂/∂x₁
            B(5, c + 4) = sd.dN_dx2[I];
        }

        // --- Transverse shear (rows 6..7): assumed strains of MITCPolicy ---
        shear_matrix_type B_shear;
        MITCPolicy::template compute_assumed_shear<num_dofs>(xi, eta, geometry_, R_, ndof, B_shear);

        B.template bottomRows<2>() = B_shear;

        return B;
    }

    // ========================= Drilling DOF stabilization ====================

    /// Sets k_drill = α max_i |K_loc,ii| from the elastic local stiffness
    /// K_loc = Σ_g w_g det J_g B_gᵀ D₀ B_g in the reference frame (virgin sections).
    ///
    /// The maximum runs over the in-plane rotations θ₁ and θ₂ of every node, entries in [F·L]
    /// like the spring on θ₃, so k_drill scales with the units as a rotational stiffness does
    /// and does not depend on the unit of length.
    void set_drilling_stiffness()
    {
        matrix_type K_loc = matrix_type::Zero();
        const auto ngp = geometry_->num_points();

        for (std::size_t gp = 0; gp < ngp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double w = geometry_->weight(gp);
            const double dm = geometry_->measure_density(xi_view);

            auto B_gp = B_local(xi_view[0], xi_view[1]);
            auto C = sections_[gp].tangent();

            K_loc += w * dm * (B_gp.transpose() * C * B_gp);
        }

        double k_ref = 0.0;
        for (std::size_t nd = 0; nd < n_nodes; ++nd) {
            for (std::size_t rotation = 3; rotation < 5; ++rotation) {
                const auto idx = nd * ndof + rotation; // θ₁_local, θ₂_local
                k_ref = std::max(k_ref, std::abs(K_loc(idx, idx)));
            }
        }

        k_drill_ = drill_factor * k_ref;
    }

    /// Adds k_drill to the diagonal entry of the local θ₃ of every node of K_loc.
    void add_drilling_penalty(matrix_type& K_loc) const
    {
        for (std::size_t nd = 0; nd < n_nodes; ++nd) {
            const auto idx = nd * ndof + 5; // θ₃_local
            K_loc(idx, idx) += k_drill_;
        }
    }

    /// Adds the internal force of the drilling spring, f(θ₃,I) = k_drill θ₃,I, with
    /// θ₃ the local drilling rotation that the kinematic policy extracts.
    void add_drilling_force(vector_type& f_loc, const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        for (std::size_t nd = 0; nd < n_nodes; ++nd) {
            const auto idx = nd * ndof + 5; // θ₃_local
            f_loc[idx] += k_drill_ * u_loc[idx];
        }
    }

public:
    /// Global element DOFs u_e [L, rad] read from a local PETSc vector, in node order.
    ///
    /// \param u_local  local (ghosted) PETSc vector of the model DOFs, not owned
    Eigen::VectorXd gather(Vec u_local) const
    {
        const auto indices = collect_dof_indices();
        const auto n = static_cast<PetscInt>(indices.size());
        Eigen::VectorXd u_e(n);
        FALL_N_PETSC_CHECK(VecGetValues(u_local, n, indices.data(), u_e.data()));
        return u_e;
    }

    // ── Topology queries (FiniteElement interface) ───────────────────────

    /// Number of nodes of the cell.
    constexpr auto num_nodes() const noexcept { return geometry_->num_nodes(); }
    /// Number of integration points (sections) of the cell's rule.
    constexpr auto num_points() const noexcept -> std::size_t { return geometry_->num_points(); }
    /// DMPlex point id of the cell.
    constexpr auto plex_id() const noexcept { return geometry_->plex_id(); }

    /// Declares 6 DOFs at every node of the cell, before the model numbers the DOFs.
    constexpr void declare_dofs() noexcept
    {
        for (std::size_t i = 0; i < num_nodes(); ++i)
            geometry_->node(i).set_num_dof(ndof);
    }

    // ── Access ──────────────────────────────────────────────────────────

    /// Constitutive sites, one per integration point in rule order.
    auto& sections() noexcept { return sections_; }
    /// Constitutive sites, one per integration point in rule order.
    const auto& sections() const noexcept { return sections_; }
    /// Cell of the element.
    const auto& geometry() const noexcept { return *geometry_; }
    /// Frame R of the last evaluation; row i is the local axis e_i in global components [-].
    const auto& rotation() const noexcept { return R_; }

    /// Local DOFs of the configuration in u_local [L, rad], extracted with the frame of the
    /// last evaluation.
    auto local_dofs(Vec u_local) const
    {
        Eigen::VectorXd u_e = gather(u_local);
        auto T = transformation_matrix();
        return extract_local(static_cast<Eigen::Vector<double, num_dofs>>(u_e), T);
    }

    /// Generalized strain B(ξ, η) u_loc at the natural coordinates xi = (ξ, η) for the local
    /// DOFs u_loc.
    strain_type strain_at(const std::array<double, 2>& xi,
                          const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        strain_type strain;
        strain.set_components(B_local(xi[0], xi[1]) * u_loc);
        return strain;
    }

    /// Generalized strain at integration point gp for the local DOFs u_loc.
    strain_type point_strain(std::size_t gp, const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        const auto xi = geometry_->xi(gp);
        return strain_at({xi[0], xi[1]}, u_loc);
    }

    /// Section resultants at integration point gp for the local DOFs u_loc, with the committed
    /// internal variables and the active overrides; nothing changes.
    auto point_resultants(std::size_t gp, const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        return sections_[gp].stress(point_strain(gp, u_loc));
    }

    /// Local translation of the mid-surface at (ξ, η), Σ_I N_I u_I of the local nodal
    /// translations [L].
    Eigen::Vector3d local_translation(const std::array<double, 2>& xi,
                                      const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        const std::array<double, 2> pt = {xi[0], xi[1]};
        Eigen::Vector3d u = Eigen::Vector3d::Zero();
        for (std::size_t i = 0; i < n_nodes; ++i) {
            const auto base = i * ndof;
            const double h = geometry_->shape(i, pt);
            u[0] += h * u_loc[base + 0];
            u[1] += h * u_loc[base + 1];
            u[2] += h * u_loc[base + 2];
        }
        return u;
    }

    /// Total global displacement of the mid-surface at (ξ, η) [L].
    ///
    /// It interpolates the global nodal translations of the PETSc vector directly, without the
    /// local extraction, so warped output shows the full deformed shape also when a nonlinear
    /// policy removes the rigid motion from local_dofs.
    ///
    /// \param xi             natural coordinates (ξ, η) [-]
    /// \param u_petsc_local  local PETSc vector of the model DOFs, not owned
    Eigen::Vector3d global_displacement(const std::array<double, 2>& xi, Vec u_petsc_local) const
    {
        const auto indices = collect_dof_indices();
        const auto n = static_cast<PetscInt>(indices.size());
        Eigen::VectorXd u_e(n);
        FALL_N_PETSC_CHECK(VecGetValues(u_petsc_local, n, indices.data(), u_e.data()));

        Eigen::Vector3d u_glob = Eigen::Vector3d::Zero();
        for (std::size_t i = 0; i < n_nodes; ++i) {
            const auto base = i * ndof;
            const double h = geometry_->shape(i, xi);
            u_glob[0] += h * u_e[base + 0];
            u_glob[1] += h * u_e[base + 1];
            u_glob[2] += h * u_e[base + 2];
        }
        return u_glob;
    }

    /// Local rotation at (ξ, η), Σ_I N_I θ_I of the local nodal rotations [rad].
    Eigen::Vector3d local_rotation(const std::array<double, 2>& xi,
                                   const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        const std::array<double, 2> pt = {xi[0], xi[1]};
        Eigen::Vector3d theta = Eigen::Vector3d::Zero();
        for (std::size_t i = 0; i < n_nodes; ++i) {
            const auto base = i * ndof;
            const double h = geometry_->shape(i, pt);
            theta[0] += h * u_loc[base + 3];
            theta[1] += h * u_loc[base + 4];
            theta[2] += h * u_loc[base + 5];
        }
        return theta;
    }

    // ── Linear stiffness ────────────────────────────────────────────────

    /// Linear element stiffness K = Tᵀ (Σ_g w_g det J_g B_gᵀ D₀ B_g + K_drill) T in the
    /// reference frame, with the tangent D₀ of the virgin sections.
    ///
    /// Every evaluation of a nonlinear element leaves R_ at its displacements, so K() works
    /// in R₀ and then restores the frame of the last evaluation.
    matrix_type K()
    {
        const Eigen::Matrix3d current_frame = std::exchange(R_, R_ref_);
        matrix_type K_loc = matrix_type::Zero();
        const auto ngp = geometry_->num_points();

        for (std::size_t gp = 0; gp < ngp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double xi = xi_view[0];
            const double eta = xi_view[1];
            const double w = geometry_->weight(gp);
            const double dm = geometry_->measure_density(xi_view);

            auto B_gp = B_local(xi, eta);
            auto C = sections_[gp].tangent();

            K_loc += w * dm * (B_gp.transpose() * C * B_gp);
        }

        add_drilling_penalty(K_loc);

        auto T = transformation_matrix();
        R_ = current_frame;
        return T.transpose() * K_loc * T;
    }

    /// Adds K() into the global matrix model_K at the DOFs of the element.
    ///
    /// \param model_K  assembled PETSc matrix, not owned
    void add_K(Mat& model_K)
    {
        const auto indices = collect_dof_indices();
        auto K_e = K();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(model_K, indices, K_e));
    }

    // ── Element vectors and matrices without PETSc writes ───────────────

    /// Global DOF indices of the element in node order, for callers that assemble the results
    /// of internal_force and K_T themselves.
    const std::vector<PetscInt>& dofs()
    {
        dof_indices_ = collect_dof_indices();
        return dof_indices_;
    }

    /// Global internal force f = Tᵀ (Σ_g w_g det J_g B_gᵀ s(B_g u_loc) + f_drill) for the
    /// global element DOFs u_e [F, F·L], with the committed internal variables of the
    /// sections. A nonlinear policy first moves the frame to u_e.
    Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e)
    {
        // Frame of u_e under a nonlinear policy.
        if constexpr (!KinematicPolicy::is_linear) {
            update_frame(u_e);
        }

        auto T = transformation_matrix();
        Eigen::Vector<double, num_dofs> u_loc =
            extract_local(static_cast<Eigen::Vector<double, num_dofs>>(u_e), T);

        vector_type f_loc = vector_type::Zero();
        const auto ngp = geometry_->num_points();

        for (std::size_t gp = 0; gp < ngp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double xi = xi_view[0];
            const double eta = xi_view[1];
            const double w = geometry_->weight(gp);
            const double dm = geometry_->measure_density(xi_view);

            auto B_gp = B_local(xi, eta);

            strain_type strain;
            strain.set_components(B_gp * u_loc);

            auto sigma = sections_[gp].stress(strain);
            f_loc += w * dm * (B_gp.transpose() * sigma.components());
        }

        add_drilling_force(f_loc, u_loc);

        return (T.transpose() * f_loc).eval();
    }

    /// Global tangent K_T = Tᵀ (Σ_g w_g det J_g B_gᵀ D_g B_g + K_drill) T for the global
    /// element DOFs u_e, with the section tangents D_g at the strains of u_e.
    ///
    /// A nonlinear policy first moves the frame to u_e and then adds its tension_stiffness,
    /// built from the local internal force, in place of a consistent geometric stiffness.
    Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e)
    {
        if constexpr (!KinematicPolicy::is_linear) {
            update_frame(u_e);
        }

        auto T = transformation_matrix();
        Eigen::Vector<double, num_dofs> u_loc =
            extract_local(static_cast<Eigen::Vector<double, num_dofs>>(u_e), T);

        matrix_type K_loc = matrix_type::Zero();
        vector_type f_loc = vector_type::Zero();
        const auto ngp = geometry_->num_points();

        for (std::size_t gp = 0; gp < ngp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double xi = xi_view[0];
            const double eta = xi_view[1];
            const double w = geometry_->weight(gp);
            const double dm = geometry_->measure_density(xi_view);

            auto B_gp = B_local(xi, eta);

            strain_type strain;
            strain.set_components(B_gp * u_loc);

            auto C_t = sections_[gp].tangent(strain);
            K_loc += w * dm * (B_gp.transpose() * C_t * B_gp);

            if constexpr (!KinematicPolicy::is_linear) {
                auto sigma = sections_[gp].stress(strain);
                f_loc += w * dm * (B_gp.transpose() * sigma.components());
            }
        }

        add_drilling_penalty(K_loc);
        matrix_type K_glob = T.transpose() * K_loc * T;

        // Stiffness of the nonlinear policy from the local internal force.
        if constexpr (!KinematicPolicy::is_linear) {
            K_glob +=
                KinematicPolicy::template tension_stiffness<num_dofs>(f_loc, T, geometry_, R_);
        }

        return K_glob;
    }

    // ── Nonlinear element operations (FiniteElement interface) ──────────

    /// Adds internal_force(u_e) into f_local at the DOFs of the element.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param f_local  local PETSc vector of the internal forces, not owned
    void add_internal_force(Vec u_local, Vec f_local)
    {
        Eigen::VectorXd u_e = gather(u_local);
        Eigen::VectorXd f_glob = internal_force(u_e);

        const auto indices = collect_dof_indices();
        FALL_N_PETSC_CHECK(VecSetValues(f_local, static_cast<PetscInt>(indices.size()),
                                        indices.data(), f_glob.data(), ADD_VALUES));
    }

    /// Adds K_T(u_e) into J_mat at the DOFs of the element.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param J_mat    assembled tangent (Jacobian) matrix, not owned
    void add_K_T(Vec u_local, Mat J_mat)
    {
        Eigen::VectorXd u_e = gather(u_local);
        auto K_glob = K_T(u_e);

        const auto indices = collect_dof_indices();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(J_mat, indices, K_glob));
    }

    /// Commits the converged configuration in u_local: a nonlinear policy moves the frame to
    /// it, and every section commits and stores its generalized strain.
    void commit(Vec u_local)
    {
        Eigen::VectorXd u_e = gather(u_local);

        if constexpr (!KinematicPolicy::is_linear) {
            update_frame(u_e);
        }

        auto T = transformation_matrix();
        Eigen::Vector<double, num_dofs> u_loc =
            extract_local(static_cast<Eigen::Vector<double, num_dofs>>(u_e), T);

        const auto ngp = geometry_->num_points();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            auto B_gp = B_local(xi_view[0], xi_view[1]);

            strain_type strain;
            strain.set_components(B_gp * u_loc);

            sections_[gp].commit(strain);
            sections_[gp].set_strain(strain);
        }
    }

    /// Restores the last committed state of every section.
    void revert()
    {
        for (auto& section : sections_) {
            section.revert();
        }
    }

    // ── Construction ────────────────────────────────────────────────────

    /// A shell needs a cell and a section law.
    Shell() = delete;

    /// Builds the element on a surface cell with one copy of section_material per integration
    /// point, the reference frame and the drilling stiffness.
    ///
    /// Places the integration points of the cell (ids from 0) when the cell has not placed
    /// them yet, and binds each section to its point.
    ///
    /// \param geometry          cell of the element with NNodes nodes, not owned; it must
    ///                          outlive the element
    /// \param section_material  section law copied into every section
    /// \throws fall_n::Error of kind usage when the cell is not a surface with NNodes nodes
    Shell(fall_n::mesh::Cell<dim>* geometry, material_type section_material) : geometry_{geometry}
    {
        check_cell();
        const auto ngp = geometry_->num_points();
        if (geometry_->integration_points().size() != ngp) {
            geometry_->setup_integration_points(0);
        }
        sections_.reserve(ngp);
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            sections_.emplace_back(section_type{section_material});
            sections_.back().bind(geometry_->integration_points()[gp]);
        }

        compute_frame();
        set_drilling_stiffness();
    }

    /// Destroys the sections; the cell is not touched.
    ~Shell() = default;

    // ── Mass (dynamic analysis) ─────────────────────────────────────────

    /// Sets the mass density ρ of the shell material [F·T²/L⁴].
    void set_density(double rho) noexcept { density_ = rho; }
    /// Mass density ρ of the shell material [F·T²/L⁴].
    [[nodiscard]] double density() const noexcept { return density_; }

    /// Consistent translational mass matrix of the element in global components.
    ///
    ///     M = Tᵀ (Σ_g ρ t w_g det J_g N_gᵀ N_g) T
    /// where N_g interpolates the nodal translations and t is the thickness that the first
    /// section reports. The rotational DOFs carry no inertia. The result is zero when ρ ≤ 0
    /// or the section reports no thickness.
    matrix_type consistent_mass() const
    {
        matrix_type M_e = matrix_type::Zero();
        if (density_ <= 0.0)
            return M_e;

        const auto snap = sections_[0].snapshot();
        const double thickness = snap.shell ? snap.shell->thickness : 0.0;
        if (thickness <= 0.0)
            return M_e;

        for (std::size_t gp = 0; gp < geometry_->num_points(); ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double w = geometry_->weight(gp);
            const double Jdet = geometry_->measure_density(xi_view);

            Eigen::Matrix<double, 3, num_dofs> N_mat = Eigen::Matrix<double, 3, num_dofs>::Zero();

            for (std::size_t a = 0; a < n_nodes; ++a) {
                const double Na = geometry_->shape(a, xi_view);
                const auto off = a * ndof;
                N_mat(0, off + 0) = Na;
                N_mat(1, off + 1) = Na;
                N_mat(2, off + 2) = Na;
            }

            M_e += density_ * thickness * w * Jdet * (N_mat.transpose() * N_mat);
        }

        auto T = transformation_matrix();
        return T.transpose() * M_e * T;
    }

    /// Adds consistent_mass() into the global mass matrix M; nothing when it is zero.
    ///
    /// \param M  assembled PETSc mass matrix, not owned
    void add_mass(Mat M)
    {
        const auto indices = collect_dof_indices();
        auto M_e = consistent_mass();
        if (M_e.isZero())
            return;
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(M, indices, M_e));
    }
};

// =============================================================================
//  Element aliases
// =============================================================================

/// Four-node bilinear flat shell with the MITC4 assumed transverse shear.
///
/// \tparam Space            section constitutive space (default mat::Shell3D)
/// \tparam KinematicPolicy  shell formulation (default kin::shell::SmallRotation)
template <typename Space = fall_n::mat::Shell3D,
          typename KinematicPolicy = fall_n::kin::shell::SmallRotation>
using MITC4 = Shell<4, Space, fall_n::kin::shell::MITC4Shear, KinematicPolicy>;

/// Nine-node biquadratic flat shell with the MITC9 assumed transverse shear.
///
/// \tparam Space            section constitutive space (default mat::Shell3D)
/// \tparam KinematicPolicy  shell formulation (default kin::shell::SmallRotation)
template <typename Space = fall_n::mat::Shell3D,
          typename KinematicPolicy = fall_n::kin::shell::SmallRotation>
using MITC9 = Shell<9, Space, fall_n::kin::shell::MITC9Shear, KinematicPolicy>;

/// Sixteen-node bicubic flat shell with the MITC16 assumed transverse shear.
///
/// \tparam Space            section constitutive space (default mat::Shell3D)
/// \tparam KinematicPolicy  shell formulation (default kin::shell::SmallRotation)
template <typename Space = fall_n::mat::Shell3D,
          typename KinematicPolicy = fall_n::kin::shell::SmallRotation>
using MITC16 = Shell<16, Space, fall_n::kin::shell::MITC16Shear, KinematicPolicy>;

// =============================================================================
//  FiniteElement checks: the three aliases with their defaults, and MITC4 with the
//  corotational implementation kin::shell::detail::Corotational.
// =============================================================================

static_assert(FiniteElement<MITC4<>>, "MITC4 must satisfy FiniteElement");

static_assert(FiniteElement<MITC9<>>, "MITC9 must satisfy FiniteElement");

static_assert(FiniteElement<MITC16<>>, "MITC16 must satisfy FiniteElement");

static_assert(FiniteElement<MITC4<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational>>,
              "MITC4 with the corotational shell implementation must satisfy FiniteElement");

} // namespace fall_n::elem
