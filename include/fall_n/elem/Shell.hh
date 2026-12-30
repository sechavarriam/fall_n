// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::Shell, the flat Mindlin–Reissner shell element with 4, 9 or 16 nodes, assumed transverse
/// shear of the MITC family (Dvorkin and Bathe 1984, Bathe and Dvorkin 1986, Bucalem and Bathe
/// 1993) [bathe2014_FiniteElementProcedures], a drilling penalty and one section per
/// integration point, with the aliases MITC4, MITC9 and MITC16.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cmath>
#include <cstring>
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
#include <fall_n/elem/HostedSection.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/elem/RotaryInertia.hh>
#include <fall_n/elem/detail/NodeFields.hh>
#include <fall_n/elem/detail/take_history.hh>
#include <fall_n/elem/detail/body_force.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/FiniteElement.hh>
#include <fall_n/kin.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/detail/point_reads.hh>
#include <fall_n/petsc/vec.hh>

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
/// \tparam PointsType       set that keeps the sections, a mat::MaterialPoints of Space
///                          (default mat::Block<Space>, which erases the law)
///
/// The element keeps its sections in one set, PointsType. The residual evaluates each section
/// once and the section keeps that trial, the Jacobian takes its tangent from the trial, and a
/// commit at the displacement of the last evaluation accepts the trials without evaluating a
/// law. A reader asks for the sections at a displacement, sections(u_local), because the strain
/// of a section is the kinematics of the element and the set does not store it.
template <std::size_t NNodes,
          typename Space,
          typename MITCPolicy,
          typename KinematicPolicy = fall_n::kin::shell::SmallRotation,
          fall_n::mat::MaterialPoints<Space> PointsType = fall_n::mat::Block<Space>>
    requires fall_n::kin::shell::Formulation<KinematicPolicy, static_cast<int>(6 * NNodes)>
class Shell {

    // The public tag kin::shell::Corotational is rejected (known limitation); the
    // implementation kin::shell::detail::Corotational stays usable for tests.
    static_assert(!std::same_as<KinematicPolicy, fall_n::kin::shell::Corotational>,
                  "kin::shell::Corotational is not available (see Known limitations in the "
                  "documentation): its tension stiffness is a tension-only heuristic whose "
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
    /// Stress resultants of the section.
    using stress_type = typename Space::stress_type;
    /// Section tangent D = ∂s/∂ε.
    using tangent_type = fall_n::mat::SpaceTangent<Space>;
    /// What a reader sees of one section.
    using section_type = HostedSection<PointsType, dim>;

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
    /// One value per DOF of a node.
    using node_vector_type = Eigen::Vector<double, ndof>;
    /// Rows of B for the transverse shear strains γ₁₃ and γ₂₃, 2 × num_dofs.
    using shear_matrix_type = Eigen::Matrix<double, 2, num_dofs>;

    // ========================= Data ==========================================

    /// Cell of the element (a surface with NNodes nodes): nodes, DOFs and quadrature rule.
    /// Non-owning.
    fall_n::mesh::Cell<dim>* geometry_;
    /// The sections of the element, one per integration point in rule order, with their state.
    PointsType points_;
    /// Displacements u_e of the last evaluation of every section, the key of their trials.
    vector_type trial_u_ = vector_type::Zero();
    /// Whether trial_u_ is the displacement of the trial that every section holds.
    bool has_trial_u_{false};

    /// Mass density ρ of the shell material [F·T²/L⁴]; zero means that the element has no
    /// mass.
    double density_{0.0};
    /// Form of the matrix of add_mass.
    Lumping lumping_{Lumping::consistent};
    /// Inertia of the rotations in add_lumped_mass.
    RotaryInertia rotary_inertia_{RotaryInertia::physical};

    /// Reference frame R₀; its rows are e₁, e₂, e₃ in global components.
    Eigen::Matrix3d R_ref_ = Eigen::Matrix3d::Identity();
    /// Frame of the last evaluation; equal to R_ref_ for a linear policy.
    Eigen::Matrix3d R_ = Eigen::Matrix3d::Identity();
    /// Frame of the accepted configuration, which revert puts back in R_.
    Eigen::Matrix3d accepted_frame_ = Eigen::Matrix3d::Identity();

    /// Ratio α of the drilling stiffness to the largest diagonal entry of the in-plane rotations
    /// θ₁ and θ₂ in the reference local stiffness, a small fraction so that the spring removes
    /// the zero pivot of θ₃ with little effect on the response [-].
    static constexpr double drill_factor = 1.0e-3;

    /// Drilling spring stiffness k_drill, fixed at construction from the reference
    /// elastic stiffness. Being a constant linear spring on the local θ₃, the same
    /// value enters K(), the tangent and the internal force.
    double k_drill_{0.0};

    /// Unknowns of the element: on each node, its displacement and its rotation.
    detail::NodeFields<Displacement<3>, Rotation<3>> dofs_{};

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

    /// Builds the reference frame R₀ from the cell with KinematicPolicy::make_axes, which is also
    /// the frame of the last evaluation and the accepted one.
    void compute_frame() noexcept
    {
        R_ref_ = KinematicPolicy::make_axes(geometry_);
        R_ = R_ref_;
        accepted_frame_ = R_ref_;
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
            const tangent_type C = fall_n::mat::detail::point_initial_tangent(points_, gp);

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

private:
    /// Records u_e as the displacement of the trial of every section.
    void keep_trial(const Eigen::VectorXd& u_e)
    {
        if (fall_n::mat::detail::points_have_memory(points_)) {
            trial_u_ = u_e.template head<num_dofs>();
            has_trial_u_ = true;
        }
    }

    /// Whether u_e has the bits of the displacement of the trials.
    [[nodiscard]] bool is_trial(const Eigen::VectorXd& u_e) const noexcept
    {
        return has_trial_u_ && u_e.size() >= static_cast<Eigen::Index>(num_dofs) &&
               std::memcmp(u_e.data(), trial_u_.data(), num_dofs * sizeof(double)) == 0;
    }

    /// \throws fall_n::DomainError when the law of a section has no solution
    static void require_solution(fall_n::mat::LawStatus status)
    {
        if (status == fall_n::mat::LawStatus::no_solution) {
            throw DomainError{"fall_n::elem::Shell: the law of a section has no solution at the "
                              "strain of this iteration"};
        }
    }

public:
    /// Global element DOFs u_e [L, rad] read from a local PETSc vector, in node order.
    ///
    /// \param u_local  local (ghosted) PETSc vector of the model DOFs, not owned
    Eigen::VectorXd gather(petsc::DofField u_local) const { return dofs_.gather(u_local); }

    // ── Topology queries (FiniteElement interface) ───────────────────────

    /// Number of nodes of the cell.
    constexpr auto num_nodes() const noexcept { return geometry_->num_nodes(); }
    /// Number of integration points (sections) of the cell's rule.
    constexpr auto num_points() const noexcept -> std::size_t { return geometry_->num_points(); }
    /// DMPlex point id of the cell.
    constexpr auto plex_id() const noexcept { return geometry_->plex_id(); }

    /// Declares the fields of the element on every node of the cell, before the model numbers
    /// its unknowns.
    ///
    /// \param map  map of the model
    void declare_dofs(DofMap& map) const { dofs_.declare(map, *geometry_); }

    /// Reads the indices of the unknowns of the element, which stay with it.
    ///
    /// \param map  map of the model, after DofMap::set_up()
    void index_dofs(const DofMap& map) { dofs_.index(map, *geometry_); }

    // ── Access ──────────────────────────────────────────────────────────

    /// The sections of the element, one per integration point in rule order: their state and
    /// their verbs.
    [[nodiscard]] const PointsType& points() const noexcept { return points_; }
    /// The sections of the element, to change their state. It discards the record of the last
    /// evaluation, so the next commit evaluates them.
    [[nodiscard]] PointsType& points() noexcept
    {
        has_trial_u_ = false;
        return points_;
    }

    /// What a reader sees of the section at integration point gp at the generalized strain e.
    ///
    /// \pre gp < num_points() (not checked)
    [[nodiscard]] section_type section_at(std::size_t gp, const strain_type& e) const
    {
        static const ImposedResponse<Space> none{};
        return section_type{points_, gp, geometry_->integration_points()[gp], e, none};
    }

    /// What a reader sees of the section at integration point gp for the global element DOFs
    /// u_e, with the frame of the last evaluation.
    ///
    /// \pre gp < num_points() (not checked)
    [[nodiscard]] section_type section(std::size_t gp, const Eigen::VectorXd& u_e) const
    {
        const auto T = transformation_matrix();
        const Eigen::Vector<double, num_dofs> u_loc =
            extract_local(static_cast<Eigen::Vector<double, num_dofs>>(u_e), T);
        return section_at(gp, point_strain(gp, u_loc));
    }

    /// The sections of the element at the global element DOFs u_e, in rule order.
    [[nodiscard]] HostedSections<Shell> sections(Eigen::VectorXd u_e) const
    {
        return HostedSections<Shell>{*this, std::move(u_e)};
    }

    /// The sections of the element at the configuration in u_local, in rule order.
    ///
    /// \param u_local  local (ghosted) PETSc vector of the model DOFs, not owned
    /// \throws fall_n::Error of kind usage when u_local is null
    [[nodiscard]] HostedSections<Shell> sections(petsc::DofField u_local) const
    {
        if (u_local == nullptr) {
            throw Error{ErrorKind::usage,
                        "fall_n::elem::Shell::sections: the sections are read at a displacement; "
                        "pass the local displacement vector of the model"};
        }
        return sections(gather(u_local));
    }
    /// Cell of the element.
    const auto& geometry() const noexcept { return *geometry_; }
    /// Frame R of the last evaluation, the accepted one after revert; row i is the local axis e_i in
    /// global components [-].
    const auto& rotation() const noexcept { return R_; }

    /// Local DOFs of the configuration in u_local [L, rad], extracted with the frame of the
    /// last evaluation.
    auto local_dofs(petsc::DofField u_local) const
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
    /// internal variables; nothing changes.
    auto point_resultants(std::size_t gp, const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        return points_.stress(gp, point_strain(gp, u_loc));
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
    Eigen::Vector3d global_displacement(const std::array<double, 2>& xi,
                                        petsc::DofField u_petsc_local) const
    {
        const auto& indices = dofs_.indices();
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
            const tangent_type C = fall_n::mat::detail::point_initial_tangent(points_, gp);

            K_loc += w * dm * (B_gp.transpose() * C * B_gp);
        }

        add_drilling_penalty(K_loc);

        auto T = transformation_matrix();
        R_ = current_frame;
        return T.transpose() * K_loc * T;
    }

    /// Geometric stiffness K_σ of the membrane forces of the linear solution u_e, in global
    /// components.
    ///
    /// It is the initial-stress stiffness of a linearized buckling analysis: the stress is the
    /// linear one of u, from the tangent D₀ of the virgin material, on the reference
    /// configuration, so K_σ is proportional to u and no material point is evaluated.
    /// With N_αβ the membrane forces of D₀ B u_loc,
    ///
    ///     K_σ(u_kI, u_kJ) = ∫ N_αβ ∂N_I/∂x_α ∂N_J/∂x_β dA   for the three translations k,
    ///
    /// integrated with the rule of the cell. The share of the rotations, of order (h/L)², is
    /// left out. It is not the tension_stiffness of kin::shell::Corotational, a heuristic
    /// without the sign of the forces.
    ///
    /// \param u_e  global element DOFs [L], [rad]
    matrix_type K_sigma(const Eigen::VectorXd& u_e)
    {
        const Eigen::Matrix3d current_frame = std::exchange(R_, R_ref_);
        const matrix_type T = transformation_matrix();
        const vector_type u_loc = T * vector_type{u_e};
        matrix_type K_loc = matrix_type::Zero();
        for (std::size_t gp = 0; gp < geometry_->num_points(); ++gp) {
            const auto xi_view = geometry_->xi(gp);
            const double w = geometry_->weight(gp);
            const double dm = geometry_->measure_density(xi_view);
            const tangent_type C = fall_n::mat::detail::point_initial_tangent(points_, gp);
            const auto resultants = (C * (B_local(xi_view[0], xi_view[1]) * u_loc)).eval();
            Eigen::Matrix2d membrane; // N₁₁, N₂₂ and N₁₂ are the first three resultants
            membrane << resultants[0], resultants[2], resultants[2], resultants[1];

            // ∂N/∂x = j⁻ᵀ ∂N/∂ξ in the axes of the reference frame.
            const Eigen::Matrix2d j_inv =
                fall_n::kin::shell::in_plane_jacobian(geometry_, R_ref_, xi_view[0], xi_view[1])
                    .inverse();
            const std::size_t count = geometry_->num_nodes();
            Eigen::Matrix<double, 2, Eigen::Dynamic> grad(2, static_cast<Eigen::Index>(count));
            for (std::size_t I = 0; I < count; ++I) {
                grad.col(static_cast<Eigen::Index>(I)) =
                    j_inv.transpose() * Eigen::Vector2d{geometry_->shape_derivative(I, 0, xi_view),
                                                        geometry_->shape_derivative(I, 1, xi_view)};
            }
            const Eigen::MatrixXd pair = w * dm * (grad.transpose() * membrane * grad);
            for (Eigen::Index I = 0; I < pair.rows(); ++I) {
                for (Eigen::Index J = 0; J < pair.cols(); ++J) {
                    for (Eigen::Index k = 0; k < 3; ++k) {
                        K_loc(6 * I + k, 6 * J + k) += pair(I, J);
                    }
                }
            }
        }
        R_ = current_frame;
        return T.transpose() * K_loc * T;
    }

    /// Adds K_sigma(u_e) into K at the DOFs of the element (elem::GeometricAssembling).
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param K        assembled PETSc matrix, not owned
    void add_K_sigma(petsc::DofField u_local, Mat K)
    {
        const matrix_type K_e = K_sigma(gather(u_local));
        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(K, indices, K_e));
    }

    /// Adds K() into the global matrix model_K at the DOFs of the element.
    ///
    /// \param model_K  assembled PETSc matrix, not owned
    void add_K(Mat& model_K)
    {
        const auto& indices = dofs_.indices();
        auto K_e = K();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(model_K, indices, K_e));
    }

    // ── Element vectors and matrices without PETSc writes ───────────────

    /// Global DOF indices of the element in node order, for callers that assemble the results
    /// of internal_force and K_T themselves.
    ///
    /// \throws fall_n::Error of kind usage before index_dofs(), which Model::setup() calls
    [[nodiscard]] const std::vector<PetscInt>& dofs() const { return dofs_.indices(); }

    /// Global internal force f = Tᵀ (Σ_g w_g det J_g B_gᵀ s(B_g u_loc) + f_drill) for the
    /// global element DOFs u_e [F, F·L], with the committed internal variables of the
    /// sections. A nonlinear policy first moves the frame to u_e.
    Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e)
    {
        has_trial_u_ = false;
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

            stress_type sigma;
            require_solution(points_.respond(gp, strain, sigma));
            f_loc += w * dm * (B_gp.transpose() * sigma.components());
        }

        add_drilling_force(f_loc, u_loc);

        keep_trial(u_e);
        return (T.transpose() * f_loc).eval();
    }

    /// Global tangent K_T = Tᵀ (Σ_g w_g det J_g B_gᵀ D_g B_g + K_drill) T for the global
    /// element DOFs u_e, with the section tangents D_g at the strains of u_e.
    ///
    /// A nonlinear policy first moves the frame to u_e and then adds its tension_stiffness,
    /// built from the local internal force, in place of a consistent geometric stiffness.
    Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e)
    {
        has_trial_u_ = false;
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

            tangent_type C_t;
            if constexpr (!KinematicPolicy::is_linear) {
                // The stiffness of the policy needs the resultants too: one evaluation gives
                // both.
                stress_type sigma;
                require_solution(points_.respond(gp, strain, sigma, &C_t));
                K_loc += w * dm * (B_gp.transpose() * C_t * B_gp);
                f_loc += w * dm * (B_gp.transpose() * sigma.components());
            } else {
                require_solution(points_.linearize(gp, strain, C_t));
                K_loc += w * dm * (B_gp.transpose() * C_t * B_gp);
            }
        }

        add_drilling_penalty(K_loc);
        keep_trial(u_e);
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
    void add_internal_force(petsc::DofField u_local, petsc::DofField f_local)
    {
        Eigen::VectorXd u_e = gather(u_local);
        Eigen::VectorXd f_glob = internal_force(u_e);

        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(VecSetValues(f_local, static_cast<PetscInt>(indices.size()),
                                        indices.data(), f_glob.data(), ADD_VALUES));
    }

    /// Adds K_T(u_e) into J_mat at the DOFs of the element.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param J_mat    assembled tangent (Jacobian) matrix, not owned
    void add_K_T(petsc::DofField u_local, Mat J_mat)
    {
        Eigen::VectorXd u_e = gather(u_local);
        auto K_glob = K_T(u_e);

        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(J_mat, indices, K_glob));
    }

    /// Commits the converged configuration in u_local: a nonlinear policy moves the frame to
    /// it, and every section commits at its generalized strain. When u_local is the
    /// displacement of the last evaluation of every section, their trials are accepted and no
    /// law is evaluated. Sections without internal variables have nothing to commit.
    void commit(petsc::DofField u_local)
    {
        Eigen::VectorXd u_e = gather(u_local);

        if constexpr (!KinematicPolicy::is_linear) {
            update_frame(u_e);
            accepted_frame_ = R_;
        }

        if (!fall_n::mat::detail::points_have_memory(points_)) {
            return;
        }
        const bool at_trial = is_trial(u_e);
        has_trial_u_ = false;
        if (at_trial && fall_n::mat::detail::promote_points(points_)) {
            return;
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

            (void)points_.commit(gp, strain);
        }
    }

    /// Discards the trial of every section and the frame of the last evaluation. It does not undo
    /// a commit.
    void revert()
    {
        points_.revert();
        R_ = accepted_frame_;
        has_trial_u_ = false;
    }

    /// Lists the accepted state of the element, for a checkpoint (elem::StateListing): the
    /// history of its sections and the accepted frame.
    ///
    /// \param visit  callable that takes the fields
    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(points_, accepted_frame_);
    }

    /// Takes the committed history of another element of this type (elem::HistoryTaking), and
    /// discards the trial. The points keep the law of this element when they take internal
    /// variables, and a set of sections is copied with its laws.
    ///
    /// \param other  element that gives its history, on a cell of any domain
    /// \return false when the points differ in number or in kind; nothing has then changed
    /// \throws fall_n::Error of kind usage when the laws keep variables of different types
    [[nodiscard]] bool take_history(const Shell& other)
    {
        if (!detail::take_history(points_, other.points_)) {
            return false;
        }
        accepted_frame_ = other.accepted_frame_;
        R_ = accepted_frame_;
        has_trial_u_ = false;
        return true;
    }

    // ── Construction ────────────────────────────────────────────────────

    /// A shell needs a cell and a section law.
    Shell() = delete;

    /// Builds the element on a surface cell with one section of section_material per
    /// integration point, the reference frame and the drilling stiffness.
    ///
    /// Places the integration points of the cell (ids from 0) when the cell has not placed
    /// them yet.
    ///
    /// \tparam MaterialType     a mat::TypedMaterial that makes sections of PointsType: a
    ///                          Material<Space> for the default set
    /// \param geometry          cell of the element with NNodes nodes, not owned; it must
    ///                          outlive the element
    /// \param section_material  material of the sections, which the element asks for one
    ///                          section per integration point
    /// \throws fall_n::Error of kind usage when the cell is not a surface with NNodes nodes
    template <fall_n::mat::TypedMaterial MaterialType>
        requires std::same_as<fall_n::mat::PointsOf<MaterialType>, PointsType>
    Shell(fall_n::mesh::Cell<dim>* geometry, const MaterialType& section_material)
        : geometry_{geometry},
          points_{
              section_material.points(geometry->num_points(), fall_n::mat::AnyRef::from(*geometry))}
    {
        check_cell();
        const auto ngp = geometry_->num_points();
        if (geometry_->integration_points().size() != ngp) {
            geometry_->setup_integration_points(0);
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

    /// Selects the form of the matrix of add_mass: the consistent mass, the default, or for
    /// either lumped form the mass of each node on its displacements, by the rule of
    /// elem::detail::lump, and no inertia on the rotations.
    void set_lumping(Lumping policy) noexcept { lumping_ = policy; }
    /// Form of the matrix of add_mass.
    [[nodiscard]] Lumping lumping() const noexcept { return lumping_; }

    /// Selects the inertia of the rotations in add_lumped_mass, physical by default.
    void set_rotary_inertia(RotaryInertia policy) noexcept { rotary_inertia_ = policy; }
    /// Inertia of the rotations in add_lumped_mass.
    [[nodiscard]] RotaryInertia rotary_inertia() const noexcept { return rotary_inertia_; }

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

        const auto snap = fall_n::mat::detail::point_section_snapshot(points_, 0, strain_type{});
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

    /// Adds into f the consistent nodal forces of a uniform force per volume, f_a = b ∫ N_a dV
    /// (elem::BodyLoadable).
    ///
    /// The volume is that of the reference configuration, dV = t dA with t the thickness that
    /// the first section reports. The rotations receive no moment.
    ///
    /// \param b  force per volume in global axes [F/L³]
    /// \param f  field of the degrees of freedom of the model [F]; the element adds into it
    /// \throws fall_n::Error of kind usage when the first section reports no thickness
    void add_body_force(const std::array<double, 3>& b, petsc::DofField f)
    {
        const auto snap = fall_n::mat::detail::point_section_snapshot(points_, 0, strain_type{});
        const double size = snap.shell ? snap.shell->thickness : 0.0;
        if (!(size > 0.0)) {
            throw Error{ErrorKind::usage,
                        "fall_n::elem::Shell::add_body_force: the section reports no "
                        "thickness"};
        }
        detail::add_body_force<dim>(*geometry_, size, b, dofs_.indices(), f);
    }

    /// Adds the mass matrix in the form of lumping() into the global mass matrix M; nothing when
    /// it is zero.
    ///
    /// \param M  assembled PETSc mass matrix, not owned
    void add_mass(Mat M)
    {
        const auto& indices = dofs_.indices();
        auto M_e = consistent_mass();
        if (M_e.isZero())
            return;
        if (is_lumped(lumping_)) {
            node_vector_type factors = node_vector_type::Zero();
            factors.template head<3>().setOnes();
            M_e = matrix_type{detail::lump_nodes(M_e, factors).asDiagonal()};
        }
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(M, indices, M_e));
    }

    /// Adds the lumped mass of the shell into m at its DOFs; nothing when ρ ≤ 0 or the section
    /// reports no thickness (elem::MassLumping).
    ///
    /// The displacements of node a take m_a = ρ t ∫ N_a dA by the rule of elem::detail::lump, and
    /// each of its three rotations takes m_a t²/12, the inertia of the thickness about an axis of
    /// the middle surface. The rotation about the normal has no inertia in the theory. It takes
    /// the same value, which makes the three entries the same in any axes, and its stiffness is
    /// the small drilling spring of the element. set_rotary_inertia raises t²/12 to h²/8 for a
    /// longer stable step, with h² the area of the shell over the number of cells that its nodes
    /// make, 1 for MITC4, 4 for MITC9 and 9 for MITC16.
    ///
    /// \param m  field of the degrees of freedom of the model [M], [M·L²]; the element adds
    ///           into it
    void add_lumped_mass(petsc::DofField m)
    {
        const matrix_type M_e = consistent_mass();
        if (M_e.isZero()) {
            return;
        }
        const auto snap = fall_n::mat::detail::point_section_snapshot(points_, 0, strain_type{});
        const double thickness = snap.shell->thickness;
        const double gyration = thickness * thickness / 12.0;
        // The mass of the shell in one direction is ρ t A, with A its area. A side of the cells
        // that its nodes make is then √A over the number of cells per side.
        node_vector_type factors = node_vector_type::Zero();
        factors.template head<3>().setOnes();
        Eigen::VectorXd m_e = detail::lump_nodes(M_e, factors);
        const double area = m_e.sum() / (3.0 * density_ * thickness);
        const double size = std::sqrt(area) / (std::sqrt(static_cast<double>(n_nodes)) - 1.0);
        const double inertia = std::max(gyration, detail::least_gyration(rotary_inertia_, size));
        for (std::size_t node = 0; node < n_nodes; ++node) {
            const auto c = static_cast<Eigen::Index>(node * ndof);
            m_e.template segment<3>(c + 3).setConstant(m_e[c] * inertia);
        }
        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(VecSetValues(m, static_cast<PetscInt>(indices.size()), indices.data(),
                                        m_e.data(), ADD_VALUES));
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
