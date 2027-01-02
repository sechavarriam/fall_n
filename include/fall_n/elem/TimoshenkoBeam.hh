// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::TimoshenkoBeam, the N-node isoparametric Timoshenko beam element in 3D with mixed
/// interpolation: full Lagrange basis for axial strain, curvatures and twist, and transverse
/// shear tied at the N − 1 integration stations and interpolated with the reduced basis, one
/// section per station kept in one set, small rotations, consistent or lumped mass
/// [Timoshenko1921],
/// [bathe2014_FiniteElementProcedures], [Hughes2000_FEMlinearStaticDynamic].

#include <array>
#include <concepts>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/elem/HostedSection.hh>
#include <fall_n/elem/detail/NodeFields.hh>
#include <fall_n/elem/detail/take_history.hh>
#include <fall_n/elem/detail/body_force.hh>
#include <fall_n/elem/detail/rotary_inertia.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/elem/RotaryInertia.hh>
#include <fall_n/FiniteElement.hh>

#include <fall_n/Material.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/detail/point_reads.hh>
#include <fall_n/math/LagrangeBasis1D.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::elem {

/// N-node isoparametric Timoshenko beam element in 3D with mixed interpolation of the
/// transverse shear; models FiniteElement.
///
/// The axis is the isoparametric map of an N-node Lagrange line cell, so ds/dξ = ‖J(ξ)‖ may
/// vary along the element. Every node has the DOFs (u, v, w, θ_x, θ_y, θ_z). In the element
/// frame, with (·)' = d(·)/ds, the generalized strains are [Timoshenko1921]
///     [0] ε = u_x',  [1] κ_y = θ_y',  [2] κ_z = θ_z',
///     [3] γ_y = u_y' − θ_z,  [4] γ_z = u_z' + θ_y,  [5] θ_x'.
/// ε, κ_y, κ_z and θ_x' use the full basis h_I of order p = N − 1, h_I' = (dh_I/dξ)/(ds/dξ).
/// γ_y and γ_z are evaluated at the N − 1 stations ξ_j of the cell's quadrature rule (the
/// tying points) and interpolated with the Lagrange basis h̄_j of order N − 2 built on them,
///     γ(ξ) = Σ_j h̄_j(ξ) γ(ξ_j),
/// the one-dimensional counterpart of the MITC shells, which removes shear locking as the
/// element becomes slender [bathe2014_FiniteElementProcedures],
/// [Hughes2000_FEMlinearStaticDynamic].
/// Since the element integrates at the same stations and h̄_j(ξ_k) = δ_jk, its stiffness equals
/// that of the displacement-based element integrated with N − 1 points. The rule may be
/// Gauss–Legendre, Gauss–Lobatto or Gauss–Radau, provided it has exactly N − 1 points.
///
/// Kinematics are small rotations: the frame R is computed once at the element center and the
/// local DOFs are u_loc = T u, with no geometric stiffness. Known limitation: for a curved cell
/// the strains are taken in the single frame of the center, so the split into axial and
/// transverse components is exact only where the axis is parallel to e₁.
///
/// The element keeps its N − 1 sections in one set, PointsType. The residual evaluates each
/// section once and the section keeps that trial, the Jacobian takes its tangent from the trial,
/// and a commit at the displacement of the last evaluation accepts the trials without
/// evaluating a law. The default set erases the law, so one element type hosts any section. A
/// reader asks for the sections at a displacement, sections(u_local), because the strain of a
/// section is the kinematics of the element and the set does not store it.
///
/// \tparam N           number of nodes, N ≥ 2
/// \tparam Space  section constitutive space with six generalized strains (default
///                     mat::Timoshenko3D)
/// \tparam PointsType  set that keeps the sections, a mat::MaterialPoints of Space (default
///                     mat::Block<Space>, which erases the law)
template <std::size_t N,
          typename Space = fall_n::mat::Timoshenko3D,
          fall_n::mat::MaterialPoints<Space> PointsType = fall_n::mat::Block<Space>>
    requires(N >= 2)
class TimoshenkoBeam {

    // ========================= Constants & Types =============================

public:
    /// Constitutive space of the sections, Space.
    using space_type = Space;
    /// Set that keeps the sections of the element.
    using points_type = PointsType;
    /// DOFs per node, 6: (u, v, w, θ_x, θ_y, θ_z).
    static constexpr std::size_t ndof = 6;

private:
    /// Spatial dimension, always 3.
    static constexpr std::size_t dim = 3;
    /// Generalized strain components per section, 6.
    static constexpr std::size_t num_components = Space::strain_type::num_components;
    /// Number of nodes N.
    static constexpr std::size_t n_nodes = N;
    /// DOFs of the element, 6N.
    static constexpr std::size_t num_dofs = ndof * N;
    /// Number of integration stations and shear tying points, N − 1.
    static constexpr std::size_t n_gp = N - 1;

    /// Generalized strain of the section, (ε, κ_y, κ_z, γ_y, γ_z, θ_x').
    using strain_type = typename Space::strain_type;
    /// Stress resultants of the section.
    using stress_type = typename Space::stress_type;
    /// Section tangent D = ∂s/∂ε.
    using tangent_type = fall_n::mat::SpaceTangent<Space>;
    /// What a reader sees of one section.
    using section_type = HostedSection<PointsType, dim>;

    /// Strain–displacement matrix B, 6 × 6N.
    using strain_matrix_type = Eigen::Matrix<double, num_components, num_dofs>;
    /// Element stiffness or mass matrix, 6N × 6N.
    using matrix_type = Eigen::Matrix<double, num_dofs, num_dofs>;
    /// Element transformation matrix T, 6N × 6N.
    using transform_type = Eigen::Matrix<double, num_dofs, num_dofs>;

    /// Reduced Lagrange basis of the transverse shear: N − 1 points, order N − 2.
    using ShearBasis = fall_n::math::LagrangeBasis1D<n_gp>;

    // ========================= Data ==========================================

    /// Cell of the element (an N-node line): nodes, DOFs and quadrature rule. Non-owning.
    fall_n::mesh::Cell<dim>* geometry_;
    /// The sections of the element, one per station in rule order, with their state.
    PointsType points_;
    /// Imposed responses of the FE² coupling, one per station; empty while none was imposed.
    std::vector<ImposedResponse<Space>> imposed_{};
    /// Displacements u_e of the last evaluation of every section, the key of their trials.
    Eigen::Vector<double, num_dofs> trial_u_ = Eigen::Vector<double, num_dofs>::Zero();
    /// Whether trial_u_ is the displacement of the trial that every section holds.
    bool has_trial_u_{false};

    /// Element frame R; its rows are the local axes e₁, e₂, e₃ in global components.
    Eigen::Matrix3d R_ = Eigen::Matrix3d::Identity();

    /// Reduced basis h̄_j of the transverse shear, built on the stations of the cell's rule.
    ShearBasis shear_basis_{};

    /// Unknowns of the element: on each node, its displacement and its rotation.
    detail::NodeFields<Displacement<3>, Rotation<3>> dofs_{};

    /// Mass density ρ [F·T²/L⁴]; zero means that the element has no mass.
    double density_{0.0};
    /// Mass representation that mass_matrix() and add_mass() use.
    Lumping lumping_{Lumping::consistent};
    /// Inertia of the rotations in add_lumped_mass.
    RotaryInertia rotary_inertia_{RotaryInertia::physical};

    // ========================= Local frame ===================================

    /// Computes the element frame R at the center ξ = 0 of the reference configuration.
    ///
    /// e₁ = J(0)/‖J(0)‖ is the tangent of the axis, e₂ = (r × e₁)/‖r × e₁‖ with the reference
    /// vector r = global Z, or global X when |e₁ · Z| > 0.99, and e₃ = e₁ × e₂, so e₃ lies in
    /// the plane of e₁ and r.
    void compute_frame() noexcept
    {
        const std::array<double, 1> center = {0.0};
        auto J = geometry_->jacobian(center); // 3×1

        Eigen::Vector3d e1 = J.col(0).normalized();

        // Reference vector: global Z unless the axis is nearly vertical.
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

    /// Transformation T = blkdiag(T_node, ..., T_node) with T_node = blkdiag(R, R) (N blocks of
    /// 6 × 6), so that u_loc = T u for translations and rotations.
    transform_type transformation_matrix() const
    {
        transform_type T = transform_type::Zero();

        Eigen::Matrix<double, ndof, ndof> T_node = Eigen::Matrix<double, ndof, ndof>::Zero();

        T_node.template topLeftCorner<3, 3>() = R_;
        T_node.template bottomRightCorner<3, 3>() = R_;

        for (std::size_t nd = 0; nd < N; ++nd) {
            const auto off = nd * ndof;
            T.block(off, off, ndof, ndof) = T_node;
        }
        return T;
    }

    // ========================= B matrix ======================================

    /// Local strain–displacement matrix B(ξ), 6 × 6N, with the mixed interpolation.
    ///
    /// Rows 0 (ε), 1 (κ_y), 2 (κ_z) and 5 (θ_x') use the full basis, h_I' = (dh_I/dξ)/(ds/dξ).
    /// Rows 3 (γ_y) and 4 (γ_z) interpolate the values at the tying points ξ_j:
    ///     γ_y(ξ) = Σ_j h̄_j(ξ) Σ_I [h_I'(ξ_j) u_y,I − h_I(ξ_j) θ_z,I]
    ///     γ_z(ξ) = Σ_j h̄_j(ξ) Σ_I [h_I'(ξ_j) u_z,I + h_I(ξ_j) θ_y,I]
    /// so the entries of node I in row 3 are Σ_j h̄_j(ξ) h_I'(ξ_j) (column of u_y) and
    /// −Σ_j h̄_j(ξ) h_I(ξ_j) (column of θ_z), and similarly in row 4.
    ///
    /// \param xi      natural coordinate ξ [-]
    /// \param ds_dxi  ds/dξ = ‖J(ξ)‖ at xi [L]
    strain_matrix_type B_local(double xi, double ds_dxi) const
    {
        strain_matrix_type B = strain_matrix_type::Zero();

        const std::array<double, 1> xi_arr = {xi};
        const double inv_J = 1.0 / ds_dxi; // 1 / (ds/dξ)

        // ── Full-basis rows (axial, bending, torsion) ────────────────────

        for (std::size_t I = 0; I < N; ++I) {
            const auto c = I * ndof;
            const double dh_ds = geometry_->shape_derivative(I, 0, xi_arr) * inv_J;
            const double h_I = geometry_->shape(I, xi_arr);

            // [0] ε   = du_x/ds
            B(0, c + 0) = dh_ds;
            // [1] κ_y = dθ_y/ds
            B(1, c + 4) = dh_ds;
            // [2] κ_z = dθ_z/ds
            B(2, c + 5) = dh_ds;
            // [5] θ_x' = dθ_x/ds
            B(5, c + 3) = dh_ds;

            // h_I at ξ is not needed: the rotation terms of the shear rows use h_I at the
            // tying points, in the loop below.
            (void)h_I;
        }

        // ── Reduced-basis rows (transverse shear) ────────────────────────
        //
        // γ_y(ξ) = Σ_j h̄_j(ξ) · [Σ_I (dh_I/ds(ξ_j)·u_y_I − h_I(ξ_j)·θ_z_I)]
        // γ_z(ξ) = Σ_j h̄_j(ξ) · [Σ_I (dh_I/ds(ξ_j)·u_z_I + h_I(ξ_j)·θ_y_I)]

        for (std::size_t j = 0; j < n_gp; ++j) {
            const double h_bar_j = shear_basis_[j](xi); // reduced basis at ξ

            auto xi_j_view = geometry_->xi(j);
            const double xi_j = xi_j_view[0];
            const double ds_dxi_j = geometry_->measure_density(xi_j_view);
            const double inv_J_j = 1.0 / ds_dxi_j;

            const std::array<double, 1> xi_j_arr = {xi_j};

            for (std::size_t I = 0; I < N; ++I) {
                const auto c = I * ndof;
                const double dhds_I_j = geometry_->shape_derivative(I, 0, xi_j_arr) * inv_J_j;
                const double h_I_j = geometry_->shape(I, xi_j_arr);

                // [3] γ_y = du_y/ds − θ_z
                B(3, c + 1) += h_bar_j * dhds_I_j; // u_y contribution
                B(3, c + 5) += h_bar_j * (-h_I_j); // −θ_z contribution

                // [4] γ_z = du_z/ds + θ_y
                B(4, c + 2) += h_bar_j * dhds_I_j; // u_z contribution
                B(4, c + 4) += h_bar_j * h_I_j;    // +θ_y contribution
            }
        }

        return B;
    }

    /// Throws unless the cell is a line with N nodes. The element evaluates the shape functions
    /// 0 to N − 1 at one natural coordinate, and the cell checks neither.
    ///
    /// \throws fall_n::Error of kind usage when the cell is another one
    void check_cell() const
    {
        if (geometry_->tdim() != 1 || geometry_->num_nodes() != N) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::elem::TimoshenkoBeam: requires a line cell with {} "
                                    "nodes; the cell has topological dimension {} and {} nodes",
                                    N, geometry_->tdim(), geometry_->num_nodes())};
        }
    }

    /// Throws unless gp is a station of the element.
    ///
    /// \param where  member that received gp, named in the message
    /// \param gp     index of the station
    /// \throws fall_n::Error of kind usage when gp ≥ N − 1
    void check_point(std::string_view where, std::size_t gp) const
    {
        if (gp >= n_gp) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::elem::TimoshenkoBeam::{}: station {} does not exist; "
                                    "the element has {}",
                                    where, gp, n_gp)};
        }
    }

    /// The imposed response of station gp, an empty one while none was imposed.
    [[nodiscard]] const ImposedResponse<Space>& imposed_at(std::size_t gp) const noexcept
    {
        static const ImposedResponse<Space> none{};
        return imposed_.empty() ? none : imposed_[gp];
    }

    /// The imposed response of station gp, to write it. A change of an imposed response
    /// discards the record of the last evaluation.
    [[nodiscard]] ImposedResponse<Space>& imposed_slot(std::size_t gp)
    {
        if (imposed_.empty()) {
            imposed_.resize(n_gp);
        }
        has_trial_u_ = false;
        return imposed_[gp];
    }

    /// Records u_e as the displacement of the trial of every section.
    void keep_trial(const Eigen::VectorXd& u_e)
    {
        if (fall_n::mat::detail::points_have_memory(points_)) {
            trial_u_ = u_e;
            has_trial_u_ = true;
        }
    }

    /// Whether u_e has the bits of the displacement of the trials.
    [[nodiscard]] bool is_trial(const Eigen::VectorXd& u_e) const noexcept
    {
        return has_trial_u_ && u_e.size() == trial_u_.size() &&
               std::memcmp(u_e.data(), trial_u_.data(), num_dofs * sizeof(double)) == 0;
    }

    /// \throws fall_n::DomainError when the law of a section has no solution
    static void require_solution(fall_n::mat::LawStatus status)
    {
        if (status == fall_n::mat::LawStatus::no_solution) {
            throw DomainError{"fall_n::elem::TimoshenkoBeam: the law of a section has no "
                              "solution at the strain of this iteration"};
        }
    }

    /// Properties of the first section, which the mass reads.
    [[nodiscard]] fall_n::mat::SectionSnapshot first_section_properties() const
    {
        return fall_n::mat::detail::point_section_snapshot(points_, 0, strain_type{});
    }

public:
    /// Global element DOFs u_e [L, rad] read from a local PETSc vector, in node order.
    ///
    /// \param u_local  local (ghosted) PETSc vector of the model DOFs, not owned
    Eigen::VectorXd gather(petsc::DofField u_local) const { return dofs_.gather(u_local); }

    // ── Topology queries (FiniteElement interface) ───────────────────────

    /// Number of nodes of the cell, N.
    constexpr auto num_nodes() const noexcept { return geometry_->num_nodes(); }
    /// Number of stations (sections), N − 1; the constructor checks that the cell's rule has
    /// as many points.
    constexpr auto num_points() const noexcept -> std::size_t { return n_gp; }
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

    // ── Section and frame access ────────────────────────────────────────

    /// The sections of the element, one per station in rule order: their state and their
    /// verbs.
    [[nodiscard]] const PointsType& points() const noexcept { return points_; }
    /// The sections of the element, to change their state. It discards the record of the last
    /// evaluation, so the next commit evaluates them.
    [[nodiscard]] PointsType& points() noexcept
    {
        has_trial_u_ = false;
        return points_;
    }

    /// What a reader sees of the section at station gp at the generalized strain e.
    ///
    /// \throws fall_n::Error of kind usage when gp ≥ N − 1
    [[nodiscard]] section_type section_at(std::size_t gp, const strain_type& e) const
    {
        check_point("section_at", gp);
        return section_type{points_, gp, geometry_->integration_points()[gp], e, imposed_at(gp)};
    }

    /// What a reader sees of the section at station gp for the global element DOFs u_e.
    ///
    /// \throws fall_n::Error of kind usage when gp ≥ N − 1
    [[nodiscard]] section_type section(std::size_t gp, const Eigen::VectorXd& u_e) const
    {
        const Eigen::Vector<double, num_dofs> u_loc = transformation_matrix() * u_e;
        return section_at(gp, point_strain(gp, u_loc));
    }

    /// The sections of the element at the global element DOFs u_e, in rule order.
    [[nodiscard]] HostedSections<TimoshenkoBeam> sections(Eigen::VectorXd u_e) const
    {
        return HostedSections<TimoshenkoBeam>{*this, std::move(u_e)};
    }

    /// The sections of the element at the configuration in u_local, in rule order.
    ///
    /// \param u_local  local (ghosted) PETSc vector of the model DOFs, not owned
    /// \throws fall_n::Error of kind usage when u_local is null
    [[nodiscard]] HostedSections<TimoshenkoBeam> sections(petsc::DofField u_local) const
    {
        if (u_local == nullptr) {
            throw Error{ErrorKind::usage,
                        "fall_n::elem::TimoshenkoBeam::sections: the sections are read at a "
                        "displacement; pass the local displacement vector of the model"};
        }
        return sections(gather(u_local));
    }
    /// Cell of the element.
    const auto& geometry() const noexcept { return *geometry_; }

    /// Element frame R; row i is the local axis e_i in global components [-].
    const auto& rotation() const noexcept { return R_; }
    /// Rotation of the reference configuration, which is rotation() at every state [-].
    const auto& reference_rotation() const noexcept { return R_; }
    /// Reduced basis h̄_j of the transverse shear on the stations.
    const auto& shear_basis() const noexcept { return shear_basis_; }

    // ── FE² coupling: homogenized section response ──────────────────

    /// Sets the homogenized tangent D_hom of the section at station gp, see
    /// ImposedResponse::tangent, and removes the share of the law.
    ///
    /// \throws fall_n::Error of kind usage when gp ≥ N − 1
    void override_tangent(std::size_t gp,
                          const Eigen::Matrix<double, num_components, num_components>& D_hom)
    {
        check_point("override_tangent", gp);
        auto& imposed = imposed_slot(gp);
        imposed.tangent = D_hom;
        imposed.law_share.reset();
    }

    /// Sets the homogenized resultants f_hom of the section at station gp and the generalized
    /// strain strain_ref at which they were computed, see ImposedResponse::forces.
    ///
    /// \throws fall_n::Error of kind usage when gp ≥ N − 1
    void override_forces(std::size_t gp,
                         const Eigen::Vector<double, num_components>& f_hom,
                         const Eigen::Vector<double, num_components>& strain_ref)
    {
        check_point("override_forces", gp);
        auto& imposed = imposed_slot(gp);
        imposed.forces = f_hom;
        imposed.strain_ref = strain_ref;
    }

    /// Gives the law of the section at station gp the share G in its imposed response, see
    /// ImposedResponse::law_share. It takes effect with the homogenized tangent and resultants;
    /// override_tangent removes it, so it is set after them.
    ///
    /// \throws fall_n::Error of kind usage when gp ≥ N − 1
    void override_law_share(std::size_t gp,
                            const Eigen::Matrix<double, num_components, num_components>& G)
    {
        check_point("override_law_share", gp);
        imposed_slot(gp).law_share = G;
    }

    /// Removes the homogenized overrides of the section at station gp.
    ///
    /// \throws fall_n::Error of kind usage when gp ≥ N − 1
    void clear_overrides(std::size_t gp)
    {
        check_point("clear_overrides", gp);
        if (!imposed_.empty()) {
            imposed_slot(gp).clear();
        }
    }

    /// True when the section at station gp has a homogenized tangent override.
    ///
    /// \throws fall_n::Error of kind usage when gp ≥ N − 1
    [[nodiscard]] bool has_override(std::size_t gp) const
    {
        check_point("has_override", gp);
        return imposed_at(gp).tangent.has_value();
    }

    /// Natural coordinate ξ_g ∈ [−1, 1] of station gp [-].
    [[nodiscard]] double xi(std::size_t gp) const { return geometry_->xi(gp)[0]; }

    /// Local DOFs u_loc = T u_e of the configuration in u_local [L, rad].
    auto local_dofs(petsc::DofField u_local) const
    {
        Eigen::VectorXd u_e = gather(u_local);
        auto T = transformation_matrix();
        return (T * u_e).eval();
    }

    /// Generalized strain B(ξ) u_loc at the natural coordinate ξ for the local DOFs u_loc.
    strain_type strain_at(double xi, const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        const std::array<double, 1> xi_arr = {xi};
        const double ds_dxi = geometry_->measure_density(xi_arr);
        strain_type strain;
        strain.set_components(B_local(xi, ds_dxi) * u_loc);
        return strain;
    }

    /// Generalized strain at station gp for the local DOFs u_loc.
    strain_type point_strain(std::size_t gp, const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        const auto xi = geometry_->xi(gp);
        return strain_at(xi[0], u_loc);
    }

    /// Section resultants at station gp for the local DOFs u_loc, with the committed internal
    /// variables and the active overrides; nothing changes.
    auto point_resultants(std::size_t gp, const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        const strain_type strain = point_strain(gp, u_loc);
        return section_at(gp, strain).stress(strain);
    }

    /// Local translation of the axis at ξ, Σ_I h_I(ξ) u_I of the local nodal translations [L].
    Eigen::Vector3d local_translation(double xi, const Eigen::Vector<double, num_dofs>& u_loc) const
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

    /// Local rotation at ξ, Σ_I h_I(ξ) θ_I of the local nodal rotations [rad].
    Eigen::Vector3d local_rotation(double xi, const Eigen::Vector<double, num_dofs>& u_loc) const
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

    // ── Linear stiffness ────────────────────────────────────────────────

    /// Linear element stiffness K = Tᵀ K_loc T in global components, with
    ///     K_loc = Σ_g w_g ‖J(ξ_g)‖ B(ξ_g)ᵀ D₀ B(ξ_g)
    /// and the tangent D₀ of the virgin sections.
    matrix_type K()
    {
        matrix_type K_loc = matrix_type::Zero();

        for (std::size_t gp = 0; gp < n_gp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double w = geometry_->weight(gp);
            const double ds_dx = geometry_->measure_density(xi_view);

            auto B_gp = B_local(xi_view[0], ds_dx);
            const tangent_type C = fall_n::mat::detail::point_initial_tangent(points_, gp);

            K_loc += w * ds_dx * (B_gp.transpose() * C * B_gp);
        }

        auto T = transformation_matrix();
        return T.transpose() * K_loc * T;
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

    /// Global internal force f = Tᵀ Σ_g w_g ‖J(ξ_g)‖ B_gᵀ s(B_g T u_e) for the global element
    /// DOFs u_e [F, F·L], with the committed internal variables of the sections. Each section
    /// is evaluated once and keeps the trial of this evaluation.
    ///
    /// \throws fall_n::DomainError when the law of a section has no solution
    Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e)
    {
        has_trial_u_ = false;
        auto T = transformation_matrix();
        Eigen::Vector<double, num_dofs> u_loc = T * u_e;

        Eigen::Vector<double, num_dofs> f_loc = Eigen::Vector<double, num_dofs>::Zero();

        for (std::size_t gp = 0; gp < n_gp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double w = geometry_->weight(gp);
            const double ds_dx = geometry_->measure_density(xi_view);

            auto B_gp = B_local(xi_view[0], ds_dx);

            strain_type strain;
            strain.set_components(B_gp * u_loc);

            stress_type sigma;
            if (const auto& imposed = imposed_at(gp); imposed.uses_law()) {
                require_solution(points_.respond(gp, strain, sigma));
                sigma = imposed.stress(strain, sigma);
            } else if (imposed.forces) {
                sigma = imposed.stress(strain);
            } else {
                require_solution(points_.respond(gp, strain, sigma));
            }
            f_loc += w * ds_dx * (B_gp.transpose() * sigma.components());
        }

        keep_trial(u_e);
        return (T.transpose() * f_loc).eval();
    }

    /// Global tangent K_T = Tᵀ (Σ_g w_g ‖J(ξ_g)‖ B_gᵀ D_g B_g) T for the global element DOFs
    /// u_e, with the section tangents D_g at the strains of u_e; no geometric stiffness. A
    /// section that holds the trial of u_e gives its tangent from it.
    ///
    /// \pre u_e.size() == 6N (checked by assert in debug builds)
    /// \throws fall_n::DomainError when the law of a section has no solution
    Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e)
    {
        assert(u_e.size() == num_dofs && "elem::TimoshenkoBeam::K_T: u_e size mismatch");
        has_trial_u_ = false;
        auto T = transformation_matrix();
        Eigen::Vector<double, num_dofs> u_loc = T * u_e;

        matrix_type K_loc = matrix_type::Zero();

        for (std::size_t gp = 0; gp < n_gp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double w = geometry_->weight(gp);
            const double ds_dx = geometry_->measure_density(xi_view);

            auto B_gp = B_local(xi_view[0], ds_dx);

            strain_type strain;
            strain.set_components(B_gp * u_loc);

            tangent_type C_t;
            if (const auto& imposed = imposed_at(gp); imposed.uses_law()) {
                require_solution(points_.linearize(gp, strain, C_t));
                C_t = imposed.total_tangent(C_t);
            } else if (imposed.tangent) {
                C_t = *imposed.tangent;
            } else {
                require_solution(points_.linearize(gp, strain, C_t));
            }
            K_loc += w * ds_dx * (B_gp.transpose() * C_t * B_gp);
        }

        keep_trial(u_e);
        return (T.transpose() * K_loc * T).eval();
    }

    /// Global DOF indices of the element in node order, for callers that assemble the results
    /// of internal_force and K_T themselves.
    ///
    /// \throws fall_n::Error of kind usage before index_dofs(), which Model::setup() calls
    [[nodiscard]] const std::vector<PetscInt>& dofs() const { return dofs_.indices(); }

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
        Eigen::MatrixXd K_glob = K_T(u_e);

        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(J_mat, indices, K_glob));
    }

    /// Commits the converged configuration in u_local: every section commits at its
    /// generalized strain. When u_local is the displacement of the last evaluation of every
    /// section, their trials are accepted and no law is evaluated. Sections without internal
    /// variables have nothing to commit. An imposed response does not take part: the law
    /// commits its own response.
    void commit(petsc::DofField u_local)
    {
        if (!fall_n::mat::detail::points_have_memory(points_)) {
            return;
        }
        Eigen::VectorXd u_e = gather(u_local);
        const bool at_trial = is_trial(u_e);
        has_trial_u_ = false;
        if (at_trial && fall_n::mat::detail::promote_points(points_)) {
            return;
        }
        auto T = transformation_matrix();
        Eigen::VectorXd u_loc = T * u_e;

        for (std::size_t gp = 0; gp < n_gp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double ds_dx = geometry_->measure_density(xi_view);

            auto B_gp = B_local(xi_view[0], ds_dx);

            strain_type strain;
            strain.set_components(B_gp * u_loc);

            (void)points_.commit(gp, strain);
        }
    }

    /// Discards the trial of every section. It does not undo a commit.
    void revert()
    {
        points_.revert();
        has_trial_u_ = false;
    }

    /// Lists the accepted state of the element, for a checkpoint (elem::StateListing): the
    /// history of its sections and the responses that the FE² coupling imposed on them.
    ///
    /// \param visit  callable that takes the fields
    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(points_, imposed_);
    }

    /// Takes the committed history of another element of this type (elem::HistoryTaking), and
    /// discards the trial. The points keep the law of this element when they take internal
    /// variables, and a set of sections is copied with its laws.
    ///
    /// \param other  element that gives its history, on a cell of any domain
    /// \return false when the points differ in number or in kind; nothing has then changed
    /// \throws fall_n::Error of kind usage when the laws keep variables of different types
    [[nodiscard]] bool take_history(const TimoshenkoBeam& other)
    {
        if (!detail::take_history(points_, other.points_)) {
            return false;
        }
        has_trial_u_ = false;
        return true;
    }

    // ── Mass (dynamic analysis) ─────────────────────────────────────────

    /// Sets the mass density ρ [F·T²/L⁴].
    void set_density(double rho) noexcept { density_ = rho; }
    /// Mass density ρ [F·T²/L⁴].
    [[nodiscard]] double density() const noexcept { return density_; }

    /// Selects the mass representation of mass_matrix() and add_mass().
    void set_lumping(Lumping policy) noexcept { lumping_ = policy; }

    /// Mass representation of mass_matrix() and add_mass(); consistent by default.
    [[nodiscard]] Lumping lumping() const noexcept { return lumping_; }

    /// Selects the inertia of the rotations in add_lumped_mass, physical by default.
    void set_rotary_inertia(RotaryInertia policy) noexcept { rotary_inertia_ = policy; }
    /// Inertia of the rotations in add_lumped_mass.
    [[nodiscard]] RotaryInertia rotary_inertia() const noexcept { return rotary_inertia_; }

    /// Consistent translational mass matrix of the element in global components.
    ///
    ///     M = Tᵀ (Σ_g ρ A w_g ‖J(ξ_g)‖ N_gᵀ N_g) T
    /// where N_g interpolates the nodal translations with h_I(ξ_g) and A is the area that the
    /// first section reports. The rotational DOFs carry no inertia. The result is zero when
    /// ρ ≤ 0 or the section reports no area. The sum runs over the N − 1
    /// stations, which does not integrate NᵀN exactly: in each direction the N × N block is a
    /// sum of N − 1 rank-one terms, so the matrix is singular for every N.
    [[nodiscard]] matrix_type consistent_mass() const
    {
        matrix_type M_loc = matrix_type::Zero();
        if (!(density_ > 0.0)) {
            return M_loc;
        }

        const auto snap = first_section_properties();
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

    /// Row-sum lumped mass: the diagonal matrix with M_ii = Σ_j M_ij of consistent_mass().
    ///
    /// Each translational entry is ρ A Σ_g w_g ‖J(ξ_g)‖ h_I(ξ_g), and the rotational entries
    /// are zero.
    [[nodiscard]] matrix_type row_sum_mass() const
    {
        const matrix_type M_c = consistent_mass();
        matrix_type M_lumped = matrix_type::Zero();
        for (std::size_t i = 0; i < num_dofs; ++i) {
            M_lumped(i, i) = M_c.row(static_cast<Eigen::Index>(i)).sum();
        }
        return M_lumped;
    }

    /// Positive nodal lumped mass: the total mass ρ A L split among the nodes with trapezoidal
    /// weights, on the three translational DOFs of each node.
    ///
    /// L = Σ_g w_g ‖J(ξ_g)‖ is the length of the axis by the rule of the cell. The weights are
    /// 1/2 and 1/2 for N = 2; for N > 2 they are h/4 for nodes 0 and N − 1 and h/2 for the
    /// others, h = 2/(N − 1), the trapezoidal rule on equally spaced nodes with nodes 0 and
    /// N − 1 at the ends. Every nodal mass is positive. The rotational DOFs carry no inertia,
    /// and the result is zero when ρ ≤ 0 or the section reports no area.
    [[nodiscard]] matrix_type nodal_mass() const
    {
        matrix_type M_lumped = matrix_type::Zero();
        if (!(density_ > 0.0)) {
            return M_lumped;
        }

        const auto snap = first_section_properties();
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

    /// Mass matrix of the selected representation: consistent_mass(), row_sum_mass() or
    /// nodal_mass() for Lumping::consistent, row_sum or nodal.
    [[nodiscard]] matrix_type mass_matrix() const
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

    /// Adds mass_matrix() into the global mass matrix M; nothing when it is zero.
    ///
    /// \param M  assembled PETSc mass matrix, not owned
    void add_mass(Mat M)
    {
        const auto& indices = dofs_.indices();
        const auto M_e = mass_matrix();
        if (M_e.isZero()) {
            return;
        }
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(M, indices, M_e));
    }

    /// Adds into f the consistent nodal forces of a uniform force per volume, f_a = b ∫ N_a dV
    /// (elem::BodyLoadable).
    ///
    /// The volume is that of the reference configuration, dV = A dS with A the area that the
    /// first section reports. The interpolation of the translations is that of the element, so
    /// the rotations receive no moment.
    ///
    /// \param b  force per volume in global axes [F/L³]
    /// \param f  field of the degrees of freedom of the model [F]; the element adds into it
    /// \throws fall_n::Error of kind usage when the first section reports no area
    void add_body_force(const std::array<double, 3>& b, petsc::DofField f)
    {
        const auto snap = first_section_properties();
        const double size = snap.beam ? snap.beam->area : 0.0;
        if (!(size > 0.0)) {
            throw Error{ErrorKind::usage,
                        "fall_n::elem::TimoshenkoBeam::add_body_force: the section reports no "
                        "area"};
        }
        detail::add_body_force<dim>(*geometry_, size, b, dofs_.indices(), f);
    }

    /// Adds the lumped mass of the beam into m at its DOFs; nothing when ρ ≤ 0 or the section
    /// reports no area (elem::MassLumping).
    ///
    /// The translations of each node take the nodal mass ρ A L_i of nodal_mass(), with L_i the
    /// length of the node. The rotations take the rotary inertia of the section over that
    /// length: ρ (I_y + I_z) L_i about the axis of the beam, and ρ I_y L_i and ρ I_z L_i about
    /// its local y and z axes. That inertia is a tensor in the frame of the element, and the
    /// rotations of the model are in global axes, so the diagonal of the tensor in global axes
    /// is taken: entry k is Σ_j R_jk² D_j with R the rotation of the element. It is exact for a
    /// beam along a global axis and keeps the trace of the tensor for any other. A section
    /// of fibers takes the moments of its fibers. A section without moments of area and without
    /// fibers leaves the rotations without mass, and an explicit analysis rejects that model in
    /// its setup. set_rotary_inertia raises the bending entries for a longer stable step, with h
    /// the distance between nodes.
    ///
    /// \param m  field of the degrees of freedom of the model [M], [M·L²]; the element adds
    ///           into it
    void add_lumped_mass(petsc::DofField m)
    {
        const matrix_type M_nodal = nodal_mass();
        if (M_nodal.isZero()) {
            return;
        }
        const auto snap = first_section_properties();
        const double area = snap.beam->area;
        // The mass of the beam in one direction is ρ A L, and h is its length over N − 1.
        const double length = M_nodal.trace() / (3.0 * density_ * area);
        const double least =
            detail::least_gyration(rotary_inertia_, length / static_cast<double>(N - 1));
        const Eigen::Vector3d rotary = detail::rotary_inertia(snap, R_, least);

        Eigen::Matrix<double, static_cast<int>(num_dofs), 1> m_e;
        for (std::size_t node = 0; node < N; ++node) {
            const auto c = static_cast<Eigen::Index>(node * ndof);
            const double nodal = M_nodal(c, c);
            for (Eigen::Index d = 0; d < 3; ++d) {
                m_e[c + d] = nodal;
                m_e[c + 3 + d] = nodal / area * rotary[d];
            }
        }
        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(VecSetValues(m, static_cast<PetscInt>(indices.size()), indices.data(),
                                        m_e.data(), ADD_VALUES));
    }

    // ── Construction ────────────────────────────────────────────────────

    /// A beam needs a cell and a section law.
    TimoshenkoBeam() = delete;

    /// Builds the element on an N-node line cell with one section of section_material per
    /// station, the reduced shear basis on the stations and the element frame.
    ///
    /// Places the integration points of the cell (ids from 0) when the cell has not placed
    /// them yet.
    ///
    /// \tparam MaterialType     a mat::TypedMaterial that makes sections of PointsType: a
    ///                          Material<Space> for the default set
    /// \param geometry          cell of the element, not owned; it must outlive the element
    /// \param section_material  material of the sections, which the element asks for its
    ///                          N − 1 sections
    /// \throws fall_n::Error of kind usage when the cell is not a line with N nodes, or its rule
    ///         does not have N − 1 points
    template <fall_n::mat::TypedMaterial MaterialType>
        requires std::same_as<fall_n::mat::PointsOf<MaterialType>, PointsType>
    TimoshenkoBeam(fall_n::mesh::Cell<dim>* geometry, const MaterialType& section_material)
        : geometry_{geometry},
          points_{section_material.points(n_gp, fall_n::mat::AnyRef::from(*geometry))}
    {
        check_cell();
        if (geometry_->num_points() != n_gp) {
            throw Error{ErrorKind::usage,
                        "fall_n::elem::TimoshenkoBeam: geometry quadrature must use exactly N-1 "
                        "integration points."};
        }

        // Reduced basis on the station coordinates of the rule.
        std::array<double, n_gp> gp_coords;
        for (std::size_t j = 0; j < n_gp; ++j)
            gp_coords[j] = geometry_->xi(j)[0];

        shear_basis_ = ShearBasis{gp_coords};

        // One integration point per station.
        if (geometry_->integration_points().size() != n_gp) {
            geometry_->setup_integration_points(0);
        }

        compute_frame();
    }

    /// Destroys the sections; the cell is not touched.
    ~TimoshenkoBeam() = default;
};

// The 2-, 3- and 4-node elements with the default section model FiniteElement.

static_assert(FiniteElement<TimoshenkoBeam<2>>, "TimoshenkoBeam<2> must satisfy FiniteElement");

static_assert(FiniteElement<TimoshenkoBeam<3>>, "TimoshenkoBeam<3> must satisfy FiniteElement");

static_assert(FiniteElement<TimoshenkoBeam<4>>, "TimoshenkoBeam<4> must satisfy FiniteElement");

} // namespace fall_n::elem
