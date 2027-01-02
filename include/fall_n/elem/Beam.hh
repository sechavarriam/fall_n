// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::Beam, the 2-node Timoshenko beam element in 2D and 3D: a linear element on the
/// reference length in a local frame, one section per integration point kept in one set, and a
/// kinematic policy (kin::beam::SmallRotation or kin::beam::Corotational) that relates local
/// and global quantities [Timoshenko1921], [bathe2014_FiniteElementProcedures],
/// [Crisfield1991_NLFEA_Vol1, Sec. 7.3].

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/elem/HostedSection.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/elem/RotaryInertia.hh>
#include <fall_n/elem/detail/NodeFields.hh>
#include <fall_n/elem/detail/take_history.hh>
#include <fall_n/elem/detail/body_force.hh>
#include <fall_n/elem/detail/rotary_inertia.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/geom/SectionShape.hh>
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

/// Two-node Timoshenko beam element of a Dim-dimensional frame model; models FiniteElement.
///
/// The element evaluates a linear element of reference length L₀ in a local frame with axes
/// e₁ (along the chord), e₂, e₃, and lets KinematicPolicy relate it to the global DOFs.
/// SmallRotation rotates the global DOFs into the fixed reference frame, u_loc = T u with
/// T = blkdiag(R₀, R₀, ...). Corotational removes the rigid motion of the chord and adds the
/// geometric stiffness K_σ to the tangent [Crisfield1991_NLFEA_Vol1, Sec. 7.3]. With
/// (·)' = d(·)/ds along the axis, the local generalized strains are [Timoshenko1921]
///     2D, DOFs (u, v, θ) per node:                ε = u',  κ = θ',  γ = v' − θ
///     3D, DOFs (u, v, w, θ_x, θ_y, θ_z) per node: ε = u',  κ_y = θ_y',  κ_z = θ_z',
///                                                 γ_y = v' − θ_z,  γ_z = w' + θ_y,  θ_x'
/// and, with B the strain–displacement matrix of B_local and s the section resultants,
///     f_loc = Σ_g w_g det J_g B_gᵀ s(B_g u_loc),   K_T,loc = Σ_g w_g det J_g B_gᵀ D_g B_g,
/// over the integration points of the cell. The element uses the quadrature rule of its cell;
/// a one-point rule integrates the shear energy of the linear interpolation reduced and avoids
/// shear locking [bathe2014_FiniteElementProcedures].
///
/// \tparam Space       section constitutive space mat::Timoshenko2D or mat::Timoshenko3D
///                          (a mat::BeamSpace)
/// \tparam Dim              spatial dimension, 2 or 3 (default Space::dim)
/// \tparam KinematicPolicy  beam formulation that models kin::beam::Formulation in Dim
///                          dimensions (default kin::beam::SmallRotation)
/// \tparam PointsType       set that keeps the sections, a mat::MaterialPoints of Space
///                          (default mat::Block<Space>, which erases the law)
///
/// The element keeps its sections in one set, PointsType. The residual evaluates each section
/// once and the section keeps that trial, the Jacobian takes its tangent from the trial, and a
/// commit at the displacement of the last evaluation accepts the trials without evaluating a
/// law. A reader asks for the sections at a displacement, sections(u_local), because the strain
/// of a section is the kinematics of the element and the set does not store it.
template <typename Space,
          std::size_t Dim = Space::dim,
          typename KinematicPolicy = fall_n::kin::beam::SmallRotation,
          fall_n::mat::MaterialPoints<Space> PointsType = fall_n::mat::Block<Space>>
    requires fall_n::kin::beam::Formulation<KinematicPolicy, Dim>
class Beam {

    // ========================= Types =========================================

public:
    /// Constitutive space of the sections, Space.
    using space_type = Space;
    /// Set that keeps the sections of the element.
    using points_type = PointsType;
    /// DOFs per node: 3 in 2D (u, v, θ) and 6 in 3D (u, v, w, θ_x, θ_y, θ_z).
    static constexpr std::size_t ndof = (Dim == 2) ? 3 : 6;
    /// Kinematic formulation of the element, KinematicPolicy.
    using kinematics_type = KinematicPolicy;

private:
    /// Spatial dimension Dim.
    static constexpr auto dim = Dim;
    /// Generalized strain components per section: 3 in 2D, 6 in 3D.
    static constexpr auto num_components = Space::strain_type::num_components;
    /// Topological dimension of the element, 1 (a line).
    static constexpr auto topological_dim = 1;

    /// Generalized strain of the section: (ε, κ, γ) in 2D, (ε, κ_y, κ_z, γ_y, γ_z, θ_x') in 3D.
    using strain_type = typename Space::strain_type;
    /// Stress resultants of the section.
    using stress_type = typename Space::stress_type;
    /// Section tangent D = ∂s/∂ε.
    using tangent_type = fall_n::mat::SpaceTangent<Space>;
    /// What a reader sees of one section.
    using section_type = HostedSection<PointsType, Dim>;

    /// DOFs of the element, ndof per node times 2 nodes.
    static constexpr std::size_t num_dofs = ndof * 2;

    /// Strain–displacement matrix B, num_components × num_dofs.
    using strain_matrix_type = Eigen::Matrix<double, num_components, num_dofs>;
    /// Element stiffness or mass matrix, num_dofs × num_dofs.
    using matrix_type = Eigen::Matrix<double, num_dofs, num_dofs>;
    /// Element transformation matrix, num_dofs × num_dofs; no member uses it.
    using transform_type = Eigen::Matrix<double, num_dofs, num_dofs>;

    // ========================= Data ==========================================

    /// Cell of the element (a 2-node line): nodes, DOFs and quadrature rule. Non-owning.
    fall_n::mesh::Cell<Dim>* geometry_;
    /// The sections of the element, one per integration point in rule order, with their state.
    PointsType points_;
    /// Imposed responses of the FE² coupling, one per integration point; empty while none was
    /// imposed.
    std::vector<ImposedResponse<Space>> imposed_{};
    /// Whether trial_u_ is the displacement of the trial that every section holds.
    bool has_trial_u_{false};

    /// Mass density ρ [F·T²/L⁴]; zero means that the element has no mass.
    double density_{0.0};
    /// Form of the matrix of add_mass.
    Lumping lumping_{Lumping::consistent};
    /// Inertia of the rotations in add_lumped_mass.
    RotaryInertia rotary_inertia_{RotaryInertia::physical};

    /// Reference frame: rows of R₀ are the local axes in global components; length is L₀.
    fall_n::kin::beam::Axes<Dim> frame0_{};
    /// Frame of the last evaluated configuration; the same as frame0_ under SmallRotation.
    fall_n::kin::beam::Axes<Dim> frame_n_{};
    /// Frame of the accepted configuration, which revert puts back in frame_n_.
    fall_n::kin::beam::Axes<Dim> accepted_frame_{};

    /// Result of KinematicPolicy::evaluate: current frame, local DOFs and the data of the
    /// global force and tangent.
    using evaluation_type = typename KinematicPolicy::template Kinematics<Dim>;
    /// Vector of the num_dofs local or global element DOFs.
    using vector_type = Eigen::Vector<double, num_dofs>;
    /// One value per DOF of a node.
    using node_vector_type = Eigen::Vector<double, ndof>;

    /// Displacements u_e of the last evaluation of every section, the key of their trials. The
    /// kinematic state enters the strains too and changes only in commit, which discards the key.
    vector_type trial_u_ = vector_type::Zero();

    /// History of the kinematic policy (committed nodal rotations of the 3D
    /// corotational beam); copied with the element by model checkpoints.
    typename KinematicPolicy::template State<Dim> kinematic_state_{};

    /// Unknowns of the element: on each node, its displacement and its rotation.
    detail::NodeFields<Displacement<Dim>, Rotation<Dim>> dofs_{};

    // ── Element-level computations ──────────────────────────────────────

    /// Reference positions x₀ and x₁ of the two nodes [L].
    auto node_coords() const
    {
        const auto& x0_ref = geometry_->node_point(0).coord();
        const auto& x1_ref = geometry_->node_point(1).coord();

        Eigen::Vector<double, Dim> x0, x1;
        for (std::size_t i = 0; i < Dim; ++i) {
            x0[i] = x0_ref[i];
            x1[i] = x1_ref[i];
        }
        return std::make_pair(x0, x1);
    }

    /// Builds the reference frame frame0_ from the node positions, which is also the frame of the
    /// last evaluation and the accepted one.
    void compute_frame() noexcept
    {
        auto [x0, x1] = node_coords();
        frame0_ = KinematicPolicy::template make_axes<Dim>(x0, x1);
        frame_n_ = frame0_;
        accepted_frame_ = frame0_;
    }

    /// Kinematics of the policy for the global element DOFs u_e at the committed kinematic
    /// state: the current frame and the local DOFs of the linear element on L₀.
    evaluation_type kinematics_of(const Eigen::VectorXd& u_e) const
    {
        auto [x0, x1] = node_coords();
        const vector_type u = u_e.template head<num_dofs>();
        return KinematicPolicy::template evaluate<Dim>(frame0_, kinematic_state_, x0, x1, u);
    }

    /// As kinematics_of, and stores the current frame in frame_n_ for rotation() and length().
    evaluation_type kinematics(const Eigen::VectorXd& u_e)
    {
        auto k = kinematics_of(u_e);
        frame_n_ = k.frame;
        return k;
    }

    /// Local internal force f_loc = Σ_g w_g det J_g B_gᵀ s(B_g u_loc) for the local DOFs u_loc,
    /// with the committed internal variables of the sections.
    vector_type local_force(const vector_type& u_loc)
    {
        vector_type f = vector_type::Zero();
        const auto ngp = geometry_->num_points();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double w = geometry_->weight(gp);
            const double dm = geometry_->measure_density(xi_view);
            const auto B_gp = B_local(xi_view[0]);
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
            f += w * dm * (B_gp.transpose() * sigma.components());
        }
        return f;
    }

    /// Local tangent K_T,loc = Σ_g w_g det J_g B_gᵀ D_g B_g at u_loc and, for a geometrically
    /// nonlinear policy, the local internal force that its global tangent needs for K_σ. Under
    /// a linear policy the returned force is zero.
    std::pair<matrix_type, vector_type> local_K_T(const vector_type& u_loc)
    {
        matrix_type K = matrix_type::Zero();
        vector_type f = vector_type::Zero();
        const auto ngp = geometry_->num_points();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double w = geometry_->weight(gp);
            const double dm = geometry_->measure_density(xi_view);
            const auto B_gp = B_local(xi_view[0]);
            strain_type strain;
            strain.set_components(B_gp * u_loc);
            const auto& imposed = imposed_at(gp);
            tangent_type C_t;
            if constexpr (!KinematicPolicy::is_linear) {
                // The geometric stiffness needs the resultants too: one evaluation gives both.
                stress_type sigma;
                if (imposed.uses_law()) {
                    require_solution(points_.respond(gp, strain, sigma, &C_t));
                    sigma = imposed.stress(strain, sigma);
                    C_t = imposed.total_tangent(C_t);
                } else if (imposed.forces) {
                    sigma = imposed.stress(strain);
                    if (imposed.tangent) {
                        C_t = *imposed.tangent;
                    } else {
                        require_solution(points_.linearize(gp, strain, C_t));
                    }
                } else if (imposed.tangent) {
                    C_t = *imposed.tangent;
                    require_solution(points_.respond(gp, strain, sigma));
                } else {
                    require_solution(points_.respond(gp, strain, sigma, &C_t));
                }
                K += w * dm * (B_gp.transpose() * C_t * B_gp);
                f += w * dm * (B_gp.transpose() * sigma.components());
            } else {
                if (imposed.uses_law()) {
                    require_solution(points_.linearize(gp, strain, C_t));
                    C_t = imposed.total_tangent(C_t);
                } else if (imposed.tangent) {
                    C_t = *imposed.tangent;
                } else {
                    require_solution(points_.linearize(gp, strain, C_t));
                }
                K += w * dm * (B_gp.transpose() * C_t * B_gp);
            }
        }
        return {K, f};
    }

    /// Linear shape function of node 1 on [−1, 1], N₁(ξ) = (1 − ξ)/2 [-].
    static double N1(double xi) { return 0.5 * (1.0 - xi); }
    /// Linear shape function of node 2 on [−1, 1], N₂(ξ) = (1 + ξ)/2 [-].
    static double N2(double xi) { return 0.5 * (1.0 + xi); }

    /// dN₁/dξ = −1/2 [-].
    static constexpr double dN1_dxi() { return -0.5; }
    /// dN₂/dξ = +1/2 [-].
    static constexpr double dN2_dxi() { return 0.5; }

    /// dN₁/ds = (dN₁/dξ)(2/L₀) [1/L]. The local linear element is defined on the reference
    /// length, also in the corotational formulation.
    double dN1_ds() const { return dN1_dxi() * 2.0 / frame0_.length; }
    /// dN₂/ds = (dN₂/dξ)(2/L₀) [1/L].
    double dN2_ds() const { return dN2_dxi() * 2.0 / frame0_.length; }

    /// Local strain–displacement matrix B(ξ), mapping the local DOFs to the generalized
    /// strains at the natural coordinate ξ; entries [1/L] and [-].
    ///
    /// 2D (3 strains × 6 DOFs):
    ///   [ dN₁/ds    0      0    dN₂/ds    0      0   ]  ε  = du/ds
    ///   [   0        0    dN₁/ds   0       0    dN₂/ds]  κ  = dθ/ds
    ///   [   0      dN₁/ds  -N₁    0     dN₂/ds  -N₂  ]  γ  = dv/ds − θ
    ///
    /// 3D (6 strains × 12 DOFs):
    ///       ux₁  uy₁  uz₁  θx₁   θy₁   θz₁  ux₂  uy₂  uz₂  θx₂   θy₂   θz₂
    ///   ε : dN₁   0    0    0     0     0      dN₂   0    0    0     0     0
    ///   κy:  0    0    0    0    dN₁    0       0    0    0    0    dN₂    0
    ///   κz:  0    0    0    0     0    dN₁      0    0    0    0     0    dN₂
    ///   γy:  0   dN₁   0    0     0   -N₁      0   dN₂   0    0     0   -N₂
    ///   γz:  0    0   dN₁   0    N₁    0       0    0   dN₂   0    N₂    0
    ///   θx':  0    0    0   dN₁    0     0       0    0    0   dN₂    0     0
    /// where dN_I stands for dN_I/ds.
    strain_matrix_type B_local(double xi) const
    {
        strain_matrix_type B = strain_matrix_type::Zero();

        const double n1 = N1(xi), n2 = N2(xi);
        const double dn1 = dN1_ds(), dn2 = dN2_ds();

        if constexpr (Dim == 2) {
            // Node 1 block (cols 0..2)
            B(0, 0) = dn1; // ε  = du/ds
            B(1, 2) = dn1; // κ  = dθ/ds
            B(2, 1) = dn1;
            B(2, 2) = -n1; // γ  = dv/ds − θ

            // Node 2 block (cols 3..5)
            B(0, 3) = dn2;
            B(1, 5) = dn2;
            B(2, 4) = dn2;
            B(2, 5) = -n2;
        } else if constexpr (Dim == 3) {
            // Node 1 block (cols 0..5)
            B(0, 0) = dn1; // ε   = du_x/ds
            B(1, 4) = dn1; // κ_y = dθ_y/ds
            B(2, 5) = dn1; // κ_z = dθ_z/ds
            B(3, 1) = dn1;
            B(3, 5) = -n1; // γ_y = du_y/ds − θ_z
            B(4, 2) = dn1;
            B(4, 4) = n1;  // γ_z = du_z/ds + θ_y
            B(5, 3) = dn1; // θ_x' = dθ_x/ds

            // Node 2 block (cols 6..11)
            B(0, 6) = dn2;
            B(1, 10) = dn2;
            B(2, 11) = dn2;
            B(3, 7) = dn2;
            B(3, 11) = -n2;
            B(4, 8) = dn2;
            B(4, 10) = n2;
            B(5, 9) = dn2;
        }
        return B;
    }

    /// Throws unless the cell is a line with two nodes. The element reads its nodes 0 and 1 and
    /// evaluates it at one natural coordinate, and the cell checks neither.
    ///
    /// \throws fall_n::Error of kind usage when the cell is another one
    void check_cell() const
    {
        if (geometry_->tdim() != 1 || geometry_->num_nodes() != 2) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::elem::Beam: requires a line cell with 2 nodes; the "
                                    "cell has topological dimension {} and {} nodes",
                                    geometry_->tdim(), geometry_->num_nodes())};
        }
    }

    /// Throws unless gp is an integration point of the element.
    ///
    /// \param where  member that received gp, named in the message
    /// \param gp     index of the integration point
    /// \throws fall_n::Error of kind usage when gp ≥ num_points()
    void check_point(std::string_view where, std::size_t gp) const
    {
        if (gp >= points_.num_points()) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::elem::Beam::{}: integration point {} does not exist; "
                                    "the element has {}",
                                    where, gp, points_.num_points())};
        }
    }

    /// The imposed response of integration point gp, an empty one while none was imposed.
    [[nodiscard]] const ImposedResponse<Space>& imposed_at(std::size_t gp) const noexcept
    {
        static const ImposedResponse<Space> none{};
        return imposed_.empty() ? none : imposed_[gp];
    }

    /// The imposed response of integration point gp, to write it. A change of an imposed
    /// response discards the record of the last evaluation.
    [[nodiscard]] ImposedResponse<Space>& imposed_slot(std::size_t gp)
    {
        if (imposed_.empty()) {
            imposed_.resize(points_.num_points());
        }
        has_trial_u_ = false;
        return imposed_[gp];
    }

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
            throw DomainError{"fall_n::elem::Beam: the law of a section has no solution at the "
                              "strain of this iteration"};
        }
    }

public:
    /// Global element DOFs u_e [L, rad] read from a local PETSc vector, in node order.
    ///
    /// \param u_local  local (ghosted) PETSc vector of the model DOFs, not owned
    Eigen::VectorXd gather(petsc::DofField u_local) const { return dofs_.gather(u_local); }

    // ── Topology queries (FiniteElement interface) ───────────────────────

    /// Number of nodes of the cell, 2.
    constexpr auto num_nodes() const noexcept { return geometry_->num_nodes(); }
    /// Number of integration points (sections) of the cell's rule.
    constexpr auto num_points() const noexcept -> std::size_t { return geometry_->num_points(); }
    /// DMPlex point id of the cell.
    constexpr auto plex_id() const noexcept { return geometry_->plex_id(); }

    /// Name of the physical group of the cell; empty when it belongs to none.
    [[nodiscard]] const std::string& group() const noexcept { return geometry_->group(); }
    /// True when the cell belongs to a physical group.
    [[nodiscard]] bool has_group() const noexcept { return geometry_->has_group(); }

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
    /// \throws fall_n::Error of kind usage when gp ≥ num_points()
    [[nodiscard]] section_type section_at(std::size_t gp, const strain_type& e) const
    {
        check_point("section_at", gp);
        return section_type{points_, gp, geometry_->integration_points()[gp], e, imposed_at(gp)};
    }

    /// What a reader sees of the section at integration point gp for the global element DOFs
    /// u_e, with the frame of u_e at the committed kinematic state.
    ///
    /// \throws fall_n::Error of kind usage when gp ≥ num_points()
    [[nodiscard]] section_type section(std::size_t gp, const Eigen::VectorXd& u_e) const
    {
        return section_at(gp, point_strain(gp, kinematics_of(u_e).local));
    }

    /// The sections of the element at the global element DOFs u_e, in rule order.
    [[nodiscard]] HostedSections<Beam> sections(Eigen::VectorXd u_e) const
    {
        return HostedSections<Beam>{*this, std::move(u_e)};
    }

    /// The sections of the element at the configuration in u_local, in rule order.
    ///
    /// \param u_local  local (ghosted) PETSc vector of the model DOFs, not owned
    /// \throws fall_n::Error of kind usage when u_local is null
    [[nodiscard]] HostedSections<Beam> sections(petsc::DofField u_local) const
    {
        if (u_local == nullptr) {
            throw Error{ErrorKind::usage,
                        "fall_n::elem::Beam::sections: the sections are read at a displacement; "
                        "pass the local displacement vector of the model"};
        }
        return sections(gather(u_local));
    }
    /// Cell of the element.
    const auto& geometry() const noexcept { return *geometry_; }

    /// Chord length of the last evaluated configuration [L]: L₀ under SmallRotation, the
    /// current chord length under Corotational. internal_force, K_T and commit update it,
    /// also at trial configurations, and revert puts back the accepted one.
    double length() const noexcept { return frame_n_.length; }
    /// Rotation R of the last evaluated configuration, the accepted one after revert; row i is the
    /// local axis e_i in global components [-].
    const auto& rotation() const noexcept { return frame_n_.R; }
    /// Reference frame (R₀, L₀).
    const auto& reference_frame() const noexcept { return frame0_; }
    /// Rotation R₀ of the reference configuration, whatever the kinematics; row i is the local axis
    /// e_i⁰ in global components [-].
    const auto& reference_rotation() const noexcept { return frame0_.R; }
    /// Frame of the last evaluated configuration (R, length), the accepted one after revert.
    const auto& current_frame() const noexcept { return frame_n_; }

    // ── FE² coupling: homogenized section response ──────────────────

    /// Sets the homogenized tangent D_hom of the section at integration point gp, see
    /// ImposedResponse::tangent, and removes the share of the law.
    ///
    /// \throws fall_n::Error of kind usage when gp ≥ num_points()
    void override_tangent(std::size_t gp,
                          const Eigen::Matrix<double, num_components, num_components>& D_hom)
    {
        check_point("override_tangent", gp);
        auto& imposed = imposed_slot(gp);
        imposed.tangent = D_hom;
        imposed.law_share.reset();
    }

    /// Sets the homogenized resultants f_hom of the section at integration point gp and the
    /// generalized strain strain_ref at which they were computed, see
    /// ImposedResponse::forces.
    ///
    /// \throws fall_n::Error of kind usage when gp ≥ num_points()
    void override_forces(std::size_t gp,
                         const Eigen::Vector<double, num_components>& f_hom,
                         const Eigen::Vector<double, num_components>& strain_ref)
    {
        check_point("override_forces", gp);
        auto& imposed = imposed_slot(gp);
        imposed.forces = f_hom;
        imposed.strain_ref = strain_ref;
    }

    /// Gives the law of the section at integration point gp the share G in its imposed response, see
    /// ImposedResponse::law_share. It takes effect with the homogenized tangent and resultants;
    /// override_tangent removes it, so it is set after them.
    ///
    /// \throws fall_n::Error of kind usage when gp ≥ num_points()
    void override_law_share(std::size_t gp,
                            const Eigen::Matrix<double, num_components, num_components>& G)
    {
        check_point("override_law_share", gp);
        imposed_slot(gp).law_share = G;
    }

    /// Removes the homogenized overrides of the section at integration point gp.
    ///
    /// \throws fall_n::Error of kind usage when gp ≥ num_points()
    void clear_overrides(std::size_t gp)
    {
        check_point("clear_overrides", gp);
        if (!imposed_.empty()) {
            imposed_slot(gp).clear();
        }
    }

    /// True when the section at integration point gp has a homogenized tangent override.
    ///
    /// \throws fall_n::Error of kind usage when gp ≥ num_points()
    [[nodiscard]] bool has_override(std::size_t gp) const
    {
        check_point("has_override", gp);
        return imposed_at(gp).tangent.has_value();
    }

    /// Natural coordinate ξ_g ∈ [−1, 1] of integration point gp [-].
    [[nodiscard]] double xi(std::size_t gp) const { return geometry_->xi(gp)[0]; }

    /// Generalized strain at ξ = 0 for the configuration in u_local, which is the element
    /// average of the linear interpolation.
    [[nodiscard]] Eigen::Vector<double, num_components>
    midpoint_strain(petsc::DofField u_local) const
    {
        auto u_loc = local_dofs(u_local);
        auto sv = strain_at(0.0, u_loc);
        return sv.components();
    }

    /// Local DOFs u_loc of the configuration in u_local [L, rad]. The frame is computed from
    /// u_local at the committed kinematic state, so the result does not depend on the last
    /// evaluation.
    vector_type local_dofs(petsc::DofField u_local) const
    {
        return kinematics_of(gather(u_local)).local;
    }

    /// Generalized strain B(ξ) u_loc at the natural coordinate ξ for the local DOFs u_loc.
    strain_type strain_at(double xi, const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        strain_type strain;
        strain.set_components(B_local(xi) * u_loc);
        return strain;
    }

    /// Generalized strain at integration point gp for the local DOFs u_loc.
    strain_type point_strain(std::size_t gp, const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        const auto xi = geometry_->xi(gp);
        return strain_at(xi[0], u_loc);
    }

    /// Section resultants at integration point gp for the local DOFs u_loc, with the committed
    /// internal variables and the active overrides; nothing changes.
    auto point_resultants(std::size_t gp, const Eigen::Vector<double, num_dofs>& u_loc) const
    {
        const strain_type strain = point_strain(gp, u_loc);
        return section_at(gp, strain).stress(strain);
    }

    /// Local translation of the axis at ξ, N₁ u₁ + N₂ u₂ of the local nodal translations [L].
    Eigen::Vector<double, Dim> local_translation(double xi,
                                                 const Eigen::Vector<double, num_dofs>& u_loc) const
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

    /// Global displacement of the axis at ξ, the linear interpolation of the global nodal
    /// translations [L]; the third component is zero in 2D.
    ///
    /// Under SmallRotation it equals R₀ᵀ local_translation(ξ). Under Corotational it is the
    /// total displacement (rigid and deformational), so that warped output of adjacent
    /// elements stays connected.
    ///
    /// \param xi             natural coordinate ξ [-]
    /// \param u_petsc_local  local PETSc vector of the model DOFs, not owned
    Eigen::Vector3d global_displacement(double xi, petsc::DofField u_petsc_local) const
    {
        Eigen::VectorXd u_e = gather(u_petsc_local);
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

    /// Local rotation at ξ, the linear interpolation of the local nodal rotations [rad]; in 2D
    /// only the component about the out-of-plane axis is nonzero.
    Eigen::Vector3d local_rotation(double xi, const Eigen::Vector<double, num_dofs>& u_loc) const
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

    // ── Linear stiffness ────────────────────────────────────────────────

    /// Linear element stiffness K in global components.
    ///
    /// K_loc = Σ_g w_g det J_g B_gᵀ D₀ B_g uses the tangent D₀ of the virgin sections, and the
    /// policy maps it to global components at the reference configuration (u = 0) with an
    /// empty kinematic state, so the nodal rotations of earlier commits do not enter.
    matrix_type K()
    {
        const auto [x0, x1] = node_coords();
        const auto k = KinematicPolicy::template evaluate<Dim>(
            frame0_, typename KinematicPolicy::template State<Dim>{}, x0, x1,
            vector_type::Zero().eval());
        return KinematicPolicy::template global_tangent<Dim>(k, local_K(), vector_type::Zero());
    }

    /// K_loc = Σ_g w_g det J_g B_gᵀ D₀ B_g of the virgin sections, in local components.
    [[nodiscard]] matrix_type local_K()
    {
        matrix_type K_loc = matrix_type::Zero();
        const auto ngp = geometry_->num_points();
        for (std::size_t gp = 0; gp < ngp; ++gp) {
            auto xi_view = geometry_->xi(gp);
            const double w = geometry_->weight(gp);
            const double dm = geometry_->measure_density(xi_view);
            const auto B_gp = B_local(xi_view[0]);
            const tangent_type C = fall_n::mat::detail::point_initial_tangent(points_, gp);
            K_loc += w * dm * (B_gp.transpose() * C * B_gp);
        }
        return K_loc;
    }

    /// Geometric stiffness K_σ of the section forces of the linear solution u_e, in global
    /// components.
    ///
    /// It is the initial-stress stiffness of a linearized buckling analysis: the stress is the
    /// linear one of u, from the tangent D₀ of the virgin material, on the reference
    /// configuration, so K_σ is proportional to u and no material point is evaluated.
    /// With f_loc = K_loc T₀ u_e the local end forces, K_σ is the variation of the corotational
    /// force map Bᵀ f_loc at fixed f_loc (kin::beam::Corotational) at u = 0, for both kinematic
    /// policies: the axial force turned by the chord, N/L, and the end moments and torque. In
    /// 3D the moments give it a skew part, which cancels between the elements of a node in
    /// equilibrium without an applied moment; the symmetric part is returned.
    ///
    /// \param u_e  global element DOFs [L], [rad]
    matrix_type K_sigma(const Eigen::VectorXd& u_e)
    {
        using Turning = fall_n::kin::beam::Corotational;
        const auto [x0, x1] = node_coords();
        const matrix_type T = fall_n::kin::beam::SmallRotation::transformation<Dim>(frame0_.R);
        const vector_type f_loc = local_K() * (T * vector_type{u_e});
        const auto k = Turning::template evaluate<Dim>(
            frame0_, typename Turning::template State<Dim>{}, x0, x1, vector_type::Zero().eval());
        const matrix_type K_g =
            Turning::template global_tangent<Dim>(k, matrix_type::Zero().eval(), f_loc);
        return 0.5 * (K_g + K_g.transpose());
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

    /// Global internal force f of the element for the global element DOFs u_e [F, F·L].
    ///
    /// The policy maps f_loc to global components. The frame of u_e becomes the current
    /// frame.
    Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e)
    {
        has_trial_u_ = false;
        const auto k = kinematics(u_e);
        const vector_type f_loc = local_force(k.local);
        keep_trial(u_e);
        return KinematicPolicy::template global_force<Dim>(k, f_loc);
    }

    /// Global tangent K_T of the element for the global element DOFs u_e.
    ///
    /// The policy maps K_T,loc to global components and, when it is geometrically nonlinear,
    /// adds K_σ from f_loc. The frame of u_e becomes the current frame.
    Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e)
    {
        has_trial_u_ = false;
        const auto k = kinematics(u_e);
        const auto [K_loc, f_loc] = local_K_T(k.local);
        keep_trial(u_e);
        return KinematicPolicy::template global_tangent<Dim>(k, K_loc, f_loc);
    }

    // ── Nonlinear element operations (FiniteElement interface) ──────────

    /// Adds internal_force(u_e) into f_local at the DOFs of the element.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param f_local  local PETSc vector of the internal forces, not owned
    void add_internal_force(petsc::DofField u_local, petsc::DofField f_local)
    {
        const vector_type f = internal_force(gather(u_local));
        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(VecSetValues(f_local, static_cast<PetscInt>(indices.size()),
                                        indices.data(), f.data(), ADD_VALUES));
    }

    /// Adds K_T(u_e) into J_mat at the DOFs of the element.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param J_mat    assembled tangent (Jacobian) matrix, not owned
    void add_K_T(petsc::DofField u_local, Mat J_mat)
    {
        const matrix_type K_e = K_T(gather(u_local));
        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(J_mat, indices, K_e));
    }

    /// Commits the converged configuration in u_local: every section commits at its
    /// generalized strain, and then the kinematic policy commits its history. When u_local is
    /// the displacement of the last evaluation of every section, their trials are accepted and
    /// no law is evaluated. Sections without internal variables have nothing to commit. An
    /// imposed response does not take part: the law commits its own response.
    void commit(petsc::DofField u_local)
    {
        const Eigen::VectorXd u_e = gather(u_local);
        const auto k = kinematics(u_e);
        accepted_frame_ = frame_n_;
        if (fall_n::mat::detail::points_have_memory(points_)) {
            const bool at_trial = is_trial(u_e);
            has_trial_u_ = false;
            if (!(at_trial && fall_n::mat::detail::promote_points(points_))) {
                const auto ngp = geometry_->num_points();
                for (std::size_t gp = 0; gp < ngp; ++gp) {
                    const auto xi_view = geometry_->xi(gp);
                    strain_type strain;
                    strain.set_components(B_local(xi_view[0]) * k.local);
                    (void)points_.commit(gp, strain);
                }
            }
        }
        const vector_type u = u_e.template head<num_dofs>();
        KinematicPolicy::template commit<Dim>(kinematic_state_, u);
    }

    /// Discards the trial of every section and the frame of the last evaluation. It does not undo
    /// a commit. The kinematic history changes only in commit, so it needs no restore.
    void revert()
    {
        points_.revert();
        frame_n_ = accepted_frame_;
        has_trial_u_ = false;
    }

    /// Lists the accepted state of the element, for a checkpoint (elem::StateListing): the
    /// history of its sections, the responses that the FE² coupling imposed on them, the history of
    /// the kinematic policy and the accepted frame.
    ///
    /// \param visit  callable that takes the fields
    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(points_, imposed_, kinematic_state_, accepted_frame_.R, accepted_frame_.length);
    }

    /// Takes the committed history of another element of this type (elem::HistoryTaking), and
    /// discards the trial. The points keep the law of this element when they take internal
    /// variables, and a set of sections is copied with its laws. The history of
    /// the kinematic policy passes too.
    ///
    /// \param other  element that gives its history, on a cell of any domain
    /// \return false when the points differ in number or in kind; nothing has then changed
    /// \throws fall_n::Error of kind usage when the laws keep variables of different types
    [[nodiscard]] bool take_history(const Beam& other)
    {
        if (!detail::take_history(points_, other.points_)) {
            return false;
        }
        kinematic_state_ = other.kinematic_state_;
        accepted_frame_ = other.accepted_frame_;
        frame_n_ = accepted_frame_;
        has_trial_u_ = false;
        return true;
    }

    // ── Mass (dynamic analysis) ─────────────────────────────────────────

    /// Sets the mass density ρ [F·T²/L⁴].
    void set_density(double rho) noexcept { density_ = rho; }
    /// Mass density ρ [F·T²/L⁴].
    [[nodiscard]] double density() const noexcept { return density_; }

    /// Selects the form of the matrix of add_mass: the consistent mass, the default, or for
    /// either lumped form ρ A L₀/2 on the displacements of each node and no inertia on the
    /// rotations. For two nodes the row sums and the nodal shares are the same.
    void set_lumping(Lumping policy) noexcept { lumping_ = policy; }
    /// Form of the matrix of add_mass.
    [[nodiscard]] Lumping lumping() const noexcept { return lumping_; }

    /// Selects the inertia of the rotations in add_lumped_mass, physical by default.
    void set_rotary_inertia(RotaryInertia policy) noexcept { rotary_inertia_ = policy; }
    /// Inertia of the rotations in add_lumped_mass.
    [[nodiscard]] RotaryInertia rotary_inertia() const noexcept { return rotary_inertia_; }

    /// Consistent translational mass matrix of the element in global components.
    ///
    ///     M = Tᵀ (Σ_g ρ A w_g det J_g N_gᵀ N_g) T,   T = blkdiag(R₀, R₀, ...),
    /// where N_g interpolates the nodal translations at ξ_g and A is the area that the first
    /// section reports. The rotational DOFs carry no inertia. The result is zero when ρ ≤ 0 or
    /// the section reports no area. NᵀN is quadratic in ξ: the sum uses the rule of the cell
    /// when it has two or more points, and the two-point Gauss–Legendre rule otherwise, so a
    /// one-point stiffness rule still gives the full-rank mass ρ A L₀/6 [2 1; 1 2] per
    /// direction.
    matrix_type consistent_mass() const
    {
        matrix_type M_e = matrix_type::Zero();
        if (density_ <= 0.0)
            return M_e;

        // Area of the cross section from the first section law.
        const auto snap = fall_n::mat::detail::point_section_snapshot(points_, 0, strain_type{});
        const double A = snap.beam ? snap.beam->area : 0.0;
        if (A <= 0.0)
            return M_e;

        using MassRule = fall_n::gauss::Legendre<2>;
        const bool cell_rule = geometry_->num_points() >= MassRule::num_points;
        const auto ngp = cell_rule ? geometry_->num_points() : MassRule::num_points;

        for (std::size_t gp = 0; gp < ngp; ++gp) {
            const auto xi_view =
                cell_rule ? std::span<const double>{geometry_->xi(gp)} : MassRule::xi(gp);
            const double xi = xi_view[0];
            const double w = cell_rule ? geometry_->weight(gp) : MassRule::weight(gp);
            const double dm = geometry_->measure_density(xi_view);

            const double n1 = N1(xi);
            const double n2 = N2(xi);

            // Interpolation of the nodal translations; the rotational columns stay zero.
            Eigen::Matrix<double, Dim, num_dofs> N_mat =
                Eigen::Matrix<double, Dim, num_dofs>::Zero();

            if constexpr (Dim == 2) {
                N_mat(0, 0) = n1;
                N_mat(0, 3) = n2; // u
                N_mat(1, 1) = n1;
                N_mat(1, 4) = n2; // v
            } else {
                N_mat(0, 0) = n1;
                N_mat(0, 6) = n2; // u
                N_mat(1, 1) = n1;
                N_mat(1, 7) = n2; // v
                N_mat(2, 2) = n1;
                N_mat(2, 8) = n2; // w
            }

            M_e += density_ * A * w * dm * (N_mat.transpose() * N_mat);
        }

        // Rotation to global components with the reference frame.
        auto T = fall_n::kin::beam::SmallRotation::transformation<Dim>(frame0_.R);
        return T.transpose() * M_e * T;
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
        const auto snap = fall_n::mat::detail::point_section_snapshot(points_, 0, strain_type{});
        const double size = snap.beam ? snap.beam->area : 0.0;
        if (!(size > 0.0)) {
            throw Error{ErrorKind::usage,
                        "fall_n::elem::Beam::add_body_force: the section reports no "
                        "area"};
        }
        detail::add_body_force<Dim>(*geometry_, size, b, dofs_.indices(), f);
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
            factors.template head<Dim>().setOnes();
            M_e = matrix_type{detail::lump_nodes(M_e, factors).asDiagonal()};
        }
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(M, indices, M_e));
    }

    /// Adds the lumped mass of the beam into m at its DOFs; nothing when ρ ≤ 0 or the section
    /// reports no area (elem::MassLumping).
    ///
    /// The displacements of each node take ρ A L₀/2, and the rotations take the rotary inertia of
    /// the section over that length. In 2D it is ρ I L₀/2. In 3D it is ρ (I_y + I_z) L₀/2 about
    /// the axis of the beam and ρ I_y L₀/2 and ρ I_z L₀/2 about its local y and z axes, a tensor
    /// of which the diagonal in global axes is taken, entry k being Σ_j R_jk² D_j with R the
    /// reference frame, as in TimoshenkoBeam. It is exact for a beam along a global axis and
    /// keeps the trace of the tensor for any other. Under a finite rotation the entries stay those
    /// of the reference frame. A section of fibers takes the moments of its fibers. A section
    /// without moments of area and without fibers leaves the rotations without mass, and an
    /// explicit analysis rejects that model in its setup. set_rotary_inertia raises the bending
    /// entries for a longer stable step, with h the length of the element.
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
        const double area = snap.beam->area;
        const double least = detail::least_gyration(rotary_inertia_, frame0_.length);
        node_vector_type factors = node_vector_type::Ones();
        if constexpr (Dim == 2) {
            factors[2] = std::max(detail::section_inertia(snap).sum() / area, least);
        } else {
            factors.template tail<3>() = detail::rotary_inertia(snap, frame0_.R, least) / area;
        }
        const Eigen::VectorXd m_e = detail::lump_nodes(M_e, factors);
        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(VecSetValues(m, static_cast<PetscInt>(indices.size()), indices.data(),
                                        m_e.data(), ADD_VALUES));
    }

    // ── Construction ────────────────────────────────────────────────────

    /// A beam needs a cell and a section law.
    Beam() = delete;

    /// Builds the element on a 2-node line cell with one section of section_material per
    /// integration point, and computes the reference frame.
    ///
    /// Places the integration points of the cell (ids from 0) when the cell has not placed
    /// them yet.
    ///
    /// \tparam MaterialType     a mat::TypedMaterial that makes sections of PointsType: a
    ///                          Material<Space> for the default set
    /// \param geometry          cell of the element, not owned; it must outlive the element
    /// \param section_material  material of the sections, which the element asks for one
    ///                          section per integration point
    /// \throws fall_n::Error of kind usage when the cell is not a line with 2 nodes
    template <fall_n::mat::TypedMaterial MaterialType>
        requires std::same_as<fall_n::mat::PointsOf<MaterialType>, PointsType>
    Beam(fall_n::mesh::Cell<Dim>* geometry, const MaterialType& section_material)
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
    }

    /// Destroys the sections; the cell is not touched.
    ~Beam() = default;
};

// The 2D and 3D Timoshenko beams with the default kinematics model FiniteElement.

static_assert(FiniteElement<Beam<fall_n::mat::Timoshenko2D, 2>>,
              "Beam<Timoshenko2D, 2> must satisfy FiniteElement");

static_assert(FiniteElement<Beam<fall_n::mat::Timoshenko3D, 3>>,
              "Beam<Timoshenko3D, 3> must satisfy FiniteElement");

} // namespace fall_n::elem
