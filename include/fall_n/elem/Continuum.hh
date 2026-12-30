// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::Continuum, the isoparametric continuum element with its material points in one set
/// and a kinematic policy (small strain, total or updated Lagrangian, corotational) that
/// supplies the strain–displacement matrix, the stress measure and the geometric stiffness
/// [bathe2014_FiniteElementProcedures], [BonetWood2008]; with consistent and row-sum masses
/// and the PointRecord export of its integration points.

#include <algorithm>
#include <cstddef>
#include <memory>
#include <array>
#include <format>
#include <span>
#include <utility>
#include <vector>

#ifdef __clang__
#include <format>
#include <print>
#include <concepts>
#include <cstring>
#include <string>
#endif

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/mesh/Cell.hh>

#include <fall_n/elem/HostedPoint.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/detail/point_reads.hh>
#include <fall_n/mat/make_strain.hh>
#include <fall_n/kin.hh>
#include <fall_n/elem/PointRecord.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/elem/detail/NodeFields.hh>
#include <fall_n/elem/detail/take_history.hh>
#include <fall_n/elem/detail/body_force.hh>
#include <fall_n/elem/detail/node_blocks.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::elem {

/// Isoparametric continuum element of a dim-dimensional solid; models FiniteElement.
///
/// The cell gives the shape functions N_I(ξ), the Jacobian J and its quadrature rule; every
/// node carries the dim displacement DOFs, and every integration point has one material
/// point in the points of the element. At the integration points the kinematic policy evaluates the deformation
/// and its strain–displacement matrix B_g (B for small strain, B(F) for total Lagrangian, B_x
/// for updated Lagrangian, B_R for corotational), and the element integrates
///     f   = Σ_g w_g det J_g c_g B_gᵀ σ̂_g,
///     K_T = Σ_g w_g det J_g c_g (B_gᵀ D̂_g B_g + K_σ,g),
/// where σ̂ and D̂ are the stress and tangent of the material point in the frame of assembly
/// (rotated by R under the corotational policy, unchanged otherwise), c_g = det F_g for the
/// spatial (updated Lagrangian) policy and 1 otherwise, and K_σ is the initial-stress
/// stiffness of the policies that have one [bathe2014_FiniteElementProcedures], [BonetWood2008].
/// Under a kin::NodewiseFormulation, such as small strain, the element forms no B: it adds the
/// force w_g det J_g σ_g ∇N_I of each node and the block w_g det J_g B_Iᵀ D_g B_J of each pair.
///
/// \tparam Space            continuum constitutive space of the material points, a
///                          mat::ContinuumSpace such as mat::Solid3D; its dim is the spatial
///                          dimension and the number of displacement DOFs per node
/// \tparam KinematicPolicy  continuum formulation that models kin::Formulation in Space::dim
///                          dimensions (default kin::SmallStrain)
/// \tparam PointsType       type of the material points of the element, a model of
///                          mat::MaterialPoints. The default, mat::Block<Space>, has the law
///                          erased, so elements of any material have one type. A typed set,
///                          such as mat::PointBlock of a law, evaluates the law in line
template <typename Space,
          typename KinematicPolicy = fall_n::kin::SmallStrain,
          fall_n::mat::MaterialPoints<Space> PointsType = fall_n::mat::Block<Space>>
    requires fall_n::kin::Formulation<KinematicPolicy, Space::dim>
class Continuum {
    // ========================= Types and Static Constant Definitions =================================

public:
    /// Constitutive space of the material points, Space.
    using space_type = Space;
    /// Displacement DOFs per node, one per spatial direction: Space::dim.
    static constexpr std::size_t ndof = Space::dim;
    /// Kinematic formulation of the element, KinematicPolicy.
    using kinematics_type = KinematicPolicy;
    /// Material points of the element, PointsType.
    using points_type = PointsType;
    /// View of one material point at a displacement of the element.
    using point_type = HostedPoint<PointsType>;

private:
    /// Strain of a material point, in Voigt notation with engineering shear.
    using strain_type = typename Space::strain_type;

    /// Owning type-erased material of the constitutive space.
    using material_type = fall_n::Material<Space>;
    /// Natural coordinates ξ of a point of the reference cell [-].
    using coord_type = std::array<double, Space::dim>;
    /// Gradients ∂N/∂X of the shape functions at one point, one row per node [1/L].
    using gradient_type = typename fall_n::mesh::Cell<Space::dim>::gradient_type;

    /// Spatial dimension of the constitutive space and of the cell.
    static constexpr auto dim = Space::dim;
    /// Topological dimension of the cell, equal to dim for a continuum element.
    static constexpr auto topological_dim = dim;

    /// Number of Voigt strain components.
    static constexpr auto num_components = Space::strain_type::num_components;

    /// Strain–displacement matrix, num_components × ndof·num_nodes.
    using strain_matrix_type = Eigen::Matrix<double, num_components, Eigen::Dynamic>;
    /// Interpolation matrix N, dim × ndof·num_nodes.
    using interpolation_type = Eigen::Matrix<double, dim, Eigen::Dynamic>;

    // =================================================================================================

    /// Cell of the element: nodes, DOFs, shape functions and quadrature rule. Non-owning.
    fall_n::mesh::Cell<dim>* geometry_;
    /// The material points, one per integration point of the cell in rule order. They keep the
    /// internal variables of the law and no strain: the strain of a point is the kinematics of
    /// the displacement of the element.
    PointsType points_;
    /// Element displacements of the last residual or tangent, the key that tells a commit
    /// whether the trials of the points are those of the displacement it accepts. Kept only
    /// for points with internal variables.
    Eigen::VectorXd trial_u_{};
    /// Whether trial_u_ is the displacement of the trial that every point holds.
    bool has_trial_u_{false};

    /// Remembers the displacement that the points were just evaluated at.
    void keep_trial(const Eigen::VectorXd& u_e)
    {
        if (fall_n::mat::detail::points_have_memory(points_)) {
            trial_u_ = u_e;
            has_trial_u_ = true;
        }
    }

    /// Whether u_e has the bits of the displacement of the trial that the points hold.
    [[nodiscard]] bool is_trial(const Eigen::VectorXd& u_e) const noexcept
    {
        return has_trial_u_ && u_e.size() == trial_u_.size() &&
               std::memcmp(u_e.data(), trial_u_.data(),
                           static_cast<std::size_t>(u_e.size()) * sizeof(double)) == 0;
    }

    /// Whether the element assembles its points node by node, without the matrix B.
    static constexpr bool is_nodewise = fall_n::kin::NodewiseFormulation<KinematicPolicy, dim>;

    /// Natural coordinates ξ of integration point gp [-].
    [[nodiscard]] coord_type natural_point(std::size_t gp) const
    {
        const auto ref_pt = geometry_->xi(gp);
        coord_type xi{};
        for (std::size_t k = 0; k < dim; ++k) {
            xi[k] = ref_pt[k];
        }
        return xi;
    }
    /// The natural coordinates xi themselves.
    [[nodiscard]] static const coord_type& natural_point(const coord_type& xi) noexcept
    {
        return xi;
    }

    /// Matrix B₀ of the policy at a point, in the form that the policy offers.
    ///
    /// \param dN_dX  gradients ∂N/∂X at the point [1/L]
    /// \param place  index of the integration point, or natural coordinates ξ of the point
    template <typename PlaceType>
    [[nodiscard]] strain_matrix_type initial_b_matrix(const gradient_type& dN_dX,
                                                      const PlaceType& place) const
    {
        if constexpr (fall_n::kin::GradientFormulation<KinematicPolicy, dim>) {
            return KinematicPolicy::template b_matrix<dim>(dN_dX, ndof);
        } else {
            return KinematicPolicy::template b_matrix<dim>(geometry_, num_nodes(), ndof,
                                                           natural_point(place));
        }
    }

    /// Kinematics of the policy at a point for the element displacements u_e, in the form that
    /// the policy offers.
    ///
    /// Every reading of the element goes through it, so the strain of a commit has the bits of
    /// the strain of the residual. It has no B when the element is nodewise.
    ///
    /// \param dN_dX  gradients ∂N/∂X at the point [1/L]
    /// \param place  index of the integration point, or natural coordinates ξ of the point
    /// \param u_e    displacements of the nodes of the element, in its order [L]
    template <typename PlaceType>
    [[nodiscard]] fall_n::kin::Evaluation<dim>
    evaluate(const gradient_type& dN_dX, const PlaceType& place, const Eigen::VectorXd& u_e) const
    {
        if constexpr (is_nodewise) {
            return KinematicPolicy::template evaluate_strain<dim>(dN_dX, u_e);
        } else if constexpr (fall_n::kin::GradientFormulation<KinematicPolicy, dim>) {
            return KinematicPolicy::template evaluate<dim>(dN_dX, ndof, u_e);
        } else {
            return KinematicPolicy::template evaluate<dim>(geometry_, num_nodes(), ndof,
                                                           natural_point(place), u_e);
        }
    }

    /// Kinematics of the policy at integration point gp for the element displacements u_e.
    [[nodiscard]] fall_n::kin::Evaluation<dim> point_kinematics(std::size_t gp,
                                                                const Eigen::VectorXd& u_e) const
    {
        gradient_type dN_dX;
        (void)geometry_->gradients(gp, dN_dX);
        return evaluate(dN_dX, gp, u_e);
    }

    /// Turns a response without solution into the domain error that shortens the load step.
    static void require_solution(fall_n::mat::LawStatus status)
    {
        if (status == fall_n::mat::LawStatus::no_solution) {
            throw DomainError{"fall_n::elem::Continuum: the law of a material point has no "
                              "solution at the strain of this iteration"};
        }
    }

    /// Number of integration points of a cell that has placed them.
    ///
    /// \throws fall_n::Error of kind usage when the cell has fewer placed than its rule has
    [[nodiscard]] static std::size_t placed_points(const fall_n::mesh::Cell<dim>* geometry)
    {
        const std::size_t n = geometry->num_points();
        if (geometry->integration_points().size() < n) {
            throw Error{
                ErrorKind::usage,
                std::format("fall_n::elem::Continuum: the cell has {} integration points for {} "
                            "material points; place them first with Domain::build() or "
                            "Domain::setup_integration_points()",
                            geometry->integration_points().size(), n)};
        }
        return n;
    }

    /// The points of a cell from one material per integration point.
    [[nodiscard]] static fall_n::mat::Block<Space> mixed(const fall_n::mesh::Cell<dim>* geometry,
                                                         std::vector<material_type> per_point)
    {
        if (per_point.size() != placed_points(geometry)) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::elem::Continuum: {} materials for the {} integration "
                                    "points of the cell",
                                    per_point.size(), geometry->num_points())};
        }
        return fall_n::mixed_points<Space>(std::move(per_point));
    }

    /// Mass density ρ [F·T²/L⁴]; zero means that the element has no mass.
    Lumping lumping_{Lumping::consistent}; ///< form of the matrix of add_mass
    double density_{0.0};

    /// Unknowns of the element: on each node, its displacement.
    detail::NodeFields<Displacement<dim>> dofs_{};

public:
    /// Element displacement DOFs u_e [L] read from a local PETSc vector, in node order.
    ///
    /// The vector and the element are only read, so concurrent calls on one element are safe.
    ///
    /// \param u_local  local (ghosted) PETSc vector of the model DOFs, not owned
    Eigen::VectorXd gather(petsc::DofField u_local) const { return dofs_.gather(u_local); }

private:
public:
    /// The material points of the element, one per integration point in rule order.
    [[nodiscard]] const PointsType& points() const noexcept { return points_; }
    /// The material points of the element, to drive them outside the element. After this
    /// call a commit does not take their trials for those of the last evaluation of the
    /// element.
    [[nodiscard]] PointsType& points() noexcept
    {
        has_trial_u_ = false;
        return points_;
    }

    /// Strain of the formulation at integration point gp for the element displacements u_e.
    ///
    /// \param gp   integration point index, 0-based; gp < num_points() (not checked)
    /// \param u_e  displacements of the nodes of the element, in its order
    [[nodiscard]] strain_type strain_at(std::size_t gp, const Eigen::VectorXd& u_e) const
    {
        const auto kin = point_kinematics(gp, u_e);
        return fall_n::mat::make_strain<strain_type>(
            fall_n::kin::make_measures<KinematicPolicy>(kin));
    }

    /// View of the material point of integration point i at the element displacements u_e.
    ///
    /// \param i    integration point index, 0-based; i < num_points() (not checked)
    /// \param u_e  displacements of the nodes of the element, in its order
    [[nodiscard]] point_type material_point(std::size_t i, const Eigen::VectorXd& u_e) const
    {
        return point_type{points_, i, geometry_->integration_points()[i], strain_at(i, u_e)};
    }

    /// The material points at the element displacements u_e, as a range of views in rule order.
    ///
    /// \param u_e  displacements of the nodes of the element, in its order
    [[nodiscard]] HostedPoints<Continuum> material_points(Eigen::VectorXd u_e) const
    {
        return HostedPoints<Continuum>{*this, std::move(u_e)};
    }

    /// The material points at the displacement u_local of the model.
    ///
    /// \param u_local  local displacement vector, with the ghost values of the element nodes
    /// \throws fall_n::Error of kind usage when u_local is null
    [[nodiscard]] HostedPoints<Continuum> material_points(petsc::DofField u_local) const
    {
        return HostedPoints<Continuum>{*this, reported_stress_input(u_local)};
    }

    /// Cell of the element, not owned.
    constexpr auto cell() const noexcept { return geometry_; };

    /// DMPlex point id of the cell.
    constexpr auto plex_id() const noexcept { return geometry_->plex_id(); };

    /// Name of the physical group of the cell; empty when it belongs to none.
    const std::string& group() const noexcept { return geometry_->group(); }
    /// True when the cell belongs to a physical group.
    bool has_group() const noexcept { return geometry_->has_group(); }

    // ── Output of the integration points ────────────────────────────

    /// Stress reported at integration point `gp` for the element displacements `u_e`.
    ///
    /// The reported stress pairs with the strain of the formulation at u_e in the same
    /// description: (ε, σ) for small strain, (E, S) for the total Lagrangian policy, and the
    /// corotated (ε, σ) for the corotational policy, all from the law at that strain. The
    /// updated Lagrangian policy has the Almansi strain e, which the law does not take as its
    /// argument, so the stress is the Cauchy stress σ = (det F)⁻¹ F S Fᵀ at the current
    /// configuration, the stress the element assembles with [BonetWood2008].
    ///
    /// \param gp   integration point index, 0-based; gp < num_points() (not checked)
    /// \param u_e  displacements of the nodes of the element, in its order
    /// \throws fall_n::DomainError when the law has no solution there
    [[nodiscard]] auto reported_stress(std::size_t gp, const Eigen::VectorXd& u_e) const
    {
        const auto kin = point_kinematics(gp, u_e);
        const auto measures = fall_n::kin::make_measures<KinematicPolicy>(kin);
        if constexpr (std::same_as<KinematicPolicy, fall_n::kin::UpdatedLagrangian>) {
            return points_.stress(gp, measures);
        } else {
            return points_.stress(gp, fall_n::mat::make_strain<strain_type>(measures));
        }
    }

    /// True: the strain and the reported stress of a point come from the element
    /// displacements under every policy, because the points keep no strain.
    static constexpr bool needs_displacement = true;

    /// Element displacements for reported_stress and for the material points, read from
    /// `u_local`.
    ///
    /// \param u_local  local displacement vector, with the ghost values of the element nodes
    /// \throws fall_n::Error of kind usage when `u_local` is null
    [[nodiscard]] Eigen::VectorXd reported_stress_input(petsc::DofField u_local) const
    {
        if (u_local == nullptr)
            throw Error{ErrorKind::usage,
                        "fall_n::elem::Continuum::reported_stress_input: the strain and the "
                        "stress of a material point need the displacement vector"};
        return gather(u_local);
    }

    /// One PointRecord per integration point, in rule order: the strain at u_local, the
    /// reported_stress and the fields of the material point. The records hold their data by
    /// value, so they are valid after the element changes or is destroyed.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned; read only under the
    ///                 updated Lagrangian policy, and may be null otherwise
    std::vector<PointRecord> fields(petsc::DofField u_local) const
    {
        std::vector<PointRecord> records;
        records.reserve(num_points());
        const Eigen::VectorXd u_e = reported_stress_input(u_local);
        fall_n::mat::FieldSink scratch;
        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            PointRecord rec;

            const strain_type state = strain_at(gp, u_e);
            rec.strain.assign(state.data(), state.data() + num_components);

            auto sigma = reported_stress(gp, u_e);
            rec.stress.assign(sigma.data(), sigma.data() + num_components);

            fall_n::mat::detail::point_record_fields(points_, gp, scratch, rec.fields, rec.extra);
            records.push_back(std::move(rec));
        }
        return records;
    }

    /// Declares the fields of the element on every node of the cell, before the model numbers
    /// its unknowns.
    ///
    /// \param map  map of the model
    void declare_dofs(DofMap& map) const { dofs_.declare(map, *geometry_); }

    /// Reads the indices of the unknowns of the element, which stay with it.
    ///
    /// \param map  map of the model, after DofMap::set_up()
    void index_dofs(const DofMap& map) { dofs_.index(map, *geometry_); }

    /// Number of integration points of the cell's rule.
    constexpr inline auto num_points() const noexcept { return geometry_->num_points(); };

    /// Number of nodes of the cell.
    constexpr auto num_nodes() const noexcept { return geometry_->num_nodes(); };

    /// Interpolation matrix N(ξ), dim × ndof·num_nodes, with N_I(ξ) on the diagonal of the
    /// block of node I, so that u(ξ) = N(ξ) u_e.
    inline interpolation_type shape(const coord_type& X)
    {
        std::size_t i, k = 0;
        interpolation_type shape = interpolation_type::Zero(dim, ndof * num_nodes());

        if constexpr (dim == 1) {
            for (i = 0; i < num_nodes(); ++i)
                shape(0, i) = geometry_->shape(i, X);
        } else if constexpr (dim == 2) {
            for (i = 0; i < num_nodes(); ++i) {
                shape(0, k) = geometry_->shape(i, X);
                shape(1, k + 1) = geometry_->shape(i, X);
                k += dim;
            }
        } else if constexpr (dim == 3) {
            for (i = 0; i < num_nodes(); ++i) {
                shape(0, k) = geometry_->shape(i, X);
                shape(1, k + 1) = geometry_->shape(i, X);
                shape(2, k + 2) = geometry_->shape(i, X);
                k += dim;
            }
        }
        return shape;
    };

    /// Linear strain–displacement matrix B₀(ξ) of the reference configuration, from
    /// KinematicPolicy::b_matrix.
    ///
    /// Every continuum policy returns the small-strain operator, the symmetric gradient with
    /// ∂N/∂X in engineering Voigt form. The displacement-dependent matrices of the nonlinear
    /// policies come from KinematicPolicy::evaluate, not from this member.
    inline strain_matrix_type B(const coord_type& X)
    {
        return initial_b_matrix(fall_n::kin::material_gradients<dim>(geometry_, num_nodes(), X), X);
    }

    /// B₀ᵀ D₀ B₀ at integration point gp and natural coordinates X, with the tangent D₀ of the
    /// virgin material point.
    inline Eigen::MatrixXd BtDB(std::size_t gp, const coord_type& X)
    {
        auto B_x = B(X);
        return B_x.transpose() * fall_n::mat::detail::point_initial_tangent(points_, gp) * B_x;
    };

    /// Linear element stiffness K = Σ_g w_g det J_g B₀ᵀ D₀ B₀, with the tangent D₀ of the
    /// virgin material points; the committed history does not enter.
    Eigen::MatrixXd K()
    {
        const auto n = ndof * num_nodes();
        Eigen::MatrixXd K_e = Eigen::MatrixXd::Zero(n, n);

        gradient_type dN_dX;
        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            const double dV = geometry_->gradients(gp, dN_dX);
            const auto D_0 = fall_n::mat::detail::point_initial_tangent(points_, gp);
            if constexpr (is_nodewise) {
                detail::add_node_blocks<dim>(dN_dX, D_0, dV, K_e);
            } else {
                const auto B_0 = initial_b_matrix(dN_dX, gp);
                const Eigen::MatrixXd K_g = B_0.transpose() * D_0 * B_0;
                K_e += dV * K_g;
            }
        }
        return K_e;
    };

    /// Adds K() into the global matrix model_K at the DOFs of the element.
    ///
    /// \param model_K  assembled PETSc matrix, not owned
    void add_K(Mat& model_K)
    {
        const auto& indices = dofs_.indices();
        auto K_e = K();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(model_K, indices, K_e));
    };

    /// Geometric stiffness K_σ = Σ_g w_g det J_g G_gᵀ Ŝ_g G_g of the linear stress σ = D₀ B₀ u_e.
    ///
    /// It is the initial-stress stiffness of a linearized buckling analysis: the stress is the
    /// linear one of u, from the tangent D₀ of the virgin material, on the reference
    /// configuration, so K_σ is proportional to u and no material point is evaluated.
    /// The formula does not depend on the kinematic policy.
    ///
    /// \param u_e  element DOFs, node by node [L]
    Eigen::MatrixXd K_sigma(const Eigen::VectorXd& u_e)
    {
        const auto n = ndof * num_nodes();
        Eigen::MatrixXd K_e = Eigen::MatrixXd::Zero(n, n);
        gradient_type dN_dX;
        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            const double dV = geometry_->gradients(gp, dN_dX);
            const auto B_0 = initial_b_matrix(dN_dX, gp);
            const Eigen::VectorXd stress =
                fall_n::mat::detail::point_initial_tangent(points_, gp) * (B_0 * u_e);
            constexpr auto NV = fall_n::math::voigt_size<dim>();
            const Eigen::Vector<double, static_cast<int>(NV)> S_voigt =
                stress.template head<static_cast<int>(NV)>();
            const auto S = fall_n::kin::TotalLagrangian::stress_voigt_to_matrix<dim>(S_voigt);
            K_e += dV * fall_n::kin::TotalLagrangian::geometric_stiffness<dim>(dN_dX, ndof, S);
        }
        return K_e;
    }

    /// Adds K_sigma(u_e) into K at the DOFs of the element (elem::GeometricAssembling).
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param K        assembled PETSc matrix, not owned
    void add_K_sigma(petsc::DofField u_local, Mat K)
    {
        const Eigen::MatrixXd K_e = K_sigma(gather(u_local));
        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(K, indices, K_e));
    }

    // ========================== Nonlinear element operations ================================

    // Element vectors and matrices without PETSc writes. They take the element DOFs u_e and
    // return Eigen objects; they change neither PETSc objects nor the material state, so
    // different elements can be evaluated concurrently.

    /// Internal force f = Σ_g w_g det J_g c_g B_gᵀ σ̂_g for the element DOFs u_e [F].
    ///
    /// At each point the policy evaluates the kinematics, the material point returns its stress
    /// with the committed internal variables, kin::assembly_stress_voigt brings it to the frame
    /// of assembly, and c_g = det F_g for a spatial policy and 1 otherwise.
    Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e)
    {
        Eigen::VectorXd f_e = Eigen::VectorXd::Zero(dim * num_nodes());
        // Until every point is evaluated at u_e, the points hold no trial of one displacement.
        has_trial_u_ = false;

        gradient_type dN_dX;
        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            const double dV = geometry_->gradients(gp, dN_dX);
            const auto kin = evaluate(dN_dX, gp, u_e);
            auto constitutive_kin = fall_n::kin::make_measures<KinematicPolicy>(kin);
            typename Space::stress_type sigma;
            require_solution(points_.respond(gp, constitutive_kin, sigma));
            auto sigma_assembly =
                fall_n::kin::assembly_stress_voigt<KinematicPolicy, dim>(sigma.components(), kin);
            const double volume_factor = KinematicPolicy::is_spatial ? kin.detF : 1.0;
            if constexpr (is_nodewise) {
                detail::add_node_forces<dim>(dN_dX, sigma_assembly, dV * volume_factor, f_e);
            } else {
                f_e += dV * volume_factor * (kin.B.transpose() * sigma_assembly);
            }
        }
        keep_trial(u_e);
        return f_e;
    }

    /// Tangent K_T = Σ_g w_g det J_g c_g (B_gᵀ D̂_g B_g + K_σ,g) for the element DOFs u_e.
    ///
    /// D̂ is the material tangent in the frame of assembly. K_σ enters only for policies with
    /// has_geometric_stiffness: the spatial K_σ from σ and ∂N/∂x under the updated Lagrangian
    /// policy, and the policy's K_σ from S otherwise.
    Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e)
    {
        Eigen::MatrixXd K_e = Eigen::MatrixXd::Zero(dim * num_nodes(), dim * num_nodes());
        has_trial_u_ = false;

        gradient_type dN_dX;
        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            const double dV = geometry_->gradients(gp, dN_dX);
            const auto kin = evaluate(dN_dX, gp, u_e);
            auto constitutive_kin = fall_n::kin::make_measures<KinematicPolicy>(kin);
            // With the initial-stress stiffness the stress is needed too, so one evaluation
            // gives both. Without it the tangent comes from the trial of the residual.
            typename Space::stress_type sigma;
            fall_n::mat::SpaceTangent<Space> C_t;
            if constexpr (KinematicPolicy::has_geometric_stiffness) {
                require_solution(points_.respond(gp, constitutive_kin, sigma, &C_t));
            } else {
                require_solution(points_.linearize(gp, constitutive_kin, C_t));
            }
            auto C_frame = fall_n::kin::assembly_tangent_matrix<KinematicPolicy, dim>(C_t, kin);
            const double volume_factor = KinematicPolicy::is_spatial ? kin.detF : 1.0;

            // Material part Bᵀ D̂ B. noalias() is valid because K_e does not appear on the
            // right-hand side.
            if constexpr (is_nodewise) {
                detail::add_node_blocks<dim>(dN_dX, C_frame, dV * volume_factor, K_e);
            } else {
                K_e.noalias() += dV * volume_factor * (kin.B.transpose() * C_frame * kin.B);
            }

            // Initial-stress stiffness K_σ of the nonlinear policies.
            if constexpr (KinematicPolicy::has_geometric_stiffness) {

                constexpr auto NV = fall_n::math::voigt_size<dim>();
                Eigen::Vector<double, static_cast<int>(NV)> S_voigt;
                for (std::size_t i = 0; i < NV; ++i)
                    S_voigt(static_cast<Eigen::Index>(i)) = sigma[i];

                Eigen::MatrixXd K_sigma;
                if constexpr (std::same_as<KinematicPolicy, fall_n::kin::UpdatedLagrangian>) {
                    auto sigma_mat =
                        fall_n::kin::TotalLagrangian::stress_voigt_to_matrix<dim>(S_voigt);
                    auto grad_x =
                        fall_n::kin::UpdatedLagrangian::spatial_gradients<dim>(dN_dX, kin.F);
                    K_sigma = fall_n::kin::UpdatedLagrangian::geometric_stiffness<dim>(grad_x, ndof,
                                                                                       sigma_mat);
                } else {
                    auto S_mat = fall_n::kin::TotalLagrangian::stress_voigt_to_matrix<dim>(S_voigt);
                    if constexpr (fall_n::kin::GradientFormulation<KinematicPolicy, dim>) {
                        K_sigma =
                            KinematicPolicy::template geometric_stiffness<dim>(dN_dX, ndof, S_mat);
                    } else {
                        K_sigma = KinematicPolicy::template geometric_stiffness<dim>(
                            geometry_, num_nodes(), ndof, natural_point(gp), S_mat);
                    }
                }

                K_e += dV * volume_factor * K_sigma;
            }
        }
        keep_trial(u_e);
        return K_e;
    }

    /// Global DOF indices of the element in node order, for callers that assemble the results
    /// of internal_force and K_T themselves.
    ///
    /// \throws fall_n::Error of kind usage before index_dofs(), which Model::setup() calls
    [[nodiscard]] const std::vector<PetscInt>& dofs() const { return dofs_.indices(); }

    // ========================== Mass matrix (for dynamics) ================================

    /// Sets the mass density ρ [F·T²/L⁴].
    void set_density(double rho) noexcept { density_ = rho; }

    /// Mass density ρ [F·T²/L⁴].
    [[nodiscard]] double density() const noexcept { return density_; }

    /// Selects the form of the matrix of add_mass: the consistent mass, the default, or for
    /// either lumped form the diagonal mass of add_lumped_mass.
    void set_lumping(Lumping policy) noexcept { lumping_ = policy; }
    /// Form of the matrix of add_mass.
    [[nodiscard]] Lumping lumping() const noexcept { return lumping_; }

    /// Consistent mass matrix M = ρ Σ_g w_g det J_g N_gᵀ N_g, with N the interpolation matrix
    /// of shape(); zero when ρ ≤ 0.
    Eigen::MatrixXd consistent_mass()
    {
        const auto n = ndof * num_nodes();
        Eigen::MatrixXd M_e = Eigen::MatrixXd::Zero(n, n);

        if (density_ <= 0.0)
            return M_e; // no mass if density not set

        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            auto ref_pt = geometry_->xi(gp);
            double w = geometry_->weight(gp);
            double Jdet = geometry_->measure_density(ref_pt);

            coord_type Xi{};
            for (std::size_t k = 0; k < dim; ++k)
                Xi[k] = ref_pt[k];

            auto N = shape(Xi); // dim × (ndof * num_nodes)
            M_e += density_ * w * Jdet * (N.transpose() * N);
        }
        return M_e;
    }

    /// Lumped mass: entry i is the diagonal mass of DOF i, by the rule of elem::detail::lump.
    ///
    /// It is the row sum Σ_j M_ij of consistent_mass() when every row sum of the element is
    /// positive, and the diagonal of consistent_mass() scaled to keep the mass of each direction
    /// otherwise, as at the corner nodes of a serendipity cell and of a quadratic simplex
    /// [Hughes2000_FEMlinearStaticDynamic]. Every entry is positive for a positive density.
    Eigen::VectorXd lumped_mass()
    {
        const Eigen::MatrixXd M_c = consistent_mass();
        return detail::lump(M_c, ndof);
    }

    /// Adds lumped_mass() into m at the DOFs of the element; nothing when ρ ≤ 0
    /// (elem::MassLumping).
    ///
    /// \param m  field of the degrees of freedom of the model [M]; the element adds into it
    void add_lumped_mass(petsc::DofField m)
    {
        if (density_ <= 0.0) {
            return;
        }
        const auto& indices = dofs_.indices();
        const Eigen::VectorXd m_e = lumped_mass();
        FALL_N_PETSC_CHECK(VecSetValues(m, static_cast<PetscInt>(indices.size()), indices.data(),
                                        m_e.data(), ADD_VALUES));
    }

    /// Adds the mass matrix in the form of lumping() into the global mass matrix M; nothing when
    /// it is zero.
    ///
    /// \param M  assembled PETSc mass matrix, not owned
    void add_mass(Mat M)
    {
        const auto& indices = dofs_.indices();
        Eigen::MatrixXd M_e = consistent_mass();
        if (is_lumped(lumping_)) {
            M_e = Eigen::MatrixXd{detail::lump(M_e, ndof).asDiagonal()};
        }
        if (M_e.isZero())
            return; // skip if no density
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(M, indices, M_e));
    }

    /// Adds into f the consistent nodal forces of a uniform force per volume, f_a = b ∫ N_a dV
    /// (elem::BodyLoadable).
    ///
    /// The volume is that of the reference configuration; a plane element uses the first two
    /// components of b and takes a unit thickness.
    ///
    /// \param b  force per volume in global axes [F/L³]
    /// \param f  field of the degrees of freedom of the model [F]; the element adds into it
    void add_body_force(const std::array<double, 3>& b, petsc::DofField f)
    {
        detail::add_body_force<dim>(*geometry_, 1.0, b, dofs_.indices(), f);
    }

    // ── Nonlinear element operations (FiniteElement interface) ────────────

    /// Adds internal_force(u_e) into f_local at the DOFs of the element.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param f_local  local PETSc vector of the internal forces, not owned
    void add_internal_force(petsc::DofField u_local, petsc::DofField f_local)
    {
        Eigen::VectorXd u_e = gather(u_local);
        Eigen::VectorXd f_e = internal_force(u_e);

        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(VecSetValues(f_local, static_cast<PetscInt>(indices.size()),
                                        indices.data(), f_e.data(), ADD_VALUES));
    }

    /// Adds K_T(u_e) into J_mat at the DOFs of the element.
    ///
    /// Small strain: K_T = ∫ Bᵀ D B dV, without K_σ. Total Lagrangian:
    /// K_T = ∫ B(F)ᵀ D B(F) dV + K_σ with K_σ = ∫ Gᵀ Ŝ G dV over the reference volume, where G
    /// maps δu to ∂δu/∂X and Ŝ holds one copy of S per displacement component
    /// [bathe2014_FiniteElementProcedures].
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param J_mat    assembled tangent (Jacobian) matrix, not owned
    void add_K_T(petsc::DofField u_local, Mat J_mat)
    {
        Eigen::VectorXd u_e = gather(u_local);
        Eigen::MatrixXd K_e = K_T(u_e);

        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(J_mat, indices, K_e));
    }

    /// Commits the converged configuration in u_local: at every integration point the material
    /// commits at the kinematic measures of the policy. When u_local has the bits of the
    /// displacement of the last residual or tangent, every point accepts the trial it holds
    /// and the element computes no kinematics. Otherwise each point commits at its measures,
    /// and one whose last trial was at them keeps it without evaluating its law again. The points keep no strain:
    /// the strain of the formulation (ε, E, e or the corotated ε) is read with a displacement,
    /// through material_points(u_local).
    void commit(petsc::DofField u_local)
    {
        // Points without internal variables have nothing to accept.
        if (!fall_n::mat::detail::points_have_memory(points_)) {
            return;
        }
        Eigen::VectorXd u_e = gather(u_local);

        // The displacement of the last residual or tangent: every point holds its trial.
        const bool at_trial = is_trial(u_e);
        has_trial_u_ = false;
        if (at_trial && fall_n::mat::detail::promote_points(points_)) {
            return;
        }

        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            const auto kin = point_kinematics(gp, u_e);
            auto constitutive_kin = fall_n::kin::make_measures<KinematicPolicy>(kin);
            (void)points_.commit(gp, constitutive_kin);
        }
    }

    /// Discards the trial of every material point, after a failed iteration or before a step
    /// is subdivided. It does not undo a commit.
    void revert()
    {
        has_trial_u_ = false;
        points_.revert();
    }

    /// Lists the accepted state of the element, for a checkpoint (elem::StateListing): the
    /// history of its material points.
    ///
    /// \param visit  callable that takes the fields
    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(points_);
    }

    /// Takes the committed history of another element of this type (elem::HistoryTaking), and
    /// discards the trial. The points keep the law of this element when they take internal
    /// variables, and a set of sections is copied with its laws.
    ///
    /// \param other  element that gives its history, on a cell of any domain
    /// \return false when the points differ in number or in kind; nothing has then changed
    /// \throws fall_n::Error of kind usage when the laws keep variables of different types
    [[nodiscard]] bool take_history(const Continuum& other)
    {
        if (!detail::take_history(points_, other.points_)) {
            return false;
        }
        has_trial_u_ = false;
        return true;
    }

    /// Replaces the internal variables of the material point at integration point gp, for the
    /// transfer of history between scales (FE²).
    ///
    /// \param gp     integration point index, 0-based; gp < num_points() (not checked)
    /// \param alpha  reference to an object of the law's variables_type, not owned
    /// \throws fall_n::Error of kind unsupported when the law has no injection route
    void set_variables(std::size_t gp, fall_n::mat::AnyRef alpha)
    {
        has_trial_u_ = false;
        points_.set_variables(gp, alpha);
    }

    /// Replaces the internal variables of every material point g with alphas[g].
    ///
    /// \param alphas  one reference per integration point, in rule order, not owned;
    ///                alphas.size() ≥ num_points() (not checked)
    /// \throws fall_n::Error of kind unsupported when a law has no injection route
    void set_variables(const std::vector<fall_n::mat::AnyRef>& alphas)
    {
        has_trial_u_ = false;
        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            points_.set_variables(gp, alphas[gp]);
        }
    }

    /// True when the element has material points and every one accepts set_variables.
    [[nodiscard]] bool takes_variables() const
    {
        const std::size_t n = points_.num_points();
        for (std::size_t gp = 0; gp < n; ++gp) {
            if (!fall_n::mat::detail::point_takes_variables(points_, gp)) {
                return false;
            }
        }
        return n > 0;
    }

    // =================================== Solution manipulation =====================================

    /// Element DOFs read from model.displacement() at the DOF indices of the nodes.
    ///
    /// \param model  object whose displacement() returns a PETSc vector in the layout that
    ///               the DOF indices address
    auto dof_values(const auto& model)
    {
        const auto& indices = dofs_.indices();
        std::vector<PetscScalar> u(indices.size());
        FALL_N_PETSC_CHECK(VecGetValues(model.displacement(), static_cast<PetscInt>(indices.size()),
                                        indices.data(), u.data()));
        return u;
    };

    /// Strain of the formulation at natural coordinates X for the displacement of model,
    /// from the kinematics of the policy (linear or nonlinear).
    ///
    /// \param X      natural coordinates ξ [-]
    /// \param model  object whose displacement() returns a PETSc vector in the layout that
    ///               the DOF indices address
    auto compute_strain(const coord_type& X, const auto& model)
    {
        typename Space::strain_type e_h;
        using EigenMap = Eigen::Map<Eigen::Vector<double, Eigen::Dynamic>>;

        std::ranges::contiguous_range auto u = dof_values(model);
        EigenMap u_h(u.data(), static_cast<Eigen::Index>(u.size()));

        // Kinematics of the policy, linear or nonlinear.
        auto kin =
            evaluate(fall_n::kin::material_gradients<dim>(geometry_, num_nodes(), X), X, u_h);
        auto constitutive_kin = fall_n::kin::make_measures<KinematicPolicy>(kin);
        e_h = fall_n::mat::make_strain<strain_type>(constitutive_kin);

        return e_h;
    };

    // ================================= Constructors and Destructor =================================

    /// An element needs a cell.
    Continuum() = delete;
    /// Element whose points are those of a material, one per integration point of the cell.
    ///
    /// \tparam MaterialType  a mat::TypedMaterial that makes points of PointsType: a Material
    ///                       for the default points, or a mat::LawMaterial for typed ones
    /// \param geometry  cell of the element, not owned; it must outlive the element
    /// \param material  material of the element; the host of its points is the cell
    /// \throws fall_n::Error of kind usage when the cell has not placed its integration points
    template <fall_n::mat::TypedMaterial MaterialType>
        requires std::same_as<fall_n::mat::PointsOf<MaterialType>, PointsType>
    Continuum(fall_n::mesh::Cell<dim>* geometry, const MaterialType& material)
        : geometry_{geometry},
          points_{material.points(placed_points(geometry), fall_n::mat::AnyRef::from(*geometry))}
    {
    }

    /// Element whose points are of different materials, one Material per integration point.
    ///
    /// \param geometry   cell of the element, not owned; it must outlive the element
    /// \param per_point  the material of each integration point, in rule order
    /// \throws fall_n::Error of kind usage when the cell has not placed its integration points
    ///         or the list does not have one material per point
    Continuum(fall_n::mesh::Cell<dim>* geometry, std::vector<material_type> per_point)
        requires std::same_as<PointsType, fall_n::mat::Block<Space>>
        : geometry_{geometry}, points_{mixed(geometry, std::move(per_point))}
    {
    }

    /// Destroys the material points; the cell is not touched.
    ~Continuum() = default;
};

} // namespace fall_n::elem
