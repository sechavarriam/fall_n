// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::Truss, the 2- or 3-node bar element in 2D or 3D with one uniaxial law per integration
/// point, the axial strain of a kinematic formulation (kin::truss::Formulation), consistent
/// mass, views of its material points and PointRecord export; with the per-point kinematic
/// record Truss::PointState.

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <format>
#include <span>
#include <string_view>
#include <utility>
#include <vector>
#include <string>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/FiniteElement.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/gauss/Legendre.hh>

#include <fall_n/kin/truss/Formulation.hh>
#include <fall_n/kin/truss/SmallStrain.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/elem/HostedPoint.hh>
#include <fall_n/elem/PointRecord.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/detail/point_reads.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/elem/detail/NodeFields.hh>
#include <fall_n/elem/detail/take_history.hh>
#include <fall_n/elem/detail/body_force.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::elem {

/// Bar element of constant cross-section area A on an isoparametric line cell; models
/// FiniteElement.
///
/// Every node carries Dim translational DOFs. At an integration point, with the unit tangent
/// t = J/‖J‖ of the reference axis, dN_I/ds = (dN_I/dξ)/‖J‖ and the axial derivative of the
/// displacement g = Σ_I (dN_I/ds) u_I, the default formulation kin::truss::SmallStrain gives the
/// axial small strain and the row of B of node I
///     ε = t · g,   B_I = (dN_I/ds) tᵀ.
/// With dV_g = w_g ‖J(ξ_g)‖ (a length) and the uniaxial law returning σ and E_t = dσ/dε at ε,
///     f   = Σ_g A σ_g dV_g Bᵀ,
///     K_T = Σ_g A E_t,g dV_g BᵀB.
/// A formulation that is not linear follows the motion exactly: with the current tangent
/// a = t + g, the stretch λ = ‖a‖ and the current direction n = a/λ, it gives the strain s(λ)
/// that the law reads, the row B_I = s′ (dN_I/ds) nᵀ and the geometric stiffness of
/// kin::truss::Measure. The bar then holds under any displacement and rotation, for space
/// trusses, cables and snap-through. Its law works in mat::Uniaxial (space_type),
/// whose dimension is not the spatial dimension Dim of the element (dim), so a Model of trusses
/// takes its dimension from dim.
///
/// The element keeps its material points in one set, PointsType. The residual evaluates each
/// point once and the point keeps that trial, the Jacobian takes its tangent from the trial, and
/// a commit at the displacement of the last evaluation accepts the trials without evaluating a
/// law. The points store no strain: it is the kinematics of the element.
///
/// \tparam Dim              spatial dimension, 2 or 3 (checked at compile time)
/// \tparam NNodes           number of nodes of the line cell, 2 or 3 (checked at compile time)
/// \tparam KinematicPolicy  formulation of the axial strain, a kin::truss::Formulation
///                          (default kin::truss::SmallStrain)
/// \tparam PointsType       set that keeps the material points, a mat::MaterialPoints of
///                          mat::Uniaxial (default mat::Block<mat::Uniaxial>, which erases the
///                          law)
template <std::size_t Dim = 3,
          std::size_t NNodes = 2,
          fall_n::kin::truss::Formulation KinematicPolicy = fall_n::kin::truss::SmallStrain,
          fall_n::mat::MaterialPoints<fall_n::mat::Uniaxial> PointsType =
              fall_n::mat::Block<fall_n::mat::Uniaxial>>
class Truss {
    // The element supports planar and spatial models with linear or quadratic lines.
    static_assert(Dim == 2 || Dim == 3, "elem::Truss supports 2D or 3D space");
    static_assert(NNodes == 2 || NNodes == 3,
                  "elem::Truss supports 2-node and 3-node interpolation");

public:
    /// Constitutive space of the law of the bar, mat::Uniaxial.
    using space_type = fall_n::mat::Uniaxial;
    /// Kinematic formulation of the element, KinematicPolicy.
    using kinematics_type = KinematicPolicy;
    /// Set that keeps the material points of the element.
    using points_type = PointsType;
    /// View of one material point of the element at a displacement, placed at an integration
    /// point of the cell.
    using point_type = HostedPoint<PointsType, Dim>;
    /// Spatial dimension Dim of the cell and of the model.
    static constexpr std::size_t dim = Dim;
    /// Translational DOFs per node, one per spatial direction: Dim.
    static constexpr std::size_t ndof = Dim;

private:
    /// Number of nodes NNodes.
    static constexpr std::size_t num_nodes_ = NNodes;
    /// DOFs of the element, Dim translations per node.
    static constexpr std::size_t num_dofs = num_nodes_ * Dim;
    /// num_dofs as an int, for the fixed sizes of Eigen.
    static constexpr int num_dofs_int = static_cast<int>(num_dofs);

    /// Strain–displacement row B, 1 × num_dofs [1/L].
    using strain_matrix_type = Eigen::Matrix<double, 1, num_dofs_int>;
    /// Element stiffness or mass matrix, num_dofs × num_dofs.
    using matrix_type = Eigen::Matrix<double, num_dofs_int, num_dofs_int>;
    /// Element displacement or force vector, num_dofs entries.
    using vector_type = Eigen::Matrix<double, num_dofs_int, 1>;
    /// Vector of the space, Dim entries: a tangent or a direction of the axis.
    using axis_type = Eigen::Matrix<double, static_cast<int>(Dim), 1>;
    /// Dim × Dim block between the translations of two nodes.
    using block_type = Eigen::Matrix<double, static_cast<int>(Dim), static_cast<int>(Dim)>;

    /// Kinematic state of one integration point for given element displacements.
    struct PointState {
        /// Row B of the variation of the strain of the formulation, δs = B δu_e [1/L].
        strain_matrix_type B = strain_matrix_type::Zero();
        /// Derivatives dN_I/ds of the shape functions along the reference axis [1/L].
        std::array<double, num_nodes_> dN_ds{};
        /// Strain of the formulation, the one that the law reads [-]: the axial small strain ε
        /// by default.
        double eps = 0.0;
        /// c, which turns the stress of the law into the stress conjugate to the strain per
        /// unit reference area; 1 unless the formulation says otherwise.
        double stress_factor = 1.0;
        /// (c s′)′ n nᵀ + (c s′/λ)(I − n nᵀ), what the stress of the law multiplies in the
        /// tangent: the geometric stiffness and the change of c. Zero for a linear formulation.
        block_type second = block_type::Zero();
        /// Length density det J = ‖J(ξ)‖ = ds/dξ of the reference axis [L].
        double detJ = 0.0;
        /// Weight w of the quadrature rule [-].
        double w = 0.0;
        /// Length element w det J of the point [L].
        double dV = 0.0;
    };

    /// Line cell of the element: nodes, DOFs, shape functions and quadrature rule. Non-owning.
    fall_n::mesh::Cell<Dim>* geometry_{};
    /// The material points of the element, one per integration point in rule order, with their
    /// state.
    PointsType points_;
    /// Displacements u_e of the last evaluation of every point, the key of their trials.
    vector_type trial_u_ = vector_type::Zero();
    /// Whether trial_u_ is the displacement of the trial that every point holds.
    bool has_trial_u_{false};
    /// Cross-section area A [L²].
    double area_{0.0};
    /// Reference length L = Σ_g w_g ‖J(ξ_g)‖ [L].
    double reference_length_{0.0};
    /// Mass density ρ [F·T²/L⁴]; zero means that the element has no mass.
    double density_{0.0};
    Lumping lumping_{Lumping::consistent}; ///< form of the matrix of add_mass

    /// Unknowns of the element: on each node, its displacement.
    detail::NodeFields<Displacement<Dim>> dofs_{};

    /// Checks the cell: present, of topological dimension 1, with NNodes nodes and at least
    /// one integration point.
    ///
    /// \throws fall_n::Error of kind usage when a check fails
    void check_cell() const
    {
        if (geometry_ == nullptr) {
            throw Error{ErrorKind::usage, "fall_n::elem::Truss: requires a valid geometry."};
        }
        if (geometry_->tdim() != 1) {
            throw Error{ErrorKind::usage,
                        "fall_n::elem::Truss: requires a one-dimensional geometry."};
        }
        if (geometry_->num_nodes() != num_nodes_) {
            throw Error{ErrorKind::usage, "fall_n::elem::Truss: geometry/node-count mismatch."};
        }
        if (geometry_->num_points() == 0) {
            throw Error{ErrorKind::usage,
                        "fall_n::elem::Truss: requires at least one integration point."};
        }
    }

    /// Records u_e as the displacement of the trial of every point.
    void keep_trial(const vector_type& u_e)
    {
        if (fall_n::mat::detail::points_have_memory(points_)) {
            trial_u_ = u_e;
            has_trial_u_ = true;
        }
    }

    /// Whether u_e has the bits of the displacement of the trials.
    [[nodiscard]] bool is_trial(const vector_type& u_e) const noexcept
    {
        return has_trial_u_ &&
               std::memcmp(u_e.data(), trial_u_.data(), num_dofs * sizeof(double)) == 0;
    }

    /// \throws fall_n::DomainError when the law of a point has no solution
    static void require_solution(fall_n::mat::LawStatus status)
    {
        if (status == fall_n::mat::LawStatus::no_solution) {
            throw DomainError{"fall_n::elem::Truss: the law of a material point has no solution "
                              "at the strain of this iteration"};
        }
    }

    /// Internal force of the element displacements u_e. Each point keeps the trial of this
    /// evaluation.
    [[nodiscard]] vector_type force_fixed(const vector_type& u_e)
    {
        has_trial_u_ = false;
        vector_type f_e = vector_type::Zero();
        for (std::size_t gp = 0; gp < points_.num_points(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            fall_n::mat::Stress<1> sigma;
            require_solution(points_.respond(gp, fall_n::mat::Strain<1>{state.eps}, sigma));
            if constexpr (KinematicPolicy::is_linear) {
                f_e += (area_ * state.dV * sigma.components()) * state.B.transpose();
            } else {
                f_e += (area_ * state.dV * state.stress_factor * sigma.components()) *
                       state.B.transpose();
            }
        }
        keep_trial(u_e);
        return f_e;
    }

    /// Tangent of the element displacements u_e. A point that holds the trial of u_e gives its
    /// tangent from it. A formulation that is not linear also needs the stress of the point, for
    /// the geometric stiffness, and evaluates the law for both.
    [[nodiscard]] matrix_type tangent_fixed(const vector_type& u_e)
    {
        has_trial_u_ = false;
        matrix_type K_e = matrix_type::Zero();
        for (std::size_t gp = 0; gp < points_.num_points(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            fall_n::mat::SpaceTangent<fall_n::mat::Uniaxial> C;
            if constexpr (KinematicPolicy::is_linear) {
                require_solution(points_.linearize(gp, fall_n::mat::Strain<1>{state.eps}, C));
                const double Et = C(0, 0);
                K_e += (area_ * state.dV * Et) * (state.B.transpose() * state.B);
            } else {
                fall_n::mat::Stress<1> sigma;
                require_solution(points_.respond(gp, fall_n::mat::Strain<1>{state.eps}, sigma, &C));
                const double stress = sigma.components();
                // c E_t on the row of the strain, and what the stress multiplies between the
                // translations of every pair of nodes.
                K_e += (area_ * state.dV * state.stress_factor * C(0, 0)) *
                       (state.B.transpose() * state.B);
                const double conjugate = area_ * state.dV * stress;
                for (std::size_t a = 0; a < num_nodes_; ++a) {
                    for (std::size_t b = 0; b < num_nodes_; ++b) {
                        K_e.template block<static_cast<int>(Dim), static_cast<int>(Dim)>(
                            static_cast<Eigen::Index>(a * Dim),
                            static_cast<Eigen::Index>(b * Dim)) +=
                            (conjugate * state.dN_ds[a] * state.dN_ds[b]) * state.second;
                    }
                }
            }
        }
        keep_trial(u_e);
        return K_e;
    }

    /// Sets reference_length_ to Σ_g w_g ‖J(ξ_g)‖, the length of the axis by the rule of the
    /// cell.
    void measure_length()
    {
        reference_length_ = 0.0;
        for (std::size_t gp = 0; gp < geometry_->num_points(); ++gp) {
            const auto xi = geometry_->xi(gp);
            reference_length_ += geometry_->weight(gp) * geometry_->measure_density(xi);
        }
    }

    /// Throws unless the element vector u_e_dyn has num_dofs entries.
    ///
    /// \param call     name of the member that received the vector, for the message
    /// \param u_e_dyn  element vector
    /// \throws fall_n::Error of kind usage when the size differs from num_dofs
    static void require_element_size(std::string_view call, const Eigen::VectorXd& u_e_dyn)
    {
        if (u_e_dyn.size() != num_dofs_int) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::elem::Truss::{}: requires an element vector with the "
                                    "exact truss DOF count.",
                                    call)};
        }
    }

    /// Element displacements u_e [L] read from a local PETSc vector, as a fixed-size vector.
    ///
    /// \param u_local  local (ghosted) PETSc vector of the model DOFs, not owned
    [[nodiscard]] vector_type gather_fixed(petsc::DofField u_local) const
    {
        const auto& indices = dofs_.indices();
        vector_type u_e = vector_type::Zero();
        FALL_N_PETSC_CHECK(
            VecGetValues(u_local, static_cast<PetscInt>(num_dofs), indices.data(), u_e.data()));
        return u_e;
    }

    /// Kinematic state of integration point gp for the element displacements u_e: weight,
    /// det J, dV, dN/ds, the strain of the formulation and its row B (see the class comment).
    ///
    /// \throws fall_n::Error of kind usage when the Jacobian has no column, and of kind input
    ///         when ‖J‖ ≤ 1e-14 [L], an absolute threshold below which the axis is degenerate
    /// \throws fall_n::DomainError when a formulation that is not linear finds the axis
    ///         collapsed to a point, a stretch λ ≤ 1e-12
    [[nodiscard]] PointState evaluate_point(std::size_t gp, const vector_type& u_e) const
    {
        PointState state{};
        const auto xi = geometry_->xi(gp);
        state.w = geometry_->weight(gp);
        state.detJ = geometry_->measure_density(xi);
        state.dV = state.w * state.detJ;

        const auto jacobian = geometry_->jacobian(xi);
        if (jacobian.cols() < 1) {
            throw Error{ErrorKind::usage,
                        "fall_n::elem::Truss: Jacobian does not expose a line tangent."};
        }

        axis_type tangent = jacobian.col(0);
        const double tangent_norm = tangent.norm();
        if (tangent_norm <= 1.0e-14) {
            throw Error{ErrorKind::input,
                        "fall_n::elem::Truss: encountered a degenerate line geometry."};
        }
        tangent /= tangent_norm;

        // g = Σ_I (dN_I/ds) u_I, the derivative of the displacement along the axis.
        axis_type gradient = axis_type::Zero();

        for (std::size_t node = 0; node < num_nodes_; ++node) {
            const double dN_ds = geometry_->shape_derivative(node, 0, xi) / tangent_norm;
            state.dN_ds[node] = dN_ds;
            for (std::size_t c = 0; c < Dim; ++c) {
                gradient[static_cast<Eigen::Index>(c)] +=
                    dN_ds * u_e[static_cast<Eigen::Index>(node * Dim + c)];
            }
        }

        if constexpr (KinematicPolicy::is_linear) {
            // ∂ε/∂u_I = (dN_I/ds) t.
            for (std::size_t node = 0; node < num_nodes_; ++node) {
                const double dN_ds = state.dN_ds[node];
                for (std::size_t c = 0; c < Dim; ++c) {
                    state.B[static_cast<Eigen::Index>(node * Dim + c)] =
                        dN_ds * tangent[static_cast<Eigen::Index>(c)];
                }
            }

            state.eps = tangent.dot(gradient);
        } else {
            // Current tangent a = t + g, stretch λ = ‖a‖ and current direction n = a/λ.
            const axis_type current = tangent + gradient;
            const double stretch = current.norm();
            // Written so that a stretch that is not a number stops here too.
            if (!(stretch > 1.0e-12)) {
                throw DomainError{"fall_n::elem::Truss: the axis of the bar has collapsed to a "
                                  "point at the displacement of this iteration"};
            }
            const axis_type direction = current / stretch;
            // q = ½(λ² − 1) from the displacement gradient: the square of λ minus one would
            // lose the digits of a small strain.
            const fall_n::kin::truss::Stretch at{
                .lambda = stretch, .green = tangent.dot(gradient) + 0.5 * gradient.squaredNorm()};
            const fall_n::kin::truss::Measure measure = KinematicPolicy::measure(at);

            // δs = s′ n · δg, so ∂s/∂u_I = s′ (dN_I/ds) n.
            for (std::size_t node = 0; node < num_nodes_; ++node) {
                const double dN_ds = state.dN_ds[node];
                for (std::size_t c = 0; c < Dim; ++c) {
                    state.B[static_cast<Eigen::Index>(node * Dim + c)] =
                        measure.slope * dN_ds * direction[static_cast<Eigen::Index>(c)];
                }
            }

            state.eps = measure.strain;
            state.stress_factor = measure.stress_factor;
            // The axial force over σ A is c s′. Its change with λ acts along n and the turn
            // of n across it.
            const double pull = measure.stress_factor * measure.slope;
            const double pull_rate =
                measure.stress_factor * measure.curvature + measure.factor_slope * measure.slope;
            const block_type along = direction * direction.transpose();
            state.second = pull_rate * along + (pull / stretch) * (block_type::Identity() - along);
        }
        return state;
    }

    /// Commits every point at the axial strain of u_e. When u_e is the displacement of the
    /// last evaluation of every point, their trials are accepted and no law is evaluated.
    /// Points without internal variables have nothing to commit.
    void commit_fixed(const vector_type& u_e)
    {
        if (!fall_n::mat::detail::points_have_memory(points_)) {
            return;
        }
        const bool at_trial = is_trial(u_e);
        has_trial_u_ = false;
        if (at_trial && fall_n::mat::detail::promote_points(points_)) {
            return;
        }
        for (std::size_t gp = 0; gp < points_.num_points(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            (void)points_.commit(gp, fall_n::mat::Strain<1>{state.eps});
        }
    }

    /// One PointRecord per integration point for u_e: six strain and six stress components
    /// with the axial value first and zeros after it, and the internal fields of the law.
    ///
    /// The stress is the law's response at the strain of u_e with the committed internal
    /// variables. A record holds its data by value, so it does not depend on the state of the
    /// law.
    [[nodiscard]] std::vector<PointRecord> fields_fixed(const vector_type& u_e) const
    {
        std::vector<PointRecord> records;
        records.reserve(points_.num_points());
        fall_n::mat::FieldSink scratch;
        for (std::size_t gp = 0; gp < points_.num_points(); ++gp) {
            const auto state = evaluate_point(gp, u_e);
            const auto sigma = points_.stress(gp, fall_n::mat::Strain<1>{state.eps});

            PointRecord rec;
            rec.strain = {state.eps, 0.0, 0.0, 0.0, 0.0, 0.0};
            rec.stress = {sigma.components(), 0.0, 0.0, 0.0, 0.0, 0.0};
            fall_n::mat::detail::point_record_fields(points_, gp, scratch, rec.fields, rec.extra);
            records.push_back(std::move(rec));
        }
        return records;
    }

public:
    /// Builds the bar on a line cell with one material point per integration point.
    ///
    /// \tparam MaterialType  a mat::TypedMaterial that makes points of PointsType: a
    ///                       Material<mat::Uniaxial> for the default set
    /// \param geometry  line cell with NNodes nodes, not owned; it must outlive the element
    /// \param material  material of the bar, which the element asks for its points
    /// \param area      cross-section area A [L²]
    /// \throws fall_n::Error of kind usage when the cell is null, not a line, has another node
    ///         count or no integration point
    template <fall_n::mat::TypedMaterial MaterialType>
        requires std::same_as<fall_n::mat::PointsOf<MaterialType>, PointsType>
    Truss(fall_n::mesh::Cell<Dim>* geometry, const MaterialType& material, double area)
        : geometry_{geometry},
          points_{
              (check_cell(),
               material.points(geometry_->num_points(), fall_n::mat::AnyRef::from(*geometry_)))},
          area_{area}
    {
        measure_length();
    }

    /// A bar needs a cell, a material and an area.
    Truss() = delete;
    /// Destroys the points; the cell is not touched.
    ~Truss() = default;

    /// Number of nodes, NNodes.
    [[nodiscard]] constexpr std::size_t num_nodes() const noexcept { return num_nodes_; }

    /// Number of integration points of the cell's rule.
    [[nodiscard]] std::size_t num_points() const noexcept { return geometry_->num_points(); }

    /// DMPlex point id of the cell.
    [[nodiscard]] PetscInt plex_id() const noexcept { return geometry_->plex_id(); }

    /// Line cell of the element.
    [[nodiscard]] const auto& geometry() const noexcept { return *geometry_; }
    /// Cross-section area A [L²].
    [[nodiscard]] double area() const noexcept { return area_; }
    /// Reference length L of the axis [L].
    [[nodiscard]] double length() const noexcept { return reference_length_; }

    /// The material points of the element, one per integration point in rule order: their
    /// state and their verbs.
    [[nodiscard]] const PointsType& points() const noexcept { return points_; }

    /// The material points of the element, to drive them outside the element. After this call
    /// a commit does not take their trials for those of the last evaluation of the element.
    [[nodiscard]] PointsType& points() noexcept
    {
        has_trial_u_ = false;
        return points_;
    }

    /// View of the material point of integration point i at the element displacements
    /// u_e_dyn, with the strain of the formulation there.
    ///
    /// \param i        integration point index, 0-based; i < num_points() (not checked)
    /// \param u_e_dyn  displacements of the nodes of the element, in its order
    /// \throws fall_n::Error of kind usage when u_e_dyn does not have num_dofs entries, or when
    ///         the cell has no integration point placed at i (a domain that was not built)
    [[nodiscard]] point_type material_point(std::size_t i, const Eigen::VectorXd& u_e_dyn) const
    {
        require_element_size("material_point", u_e_dyn);
        if (i >= geometry_->integration_points().size()) {
            throw Error{ErrorKind::usage,
                        "fall_n::elem::Truss::material_point: the cell has no integration "
                        "point placed for this index; call Domain::build() before reading "
                        "the points"};
        }
        const vector_type u_e = u_e_dyn;
        return point_type{points_, i, geometry_->integration_points()[i],
                          fall_n::mat::Strain<1>{evaluate_point(i, u_e).eps}};
    }

    /// The material points at the element displacements u_e_dyn, as a range of views in rule
    /// order.
    ///
    /// \param u_e_dyn  displacements of the nodes of the element, in its order
    [[nodiscard]] HostedPoints<Truss> material_points(Eigen::VectorXd u_e_dyn) const
    {
        return HostedPoints<Truss>{*this, std::move(u_e_dyn)};
    }

    /// The material points at the displacement u_local of the model.
    ///
    /// \param u_local  local (ghosted) PETSc vector of the model DOFs, not owned
    [[nodiscard]] HostedPoints<Truss> material_points(petsc::DofField u_local) const
    {
        return HostedPoints<Truss>{*this, gather(u_local)};
    }

    /// Cell of the element, not owned.
    [[nodiscard]] constexpr auto cell() const noexcept { return geometry_; }

    /// Name of the physical group of the cell; empty when it belongs to none.
    [[nodiscard]] const std::string& group() const noexcept { return geometry_->group(); }

    /// True when the cell belongs to a physical group.
    [[nodiscard]] bool has_group() const noexcept { return geometry_->has_group(); }

    /// Element displacements u_e [L] read from a local PETSc vector, in node order.
    ///
    /// \param u_local  local (ghosted) PETSc vector of the model DOFs, not owned
    [[nodiscard]] Eigen::VectorXd gather(petsc::DofField u_local) const
    {
        const auto u_e_fixed = gather_fixed(u_local);
        Eigen::VectorXd u_e(num_dofs);
        u_e = u_e_fixed;
        return u_e;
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

    /// Adds the linear stiffness K = Σ_g A E₀ dV_g BᵀB at u = 0 into K, with the tangent E₀
    /// of the virgin law; no K_σ. Every formulation gives the same B there.
    ///
    /// \param K  assembled PETSc matrix, not owned
    void add_K(Mat K)
    {
        const auto& indices = dofs_.indices();
        matrix_type K_e = matrix_type::Zero();

        for (std::size_t gp = 0; gp < points_.num_points(); ++gp) {
            const auto state = evaluate_point(gp, vector_type::Zero());
            const double E = fall_n::mat::detail::point_initial_tangent(points_, gp)(0, 0);
            K_e += (area_ * state.dV * E) * (state.B.transpose() * state.B);
        }

        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(K, indices, K_e));
    }

    /// Adds the geometric stiffness K_σ = Σ_g N_g dV_g N′ᵀ H N′ of the bar into K, with the
    /// axial force N = A E₀ B u_e of the linear solution (elem::GeometricAssembling).
    ///
    /// It is the initial-stress stiffness of a linearized buckling analysis: the stress is the
    /// linear one of u, from the tangent D₀ of the virgin material, on the reference
    /// configuration, so K_σ is proportional to u and no material point is evaluated.
    /// H is what the stress multiplies in the tangent of the formulation at u = 0: I for the
    /// Green-Lagrange strain, and I − t tᵀ, the turn of the axis t, for the engineering strain
    /// of the corotational formulation and for the linear one.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param K        assembled PETSc matrix, not owned
    void add_K_sigma(petsc::DofField u_local, Mat K)
    {
        const vector_type u_e = gather_fixed(u_local);
        matrix_type K_e = matrix_type::Zero();
        for (std::size_t gp = 0; gp < points_.num_points(); ++gp) {
            const auto state = evaluate_point(gp, vector_type::Zero());
            const double E = fall_n::mat::detail::point_initial_tangent(points_, gp)(0, 0);
            const double force = area_ * E * (state.B * u_e)(0, 0);
            block_type turn = state.second;
            if constexpr (KinematicPolicy::is_linear) {
                const axis_type axis = geometry_->jacobian(geometry_->xi(gp)).col(0).normalized();
                turn = block_type::Identity() - axis * axis.transpose();
            }
            for (std::size_t a = 0; a < num_nodes_; ++a) {
                for (std::size_t b = 0; b < num_nodes_; ++b) {
                    K_e.template block<static_cast<int>(Dim), static_cast<int>(Dim)>(
                        static_cast<Eigen::Index>(a * Dim), static_cast<Eigen::Index>(b * Dim)) +=
                        (force * state.dV * state.dN_ds[a] * state.dN_ds[b]) * turn;
                }
            }
        }
        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(K, indices, K_e));
    }

    /// Adds the internal force f = Σ_g A σ_g dV_g Bᵀ of the displacements in u_local into
    /// f_local, with the committed internal variables of the laws. A formulation that is not
    /// linear uses its strain, its row B and the stress conjugate to them.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param f_local  local PETSc vector of the internal forces, not owned
    void add_internal_force(petsc::DofField u_local, petsc::DofField f_local)
    {
        const vector_type u_e = gather_fixed(u_local);
        const vector_type f_e = force_fixed(u_e);

        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(VecSetValues(f_local, static_cast<PetscInt>(num_dofs), indices.data(),
                                        f_e.data(), ADD_VALUES));
    }

    /// Internal force f = Σ_g A σ_g dV_g Bᵀ for the element displacements u_e_dyn [F].
    ///
    /// \return  f, with num_dofs entries
    /// \throws fall_n::Error of kind usage when u_e_dyn does not have num_dofs entries
    [[nodiscard]] Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e_dyn)
    {
        require_element_size("internal_force", u_e_dyn);

        const vector_type u_e = u_e_dyn;
        const vector_type f_e = force_fixed(u_e);

        Eigen::VectorXd out(num_dofs);
        out = f_e;
        return out;
    }

    /// Adds the tangent K_T = Σ_g A E_t,g dV_g BᵀB of the displacements in u_local into
    /// K. A formulation that is not linear adds its geometric stiffness.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \param K        assembled tangent (Jacobian) matrix, not owned
    void add_K_T(petsc::DofField u_local, Mat K)
    {
        const vector_type u_e = gather_fixed(u_local);
        const matrix_type K_e = tangent_fixed(u_e);

        const auto& indices = dofs_.indices();
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(K, indices, K_e));
    }

    /// Tangent K_T = Σ_g A E_t,g dV_g BᵀB for the element displacements u_e_dyn.
    ///
    /// \return  K_T, num_dofs × num_dofs
    /// \throws fall_n::Error of kind usage when u_e_dyn does not have num_dofs entries
    [[nodiscard]] Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e_dyn)
    {
        require_element_size("K_T", u_e_dyn);

        const vector_type u_e = u_e_dyn;
        const matrix_type K_e = tangent_fixed(u_e);

        Eigen::MatrixXd out(num_dofs, num_dofs);
        out = K_e;
        return out;
    }

    /// Global DOF indices of the element in node order, for callers that assemble the results
    /// of internal_force and K_T themselves.
    ///
    /// \throws fall_n::Error of kind usage before index_dofs(), which Model::setup() calls
    [[nodiscard]] const std::vector<PetscInt>& dofs() const { return dofs_.indices(); }

    /// Commits every law at the axial strain of the converged displacements in u_local.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    void commit(petsc::DofField u_local)
    {
        const vector_type u_e = gather_fixed(u_local);
        commit_fixed(u_e);
    }

    /// Commits every law at the axial strain of the element displacements u_e_dyn.
    ///
    /// \throws fall_n::Error of kind usage when u_e_dyn does not have num_dofs entries
    void commit(const Eigen::VectorXd& u_e_dyn)
    {
        require_element_size("commit", u_e_dyn);
        const vector_type u_e = u_e_dyn;
        commit_fixed(u_e);
    }

    /// Discards the trial of every point. It does not undo a commit.
    void revert()
    {
        points_.revert();
        has_trial_u_ = false;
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
    [[nodiscard]] bool take_history(const Truss& other)
    {
        if (!detail::take_history(points_, other.points_)) {
            return false;
        }
        has_trial_u_ = false;
        return true;
    }

    /// Replaces the internal variables of every point with the object that alpha refers to,
    /// the same at every integration point (transfer of history between scales, FE²).
    ///
    /// \param alpha  reference to an object of the law's variables_type, not owned
    /// \throws fall_n::Error of kind unsupported when a law has no injection route
    void set_variables(fall_n::mat::AnyRef alpha)
    {
        has_trial_u_ = false;
        for (std::size_t gp = 0; gp < points_.num_points(); ++gp) {
            points_.set_variables(gp, alpha);
        }
    }

    /// True when the element has points and every point accepts set_variables.
    [[nodiscard]] bool takes_variables() const noexcept
    {
        if (points_.num_points() == 0) {
            return false;
        }
        for (std::size_t gp = 0; gp < points_.num_points(); ++gp) {
            if (!fall_n::mat::detail::point_takes_variables(points_, gp)) {
                return false;
            }
        }
        return true;
    }

    /// One PointRecord per integration point for the displacements in u_local, see
    /// fields_fixed.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    [[nodiscard]] std::vector<PointRecord> fields(petsc::DofField u_local) const
    {
        const vector_type u_e = gather_fixed(u_local);
        return fields_fixed(u_e);
    }

    /// One PointRecord per integration point for the element displacements u_e_dyn, see
    /// fields_fixed.
    ///
    /// \throws fall_n::Error of kind usage when u_e_dyn does not have num_dofs entries
    [[nodiscard]] std::vector<PointRecord> fields(const Eigen::VectorXd& u_e_dyn) const
    {
        if (u_e_dyn.size() != num_dofs_int) {
            throw Error{
                ErrorKind::usage,
                "fall_n::elem::Truss::fields: requires an element vector with the exact truss DOF "
                "count."};
        }
        const vector_type u_e = u_e_dyn;
        return fields_fixed(u_e);
    }

    /// Sets the mass density ρ [F·T²/L⁴].
    void set_density(double rho) noexcept { density_ = rho; }
    /// Mass density ρ [F·T²/L⁴].
    [[nodiscard]] double density() const noexcept { return density_; }

    /// Selects the form of the matrix of add_mass: the consistent mass, the default, or for
    /// either lumped form the diagonal mass of add_lumped_mass.
    void set_lumping(Lumping policy) noexcept { lumping_ = policy; }
    /// Form of the matrix of add_mass.
    [[nodiscard]] Lumping lumping() const noexcept { return lumping_; }

    /// Consistent mass M_IJ = ρ A Σ_g w_g ‖J(ξ_g)‖ N_I N_J I of the element [F·T²/L]; zero
    /// when ρ ≤ 0.
    ///
    /// A Gauss–Legendre rule integrates N_I N_J of a straight bar exactly with NNodes or more
    /// points: the sum uses the rule of the cell when it has that many, and the NNodes-point
    /// Gauss–Legendre rule otherwise, so a reduced stiffness rule still gives a full-rank mass.
    [[nodiscard]] matrix_type consistent_mass() const
    {
        matrix_type M_e = matrix_type::Zero();
        if (density_ <= 0.0) {
            return M_e;
        }

        using MassRule = fall_n::gauss::Legendre<NNodes>;
        const bool cell_rule = geometry_->num_points() >= MassRule::num_points;
        const auto point_count = cell_rule ? geometry_->num_points() : MassRule::num_points;
        for (std::size_t gp = 0; gp < point_count; ++gp) {
            const auto xi =
                cell_rule ? std::span<const double>{geometry_->xi(gp)} : MassRule::xi(gp);
            const double weight = cell_rule ? geometry_->weight(gp) : MassRule::weight(gp);
            const double weight_measure = weight * geometry_->measure_density(xi);
            for (std::size_t a = 0; a < num_nodes_; ++a) {
                const double Na = geometry_->shape(a, xi);
                for (std::size_t b = 0; b < num_nodes_; ++b) {
                    const double Nb = geometry_->shape(b, xi);
                    const double coeff = density_ * area_ * weight_measure * Na * Nb;
                    for (std::size_t c = 0; c < Dim; ++c) {
                        const auto row = static_cast<Eigen::Index>(a * Dim + c);
                        const auto col = static_cast<Eigen::Index>(b * Dim + c);
                        M_e(row, col) += coeff;
                    }
                }
            }
        }
        return M_e;
    }

    /// Adds the mass matrix in the form of lumping() into M; nothing when ρ ≤ 0.
    ///
    /// \param M  assembled PETSc mass matrix, not owned
    void add_mass(Mat M)
    {
        if (density_ <= 0.0) {
            return;
        }
        const auto& indices = dofs_.indices();
        matrix_type M_e = consistent_mass();
        if (is_lumped(lumping_)) {
            M_e = matrix_type{detail::lump(M_e, ndof).asDiagonal()};
        }
        FALL_N_PETSC_CHECK(fall_n::petsc::add_matrix(M, indices, M_e));
    }

    /// Adds into f the consistent nodal forces of a uniform force per volume, f_a = b ∫ N_a dV
    /// (elem::BodyLoadable).
    ///
    /// The volume is that of the reference configuration, dV = A dS with A the area of the bar.
    ///
    /// \param b  force per volume in global axes [F/L³]
    /// \param f  field of the degrees of freedom of the model [F]; the element adds into it
    void add_body_force(const std::array<double, 3>& b, petsc::DofField f)
    {
        detail::add_body_force<Dim>(*geometry_, area_, b, dofs_.indices(), f);
    }

    /// Adds the lumped mass of the bar into m at its DOFs: the row sums of consistent_mass(),
    /// which are positive, so each node takes its share of ρ A L in every direction; nothing
    /// when ρ ≤ 0 (elem::MassLumping).
    ///
    /// \param m  field of the degrees of freedom of the model [M]; the element adds into it
    void add_lumped_mass(petsc::DofField m)
    {
        if (density_ <= 0.0) {
            return;
        }
        const auto& indices = dofs_.indices();
        const Eigen::VectorXd m_e = detail::lump(consistent_mass(), ndof);
        FALL_N_PETSC_CHECK(VecSetValues(m, static_cast<PetscInt>(indices.size()), indices.data(),
                                        m_e.data(), ADD_VALUES));
    }
};

// Two- and three-node bars in 3D and the two-node bar in 2D model FiniteElement.
static_assert(FiniteElement<Truss<3>>, "Truss<3> must satisfy the FiniteElement concept");
static_assert(FiniteElement<Truss<2>>, "Truss<2> must satisfy the FiniteElement concept");
static_assert(FiniteElement<Truss<3, 3>>, "Truss<3, 3> must satisfy the FiniteElement concept");

} // namespace fall_n::elem
