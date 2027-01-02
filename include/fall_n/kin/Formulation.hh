// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Compile-time interface of a continuum kinematic formulation: the primary template
/// kin::FormulationTraits that records a formulation's measure pair and
/// configurations, the concept kin::Formulation of the members that elem::Continuum calls, its
/// two forms, kin::GradientFormulation and kin::CellFormulation, and kin::NodewiseFormulation of
/// the formulations that the element assembles node by node.

#include <array>
#include <concepts>
#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/math/Embeddable.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/kin/Evaluation.hh>
#include <fall_n/kin/gradients.hh>

namespace fall_n::kin {

/// Compile-time record of a formulation's measure pair and configurations, one specialization
/// per formulation. make_measures copies it into kin::Measures.
template <typename Policy>
struct FormulationTraits;

/// Continuum formulation whose members read a point through the gradients ∂N/∂X of the shape
/// functions there, a matrix with one row per node.
///
/// It knows neither the cell nor its rule, so a discretization without cells uses it too. An
/// element gives it the gradients of mesh::Cell::gradients, which take the natural derivatives
/// from a table.
///
/// - `P::b_matrix<dim>(∂N/∂X, ndof)`: the small-strain matrix B₀ of the point.
/// - `P::evaluate<dim>(∂N/∂X, ndof, u_e)`: the kin::Evaluation of the point.
/// - `P::geometric_stiffness<dim>(∂N/∂X, ndof, S)`, convertible to Eigen::MatrixXd, when
///   P::has_geometric_stiffness is true.
///
/// \tparam P    candidate formulation type
/// \tparam dim  spatial dimension of the element, 1 ≤ dim ≤ 3 (default 3)
template <typename P, std::size_t dim = 3>
concept GradientFormulation =
    fall_n::math::Embeddable<dim> &&
    requires(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& dN_dX,
             std::size_t ndof,
             const Eigen::VectorXd& u_e) {
        {
            P::template b_matrix<dim>(dN_dX, ndof)
        } -> std::convertible_to<Eigen::Matrix<
            double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>>;
        { P::template evaluate<dim>(dN_dX, ndof, u_e) } -> std::same_as<Evaluation<dim>>;
    } &&
    (!P::has_geometric_stiffness ||
     requires(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& dN_dX,
              std::size_t ndof,
              const Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)>& S) {
         {
             P::template geometric_stiffness<dim>(dN_dX, ndof, S)
         } -> std::convertible_to<Eigen::MatrixXd>;
     });

/// Continuum formulation whose members read a point through its cell and its natural coordinates
/// ξ, so it can use whatever the cell offers there.
///
/// - `P::b_matrix<dim>(cell, n, ndof, ξ)`: the small-strain matrix B₀ of the point.
/// - `P::evaluate<dim>(cell, n, ndof, ξ, u_e)`: the kin::Evaluation of the point.
/// - `P::geometric_stiffness<dim>(cell, n, ndof, ξ, S)`, convertible to Eigen::MatrixXd, when
///   P::has_geometric_stiffness is true.
///
/// \tparam P    candidate formulation type
/// \tparam dim  spatial dimension of the element, 1 ≤ dim ≤ 3 (default 3)
template <typename P, std::size_t dim = 3>
concept CellFormulation =
    fall_n::math::Embeddable<dim> &&
    requires(fall_n::mesh::Cell<dim>* cell,
             std::size_t count,
             const std::array<double, dim>& xi,
             const Eigen::VectorXd& u_e) {
        {
            P::template b_matrix<dim>(cell, count, count, xi)
        } -> std::convertible_to<Eigen::Matrix<
            double, static_cast<int>(fall_n::math::voigt_size<dim>()), Eigen::Dynamic>>;
        { P::template evaluate<dim>(cell, count, count, xi, u_e) } -> std::same_as<Evaluation<dim>>;
    } &&
    (!P::has_geometric_stiffness ||
     requires(fall_n::mesh::Cell<dim>* cell,
              std::size_t count,
              const std::array<double, dim>& xi,
              const Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)>& S) {
         {
             P::template geometric_stiffness<dim>(cell, count, count, xi, S)
         } -> std::convertible_to<Eigen::MatrixXd>;
     });

/// Continuum kinematic formulation in dim dimensions: the members that elem::Continuum calls on
/// P, with the types it gives them.
///
/// - `P::is_spatial` and `P::has_geometric_stiffness`, convertible to bool: the element
///   multiplies the integrand by det F when the first is true and adds K_σ when the second is.
/// - The kinematics of a point in one of two forms, on its gradients (kin::GradientFormulation) or
///   on its cell (kin::CellFormulation). An element takes the first when P offers both.
/// - A FormulationTraits<P> specialization with kind, description_kind, work_configuration,
///   volume_measure, compatibility and conjugate_pair, which make_measures reads.
///
/// kin::SmallStrain, kin::TotalLagrangian, kin::UpdatedLagrangian and kin::detail::Corotational
/// model it in 1, 2 and 3 dimensions, with the two forms. A beam or shell formulation does not.
///
/// \tparam P    candidate formulation type
/// \tparam dim  spatial dimension of the element, 1 ≤ dim ≤ 3 (default 3)
template <typename P, std::size_t dim = 3>
concept Formulation = fall_n::math::Embeddable<dim> && requires {
    { P::is_spatial } -> std::convertible_to<bool>;
    { P::has_geometric_stiffness } -> std::convertible_to<bool>;
    { FormulationTraits<P>::kind } -> std::convertible_to<FormulationKind>;
    { FormulationTraits<P>::description_kind } -> std::convertible_to<DescriptionKind>;
    { FormulationTraits<P>::work_configuration } -> std::convertible_to<ConfigurationKind>;
    { FormulationTraits<P>::volume_measure } -> std::convertible_to<VolumeMeasureKind>;
    { FormulationTraits<P>::compatibility } -> std::convertible_to<CompatibilityKind>;
    { FormulationTraits<P>::conjugate_pair } -> std::convertible_to<MeasurePair>;
} && (GradientFormulation<P, dim> || CellFormulation<P, dim>);

/// Continuum formulation whose B is the symmetric gradient operator on ∂N/∂X at every u_e, the
/// matrix of SmallStrain::b_matrix, so an element contracts it node by node without forming it.
///
/// The formulation says so by offering `P::evaluate_strain<dim>(∂N/∂X, u_e)`, the evaluation of the
/// point with an empty B and the strain of P::evaluate. elem::Continuum then assembles the forces
/// f_I = ∫ σ ∇N_I dV and the blocks K_IJ = ∫ B_Iᵀ D B_J dV. kin::SmallStrain models it.
///
/// `P::nodewise_type` names the formulation that makes the promise, and has to be P. A type that
/// derives from SmallStrain to change its B inherits the name of its base, so the element forms
/// the B of that type.
///
/// \tparam P    candidate formulation type
/// \tparam dim  spatial dimension of the element, 1 ≤ dim ≤ 3 (default 3)
template <typename P, std::size_t dim = 3>
concept NodewiseFormulation =
    Formulation<P, dim> &&
    requires(const Eigen::Matrix<double, Eigen::Dynamic, static_cast<int>(dim)>& dN_dX,
             const Eigen::VectorXd& u_e) {
        requires std::same_as<typename P::nodewise_type, P>;
        { P::template evaluate_strain<dim>(dN_dX, u_e) } -> std::same_as<Evaluation<dim>>;
    };

} // namespace fall_n::kin
