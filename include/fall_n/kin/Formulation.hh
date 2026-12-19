#pragma once

/// \file
/// Compile-time interface of a continuum kinematic formulation: the primary template
/// kin::KinematicFormulationTraits that records a formulation's measure pair and
/// configurations, the concept kin::Formulation of the members that elem::Continuum calls, and
/// kin::CompatibleFormulation.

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
struct KinematicFormulationTraits;

/// Continuum kinematic formulation in dim dimensions: the members that elem::Continuum calls on
/// P, with the types it gives them.
///
/// - `P::is_spatial` and `P::has_geometric_stiffness`, convertible to bool: the element
///   multiplies the integrand by det F when the first is true and adds K_σ when the second is.
/// - `P::b_matrix<dim>(cell, n, ndof, ξ)`: the small-strain matrix B₀ at a natural point.
/// - `P::evaluate<dim>(cell, n, ndof, ξ, u_e)`: the kin::Evaluation of the point.
/// - `P::geometric_stiffness<dim>(cell, n, ndof, ξ, S)`, convertible to Eigen::MatrixXd, when
///   has_geometric_stiffness is true.
/// - A KinematicFormulationTraits<P> specialization with kind, description_kind,
///   assembly_configuration, volume_measure, virtual_work_compatibility and conjugate_pair,
///   which make_measures reads.
///
/// kin::SmallStrain, kin::TotalLagrangian, kin::UpdatedLagrangian and kin::detail::Corotational
/// model it in 1, 2 and 3 dimensions. A beam or shell formulation does not.
///
/// \tparam P    candidate formulation type
/// \tparam dim  spatial dimension of the element, 1 ≤ dim ≤ 3 (default 3)
template <typename P, std::size_t dim = 3>
concept Formulation =
    fall_n::math::Embeddable<dim> &&
    requires(fall_n::mesh::Cell<dim>* cell,
             std::size_t count,
             const std::array<double, dim>& xi,
             const Eigen::VectorXd& u_e) {
        { P::is_spatial } -> std::convertible_to<bool>;
        { P::has_geometric_stiffness } -> std::convertible_to<bool>;
        { P::template b_matrix<dim>(cell, count, count, xi) }
            -> std::convertible_to<
                Eigen::Matrix<double, static_cast<int>(fall_n::math::voigt_size<dim>()),
                              Eigen::Dynamic>>;
        { P::template evaluate<dim>(cell, count, count, xi, u_e) }
            -> std::same_as<Evaluation<dim>>;
        { KinematicFormulationTraits<P>::kind } -> std::convertible_to<FormulationKind>;
        { KinematicFormulationTraits<P>::description_kind }
            -> std::convertible_to<KinematicDescriptionKind>;
        { KinematicFormulationTraits<P>::assembly_configuration }
            -> std::convertible_to<ConfigurationKind>;
        { KinematicFormulationTraits<P>::volume_measure } -> std::convertible_to<VolumeMeasureKind>;
        { KinematicFormulationTraits<P>::virtual_work_compatibility }
            -> std::convertible_to<VirtualWorkCompatibilityKind>;
        { KinematicFormulationTraits<P>::conjugate_pair }
            -> std::convertible_to<ConjugateMeasureSemantics>;
    } &&
    (!P::has_geometric_stiffness ||
     requires(fall_n::mesh::Cell<dim>* cell,
              std::size_t count,
              const std::array<double, dim>& xi,
              const Eigen::Matrix<double, static_cast<int>(dim), static_cast<int>(dim)>& S) {
         { P::template geometric_stiffness<dim>(cell, count, count, xi, S) }
             -> std::convertible_to<Eigen::MatrixXd>;
     });

/// Formulation that the continuum element accepts, kin::Formulation<KinPolicy> in three
/// dimensions; the material policy is not checked.
///
/// \tparam KinPolicy  candidate formulation type
/// \tparam MatPolicy  material policy, unused
template <typename KinPolicy, typename MatPolicy>
concept CompatibleFormulation = Formulation<KinPolicy>;

}  // namespace fall_n::kin
