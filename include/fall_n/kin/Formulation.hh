#pragma once

/// \file
/// Compile-time interface of a continuum kinematic formulation: the concept kin::Formulation, the
/// primary template kin::KinematicFormulationTraits that records a formulation's measure pair,
/// configurations and maturity, and the concept kin::CompatibleFormulation of the formulations
/// that the continuum solid family supports normatively.

#include <concepts>

#include <fall_n/kin/StrainMeasure.hh>
#include "src/continuum/FormulationScopeAudit.hh"

namespace fall_n::kin {

/// Minimal compile-time requirement on a continuum formulation: the traits is_linear and
/// has_geometric_stiffness, both convertible to bool.
///
/// Every continuum formulation of kin (SmallStrain, TotalLagrangian, UpdatedLagrangian and
/// detail::Corotational) also provides is_spatial, b_matrix, evaluate and, when
/// has_geometric_stiffness is true, geometric_stiffness. ContinuumElement calls those members, but
/// the concept does not list them, so a missing one shows up only when the element is instantiated.
///
/// \tparam P  candidate formulation type
template <typename P>
concept Formulation = requires {
    { P::is_linear }   -> std::convertible_to<bool>;
    { P::has_geometric_stiffness } -> std::convertible_to<bool>;
};

/// Compile-time record of a formulation's measure pair, configurations and maturity.
template <typename Policy>
struct KinematicFormulationTraits;

/// Formulation the continuum solid family supports normatively; the material policy is not checked.
template <typename KinPolicy, typename MatPolicy>
concept CompatibleFormulation =
    Formulation<KinPolicy> &&
    FamilyNormativelySupportedKinematicPolicy<ElementFamilyKind::continuum_solid_3d,
                                              KinPolicy>;

}  // namespace fall_n::kin
