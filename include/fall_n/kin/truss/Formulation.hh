// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The concept kin::truss::Formulation of the kinematics of a bar, and kin::truss::Measure, the
/// strain of a bar as a function of the stretch of its axis with the derivatives that the
/// element needs.

#include <concepts>

namespace fall_n::kin::truss {

/// Strain of a bar at a stretch λ of its axis, with what the element builds its force and its
/// tangent from.
///
/// With t the unit tangent of the reference axis and g = du/ds the derivative of the
/// displacement along it, the current tangent is a = t + g, the stretch λ = ‖a‖ and the current
/// direction n = a/λ. A formulation chooses the strain s(λ) that the law reads. The law returns
/// a stress σ(s), and T = c(λ) σ is the stress conjugate to s per unit reference area, so the
/// internal virtual work per unit reference length is A T δs. Then
/// [Crisfield1991_NLFEA_Vol1, Ch. 3]
///     δs = s′ n · δg,
///     ∂²s/∂g∂g = s″ n nᵀ + (s′/λ)(I − n nᵀ),
///     dT/ds = c E_t + (c′/s′) σ,
/// with E_t = dσ/ds, and the element gives
///     f_I = ∫ A T s′ (dN_I/ds) n ds,
///     K_IJ = ∫ A [dT/ds s′² n nᵀ + T ∂²s/∂g∂g] (dN_I/ds)(dN_J/ds) ds.
/// The element groups what the stress of the law multiplies,
///     K_IJ = ∫ A [c E_t s′² n nᵀ + σ ((c s′)′ n nᵀ + (c s′/λ)(I − n nᵀ))]
///            (dN_I/ds)(dN_J/ds) ds,
/// so it never divides by s′. A formulation whose law returns the conjugate stress itself
/// leaves c = 1.
struct Measure {
    /// s(λ), the strain that the law reads [-].
    double strain{0.0};
    /// s′ = ds/dλ.
    double slope{1.0};
    /// s″ = d²s/dλ².
    double curvature{0.0};
    /// c(λ): the stress of the law times c is the stress conjugate to s per unit reference
    /// area; 1 when the law returns that stress.
    double stress_factor{1.0};
    /// c′ = dc/dλ.
    double factor_slope{0.0};
};

struct SmallStrain;

/// Kinematic formulation of a bar element, the policy of elem::Truss.
///
/// The linear formulation is kin::truss::SmallStrain and no other: the element uses the small
/// strain ε = t · g on the reference axis, without geometric stiffness. Any other formulation
/// P declares `P::is_linear` false and gives `P::measure(λ)`, the kin::truss::Measure of the
/// stretch λ > 0, with s(1) = 0, s′(1) = 1 and c(1) = 1 so that it agrees with the small
/// strain at the reference configuration. The motion is exact for every such formulation. What
/// changes is the pair of strain and stress that the uniaxial law works with, so a law has to
/// be calibrated in the measures of the formulation that uses it. A formulation of a continuum,
/// a beam or a shell is none of the two and does not model the concept.
///
/// kin::truss::Corotational, kin::truss::TotalLagrangian, kin::truss::Logarithmic and
/// kin::truss::UpdatedLagrangian model it. A measure of another library is a struct with these
/// two members.
///
/// \tparam P  candidate formulation type
template <class P>
concept Formulation = std::same_as<P, SmallStrain> || requires(double lambda) {
    requires !static_cast<bool>(P::is_linear);
    { P::measure(lambda) } -> std::convertible_to<Measure>;
};

} // namespace fall_n::kin::truss
