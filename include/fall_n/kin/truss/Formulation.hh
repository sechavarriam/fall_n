// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The concept kin::truss::Formulation of the kinematics of a bar, kin::truss::Stretch, the
/// stretch of its axis at a point as a formulation receives it, and kin::truss::Measure, the
/// strain of a bar as a function of that stretch with the derivatives that the element needs.

#include <concepts>

namespace fall_n::kin::truss {

/// Stretch of the axis of a bar at a point, as a formulation receives it.
///
/// With t the unit tangent of the reference axis and g = du/ds, the current tangent is
/// a = t + g. The carrier holds the stretch λ = ‖a‖ and q = ½(λ² − 1), the Green–Lagrange
/// strain of the axis, which the element forms as t · g + ½ g · g. Both say the same, and each
/// keeps its digits where the other loses them: a strain formed from λ, such as λ − 1, loses
/// the digits of a small strain to the difference of two numbers close to one, and q keeps
/// them and is exactly zero at rest [Crisfield1991_NLFEA_Vol1, Ch. 3].
struct Stretch {
    /// λ = ‖t + g‖ > 0, the ratio of current to reference length of the axis [-].
    double lambda{1.0};
    /// q = ½(λ² − 1) = t · g + ½ g · g [-].
    double green{0.0};
};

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
/// P declares `P::is_linear` false and gives `P::measure(at)`, the kin::truss::Measure at the
/// kin::truss::Stretch `at` of the axis, with s(1) = 0, s′(1) = 1 and c(1) = 1 so that it
/// agrees with the small strain at the reference configuration. The derivatives are taken
/// with respect to λ. The motion is exact for every such formulation. What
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
concept Formulation = std::same_as<P, SmallStrain> || requires(const Stretch& at) {
    requires !static_cast<bool>(P::is_linear);
    { P::measure(at) } -> std::convertible_to<Measure>;
};

} // namespace fall_n::kin::truss
