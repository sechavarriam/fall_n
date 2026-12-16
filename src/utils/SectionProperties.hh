#ifndef FN_SECTION_PROPERTIES_HH
#define FN_SECTION_PROPERTIES_HH

// =============================================================================
//  SectionProperties.hh — Pure geometric/mechanical section utilities
// =============================================================================
//
//  Small constexpr helpers for cross-section property calculations.
//  No dependencies beyond <cmath> and <numbers>.
//

#include <algorithm>
#include <cmath>
#include <numbers>

namespace fall_n::rc {

/// St-Venant torsion constant of a solid rectangular section:
///
///   J = a·b³·[1/3 − 0.21·r·(1 − r⁴/12)],  r = b/a,
///
/// with a = max(width, height) and b = min(width, height). It is Roark's
/// formula (Young and Budynas, Roark's Formulas for Stress and Strain,
/// ch. 10) and the one section::RectangularSection uses.
constexpr double rectangular_torsion_constant(double width,
                                              double height) noexcept {
    const double a = std::max(width, height);
    const double b = std::min(width, height);
    const double r = b / a;
    return a * b * b * b * (1.0 / 3.0 - 0.21 * r * (1.0 - r * r * r * r / 12.0));
}

/// Area of a circular rebar from its diameter: A = π·d²/4.
constexpr double bar_area(double diameter) noexcept {
    return std::numbers::pi * diameter * diameter / 4.0;
}

}  // namespace fall_n::rc

namespace fall_n::mat {

/// Isotropic shear modulus: G = E / (2·(1+ν)).
constexpr double shear_modulus(double E, double nu) noexcept {
    return E / (2.0 * (1.0 + nu));
}

}  // namespace fall_n::mat

namespace fall_n::rc {

/// Initial elastic modulus of concrete in the Kent–Park law: Ec = 1000·f'c,
/// the initial slope 2·f'c/ε0 of the parabola with ε0 = 0.002 (f'c in MPa).
///
/// The elasticized fiber sections use it as the fiber modulus, and the
/// fiber sections use it for the shear and torsional stiffness.
constexpr double concrete_initial_modulus(double fpc) noexcept {
    return 1000.0 * fpc;
}

}  // namespace fall_n::rc

#endif // FN_SECTION_PROPERTIES_HH
