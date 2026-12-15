#ifndef FALL_N_SECTION_GEOMETRY_HH
#define FALL_N_SECTION_GEOMETRY_HH

/// \file
/// Shapes of beam cross-sections and the concept geom::SectionShape. A shape supplies the area A,
/// the second moments of area I_y and I_z, the St-Venant torsion constant J and the shear
/// correction factors k_y and k_z, and nothing about the material. A section law combines these
/// numbers with the moduli E and G. Models: geom::Rectangle, geom::Circle and
/// geom::GenericSection, whose values the user supplies.

#include <concepts>
#include <cmath>
#include <numbers>

namespace fall_n::geom {

// ── Concept ─────────────────────────────────────────────────────────────────

/// Geometric properties of a beam cross-section, referred to its local axes y and z.
///
/// G models SectionShape when a const G provides, each convertible to double,
/// - area() = A = ∫ dA [L²];
/// - inertia_y() = I_y = ∫ z² dA [L⁴], the second moment of area about the local y axis. It
///   governs bending about y and is a property of the area, not a bending moment;
/// - inertia_z() = I_z = ∫ y² dA [L⁴], the second moment of area about the local z axis;
/// - torsion_constant() = J [L⁴], the St-Venant torsion constant, so that the torsional
///   stiffness is G J. J equals the polar moment I_y + I_z only for circular sections;
/// - shear_factor_y() and shear_factor_z() = k_y, k_z [-], the shear correction factors of
///   Timoshenko beam theory [Timoshenko1921], so that the shear stiffnesses are k_y G A and
///   k_z G A.
///
/// The concept has no product of inertia, so y and z are the centroidal principal axes of the
/// section.
///
/// \tparam G  candidate shape type
template <typename G>
concept SectionShape = requires(const G& g) {
    { g.area()           } -> std::convertible_to<double>;
    { g.inertia_y()       } -> std::convertible_to<double>;
    { g.inertia_z()       } -> std::convertible_to<double>;
    { g.torsion_constant()      } -> std::convertible_to<double>;
    { g.shear_factor_y() } -> std::convertible_to<double>;
    { g.shear_factor_z() } -> std::convertible_to<double>;
};

/// Solid rectangular cross-section, width b along the local y axis and height h along z.
///
/// A = b h, I_y = b h³/12 (bending about y) and I_z = h b³/12 (bending about z), so y is the
/// strong axis when h > b. The caller chooses the orientation through the order of (b, h).
///
/// The torsion constant is the closed-form approximation of the St-Venant series solution
/// J ≈ a c³ [1/3 − 0.21 (c/a)(1 − (c/a)⁴/12)], with a = max(b, h) and c = min(b, h). It is
/// symmetric in b and h and equal to fall_n::rectangular_torsion_constant(b, h). For a square it
/// gives J = 0.1408 a⁴, where the series solution gives 0.1406 a⁴.
///
/// Both shear correction factors are k = 5/6, independent of b/h and of Poisson's ratio.
///
/// Known limitation: the members have no default initializers. A default-initialized
/// Rectangle (Rectangle r;) holds indeterminate values; Rectangle{} holds zeros.
class Rectangle {
    double b_;   ///< width b along the local y axis [L]
    double h_;   ///< height h along the local z axis [L]

    double area_; ///< area A = b h [L²]
    double Iy_;   ///< second moment of area I_y = b h³/12 about y [L⁴]
    double Iz_;   ///< second moment of area I_z = h b³/12 about z [L⁴]
    double J_;    ///< St-Venant torsion constant J [L⁴]

    /// Computes area_, Iy_, Iz_ and J_ from b_ and h_. The constructor calls it.
    constexpr void compute() noexcept {
        area_ = b_ * h_;
        Iy_   = b_ * h_ * h_ * h_ / 12.0;
        Iz_   = h_ * b_ * b_ * b_ / 12.0;

        // St-Venant torsion: a is the longer side, bb the shorter one, r = bb/a ≤ 1.
        const double a = std::max(b_, h_);
        const double bb = std::min(b_, h_);
        const double r = bb / a;
        J_ = a * bb * bb * bb * (1.0 / 3.0 - 0.21 * r * (1.0 - r * r * r * r / 12.0));
    }

public:
    /// Area A = b h [L²].
    constexpr double area()           const noexcept { return area_; }
    /// Second moment of area I_y = b h³/12 about the local y axis [L⁴].
    constexpr double inertia_y()       const noexcept { return Iy_; }
    /// Second moment of area I_z = h b³/12 about the local z axis [L⁴].
    constexpr double inertia_z()       const noexcept { return Iz_; }
    /// St-Venant torsion constant J ≈ a c³ [1/3 − 0.21 (c/a)(1 − (c/a)⁴/12)] [L⁴].
    constexpr double torsion_constant()      const noexcept { return J_; }
    /// Shear correction factor k_y = 5/6 [-].
    constexpr double shear_factor_y() const noexcept { return 5.0 / 6.0; }
    /// Shear correction factor k_z = 5/6 [-].
    constexpr double shear_factor_z() const noexcept { return 5.0 / 6.0; }

    /// Width b along the local y axis [L].
    constexpr double width()  const noexcept { return b_; }
    /// Height h along the local z axis [L].
    constexpr double height() const noexcept { return h_; }

    /// Rectangle of width b and height h.
    ///
    /// \param b  width along the local y axis [L]
    /// \param h  height along the local z axis [L]
    /// \pre   b > 0 and h > 0 (assumed, not checked). b = h = 0 makes r = 0/0 and J NaN.
    constexpr Rectangle(double b, double h) : b_{b}, h_{h},
        area_{0}, Iy_{0}, Iz_{0}, J_{0}
    {
        compute();
    }

    /// Rectangle without dimensions. See the known limitation of the class.
    constexpr Rectangle() = default;
};

/// Solid circular cross-section of radius r.
///
/// A = π r², I_y = I_z = π r⁴/4 and J = π r⁴/2. For a circle the St-Venant torsion constant
/// equals the polar moment I_y + I_z exactly.
///
/// Both shear correction factors are k = 9/10. A Poisson-dependent estimate for the solid circle
/// is 6(1 + ν)/(7 + 6ν), which runs from 6/7 at ν = 0 through 0.886 at ν = 0.3 to 9/10 at
/// ν = 1/2. The constant 9/10 is the upper end of that range.
///
/// Known limitation: the members have no default initializers. A default-initialized Circle
/// (Circle c;) holds indeterminate values; Circle{} holds zeros.
class Circle {
    double r_;    ///< radius r [L]

    double area_; ///< area A = π r² [L²]
    double I_;    ///< second moment of area I_y = I_z = π r⁴/4 [L⁴]
    double J_;    ///< St-Venant torsion constant J = π r⁴/2 [L⁴]

    /// Computes area_, I_ and J_ from r_. The constructor calls it.
    constexpr void compute() noexcept {
        const double r2 = r_ * r_;
        const double r4 = r2 * r2;
        area_ = std::numbers::pi * r2;
        I_    = std::numbers::pi * r4 / 4.0;
        J_    = std::numbers::pi * r4 / 2.0;
    }

public:
    /// Area A = π r² [L²].
    constexpr double area()           const noexcept { return area_; }
    /// Second moment of area I_y = π r⁴/4 [L⁴].
    constexpr double inertia_y()       const noexcept { return I_; }
    /// Second moment of area I_z = π r⁴/4 [L⁴], equal to I_y.
    constexpr double inertia_z()       const noexcept { return I_; }
    /// St-Venant torsion constant J = π r⁴/2 [L⁴], the polar moment of the circle.
    constexpr double torsion_constant()      const noexcept { return J_; }
    /// Shear correction factor k_y = 9/10 [-].
    constexpr double shear_factor_y() const noexcept { return 9.0 / 10.0; }
    /// Shear correction factor k_z = 9/10 [-].
    constexpr double shear_factor_z() const noexcept { return 9.0 / 10.0; }

    /// Radius r [L].
    constexpr double radius() const noexcept { return r_; }

    /// Circle of radius r.
    ///
    /// \param r  radius [L]
    /// \pre   r ≥ 0 (assumed, not checked)
    constexpr Circle(double r) : r_{r}, area_{0}, I_{0}, J_{0} {
        compute();
    }

    /// Circle without a radius. See the known limitation of the class.
    constexpr Circle() = default;
};

/// Cross-section whose properties the user supplies, for I, L and other shapes without a class.
///
/// It stores the six values of SectionShape as given and assumes nothing about the shape. A
/// default-constructed GenericSection has A = I_y = I_z = J = 0 and k_y = k_z = 5/6.
class GenericSection {
    double A_{0};          ///< area A [L²]
    double Iy_{0};         ///< second moment of area I_y about the local y axis [L⁴]
    double Iz_{0};         ///< second moment of area I_z about the local z axis [L⁴]
    double J_{0};          ///< St-Venant torsion constant J [L⁴]
    double ky_{5.0 / 6.0}; ///< shear correction factor k_y [-]
    double kz_{5.0 / 6.0}; ///< shear correction factor k_z [-]

public:
    /// Area A [L²].
    constexpr double area()           const noexcept { return A_; }
    /// Second moment of area I_y about the local y axis [L⁴].
    constexpr double inertia_y()       const noexcept { return Iy_; }
    /// Second moment of area I_z about the local z axis [L⁴].
    constexpr double inertia_z()       const noexcept { return Iz_; }
    /// St-Venant torsion constant J [L⁴].
    constexpr double torsion_constant()      const noexcept { return J_; }
    /// Shear correction factor k_y [-].
    constexpr double shear_factor_y() const noexcept { return ky_; }
    /// Shear correction factor k_z [-].
    constexpr double shear_factor_z() const noexcept { return kz_; }

    /// Section with the given properties, stored as given.
    ///
    /// \param A   area [L²]
    /// \param Iy  second moment of area about the local y axis, ∫ z² dA [L⁴]
    /// \param Iz  second moment of area about the local z axis, ∫ y² dA [L⁴]
    /// \param J   St-Venant torsion constant [L⁴]
    /// \param ky  shear correction factor for shear along y [-], 5/6 by default
    /// \param kz  shear correction factor for shear along z [-], 5/6 by default
    /// \pre   y and z are the centroidal principal axes of the section (assumed, not checked)
    constexpr GenericSection(double A, double Iy, double Iz, double J,
                             double ky = 5.0 / 6.0, double kz = 5.0 / 6.0)
        : A_{A}, Iy_{Iy}, Iz_{Iz}, J_{J}, ky_{ky}, kz_{kz} {}

    /// Section with A = I_y = I_z = J = 0 and k_y = k_z = 5/6.
    constexpr GenericSection() = default;
};

// ── Static assertions ───────────────────────────────────────────────────────

// Every shape of this header models SectionShape.
static_assert(SectionShape<Rectangle>,
              "RectangularSection must satisfy SectionGeometryLike.");
static_assert(SectionShape<Circle>,
              "CircularSection must satisfy SectionGeometryLike.");
static_assert(SectionShape<GenericSection>,
              "GenericSection must satisfy SectionGeometryLike.");

}  // namespace fall_n::geom

#endif // FALL_N_SECTION_GEOMETRY_HH
