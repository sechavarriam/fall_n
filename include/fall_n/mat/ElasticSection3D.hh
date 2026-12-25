// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Elastic section laws of Timoshenko beams. mat::ElasticSection3D (six generalized strains) and
/// mat::ElasticSection2D (three) fill the diagonal section tangent of mat::detail::LinearElastic
/// from their constants mat::Section3DParameters and mat::Section2DParameters: E, G, the area,
/// the second moments of area, the torsional constant and the shear correction factors.
/// Implements the shear-deformable beam of [Timoshenko1921] with an uncoupled section.

#include <iostream>
#include <ostream>

#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/detail/LinearElastic.hh>

namespace fall_n::mat {

/// Constants of the elastic 3D beam section ElasticSection3D.
///
/// The fields follow the order of use: the moduli, the area, the second moments of area and the
/// torsional constant, then the shear correction factors. For an isotropic material
/// G = shear_modulus(E, ν). The properties have no meaningful default; a section built from the
/// zero defaults has D = 0.
struct Section3DParameters {
    /// Young's modulus E [F/L²]; 0 by default.
    double E{0.0};
    /// Shear modulus G [F/L²]; 0 by default.
    double G{0.0};
    /// Cross-section area A [L²]; 0 by default.
    double A{0.0};
    /// Second moment of area about the local y axis, I_y = ∫ z² dA [L⁴]; 0 by default.
    double Iy{0.0};
    /// Second moment of area about the local z axis, I_z = ∫ y² dA [L⁴]; 0 by default.
    double Iz{0.0};
    /// Saint-Venant torsional constant J [L⁴]; 0 by default.
    double J{0.0};
    /// Shear correction factor k_y for V_y [-]; 5/6 by default, the factor of a solid rectangle.
    /// About 9/10 suits a solid circle and about 1/2 a thin-walled tube.
    double ky{5.0 / 6.0};
    /// Shear correction factor k_z for V_z [-]; 5/6 by default.
    double kz{5.0 / 6.0};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const Section3DParameters&) const = default;
};

/// Constants of the elastic 2D beam section ElasticSection2D.
///
/// The fields follow the order of use, as in Section3DParameters. The properties have no
/// meaningful default; a section built from the zero defaults has D = 0.
struct Section2DParameters {
    /// Young's modulus E [F/L²]; 0 by default.
    double E{0.0};
    /// Shear modulus G [F/L²]; 0 by default.
    double G{0.0};
    /// Cross-section area A [L²]; 0 by default.
    double A{0.0};
    /// Second moment of area I about the in-plane bending axis [L⁴]; 0 by default.
    double I{0.0};
    /// Shear correction factor k [-]; 5/6 by default.
    double k{5.0 / 6.0};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const Section2DParameters&) const = default;
};

/// Elastic section law of a 3D Timoshenko beam, s = D e with a diagonal D.
///
/// The generalized strain e (BeamStrain<6, 3>) and the resultants s (BeamResultants<6>) pair as
///   [0] axial strain ε [-]      with N [F]      D₀₀ = EA
///   [1] curvature κ_y [1/L]     with M_y [F·L]  D₁₁ = EI_y
///   [2] curvature κ_z [1/L]     with M_z [F·L]  D₂₂ = EI_z
///   [3] shear strain γ_y [-]    with V_y [F]    D₃₃ = k_y GA
///   [4] shear strain γ_z [-]    with V_z [F]    D₄₄ = k_z GA
///   [5] twist rate θ' [1/L]     with T [F·L]    D₅₅ = GJ
/// [Timoshenko1921]. The diagonal form holds when y and z are principal axes through the
/// centroid and the shear center coincides with the centroid. A section without that symmetry,
/// an asymmetric thin-walled or a composite section, needs off-diagonal terms: set_matrix()
/// replaces D with any 6 × 6 matrix, which the parameter accessors then do not describe.
class ElasticSection3D : public detail::LinearElastic<Timoshenko3D> {

public:
    /// Base law that stores D.
    using Base = detail::LinearElastic<Timoshenko3D>;

    /// Generalized strain e of the 3D beam, BeamStrain<6, 3>.
    using Base::strain_type;
    /// Resultants s of the 3D beam, BeamResultants<6>.
    using Base::stress_type;
    /// 6 × 6 section tangent D.
    using Base::tangent_type;
    /// Constants of the section.
    using parameters_type = Section3DParameters;

private:
    double E_{0.0}; ///< Young's modulus E [F/L²].
    double G_{0.0}; ///< Shear modulus G [F/L²].

    double A_{0.0};  ///< Cross-section area A [L²].
    double Iy_{0.0}; ///< Second moment of area about the local y axis, I_y = ∫ z² dA [L⁴].
    double Iz_{0.0}; ///< Second moment of area about the local z axis, I_z = ∫ y² dA [L⁴].
    double J_{0.0};  ///< Saint-Venant torsional constant J [L⁴].

    // Shear correction factors k_y and k_z [-], so that k A is the effective shear area. Typical
    // values are 5/6 for a solid rectangle, about 9/10 for a solid circle and about 1/2 for a
    // thin-walled tube.
    double ky_{5.0 / 6.0}; ///< Shear correction factor k_y for V_y [-].
    double kz_{5.0 / 6.0}; ///< Shear correction factor k_z for V_z [-].

public:
    /// Young's modulus E [F/L²].
    constexpr double young_modulus() const { return E_; }
    /// Shear modulus G [F/L²].
    constexpr double shear_modulus() const { return G_; }
    /// Cross-section area A [L²].
    constexpr double area() const { return A_; }
    /// Second moment of area I_y about the local y axis [L⁴].
    constexpr double inertia_y() const { return Iy_; }
    /// Second moment of area I_z about the local z axis [L⁴].
    constexpr double inertia_z() const { return Iz_; }
    /// Saint-Venant torsional constant J [L⁴].
    constexpr double torsional_constant() const { return J_; }
    /// Shear correction factor k_y [-].
    constexpr double shear_correction_y() const { return ky_; }
    /// Shear correction factor k_z [-].
    constexpr double shear_correction_z() const { return kz_; }

    /// Axial rigidity EA [F].
    constexpr double axial_stiffness() const { return E_ * A_; }
    /// Bending rigidity EI_y about the local y axis [F·L²].
    constexpr double bending_stiffness_y() const { return E_ * Iy_; }
    /// Bending rigidity EI_z about the local z axis [F·L²].
    constexpr double bending_stiffness_z() const { return E_ * Iz_; }
    /// Shear rigidity k_y G A along the local y axis [F].
    constexpr double shear_stiffness_y() const { return ky_ * G_ * A_; }
    /// Shear rigidity k_z G A along the local z axis [F].
    constexpr double shear_stiffness_z() const { return kz_ * G_ * A_; }
    /// Torsional rigidity GJ [F·L²].
    constexpr double torsional_stiffness() const { return G_ * J_; }

    /// Zeroes D and writes the six diagonal rigidities. A matrix given to set_matrix() is discarded.
    constexpr void build_tangent()
    {
        D_.setZero();
        D_(0, 0) = axial_stiffness();     //  EA
        D_(1, 1) = bending_stiffness_y(); //  EI_y
        D_(2, 2) = bending_stiffness_z(); //  EI_z
        D_(3, 3) = shear_stiffness_y();   //  k_y · GA
        D_(4, 4) = shear_stiffness_z();   //  k_z · GA
        D_(5, 5) = torsional_stiffness(); //  GJ
    }

    /// Sets the material and section properties, then fills D.
    ///
    /// \param parameters  constants of the section
    constexpr void build_tangent(const Section3DParameters& parameters)
    {
        E_ = parameters.E;
        G_ = parameters.G;
        A_ = parameters.A;
        Iy_ = parameters.Iy;
        Iz_ = parameters.Iz;
        J_ = parameters.J;
        ky_ = parameters.ky;
        kz_ = parameters.kz;
        build_tangent();
    }

    /// Constants the section was built from.
    [[nodiscard]] constexpr Section3DParameters parameters() const noexcept
    {
        return {.E = E_, .G = G_, .A = A_, .Iy = Iy_, .Iz = Iz_, .J = J_, .ky = ky_, .kz = kz_};
    }

    /// Replaces D with a given section tangent, for sections with coupled terms.
    ///
    /// The stored properties keep their values, so the parameter accessors do not describe D.
    /// A later build_tangent() overwrites the matrix.
    ///
    /// \param D  6 × 6 section tangent in the component order of the class
    void set_matrix(const tangent_type& D) { D_ = D; }

    /// Section from its constants, with D filled, for example
    /// ElasticSection3D{{.E = E, .G = G, .A = A, .Iy = Iy, .Iz = Iz, .J = J}}.
    ///
    /// \param parameters  constants of the section
    constexpr explicit ElasticSection3D(const Section3DParameters& parameters)
        : E_{parameters.E},
          G_{parameters.G},
          A_{parameters.A},
          Iy_{parameters.Iy},
          Iz_{parameters.Iz},
          J_{parameters.J},
          ky_{parameters.ky},
          kz_{parameters.kz}
    {
        build_tangent();
    }

    /// Writes the properties and D to a stream.
    ///
    /// \param os  stream that receives the text, std::cout by default
    void print_section_properties(std::ostream& os = std::cout) const
    {
        os << "=== Timoshenko Beam Section 3D ===" << std::endl;
        os << "E  = " << E_ << "  G  = " << G_ << std::endl;
        os << "A  = " << A_ << std::endl;
        os << "Iy = " << Iy_ << "  Iz = " << Iz_ << std::endl;
        os << "J  = " << J_ << std::endl;
        os << "ky = " << ky_ << "  kz = " << kz_ << std::endl;
        os << std::endl;
        os << "Section stiffness matrix D_s:" << std::endl;
        os << stiffness_matrix() << std::endl;
    }
};

/// Elastic section law of a 2D Timoshenko beam, s = D e with D = diag(EA, EI, kGA).
///
/// The generalized strain e (BeamStrain<3, 2>) and the resultants s (BeamResultants<3>) pair as
/// axial strain ε [-] with N [F], curvature κ [1/L] with M [F·L] and shear strain γ [-] with
/// V [F] [Timoshenko1921]. I is the second moment of area about the bending axis, which must be a
/// principal axis through the centroid.
class ElasticSection2D : public detail::LinearElastic<Timoshenko2D> {

public:
    /// Base law that stores D.
    using Base = detail::LinearElastic<Timoshenko2D>;
    /// Generalized strain e of the 2D beam, BeamStrain<3, 2>.
    using Base::strain_type;
    /// Resultants s of the 2D beam, BeamResultants<3>.
    using Base::stress_type;
    /// 3 × 3 section tangent D.
    using Base::tangent_type;
    /// Constants of the section.
    using parameters_type = Section2DParameters;

private:
    double E_{0.0};       ///< Young's modulus E [F/L²].
    double G_{0.0};       ///< Shear modulus G [F/L²].
    double A_{0.0};       ///< Cross-section area A [L²].
    double I_{0.0};       ///< Second moment of area I about the in-plane bending axis [L⁴].
    double k_{5.0 / 6.0}; ///< Shear correction factor k [-].

public:
    /// Young's modulus E [F/L²].
    constexpr double young_modulus() const { return E_; }
    /// Shear modulus G [F/L²].
    constexpr double shear_modulus() const { return G_; }
    /// Cross-section area A [L²].
    constexpr double area() const { return A_; }
    /// Second moment of area I about the bending axis [L⁴].
    constexpr double moment_of_inertia() const { return I_; }
    /// Shear correction factor k [-].
    constexpr double shear_factor() const { return k_; }

    /// Axial rigidity EA [F].
    constexpr double axial_stiffness() const { return E_ * A_; }
    /// Bending rigidity EI [F·L²].
    constexpr double bending_stiffness() const { return E_ * I_; }
    /// Shear rigidity k G A [F].
    constexpr double shear_stiffness() const { return k_ * G_ * A_; }

    /// Zeroes D and writes EA, EI and kGA on its diagonal.
    constexpr void build_tangent()
    {
        D_.setZero();
        D_(0, 0) = axial_stiffness();
        D_(1, 1) = bending_stiffness();
        D_(2, 2) = shear_stiffness();
    }

    /// Sets the material and section properties, then fills D.
    ///
    /// \param parameters  constants of the section
    constexpr void build_tangent(const Section2DParameters& parameters)
    {
        E_ = parameters.E;
        G_ = parameters.G;
        A_ = parameters.A;
        I_ = parameters.I;
        k_ = parameters.k;
        build_tangent();
    }

    /// Constants the section was built from.
    [[nodiscard]] constexpr Section2DParameters parameters() const noexcept
    {
        return {.E = E_, .G = G_, .A = A_, .I = I_, .k = k_};
    }

    /// Section from its constants, with D filled, for example
    /// ElasticSection2D{{.E = E, .G = G, .A = A, .I = I}}.
    ///
    /// \param parameters  constants of the section
    constexpr explicit ElasticSection2D(const Section2DParameters& parameters)
        : E_{parameters.E}, G_{parameters.G}, A_{parameters.A}, I_{parameters.I}, k_{parameters.k}
    {
        build_tangent();
    }

    /// Writes the properties and D to a stream.
    ///
    /// \param os  stream that receives the text, std::cout by default
    void print_section_properties(std::ostream& os = std::cout) const
    {
        os << "=== Timoshenko Beam Section 2D ===" << std::endl;
        os << "E = " << E_ << "  G = " << G_ << std::endl;
        os << "A = " << A_ << "  I = " << I_ << "  k = " << k_ << std::endl;
        os << std::endl;
        os << "Section stiffness matrix D_s:" << std::endl;
        os << stiffness_matrix() << std::endl;
    }
};

// Compile-time checks that both sections, and the base law over Timoshenko3D, model mat::Law
// and mat::LinearLaw.

static_assert(Law<ElasticSection3D>, "ElasticSection3D must satisfy Law");

static_assert(LinearLaw<ElasticSection3D>, "ElasticSection3D must satisfy LinearLaw");

static_assert(Law<ElasticSection2D>, "ElasticSection2D must satisfy Law");

static_assert(LinearLaw<ElasticSection2D>, "ElasticSection2D must satisfy LinearLaw");

static_assert(LinearLaw<detail::LinearElastic<Timoshenko3D>>,
              "LinearElastic<Timoshenko3D> must satisfy LinearLaw");

// Both sections report their elastic properties to section_snapshot: the 3D section per axis,
// the plane section with one inertia and one shear factor.
static_assert(BeamSectionLaw<ElasticSection3D> && BeamSectionLaw<ElasticSection2D>);

static_assert(LinearizableLaw<ElasticSection3D> && LinearizableLaw<ElasticSection2D>);
static_assert(detail::InertiaY<ElasticSection3D> && detail::InertiaZ<ElasticSection3D> &&
              detail::TorsionConstant<ElasticSection3D> &&
              detail::ShearCorrectionY<ElasticSection3D> &&
              detail::ShearCorrectionZ<ElasticSection3D> && detail::ShearModulus<ElasticSection3D>);
static_assert(detail::Inertia<ElasticSection2D> && detail::ShearFactor<ElasticSection2D> &&
              detail::ShearModulus<ElasticSection2D>);

} // namespace fall_n::mat
