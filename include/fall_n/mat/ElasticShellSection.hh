// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Elastic section law of a Reissner–Mindlin shell. mat::ElasticShellSection fills the 8 × 8
/// block-diagonal section tangent of mat::detail::LinearElastic<Shell3D> from its constants
/// mat::ShellParameters: the Young's modulus E, the Poisson's ratio ν, the thickness t and the
/// transverse shear correction factor k of a homogeneous isotropic shell. Implements the plate
/// constitutive law of [Oñate2013_StructuralFEM2].

#include <iostream>
#include <ostream>

#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/detail/LinearElastic.hh>

namespace fall_n::mat {

/// Constants of the elastic shell section ElasticShellSection.
///
/// The fields follow the order of use: E, ν and t, then the shear correction factor. The
/// properties have no meaningful default; a section built from the zero defaults has D = 0.
struct ShellParameters {
    /// Young's modulus E [F/L²]; 0 by default.
    double E{0.0};
    /// Poisson's ratio ν, −1 < ν < 1 [-]; 0 by default.
    double nu{0.0};
    /// Shell thickness t > 0 [L]; 0 by default.
    double t{0.0};
    /// Transverse shear correction factor k [-]; 5/6 by default.
    double k{5.0 / 6.0};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const ShellParameters&) const = default;
};

/// Elastic section law of a homogeneous isotropic Reissner–Mindlin shell, s = D e.
///
/// The generalized strain e and the resultants s pair as
///   [0] ε₁₁ [1] ε₂₂ [2] γ₁₂   membrane strains [-]          with N₁₁, N₂₂, N₁₂ [F/L]
///   [3] κ₁₁ [4] κ₂₂ [5] κ₁₂   curvatures [1/L]              with M₁₁, M₂₂, M₁₂ [F·L/L]
///   [6] γ₁₃ [7] γ₂₃           transverse shear strains [-]  with Q₁, Q₂ [F/L]
/// where γ₁₂ and κ₁₂ are engineering components (twice the tensor component), as the shell
/// elements compute them. With the plane-stress pattern C₀ = [1 ν 0; ν 1 0; 0 0 (1 − ν)/2],
///   D = blkdiag( E t/(1 − ν²) C₀,  E t³/(12(1 − ν²)) C₀,  k G t I₂ ),   G = E/(2(1 + ν))
/// [Oñate2013_StructuralFEM2]. There is no membrane–bending coupling, which holds for a section
/// symmetric about the mid-surface. k defaults to 5/6, the factor that matches the shear strain
/// energy of a parabolic distribution of transverse shear stress through a homogeneous thickness.
///
/// set_matrix() replaces D with any 8 × 8 matrix, a laminate for instance. The parameter
/// accessors then keep the isotropic values, which do not describe that D.
class ElasticShellSection : public detail::LinearElastic<Shell3D> {

public:
    /// Base law that stores D.
    using Base = detail::LinearElastic<Shell3D>;
    /// Generalized strain e of the shell, ShellStrain<8, 3>.
    using Base::strain_type;
    /// Resultants s of the shell, ShellResultants<8>.
    using Base::stress_type;
    /// 8 × 8 section tangent D.
    using Base::tangent_type;
    /// Constants of the section.
    using parameters_type = ShellParameters;

private:
    double E_{0.0};       ///< Young's modulus E [F/L²].
    double nu_{0.0};      ///< Poisson's ratio ν [-].
    double t_{0.0};       ///< Shell thickness t [L].
    double k_{5.0 / 6.0}; ///< Transverse shear correction factor k [-].

public:
    /// Young's modulus E [F/L²].
    constexpr double young_modulus() const { return E_; }
    /// Poisson's ratio ν [-].
    constexpr double poisson_ratio() const { return nu_; }
    /// Shell thickness t [L].
    constexpr double thickness() const { return t_; }
    /// Transverse shear correction factor k [-].
    constexpr double shear_factor() const { return k_; }

    /// Shear modulus G = E/(2(1 + ν)) [F/L²].
    constexpr double shear_modulus() const { return E_ / (2.0 * (1.0 + nu_)); }

    /// Membrane rigidity E t/(1 − ν²) [F/L], the scale of the membrane block.
    constexpr double membrane_stiffness() const { return E_ * t_ / (1.0 - nu_ * nu_); }
    /// Flexural rigidity E t³/(12(1 − ν²)) [F·L], the scale of the bending block.
    constexpr double bending_stiffness() const
    {
        return E_ * t_ * t_ * t_ / (12.0 * (1.0 - nu_ * nu_));
    }
    /// Transverse shear rigidity k G t [F/L], the diagonal of the shear block.
    constexpr double shear_stiffness() const { return k_ * shear_modulus() * t_; }

    /// Zeroes D and fills its three blocks from E, ν, t and k.
    ///
    /// A matrix given to set_matrix() is discarded.
    ///
    /// \pre  −1 < ν < 1 (not checked); ν = ±1 divides by zero
    constexpr void build_tangent()
    {
        D_.setZero();

        const double Dm = membrane_stiffness();
        const double Db = bending_stiffness();
        const double Ds = shear_stiffness();

        // Membrane block, rows and columns 0 to 2.
        D_(0, 0) = Dm;
        D_(0, 1) = Dm * nu_;
        D_(1, 0) = Dm * nu_;
        D_(1, 1) = Dm;
        D_(2, 2) = Dm * (1.0 - nu_) / 2.0;

        // Bending block, rows and columns 3 to 5.
        D_(3, 3) = Db;
        D_(3, 4) = Db * nu_;
        D_(4, 3) = Db * nu_;
        D_(4, 4) = Db;
        D_(5, 5) = Db * (1.0 - nu_) / 2.0;

        // Transverse shear block, rows and columns 6 and 7.
        D_(6, 6) = Ds;
        D_(7, 7) = Ds;
    }

    /// Sets E, ν, t and k, then fills D.
    ///
    /// \param parameters  constants of the section
    constexpr void build_tangent(const ShellParameters& parameters)
    {
        E_ = parameters.E;
        nu_ = parameters.nu;
        t_ = parameters.t;
        k_ = parameters.k;
        build_tangent();
    }

    /// Constants the section was built from.
    [[nodiscard]] constexpr ShellParameters parameters() const noexcept
    {
        return {.E = E_, .nu = nu_, .t = t_, .k = k_};
    }

    /// Replaces D with a given section tangent.
    ///
    /// E, ν, t and k keep their values, so the parameter accessors do not describe D. A later
    /// build_tangent() overwrites the matrix.
    ///
    /// \param D  8 × 8 section tangent in the component order of the class
    void set_matrix(const tangent_type& D) { D_ = D; }

    /// Section from its constants, with D filled, for example
    /// ElasticShellSection{{.E = E, .nu = nu, .t = t}}.
    ///
    /// \param parameters  constants of the section
    /// \pre   −1 < ν < 1 and t > 0 (not checked)
    constexpr explicit ElasticShellSection(const ShellParameters& parameters)
        : E_{parameters.E}, nu_{parameters.nu}, t_{parameters.t}, k_{parameters.k}
    {
        build_tangent();
    }

    /// Writes E, ν, t, k and D to a stream.
    ///
    /// \param os  stream that receives the text, std::cout by default
    void print_section_properties(std::ostream& os = std::cout) const
    {
        os << "=== Mindlin-Reissner Shell Section ===" << std::endl;
        os << "E = " << E_ << "  nu = " << nu_ << "  t = " << t_ << std::endl;
        os << "kappa = " << k_ << std::endl;
        os << std::endl;
        os << "Section stiffness matrix D_s:" << std::endl;
        os << stiffness_matrix() << std::endl;
    }
};

// The section reports its elastic properties to section_snapshot.
static_assert(ShellSectionLaw<ElasticShellSection> && detail::ShearModulus<ElasticShellSection> &&
              detail::ShearFactor<ElasticShellSection>);

static_assert(LinearizableLaw<ElasticShellSection>);

} // namespace fall_n::mat
