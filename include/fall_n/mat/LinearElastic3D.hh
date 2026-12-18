
#pragma once

/// \file
/// Isotropic linear elastic laws. mat::LinearElastic3D fills the 6 × 6 tangent D of
/// mat::detail::LinearElastic<Solid3D> from the Young's modulus E and the Poisson's ratio ν, and
/// mat::UniaxialIsotropicRelation names the uniaxial law σ = E ε. Implements the isotropic Hooke
/// law of [Hughes2000_FEMlinearStaticDynamic].

#include <iostream>
#include <ostream>

#include <fall_n/mat/detail/LinearElastic.hh>

namespace fall_n::mat {

/// Isotropic linear elastic law for 3D solids, σ = D ε with D built from E and ν.
///
/// The strain is in engineering Voigt form {ε₁₁, ε₂₂, ε₃₃, γ₂₃, γ₁₃, γ₁₂} with γᵢⱼ = 2εᵢⱼ, and
/// the stress is {σ₁₁, σ₂₂, σ₃₃, σ₂₃, σ₁₃, σ₁₂}. With the Lamé constants
/// λ = Eν/((1 + ν)(1 − 2ν)) and μ = G = E/(2(1 + ν)), D is the 3 × 3 block with λ + 2μ on the
/// diagonal and λ off it, followed by μ on the three shear diagonal entries, that is
/// σ = λ tr(ε) I + 2μ ε [Hughes2000_FEMlinearStaticDynamic]. D is positive definite for E > 0 and
/// −1 < ν < ½. set_E() and set_v() change a parameter without rebuilding D, so build_tangent()
/// must follow them.
class LinearElastic3D : public detail::LinearElastic<Solid3D> {

public:
    /// Constitutive space, the same type as space_type: mat::Solid3D.
    using MaterialPolicy = Solid3D;

    /// Base law that stores D.
    using Base = detail::LinearElastic<Solid3D>;
    /// Strain<6> in engineering Voigt order [-], from Base.
    using Base::strain_type;
    /// Stress<6> [F/L²], from Base.
    using Base::stress_type;
    /// 6 × 6 tangent D [F/L²], from Base.
    using Base::tangent_type;

    /// Alias of Base::storage_type, the storage of the last committed strain.
    using MaterialStateT = Base::MaterialStateT;
    /// Value that the storage keeps, the same type as strain_type.
    using StateVariableT = Base::StateVariableT;
    /// Alias of strain_type.
    using StrainT        = Base::StrainT;
    /// Alias of stress_type.
    using StressT        = Base::StressT;

private:
    /// Young's modulus E [F/L²].
    double E_{0.0};
    /// Poisson's ratio ν [-].
    double nu_{0.0};

public:
    /// Sets the Young's modulus E [F/L²] without rebuilding D.
    constexpr void set_E(double E) { E_ = E; }
    /// Sets the Poisson's ratio ν [-] without rebuilding D.
    constexpr void set_v(double v) { nu_ = v; }

    /// Young's modulus E [F/L²].
    constexpr double young_modulus()  const { return E_; }
    /// Poisson's ratio ν [-].
    constexpr double poisson_ratio()  const { return nu_; }

    /// Normal diagonal entry D₁₁ = E(1 − ν)/((1 + ν)(1 − 2ν)) = λ + 2μ [F/L²].
    constexpr double c11()    const { return E_ * (1.0 - nu_) / ((1.0 + nu_) * (1.0 - 2.0 * nu_)); }
    /// Normal off-diagonal entry D₁₂ = Eν/((1 + ν)(1 − 2ν)) = λ [F/L²].
    constexpr double c12()    const { return E_ * nu_         / ((1.0 + nu_) * (1.0 - 2.0 * nu_)); }
    /// Shear modulus G = E/(2(1 + ν)) [F/L²], the same value as mu().
    constexpr double G()      const { return E_ / (2.0 * (1.0 + nu_)); }
    /// Bulk modulus K = E/(3(1 − 2ν)) [F/L²].
    constexpr double bulk_modulus()      const { return E_ / (3.0 * (1.0 - 2.0 * nu_)); }
    /// First Lamé constant λ = Eν/((1 + ν)(1 − 2ν)) [F/L²], the same value as c12().
    constexpr double lam() const { return E_ * nu_ / ((1.0 + nu_) * (1.0 - 2.0 * nu_)); }
    /// Second Lamé constant μ = E/(2(1 + ν)) [F/L²], the same value as G().
    constexpr double mu()     const { return E_ / (2.0 * (1.0 + nu_)); }

    /// Fills D from the stored E and ν.
    ///
    /// Writes the twelve nonzero entries: c11() on the normal diagonal, c12() off it within the
    /// normal block and (c11() − c12())/2 = μ on the shear diagonal. The other entries keep their
    /// value, which is zero because nothing else writes D.
    ///
    /// \pre  −1 < ν < ½ (not checked); ν = ½ divides by zero
    constexpr void build_tangent() {
        D_(0, 0) = c11();
        D_(1, 1) = c11();
        D_(2, 2) = c11();
        D_(3, 3) = (c11() - c12()) / 2.0;
        D_(4, 4) = (c11() - c12()) / 2.0;
        D_(5, 5) = (c11() - c12()) / 2.0;
        D_(0, 1) = c12();
        D_(0, 2) = c12();
        D_(1, 0) = c12();
        D_(1, 2) = c12();
        D_(2, 0) = c12();
        D_(2, 1) = c12();
    }

    /// Sets E and ν, then fills D.
    ///
    /// \param young_modulus  Young's modulus E [F/L²]
    /// \param poisson_ratio  Poisson's ratio ν [-]
    /// \pre   −1 < ν < ½ (not checked)
    constexpr void build_tangent(double young_modulus, double poisson_ratio) {
        E_ = young_modulus;
        nu_ = poisson_ratio;
        build_tangent();
    }

    /// Writes E and ν to a stream.
    ///
    /// \param os  stream that receives the text, std::cout by default
    void print_constitutive_parameters(std::ostream& os = std::cout) const {
        os << "E = " << E_ << ", ν = " << nu_ << std::endl;
    }

    /// Law with modulus E and ratio ν, with D filled.
    ///
    /// \param young_modulus  Young's modulus E [F/L²]
    /// \param poisson_ratio  Poisson's ratio ν [-]
    /// \pre   −1 < ν < ½ (not checked)
    constexpr LinearElastic3D(double young_modulus, double poisson_ratio)
        : E_{young_modulus}, nu_{poisson_ratio}
    {
        build_tangent();
    }

    /// Law with E = ν = 0 and D = 0.
    constexpr LinearElastic3D() = default;
};

/// Uniaxial linear elastic law σ = E ε, mat::detail::LinearElastic<Uniaxial>.
using UniaxialIsotropicRelation = detail::LinearElastic<Uniaxial>;

}  // namespace fall_n::mat
