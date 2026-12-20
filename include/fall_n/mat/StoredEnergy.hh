// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Stored-energy functions W(E) of isotropic hyperelasticity in the Green–Lagrange strain E, with
/// the second Piola–Kirchhoff stress S = ∂W/∂E and the material tangent ℂ = ∂²W/∂E² (the
/// constitutive tangent D written as a fourth-order tensor): the concept mat::StoredEnergy, the
/// Saint Venant–Kirchhoff model mat::SaintVenantKirchhoff and the compressible neo-Hookean model
/// mat::NeoHookean [BonetWood2008] [Holzapfel2000]. Strains enter in tensor Voigt form and
/// tangents leave in the mixed Voigt form described at mat::StoredEnergy.

#include <cstddef>
#include <cmath>
#include <concepts>

#include <fall_n/mat/detail/poisson_ratio.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/math/Tensor4.hh>
#include <fall_n/math/stress.hh>

namespace fall_n::mat {

/// Interface of a hyperelastic stored-energy model, the template argument of HyperelasticRelation.
///
/// A model m of type M has a static member M::dimension = dim and evaluates, for a Green–Lagrange
/// strain E given as a SymmetricTensor2<dim> in tensor Voigt form (shear entries E_ij, no
/// factor 2):
///  - m.energy(E): the stored energy W(E) per unit reference volume [F/L²];
///  - m.second_piola_kirchhoff(E): S = ∂W/∂E [F/L²];
///  - m.material_tangent(E): ℂ = ∂S/∂E [F/L²], a Tensor4<dim> in mixed Voigt form.
///
/// Mixed Voigt form: entry (I, J) is the tensor component ℂ_ijkl, with (i, j) the index pair of
/// I and (k, l) that of J, without factors. It maps an engineering Voigt strain increment
/// (γ_kl = 2 E_kl on shears) to the tensor Voigt stress increment, dS_I = Σ_J ℂ(I, J) dγ_J,
/// because the two terms ℂ_ijkl dE_kl and ℂ_ijlk dE_lk of a shear pair add up to ℂ_ijkl dγ_kl.
/// It is the convention of Tensor4::isotropic_lame and of an element stiffness ∫ Bᵀ ℂ B dV with
/// B in engineering Voigt form.
///
/// \tparam M  model type; M::dimension models math::Embeddable (1 ≤ dim ≤ 3)
template <typename M>
concept StoredEnergy = fall_n::math::Embeddable<M::dimension> &&
                       requires(const M& m, const fall_n::math::SymmetricTensor2<M::dimension>& E) {
                           { m.energy(E) } -> std::convertible_to<double>;
                           {
                               m.second_piola_kirchhoff(E)
                           } -> std::same_as<fall_n::math::SymmetricTensor2<M::dimension>>;
                           {
                               m.material_tangent(E)
                           } -> std::same_as<fall_n::math::Tensor4<M::dimension>>;
                       };

/// Saint Venant–Kirchhoff model, Hooke's law written in E and S [BonetWood2008] [Holzapfel2000].
///
///     W(E) = λ/2 (tr E)² + μ E : E,   S = λ (tr E) I + 2μ E,   ℂ = λ I ⊗ I + 2μ 𝕀ˢʸᵐ
///
/// with 𝕀ˢʸᵐ the symmetric fourth-order identity. ℂ does not depend on E, so
/// has_constant_tangent is true and material_tangent() also exists without argument. W depends
/// on F only through E, so the model is objective. To first order in the displacement gradient
/// it reproduces isotropic linear elasticity with the same λ and μ.
///
/// Known limitation: W is not polyconvex and stays bounded as det F → 0 (W(F = 0) = 9λ/8 + 3μ/4
/// for dim = 3), so the model does not resist total compression and its response under large
/// compressive strain is not physical. It suits large rotations with moderate strains.
///
/// For dim < 3, E is the in-plane (or axial) block of a three-dimensional strain whose other
/// components vanish: plane strain for dim = 2, uniaxial strain for dim = 1.
///
/// \tparam dim  spatial dimension, models math::Embeddable (1 ≤ dim ≤ 3)
template <std::size_t dim>
    requires fall_n::math::Embeddable<dim>
class SaintVenantKirchhoff {

    double lam_{0.0}; ///< first Lamé parameter λ [F/L²]
    double mu_{0.0};  ///< shear modulus μ, the second Lamé parameter [F/L²]

public:
    /// Spatial dimension dim, read by StoredEnergy and HyperelasticRelation.
    static constexpr std::size_t dimension = dim;
    /// True: ℂ does not depend on E, so HyperelasticRelation offers tangent() without argument.
    static constexpr bool has_constant_tangent = true;

    /// Model with the Lamé parameters λ and μ.
    ///
    /// \param lambda  first Lamé parameter λ [F/L²]
    /// \param mu      shear modulus μ [F/L²]
    /// \pre           μ > 0 and 3λ + 2μ > 0, for a positive definite ℂ (not checked)
    constexpr SaintVenantKirchhoff(double lambda, double mu) noexcept : lam_{lambda}, mu_{mu} {}

    /// Model from Young's modulus and Poisson's ratio.
    ///
    /// Uses the three-dimensional relations λ = Eν / ((1 + ν)(1 − 2ν)) and μ = E / (2(1 + ν)),
    /// which also hold for dim = 2 because the model is then in plane strain.
    ///
    /// \param E   Young's modulus (not the Green–Lagrange strain) [F/L²]
    /// \param nu  Poisson's ratio ν [-]
    /// \return    the model with these λ and μ
    /// \throws fall_n::Error of kind input unless E > 0 and −1 < ν < ½
    static constexpr SaintVenantKirchhoff from_E_nu(double E, double nu)
    {
        detail::require_young_modulus("fall_n::mat::SaintVenantKirchhoff", E);
        detail::require_poisson_ratio("fall_n::mat::SaintVenantKirchhoff", nu);
        double lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        double mu = E / (2.0 * (1.0 + nu));
        return SaintVenantKirchhoff{lam, mu};
    }

    /// Model with λ = μ = 0, which has no stiffness; assign a constructed model before use.
    constexpr SaintVenantKirchhoff() noexcept = default;

    /// Stored energy W = λ/2 (tr E)² + μ E : E per unit reference volume.
    ///
    /// \param E  Green–Lagrange strain, tensor Voigt form [-]
    /// \return   W [F/L²]
    [[nodiscard]] double energy(const fall_n::math::SymmetricTensor2<dim>& E) const noexcept
    {
        const double trE = E.trace();
        const double E_E = E.double_contract(E);
        return 0.5 * lam_ * trE * trE + mu_ * E_E;
    }

    /// Second Piola–Kirchhoff stress S = ∂W/∂E = λ (tr E) I + 2μ E.
    ///
    /// \param E  Green–Lagrange strain, tensor Voigt form [-]
    /// \return   S, tensor Voigt form [F/L²]
    [[nodiscard]] fall_n::math::SymmetricTensor2<dim>
    second_piola_kirchhoff(const fall_n::math::SymmetricTensor2<dim>& E) const noexcept
    {
        return fall_n::math::SymmetricTensor2<dim>::identity() * (lam_ * E.trace()) +
               E * (2.0 * mu_);
    }

    /// Material tangent ℂ = ∂S/∂E = λ I ⊗ I + 2μ 𝕀ˢʸᵐ, independent of E.
    ///
    /// \param E  Green–Lagrange strain, not read [-]
    /// \return   ℂ in mixed Voigt form, equal to Tensor4::isotropic_lame(λ, μ) [F/L²]
    [[nodiscard]] fall_n::math::Tensor4<dim>
    material_tangent([[maybe_unused]] const fall_n::math::SymmetricTensor2<dim>& E) const noexcept
    {
        return fall_n::math::Tensor4<dim>::isotropic_lame(lam_, mu_);
    }

    /// Material tangent ℂ without a strain argument, the value of material_tangent(E).
    ///
    /// \return  ℂ in mixed Voigt form [F/L²]
    [[nodiscard]] fall_n::math::Tensor4<dim> material_tangent() const noexcept
    {
        return fall_n::math::Tensor4<dim>::isotropic_lame(lam_, mu_);
    }

    /// First Lamé parameter λ [F/L²].
    [[nodiscard]] constexpr double lam() const noexcept { return lam_; }
    /// Shear modulus μ, the second Lamé parameter [F/L²].
    [[nodiscard]] constexpr double mu() const noexcept { return mu_; }
    /// Shear modulus μ [F/L²], the value of mu().
    [[nodiscard]] constexpr double shear_modulus() const noexcept { return mu_; }

    /// Young's modulus μ(3λ + 2μ)/(λ + μ) [F/L²], the inverse of the map in from_E_nu.
    [[nodiscard]] constexpr double young_modulus() const noexcept
    {
        return mu_ * (3.0 * lam_ + 2.0 * mu_) / (lam_ + mu_);
    }

    /// Poisson's ratio ν = λ / (2(λ + μ)) [-], the inverse of the map in from_E_nu.
    [[nodiscard]] constexpr double poisson_ratio() const noexcept
    {
        return lam_ / (2.0 * (lam_ + mu_));
    }
};

/// Compressible neo-Hookean model with a logarithmic volumetric term [BonetWood2008].
///
///     W(C) = μ/2 (tr C − dim) − μ ln J + λ/2 (ln J)²,   C = I + 2E,   J = √(det C) = det F
///     S = μ (I − C⁻¹) + λ (ln J) C⁻¹
///     ℂ_IJKL = λ C⁻¹_IJ C⁻¹_KL + (μ − λ ln J)(C⁻¹_IK C⁻¹_JL + C⁻¹_IL C⁻¹_JK)
///
/// The model computes J from C, so it reads E only and assumes det F > 0. At E = 0 the tangent
/// is λ I ⊗ I + 2μ 𝕀ˢʸᵐ, the isotropic linear-elastic one. W depends on F only through C, so the
/// model is objective. W → +∞ as det F → 0⁺, so the model resists total compression. For μ > 0
/// and λ > 0 the volumetric part −μ ln J + λ/2 (ln J)² is convex in J for J < exp(1 + μ/λ)
/// (about 5.3 at ν = 0.3), and W is polyconvex in that range. ℂ depends on E, so
/// has_constant_tangent is false.
///
/// For dim < 3 the model is the three-dimensional one with unit out-of-plane stretch (plane
/// strain for dim = 2, uniaxial strain for dim = 1), for which tr C − dim and det C equal their
/// three-dimensional values.
///
/// \tparam dim  spatial dimension, models math::Embeddable (1 ≤ dim ≤ 3)
template <std::size_t dim>
    requires fall_n::math::Embeddable<dim>
class NeoHookean {

    double lam_{0.0}; ///< first Lamé parameter λ [F/L²]
    double mu_{0.0};  ///< shear modulus μ, the second Lamé parameter [F/L²]

public:
    /// Spatial dimension dim, read by StoredEnergy and HyperelasticRelation.
    static constexpr std::size_t dimension = dim;
    /// False: ℂ depends on E, so HyperelasticRelation offers no tangent() without argument.
    static constexpr bool has_constant_tangent = false;

    /// Model with the Lamé parameters λ and μ.
    ///
    /// \param lambda  first Lamé parameter λ [F/L²]
    /// \param mu      shear modulus μ [F/L²]
    /// \pre           μ > 0 and λ > 0 (not checked)
    constexpr NeoHookean(double lambda, double mu) noexcept : lam_{lambda}, mu_{mu} {}

    /// Model from Young's modulus and Poisson's ratio, with the small-strain values of λ and μ.
    ///
    /// Uses λ = Eν / ((1 + ν)(1 − 2ν)) and μ = E / (2(1 + ν)), so the tangent at E = 0 is the
    /// isotropic linear-elastic one with these E and ν.
    ///
    /// \param E   Young's modulus (not the Green–Lagrange strain) [F/L²]
    /// \param nu  Poisson's ratio ν [-]
    /// \return    the model with these λ and μ
    /// \throws fall_n::Error of kind input unless E > 0 and −1 < ν < ½
    static constexpr NeoHookean from_E_nu(double E, double nu)
    {
        detail::require_young_modulus("fall_n::mat::NeoHookean", E);
        detail::require_poisson_ratio("fall_n::mat::NeoHookean", nu);
        double lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        double mu = E / (2.0 * (1.0 + nu));
        return NeoHookean{lam, mu};
    }

    /// Model with λ = μ = 0, which has no stiffness; assign a constructed model before use.
    constexpr NeoHookean() noexcept = default;

    /// Stored energy W = μ/2 (tr C − dim) − μ ln J + λ/2 (ln J)² per unit reference volume.
    ///
    /// \param E  Green–Lagrange strain, tensor Voigt form [-]
    /// \return   W [F/L²]
    /// \pre      det C = det(I + 2E) > 0 (not checked); otherwise W is not finite
    [[nodiscard]] double energy(const fall_n::math::SymmetricTensor2<dim>& E) const noexcept
    {
        auto C = E * 2.0 + fall_n::math::SymmetricTensor2<dim>::identity();
        double I1 = C.trace();
        double J = std::sqrt(C.determinant());
        double lnJ = std::log(J);

        return 0.5 * mu_ * (I1 - static_cast<double>(dim)) - mu_ * lnJ + 0.5 * lam_ * lnJ * lnJ;
    }

    /// Second Piola–Kirchhoff stress S = ∂W/∂E = μ (I − C⁻¹) + λ (ln J) C⁻¹.
    ///
    /// \param E  Green–Lagrange strain, tensor Voigt form [-]
    /// \return   S, tensor Voigt form [F/L²]
    /// \pre      det C = det(I + 2E) > 0 (not checked)
    [[nodiscard]] fall_n::math::SymmetricTensor2<dim>
    second_piola_kirchhoff(const fall_n::math::SymmetricTensor2<dim>& E) const noexcept
    {
        auto I = fall_n::math::SymmetricTensor2<dim>::identity();
        auto C = E * 2.0 + I;
        auto C_inv = C.inverse();
        double J = std::sqrt(C.determinant());
        double lnJ = std::log(J);

        return (I - C_inv) * mu_ + C_inv * (lam_ * lnJ);
    }

    /// Material tangent ℂ = ∂S/∂E = λ C⁻¹ ⊗ C⁻¹ + 2(μ − λ ln J) 𝕀_C⁻¹.
    ///
    /// Here (𝕀_C⁻¹)_IJKL = ½(C⁻¹_IK C⁻¹_JL + C⁻¹_IL C⁻¹_JK) = −∂C⁻¹_IJ/∂C_KL, so
    /// ℂ_IJKL = λ C⁻¹_IJ C⁻¹_KL + α (C⁻¹_IK C⁻¹_JL + C⁻¹_IL C⁻¹_JK) with α = μ − λ ln J. Entry
    /// (A, B) of the result is the component ℂ_ijkl with (i, j) the index pair of A and (k, l)
    /// that of B, the mixed Voigt form of StoredEnergy.
    ///
    /// \param E  Green–Lagrange strain, tensor Voigt form [-]
    /// \return   ℂ in mixed Voigt form [F/L²]
    /// \pre      det C = det(I + 2E) > 0 (not checked)
    [[nodiscard]] fall_n::math::Tensor4<dim>
    material_tangent(const fall_n::math::SymmetricTensor2<dim>& E) const noexcept
    {
        auto I = fall_n::math::SymmetricTensor2<dim>::identity();
        auto C = E * 2.0 + I;
        auto C_inv = C.inverse();
        double J = std::sqrt(C.determinant());
        double lnJ = std::log(J);
        double alpha = mu_ - lam_ * lnJ;

        constexpr std::size_t N = fall_n::math::voigt_size<dim>();
        using VoigtMatT = Eigen::Matrix<double, static_cast<int>(N), static_cast<int>(N)>;
        VoigtMatT CC;

        for (std::size_t A = 0; A < N; ++A) {
            auto [i, j] = fall_n::math::SymmetricTensor2<dim>::tensor_indices(A);
            for (std::size_t B = 0; B < N; ++B) {
                auto [k, l] = fall_n::math::SymmetricTensor2<dim>::tensor_indices(B);

                CC(static_cast<Eigen::Index>(A), static_cast<Eigen::Index>(B)) =
                    lam_ * C_inv(i, j) * C_inv(k, l) +
                    alpha * (C_inv(i, k) * C_inv(j, l) + C_inv(i, l) * C_inv(j, k));
            }
        }

        return fall_n::math::Tensor4<dim>{CC};
    }

    /// First Lamé parameter λ [F/L²].
    [[nodiscard]] constexpr double lam() const noexcept { return lam_; }
    /// Shear modulus μ, the second Lamé parameter [F/L²].
    [[nodiscard]] constexpr double mu() const noexcept { return mu_; }
    /// Shear modulus μ [F/L²], the value of mu().
    [[nodiscard]] constexpr double shear_modulus() const noexcept { return mu_; }

    /// Young's modulus μ(3λ + 2μ)/(λ + μ) of the tangent at E = 0 [F/L²].
    [[nodiscard]] constexpr double young_modulus() const noexcept
    {
        return mu_ * (3.0 * lam_ + 2.0 * mu_) / (lam_ + mu_);
    }

    /// Poisson's ratio ν = λ / (2(λ + μ)) of the tangent at E = 0 [-].
    [[nodiscard]] constexpr double poisson_ratio() const noexcept
    {
        return lam_ / (2.0 * (lam_ + mu_));
    }
};

// Both models satisfy StoredEnergy in every admissible dimension.
static_assert(StoredEnergy<SaintVenantKirchhoff<1>>);
static_assert(StoredEnergy<SaintVenantKirchhoff<2>>);
static_assert(StoredEnergy<SaintVenantKirchhoff<3>>);

static_assert(StoredEnergy<NeoHookean<1>>);
static_assert(StoredEnergy<NeoHookean<2>>);
static_assert(StoredEnergy<NeoHookean<3>>);

} // namespace fall_n::mat
