// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Constitutive law of a hyperelastic material: mat::Hyperelastic<Model> puts a
/// mat::StoredEnergy model behind the law interface of fall_n::mat, reading the engineering Voigt
/// strain of an element or a kin::Measures and returning S, or the Cauchy stress σ obtained by
/// the Piola push-forward, with the matching tangent [BonetWood2008]. Also provides the Voigt
/// conversions mat::to_tensor and mat::to_stress and the aliases mat::SvkElastic and
/// mat::NeoHookeanElastic.

#include <cstddef>
#include <concepts>
#include <memory>

#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/Stress.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/Law.hh>

#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/math/stress.hh>

namespace fall_n::mat {

/// Strain tensor from an engineering Voigt strain vector.
///
/// Normal components are copied and shear components are halved, E_ij = γ_ij / 2, so the result
/// holds tensor Voigt components in the order of SymmetricTensor2 (for dim = 3: 11, 22, 33, 23,
/// 13, 12).
///
/// \tparam dim     spatial dimension, models math::Embeddable
/// \param strain   strain in engineering Voigt form, shear γ_ij = 2 E_ij [-]
/// \return         the same strain as a SymmetricTensor2<dim> in tensor Voigt form [-]
template <std::size_t dim>
    requires fall_n::math::Embeddable<dim>
fall_n::math::SymmetricTensor2<dim>
to_tensor(const Strain<fall_n::math::voigt_size<dim>()>& strain) noexcept
{
    constexpr std::size_t N = fall_n::math::voigt_size<dim>();
    Eigen::Matrix<double, static_cast<int>(N), 1> v;

    for (std::size_t k = 0; k < N; ++k) {
        v(static_cast<Eigen::Index>(k)) = strain[k];
        if (k >= dim)
            v(static_cast<Eigen::Index>(k)) *= 0.5; // shear entry: γ_ij → E_ij
    }
    return fall_n::math::SymmetricTensor2<dim>{v};
}

/// Stress vector of the law interface from a symmetric stress tensor.
///
/// Stress<N> and SymmetricTensor2 both store tensor Voigt components (no factor on shears) in the
/// same order, so the function copies the N components.
///
/// \tparam dim  spatial dimension, models math::Embeddable
/// \param S     symmetric stress, S or σ [F/L²]
/// \return      the same components as a Stress<N> [F/L²]
template <std::size_t dim>
    requires fall_n::math::Embeddable<dim>
Stress<fall_n::math::voigt_size<dim>()>
to_stress(const fall_n::math::SymmetricTensor2<dim>& S) noexcept
{
    Stress<fall_n::math::voigt_size<dim>()> stress;
    for (std::size_t k = 0; k < fall_n::math::voigt_size<dim>(); ++k)
        stress[k] = S[k];
    return stress;
}

/// Constitutive law of a hyperelastic material, a StoredEnergy model behind the law interface.
///
/// The law has no internal variables: its response depends on the current strain only. It has
/// two entry points.
///  - An engineering Voigt strain (strain_type): the law reads it as E and returns S and ℂ.
///  - A kin::Measures: the law reads kin.green_lagrange and kin.F. For
///    StressMeasure::second_piola it returns S and ℂ. Otherwise it returns the Cauchy stress
///    σ = (det F)⁻¹ F S Fᵀ = (det F)⁻¹ φ_*(S), the Piola push-forward of S, and the spatial tangent
///    𝕔 = (det F)⁻¹ φ_*(ℂ), the push-forward of ℂ (math::cauchy_stress, math::spatial_tangent)
///    [BonetWood2008]. Under SmallStrain, kin.green_lagrange holds ε and F = I, so σ = S(ε).
///
/// Tangents are N × N matrices in the mixed Voigt form of StoredEnergy: they map engineering
/// strain increments to tensor stress increments. The law models mat::Law and
/// mat::DeformationLaw, and mat::LinearLaw when Model::has_constant_tangent is true
/// (SaintVenantKirchhoff, not NeoHookean).
///
/// \tparam Model  stored-energy model, models mat::StoredEnergy
template <StoredEnergy Model>
class Hyperelastic {

public:
    /// Spatial dimension, Model::dimension.
    static constexpr std::size_t dim = Model::dimension;
    /// Number of Voigt components N = voigt_size<dim>(): 1, 3 or 6.
    static constexpr std::size_t num_components = fall_n::math::voigt_size<dim>();

    /// Constitutive space of the law, ContinuumSpace<N>: strain and stress of a continuum point.
    using space_type = ContinuumSpace<num_components>;
    /// Strain the law reads, Strain<N> in engineering Voigt form [-].
    using strain_type = Strain<num_components>;
    /// Stress the law returns, Stress<N> in tensor Voigt form [F/L²].
    using stress_type = Stress<num_components>;
    /// Tangent the law returns, an N × N matrix in mixed Voigt form [F/L²].
    using tangent_type = TangentMatrix<strain_type, stress_type>;
    /// Kinematic measures that respond reads when the cause carries them.
    using measures_type = fall_n::kin::Measures<dim>;

    /// Second Piola–Kirchhoff stress S = ∂W/∂E for an engineering Voigt strain.
    ///
    /// The law halves the shear entries of the strain (to_tensor), reads the result as E and
    /// evaluates S. A geometrically linear element passes ε, and the law then returns S(ε).
    ///
    /// \param strain  E in engineering Voigt form [-]
    /// \return        S in tensor Voigt form [F/L²]
    [[nodiscard]] stress_type stress(const strain_type& strain) const
    {
        auto E = to_tensor<dim>(strain);
        auto S = potential_.second_piola_kirchhoff(E);
        return to_stress<dim>(S);
    }

    /// Material tangent ℂ = ∂S/∂E at an engineering Voigt strain.
    ///
    /// \param strain  E in engineering Voigt form [-]
    /// \return        ℂ as an N × N mixed Voigt matrix, dS = ℂ dγ [F/L²]
    [[nodiscard]] tangent_type tangent(const strain_type& strain) const
    {
        auto E = to_tensor<dim>(strain);
        return potential_.material_tangent(E).matrix();
    }

    /// Stress of the measure kin.stress_measure, from the Green–Lagrange strain of kin.
    ///
    /// The law evaluates S = ∂W/∂E at kin.green_lagrange, whatever kin.strain_measure says. For
    /// StressMeasure::second_piola it returns S. Otherwise it returns the Cauchy stress
    /// σ = (det F)⁻¹ F S Fᵀ = (det F)⁻¹ φ_*(S), the Piola push-forward of S with F = kin.F
    /// (math::cauchy_stress computes det F from F and does not read kin.detF).
    ///
    /// \param kin  kinematic state of the point; reads green_lagrange, F and stress_measure
    /// \return     S or σ in tensor Voigt form [F/L²]
    /// \pre        det F > 0 when σ is requested (not checked)
    [[nodiscard]] stress_type stress(const fall_n::kin::Measures<dim>& kin) const
    {
        auto S = potential_.second_piola_kirchhoff(kin.green_lagrange);
        if (kin.stress_measure == fall_n::kin::StressMeasure::second_piola) {
            return to_stress<dim>(S);
        }
        auto sigma = fall_n::math::cauchy_stress(S, kin.F);
        return to_stress<dim>(sigma);
    }

    /// Tangent that matches stress(kin): ℂ, or its push-forward 𝕔 when σ is requested.
    ///
    /// For StressMeasure::second_piola it returns ℂ = ∂S/∂E at kin.green_lagrange. Otherwise it
    /// returns the spatial tangent 𝕔 = (det F)⁻¹ φ_*(ℂ), with components
    /// 𝕔_ijkl = (det F)⁻¹ F_iI F_jJ F_kK F_lL ℂ_IJKL (math::spatial_tangent), the tangent of the
    /// Truesdell rate of σ [BonetWood2008].
    ///
    /// \param kin  kinematic state of the point; reads green_lagrange, F and stress_measure
    /// \return     ℂ or 𝕔 as an N × N mixed Voigt matrix [F/L²]
    /// \pre        det F > 0 when 𝕔 is requested (not checked)
    [[nodiscard]] tangent_type tangent(const fall_n::kin::Measures<dim>& kin) const
    {
        auto C = potential_.material_tangent(kin.green_lagrange);
        if (kin.stress_measure == fall_n::kin::StressMeasure::second_piola) {
            return C.matrix();
        }
        return fall_n::math::spatial_tangent(C, kin.F).matrix();
    }

    /// Constant material tangent ℂ, for a model whose ℂ does not depend on E.
    ///
    /// Present only when Model::has_constant_tangent is true; it makes the law a mat::LinearLaw.
    ///
    /// \return  ℂ as an N × N mixed Voigt matrix [F/L²]
    [[nodiscard]] tangent_type tangent() const
        requires(Model::has_constant_tangent)
    {
        return potential_.material_tangent().matrix();
    }

    /// Response at a cause. See mat::ConstitutiveLaw.
    ///
    /// With the kinematic measures it is the response of stress(kin) and tangent(kin), in the
    /// stress measure that the measures ask for. With the strain alone it is that of stress(E)
    /// and tangent(E).
    ///
    /// \param in   strain and, when the cause carries them, the kinematic measures
    /// \param out  stress and, when requested, the tangent
    /// \return  LawStatus::solved, because the response is explicit
    LawStatus respond(const LawInput<Hyperelastic>& in, LawOutput<Hyperelastic>& out) const
    {
        if (in.measures != nullptr) {
            out.stress = stress(*in.measures);
            if (out.tangent != nullptr) {
                *out.tangent = tangent(*in.measures);
            }
        } else {
            out.stress = stress(in.strain);
            if (out.tangent != nullptr) {
                *out.tangent = tangent(in.strain);
            }
        }
        return LawStatus::solved;
    }

    /// Tangent at a cause, which no trial changes.
    ///
    /// \param in       strain and, when the cause carries them, the kinematic measures
    /// \param tangent  tangent to write
    void linearize(const LawInput<Hyperelastic>& in,
                   const LawTrial<Hyperelastic>&,
                   tangent_type& tangent) const
    {
        tangent = in.measures != nullptr ? this->tangent(*in.measures) : this->tangent(in.strain);
    }

    /// Stored energy W(E) per unit reference volume for an engineering Voigt strain.
    ///
    /// \param strain  E in engineering Voigt form [-]
    /// \return        W [F/L²]
    [[nodiscard]] double energy(const strain_type& strain) const
    {
        auto E = to_tensor<dim>(strain);
        return potential_.energy(E);
    }

    /// Stored energy W(E) per unit reference volume at E = kin.green_lagrange.
    ///
    /// \param kin  kinematic state of the point; reads green_lagrange
    /// \return     W [F/L²]
    [[nodiscard]] double energy(const fall_n::kin::Measures<dim>& kin) const
    {
        return potential_.energy(kin.green_lagrange);
    }

    /// Stored-energy model of the law.
    [[nodiscard]] const Model& potential() const noexcept { return potential_; }
    /// Stored-energy model of the law, writable: a change of its parameters changes the law.
    [[nodiscard]] Model& potential() noexcept { return potential_; }

    /// Law whose model is constructed from args, for instance the Lamé parameters (λ, μ).
    ///
    /// \tparam Args  argument types from which Model is constructible
    /// \param args   arguments forwarded to the constructor of Model
    template <typename... Args>
        requires std::constructible_from<Model, Args...>
    explicit constexpr Hyperelastic(Args&&... args) : potential_{std::forward<Args>(args)...}
    {
    }

    /// Law with a copy of the model m, for instance SaintVenantKirchhoff<3>::from_E_nu(E, ν).
    explicit constexpr Hyperelastic(const Model& m) : potential_{m} {}
    /// Law that takes the model m by move.
    explicit constexpr Hyperelastic(Model&& m) : potential_{std::move(m)} {}

    /// Law with a value-initialized model (λ = μ = 0 for the models of StoredEnergy.hh).
    constexpr Hyperelastic() noexcept = default;

private:
    Model potential_{}; ///< stored-energy model, the only data of the law
};

/// Hyperelastic law of the Saint Venant–Kirchhoff model, a mat::LinearLaw.
template <std::size_t dim>
using SvkElastic = Hyperelastic<SaintVenantKirchhoff<dim>>;

/// Hyperelastic law of the compressible neo-Hookean model.
template <std::size_t dim>
using NeoHookeanElastic = Hyperelastic<NeoHookean<dim>>;

// The tangent of SaintVenantKirchhoff is constant, so its law is also a LinearLaw.
static_assert(Law<SvkElastic<1>>);
static_assert(Law<SvkElastic<2>>);
static_assert(Law<SvkElastic<3>>);
static_assert(LinearLaw<SvkElastic<1>>);
static_assert(LinearLaw<SvkElastic<2>>);
static_assert(LinearLaw<SvkElastic<3>>);

// The tangent of NeoHookean depends on E, so its law is a Law only.
static_assert(Law<NeoHookeanElastic<1>>);
static_assert(Law<NeoHookeanElastic<2>>);
static_assert(Law<NeoHookeanElastic<3>>);

static_assert(LinearizableLaw<SvkElastic<2>> && LinearizableLaw<SvkElastic<3>>);
static_assert(LinearizableLaw<NeoHookeanElastic<2>> && LinearizableLaw<NeoHookeanElastic<3>>);

} // namespace fall_n::mat
