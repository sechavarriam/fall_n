// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Finite-strain isotropic damage law mat::FiniteStrainDamage: the second Piola–Kirchhoff stress
/// of a mat::StoredEnergy model degraded by g(d), S = g(d) S₀(E), with d driven by the history of
/// a strain-based driving force Y, and its consistent tangent; the aliases mat::NeoHookeanDamage
/// and mat::SvkDamage [JirasekBazant2002_InelasticAnalysis] [BonetWood2008]
/// [SimoTaylor1985_ConsistentTangent].

#include <algorithm>
#include <cmath>
#include <concepts>
#include <format>
#include <utility>

#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/Stress.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/ConjugatePair.hh>
#include <fall_n/mat/make_strain.hh>
#include <fall_n/mat/DamageProblem.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/Hyperelastic.hh>
#include <fall_n/math/stress.hh>
#include <fall_n/Error.hh>

namespace fall_n::mat {

/// Isotropic damage law at finite strain, S = g(d) S₀(E) with S₀ = ∂W/∂E of a hyperelastic model.
///
/// For the Green–Lagrange strain E of one integration point and its state α = (κ, d):
///     Y = Y(E)                driving force, ‖E₊‖ for the default PositiveStrainNorm
///     κₙ₊₁ = max(κₙ, Y)       history, nondecreasing (irreversible, rate-independent)
///     d = d(κ), g = g(d)      evolution law, ExponentialDamage by default
///     S = g(d) S₀(E)          degraded second Piola–Kirchhoff stress
/// The damage acts on the work-conjugate pair (E, S) [JirasekBazant2002_InelasticAnalysis].
///
/// respond runs this update from the committed variables αₙ and gives S at κₙ₊₁, the derivative
/// of that function of E and the updated variables. The update is idempotent: from the variables
/// it produces, the same strain gives the same stress, so DamageProblem, which passes the updated
/// variables, obtains the same response.
///
/// Through a kin::Measures the law follows kin.stress_measure as Hyperelastic does: for
/// StressMeasure::second_piola it returns S and ∂S/∂E; otherwise it returns the Cauchy stress
/// σ = (det F)⁻¹ F S Fᵀ = (det F)⁻¹ φ_*(S), the Piola push-forward of S, and the spatial tangent
/// 𝕔 = (det F)⁻¹ φ_*(∂S/∂E), the push-forward of the material tangent [BonetWood2008]. With the
/// strain alone it gives S and ∂S/∂E.
///
/// The law models mat::ConstitutiveLaw and reads the kinematic carrier, and DamageProblem can
/// update it. Known limitation: softening is not regularized (see ExponentialDamage).
///
/// \tparam Model             stored-energy model of the intact material, models mat::StoredEnergy
/// \tparam DriverPolicy     driving force Y, models mat::DamageDriver for Model::dimension
/// \tparam EvolutionPolicy  evolution law d(κ) and g(d), models mat::DamageEvolution
template <StoredEnergy Model,
          typename DriverPolicy = PositiveStrainNorm<Model::dimension>,
          typename EvolutionPolicy = ExponentialDamage>
    requires DamageDriver<DriverPolicy, Model::dimension> && DamageEvolution<EvolutionPolicy>
class FiniteStrainDamage {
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
    /// Tangent the law returns, an N × N matrix in mixed Voigt form, not symmetric in general
    /// [F/L²].
    using tangent_type = TangentMatrix<strain_type, stress_type>;
    /// Internal variables α = (κ, d) of one integration point: the history and the damage.
    using variables_type = DamageVariables;
    /// Kinematic measures that respond reads when the cause carries them.
    using measures_type = fall_n::kin::Measures<dim>;
    /// Stored-energy model of the intact material.
    using potential_type = Model;
    /// Type of the driving-force evaluator, whose call returns Y.
    using driver_type = DriverPolicy;
    /// Type of the evolution law d(κ), g(d).
    using evolution_type = EvolutionPolicy;
    /// Engineering Voigt vector of N entries, the type of ∂Y/∂γ.
    using gradient_type = typename fall_n::kin::Measures<dim>::voigt_type;

    /// Law with value-initialized parts.
    ///
    /// For the default template arguments: λ = μ = 0 in the model (so no stiffness), and
    /// κ₀ = 10⁻⁴, κ_f = 5·10⁻³, r = 10⁻⁸ in the evolution law.
    constexpr FiniteStrainDamage() noexcept = default;

    /// Law from a model, a driving-force evaluator and an evolution law, with an undamaged stored
    /// state.
    ///
    /// \param model             stored-energy model of the intact material
    /// \param driving_force     driving-force evaluator, stored as driver()
    /// \param damage_evolution  evolution law, stored as evolution()
    constexpr explicit FiniteStrainDamage(Model model,
                                          DriverPolicy driving_force = {},
                                          EvolutionPolicy damage_evolution = {}) noexcept
        : potential_{std::move(model)},
          driver_{std::move(driving_force)},
          evolution_{std::move(damage_evolution)}
    {
    }

    /// Response at a cause from the committed variables. See mat::ConstitutiveLaw.
    ///
    /// The driving force Y is evaluated once, κ = max(κₙ, Y) and d = d(κ) are the variables after
    /// the increment, and the stress is S = g(d) S₀(E). The tangent is the derivative of that
    /// stress with the committed variables fixed (reference_tangent). It carries the damage term
    /// when Y ≥ κₙ above the threshold and is g(d) ℂ₀(E) on unloading. At Y = κₙ the stress has a
    /// corner, and the tangent is the derivative for further loading.
    ///
    /// With the kinematic measures, E = kin.green_lagrange and the result follows
    /// kin.stress_measure: S and ∂S/∂E for StressMeasure::second_piola, and otherwise the Cauchy
    /// stress σ = (det F)⁻¹ F S Fᵀ and the spatial tangent 𝕔 = (det F)⁻¹ φ_*(∂S/∂E), the
    /// push-forwards with F = kin.F (math::cauchy_stress, math::spatial_tangent). With the strain
    /// alone the result is S and ∂S/∂E.
    ///
    /// \param in   strain E in engineering Voigt form [-], committed variables (κₙ, dₙ) and, when
    ///             the cause carries them, the measures
    /// \param out  stress in tensor Voigt form [F/L²], variables after the increment and, when
    ///             requested, the tangent as an N × N mixed Voigt matrix [F/L²]
    /// \return  LawStatus::solved, because the response is explicit
    /// \throws fall_n::DomainError  when the strain alone is not that of a deformation
    /// \pre  det F > 0 when the Cauchy stress is requested (not checked)
    LawStatus respond(const LawInput<FiniteStrainDamage>& in,
                      LawOutput<FiniteStrainDamage>& out) const
    {
        if (in.measures != nullptr) {
            const auto& kin = *in.measures;
            const double Y = driver_(kin);
            out.variables = advanced(in.variables, Y);
            const auto S_eff = intact_stress(kin.green_lagrange) * degradation(out.variables);
            const bool material = kin.stress_measure == fall_n::kin::StressMeasure::second_piola;
            if (material) {
                out.stress = to_stress<dim>(S_eff);
            } else {
                out.stress = to_stress<dim>(fall_n::math::cauchy_stress(S_eff, kin.F));
            }
            if (out.tangent != nullptr) {
                const auto C_ref =
                    reference_tangent(kin.green_lagrange, out.variables, Y, driver_gradient(kin));
                if (material) {
                    *out.tangent = C_ref;
                } else {
                    *out.tangent =
                        fall_n::math::spatial_tangent(fall_n::math::Tensor4<dim>{C_ref}, kin.F)
                            .matrix();
                }
            }
        } else {
            const auto E = to_tensor<dim>(in.strain);
            const double Y = driving_force(in.strain);
            out.variables = advanced(in.variables, Y);
            out.stress = to_stress<dim>(intact_stress(E) * degradation(out.variables));
            if (out.tangent != nullptr) {
                *out.tangent = reference_tangent(E, out.variables, Y, driver_gradient(in.strain));
            }
        }
        return LawStatus::solved;
    }

    /// Stored-energy model of the intact material.
    [[nodiscard]] const Model& potential() const noexcept { return potential_; }
    /// Driving-force evaluator; driver()(kin) returns Y for a kin::Measures.
    [[nodiscard]] const DriverPolicy& driver() const noexcept { return driver_; }
    /// Evolution law d(κ), g(d).
    [[nodiscard]] const EvolutionPolicy& evolution() const noexcept { return evolution_; }

private:
    /// Driving force Y for a strain object [-].
    ///
    /// Calls the driver with the strain object when the driver accepts one; otherwise it calls
    /// the driver with reference_measures(E).
    [[nodiscard]] double driving_force(const strain_type& strain) const
    {
        if constexpr (StrainDamageDriver<DriverPolicy, strain_type>) {
            return driver_(strain);
        } else {
            return driver_(reference_measures(to_tensor<dim>(strain)));
        }
    }

    /// Gradient ∂Y/∂γ for a strain object [-]: the driver's engineering_gradient(strain) when it
    /// has one, otherwise driver_gradient(reference_measures(E)).
    [[nodiscard]] gradient_type driver_gradient(const strain_type& strain) const
    {
        if constexpr (VoigtGradientDriver<DriverPolicy, strain_type>) {
            return driver_.engineering_gradient(strain);
        } else {
            return driver_gradient(reference_measures(to_tensor<dim>(strain)));
        }
    }

    /// Gradient ∂Y/∂γ at kin [-].
    ///
    /// The driver's engineering_gradient(kin) when it has one; otherwise the tensor Voigt
    /// components of its gradient(kin) = ∂Y/∂E, which equal ∂Y/∂γ (see
    /// PositiveStrainNorm::engineering_gradient); otherwise zero, for a driver without gradient.
    [[nodiscard]] gradient_type driver_gradient(const fall_n::kin::Measures<dim>& kin) const
    {
        if constexpr (VoigtGradientDriver<DriverPolicy, fall_n::kin::Measures<dim>>) {
            return driver_.engineering_gradient(kin);
        } else if constexpr (TensorGradientDriver<DriverPolicy, fall_n::kin::Measures<dim>>) {
            return driver_.gradient(kin).voigt();
        } else {
            return gradient_type::Zero();
        }
    }

    /// State the update reaches from alpha under the driving force Y: κ = max(κₙ, Y), d = d(κ).
    [[nodiscard]] variables_type advanced(const variables_type& alpha, double driving_force) const
    {
        const double kappa = std::max(alpha.kappa, driving_force);
        return variables_type{kappa, evolution_.damage(kappa)};
    }

    /// Degradation g(d) at the damage of alpha [-].
    [[nodiscard]] double degradation(const variables_type& alpha) const
    {
        return evolution_.degradation(alpha.damage);
    }

    /// Measures with the pair (E, S) built from E alone, so that a driver that reads a
    /// kin::Measures can evaluate a strain object.
    ///
    /// E does not determine the rotation R of F = RU. The carrier is the one of a total
    /// Lagrangian point with R = I, that is F = U = (I + 2E)^½, so det F, C and every invariant
    /// of b or of the Almansi strain take the values of any F with this E [BonetWood2008]. A
    /// driving force that is objective therefore sees the exact values, and one that depends on
    /// R sees R = I.
    ///
    /// \param E  Green–Lagrange strain, tensor Voigt form [-]
    /// \throws fall_n::DomainError  when I + 2E is not positive definite, so no
    ///         deformation has the strain E
    [[nodiscard]] static fall_n::kin::Measures<dim>
    reference_measures(const fall_n::math::SymmetricTensor2<dim>& E)
    {
        const auto C = E * 2.0 + fall_n::math::SymmetricTensor2<dim>::identity();
        const double smallest = C.eigenvalues().minCoeff();
        if (!(smallest > 0.0)) {
            throw DomainError{std::format(
                "FiniteStrainDamage: the Green-Lagrange strain has the principal value {:.6g}, "
                "and a deformation needs all of them above -0.5; shorten the load step",
                0.5 * (smallest - 1.0))};
        }

        fall_n::kin::Evaluation<dim> point;
        point.F = fall_n::math::Tensor2<dim>{C.sqrt().matrix()};
        point.detF = std::sqrt(C.determinant());
        point.strain = E.voigt_engineering();
        auto kin = fall_n::kin::make_measures<fall_n::kin::TotalLagrangian>(point);
        kin.green_lagrange = E;
        return kin;
    }

    /// True when the advanced state alpha sits at a damage-loading point for the driving force Y.
    ///
    /// Tests κ > κ₀ + tol and |κ − Y| ≤ tol with tol = 10⁻¹⁰ max(1, |Y|, |κ|), a round-off
    /// margin on strain-unit values: the history follows Y and damage grows with it, so the
    /// tangent takes the damage term.
    [[nodiscard]] bool is_loading(double driving_force, const variables_type& alpha) const
    {
        const double tol =
            1.0e-10 * std::max(1.0, std::max(std::abs(driving_force), std::abs(alpha.kappa)));
        return alpha.kappa > evolution_.threshold() + tol &&
               std::abs(alpha.kappa - driving_force) <= tol;
    }

    /// Material tangent ∂S/∂E of S = g(d(κ)) S₀(E), consistent with the update κ = max(κₙ, Y)
    /// [SimoTaylor1985_ConsistentTangent].
    ///
    ///     ∂S/∂E = g(d) ℂ₀(E) + g′(d) d′(κ) S₀(E) ⊗ ∂Y/∂E   at a loading point (is_loading)
    ///     ∂S/∂E = g(d) ℂ₀(E)                               otherwise
    ///
    /// In mixed Voigt form the damage term is the rank-one matrix S₀ (∂Y/∂γ)ᵀ, a tensor Voigt
    /// column times an engineering Voigt row, so the tangent is not symmetric in general. The
    /// term is added only when the driver models SmoothDamageDriver and the evolution models
    /// SmoothEvolution. At a loading point it is the derivative for further loading; on
    /// unloading κ stays fixed and only g(d) ℂ₀ remains.
    ///
    /// \param E                       Green–Lagrange strain, tensor Voigt form [-]
    /// \param alpha                   advanced state (κₙ₊₁, dₙ₊₁), with κₙ₊₁ = max(κₙ, Y)
    /// \param driving_force           Y at E [-]
    /// \param driving_force_gradient  ∂Y/∂γ at E, engineering Voigt form [-]
    /// \return                        ∂S/∂E as an N × N mixed Voigt matrix [F/L²]
    [[nodiscard]] tangent_type reference_tangent(const fall_n::math::SymmetricTensor2<dim>& E,
                                                 const variables_type& alpha,
                                                 double driving_force,
                                                 const gradient_type& driving_force_gradient) const
    {
        tangent_type tangent = degradation(alpha) * intact_tangent(E).matrix();

        if constexpr (SmoothDamageDriver<DriverPolicy, dim> && SmoothEvolution<EvolutionPolicy>) {
            if (is_loading(driving_force, alpha)) {
                const auto S0 = intact_stress(E).voigt();
                const double dg_dk = evolution_.degradation_derivative(alpha.damage) *
                                     evolution_.damage_derivative(alpha.kappa);

                // dg/dκ times the rank-one product S₀ (∂Y/∂γ)ᵀ.
                tangent += dg_dk * (S0 * driving_force_gradient.transpose());
            }
        }

        return tangent;
    }

    /// Stress S₀(E) = ∂W/∂E of the intact material, tensor Voigt form [F/L²].
    [[nodiscard]] fall_n::math::SymmetricTensor2<dim>
    intact_stress(const fall_n::math::SymmetricTensor2<dim>& E) const
    {
        return potential_.second_piola_kirchhoff(E);
    }

    /// Tangent ℂ₀(E) = ∂S₀/∂E of the intact material, mixed Voigt form [F/L²].
    [[nodiscard]] fall_n::math::Tensor4<dim>
    intact_tangent(const fall_n::math::SymmetricTensor2<dim>& E) const
    {
        return potential_.material_tangent(E);
    }

    Model potential_{};           ///< stored-energy model of the intact material
    DriverPolicy driver_{};       ///< driving-force evaluator Y
    EvolutionPolicy evolution_{}; ///< evolution law d(κ), g(d)
};

/// Damage law over the compressible neo-Hookean model, with PositiveStrainNorm and
/// ExponentialDamage.
template <std::size_t dim>
using NeoHookeanDamage = FiniteStrainDamage<NeoHookean<dim>>;

/// Damage law over the Saint Venant–Kirchhoff model, with PositiveStrainNorm and
/// ExponentialDamage.
template <std::size_t dim>
using SvkDamage = FiniteStrainDamage<SaintVenantKirchhoff<dim>>;

// NeoHookeanDamage<3> models every law concept, and DamageProblem can update it.
static_assert(ContinuumProblem<DamageProblem, NeoHookeanDamage<3>>);
static_assert(ConstitutiveLaw<NeoHookeanDamage<3>> && ConstitutiveLaw<SvkDamage<3>>);

} // namespace fall_n::mat
