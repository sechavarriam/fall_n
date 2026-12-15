#ifndef FALL_N_FINITE_STRAIN_DAMAGE_RELATION_HH
#define FALL_N_FINITE_STRAIN_DAMAGE_RELATION_HH

// =============================================================================
//  FiniteStrainDamageRelation — isotropic finite-strain scalar-damage law
// =============================================================================
//
//  The library's first finite-strain inelastic continuum law.  It degrades an
//  elastic finite-strain response by a scalar isotropic damage variable:
//
//    driving force   Y      = ‖E₊‖, the norm of the positive (tensile)
//                             spectral part of the Green–Lagrange strain E
//    history         κ_{n+1}= max(κ_n, Y)       (rate-independent, irreversible)
//    damage          d      = 1 − exp(−(κ − κ₀)/κ_f)   for κ > κ₀, else 0
//    degradation     g(d)   = r + (1 − r)(1 − d)²      (residual stiffness r)
//    effective stress S     = g(d) · S₀(E)
//
//  The work-conjugate pair it degrades is (E, 2nd Piola–Kirchhoff S).  κ₀ and
//  κ_f carry strain-equivalent units (thresholds/scales on the driving force Y).
//
// =============================================================================

#include <concepts>
#include <utility>

#include "../materials/MaterialPolicy.hh"
#include "../materials/Strain.hh"
#include "../materials/Stress.hh"
#include "../materials/ConstitutiveRelation.hh"
#include "../materials/DeformationLaw.hh"
#include "FiniteStrainDamageLocalProblem.hh"
#include "HyperelasticModel.hh"
#include "HyperelasticRelation.hh"
#include <fall_n/math/stress.hh>

namespace fall_n::mat {

template <
    StoredEnergy Model,
    typename DrivingForceT = PositiveStrainNorm<Model::dimension>,
    typename DamageEvolutionT = ExponentialDamageEvolution
>
    requires DamageDriver<DrivingForceT, Model::dimension> &&
             DamageEvolution<DamageEvolutionT>
class FiniteStrainDamage {
public:
    static constexpr std::size_t dim = Model::dimension;
    static constexpr std::size_t num_components = fall_n::math::voigt_size<dim>();

    using space_type = ContinuumSpace<num_components>;
    using MaterialPolicy = space_type;
    using strain_type = Strain<num_components>;
    using stress_type = Stress<num_components>;
    using tangent_type = TangentMatrix<strain_type, stress_type>;
    using state_type = DamageState;
    using potential_type = Model;
    using driver_type = DrivingForceT;
    using evolution_type = DamageEvolutionT;
    using gradient_type = typename fall_n::kin::Measures<dim>::voigt_type;

    constexpr FiniteStrainDamage() noexcept = default;

    constexpr explicit FiniteStrainDamage(
        Model model,
        DrivingForceT driving_force = {},
        DamageEvolutionT damage_evolution = {}) noexcept
        : potential_{std::move(model)}
        , driver_{std::move(driving_force)}
        , evolution_{std::move(damage_evolution)}
    {}

    [[nodiscard]] stress_type stress(const strain_type& strain) const {
        return stress(strain, state_);
    }

    [[nodiscard]] tangent_type tangent(const strain_type& strain) const {
        return tangent(strain, state_);
    }

    void commit(const strain_type& strain) {
        commit(state_, strain);
    }

    [[nodiscard]] const state_type& state() const noexcept {
        return state_;
    }

    [[nodiscard]] stress_type stress(
        const strain_type& strain,
        const state_type& alpha) const
    {
        const auto E = to_tensor<dim>(strain);
        return to_stress<dim>(
            intact_stress(E) * degradation(alpha));
    }

    [[nodiscard]] tangent_type tangent(
        const strain_type& strain,
        const state_type& alpha) const
    {
        const auto E = to_tensor<dim>(strain);
        const double Y = driving_force(strain);
        return reference_tangent(
            E,
            alpha,
            Y,
            driver_gradient(strain));
    }

    void commit(state_type& alpha, const strain_type& strain) const {
        const double kappa_trial =
            std::max(alpha.kappa, driving_force(strain));
        alpha.kappa = kappa_trial;
        alpha.damage = evolution_.damage(kappa_trial);
    }

    [[nodiscard]] stress_type stress(
        const fall_n::kin::Measures<dim>& kin) const
    {
        return stress(kin, state_);
    }

    [[nodiscard]] tangent_type tangent(
        const fall_n::kin::Measures<dim>& kin) const
    {
        return tangent(kin, state_);
    }

    [[nodiscard]] stress_type stress(
        const fall_n::kin::Measures<dim>& kin,
        const state_type& alpha) const
    {
        const auto S_eff =
            intact_stress(kin.green_lagrange) * degradation(alpha);

        if (kin.stress_measure == fall_n::kin::StressMeasure::second_piola) {
            return to_stress<dim>(S_eff);
        }

        return to_stress<dim>(fall_n::math::cauchy_stress(S_eff, kin.F));
    }

    [[nodiscard]] tangent_type tangent(
        const fall_n::kin::Measures<dim>& kin,
        const state_type& alpha) const
    {
        const auto C_ref = reference_tangent(
            kin.green_lagrange,
            alpha,
            driver_(kin),
            driver_gradient(kin));

        if (kin.stress_measure == fall_n::kin::StressMeasure::second_piola) {
            return C_ref;
        }

        return fall_n::math::spatial_tangent(fall_n::math::Tensor4<dim>{C_ref}, kin.F).matrix();
    }

    void commit(
        state_type& alpha,
        const fall_n::kin::Measures<dim>& kin) const
    {
        const double kappa_trial =
            std::max(alpha.kappa, driver_(kin));
        alpha.kappa = kappa_trial;
        alpha.damage = evolution_.damage(kappa_trial);
    }

    [[nodiscard]] const Model& potential() const noexcept { return potential_; }
    [[nodiscard]] const DrivingForceT& driver() const noexcept { return driver_; }
    [[nodiscard]] const DamageEvolutionT& evolution() const noexcept {
        return evolution_;
    }

private:
    // The continuum path is the primary one for this relation.  The legacy
    // Strain<N> overload remains available so existing small-strain callers can
    // still talk to the law without manufacturing a full continuum carrier.
    [[nodiscard]] double driving_force(const strain_type& strain) const {
        if constexpr (requires { driver_(strain); }) {
            return driver_(strain);
        } else {
            return driver_(reference_measures(to_tensor<dim>(strain)));
        }
    }

    [[nodiscard]] gradient_type driver_gradient(
        const strain_type& strain) const
    {
        if constexpr (requires {
            driver_.engineering_gradient(strain);
        }) {
            return driver_.engineering_gradient(strain);
        } else {
            return driver_gradient(
                reference_measures(to_tensor<dim>(strain)));
        }
    }

    [[nodiscard]] gradient_type driver_gradient(
        const fall_n::kin::Measures<dim>& kin) const
    {
        if constexpr (requires {
            driver_.engineering_gradient(kin);
        }) {
            return driver_.engineering_gradient(kin);
        } else if constexpr (requires {
            driver_.gradient(kin);
        }) {
            return driver_.gradient(kin).voigt();
        } else {
            return gradient_type::Zero();
        }
    }

    [[nodiscard]] double degradation(const state_type& alpha) const {
        return evolution_.degradation(alpha.damage);
    }

    [[nodiscard]] static fall_n::kin::Measures<dim> reference_measures(
        const fall_n::math::SymmetricTensor2<dim>& E)
    {
        fall_n::kin::Measures<dim> kin;
        kin.strain_measure = fall_n::kin::StrainMeasure::green_lagrange;
        kin.stress_measure = fall_n::kin::StressMeasure::second_piola;
        kin.strain = E.voigt_engineering();
        kin.green_lagrange = E;
        kin.infinitesimal = E;
        kin.almansi = E;
        kin.F = fall_n::math::Tensor2<dim>::identity();
        kin.detF = 1.0;
        return kin;
    }

    [[nodiscard]] bool is_loading(
        double driving_force,
        const state_type& alpha) const
    {
        const double tol = 1.0e-10 * std::max(
            1.0,
            std::max(std::abs(driving_force), std::abs(alpha.kappa)));
        return alpha.kappa > evolution_.threshold() + tol &&
               std::abs(alpha.kappa - driving_force) <= tol;
    }

    [[nodiscard]] tangent_type reference_tangent(
        const fall_n::math::SymmetricTensor2<dim>& E,
        const state_type& alpha,
        double driving_force,
        const gradient_type& driving_force_gradient) const
    {
        tangent_type tangent = degradation(alpha) *
                           intact_tangent(E).matrix();

        if constexpr (SmoothDamageDriver<DrivingForceT, dim> &&
                      SmoothEvolution<DamageEvolutionT>) {
            if (is_loading(driving_force, alpha)) {
                const auto S0 = intact_stress(E).voigt();
                const double dg_dk =
                    evolution_.degradation_derivative(alpha.damage) *
                    evolution_.damage_derivative(alpha.kappa);

                // S = g(d(kappa(E))) S0(E); during active loading the scalar
                // correction is rank-one in engineering-Voigt form.
                tangent += dg_dk * (S0 * driving_force_gradient.transpose());
            }
        }

        return tangent;
    }

    [[nodiscard]] fall_n::math::SymmetricTensor2<dim> intact_stress(
        const fall_n::math::SymmetricTensor2<dim>& E) const
    {
        return potential_.second_piola_kirchhoff(E);
    }

    [[nodiscard]] fall_n::math::Tensor4<dim> intact_tangent(
        const fall_n::math::SymmetricTensor2<dim>& E) const
    {
        return potential_.material_tangent(E);
    }

    Model potential_{};
    DrivingForceT driver_{};
    DamageEvolutionT evolution_{};
    state_type state_{};
};

template <std::size_t dim>
using NeoHookeanDamage = FiniteStrainDamage<NeoHookean<dim>>;

template <std::size_t dim>
using SVKDamageRelation = FiniteStrainDamage<SaintVenantKirchhoff<dim>>;

static_assert(Law<NeoHookeanDamage<3>>);
static_assert(InelasticLaw<NeoHookeanDamage<3>>);
static_assert(DrivenLaw<NeoHookeanDamage<3>>);
static_assert(DeformationLaw<NeoHookeanDamage<3>>);
static_assert(DrivenDeformationLaw<NeoHookeanDamage<3>>);
static_assert(
    ContinuumProblem<
        DamageProblem,
        NeoHookeanDamage<3>>);

}  // namespace fall_n::mat

#endif // FALL_N_FINITE_STRAIN_DAMAGE_RELATION_HH
