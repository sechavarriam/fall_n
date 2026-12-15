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

namespace continuum {

template <
    HyperelasticModelConcept Model,
    typename DrivingForceT = damage::PositiveGreenLagrangeEquivalentStrain<Model::dimension>,
    typename DamageEvolutionT = damage::ExponentialDamageEvolution
>
    requires damage::DamageDrivingForcePolicy<DrivingForceT, Model::dimension> &&
             damage::DamageEvolutionPolicy<DamageEvolutionT>
class FiniteStrainDamageRelation {
public:
    static constexpr std::size_t dim = Model::dimension;
    static constexpr std::size_t N = fall_n::math::voigt_size<dim>();

    using MaterialPolicyT = SolidMaterial<N>;
    using MaterialPolicy = MaterialPolicyT;
    using KinematicT = Strain<N>;
    using ConjugateT = Stress<N>;
    using TangentT = TangentMatrix<KinematicT, ConjugateT>;
    using InternalVariablesT = damage::IsotropicDamageState;
    using HyperelasticModelT = Model;
    using DrivingForcePolicyT = DrivingForceT;
    using DamageEvolutionPolicyT = DamageEvolutionT;
    using GradientVectorT = typename fall_n::kin::ConstitutiveKinematics<dim>::VoigtVectorT;

    constexpr FiniteStrainDamageRelation() noexcept = default;

    constexpr explicit FiniteStrainDamageRelation(
        Model model,
        DrivingForceT driving_force = {},
        DamageEvolutionT damage_evolution = {}) noexcept
        : model_{std::move(model)}
        , driving_force_{std::move(driving_force)}
        , damage_evolution_{std::move(damage_evolution)}
    {}

    [[nodiscard]] ConjugateT compute_response(const KinematicT& strain) const {
        return compute_response(strain, embedded_state_);
    }

    [[nodiscard]] TangentT tangent(const KinematicT& strain) const {
        return tangent(strain, embedded_state_);
    }

    void update(const KinematicT& strain) {
        commit(embedded_state_, strain);
    }

    [[nodiscard]] const InternalVariablesT& internal_state() const noexcept {
        return embedded_state_;
    }

    [[nodiscard]] ConjugateT compute_response(
        const KinematicT& strain,
        const InternalVariablesT& alpha) const
    {
        const auto E = strain_eng_to_tensor<dim>(strain);
        return tensor_to_stress<dim>(
            undamaged_second_piola(E) * degradation(alpha));
    }

    [[nodiscard]] TangentT tangent(
        const KinematicT& strain,
        const InternalVariablesT& alpha) const
    {
        const auto E = strain_eng_to_tensor<dim>(strain);
        const double Y = evaluate_driving_force(strain);
        return consistent_reference_tangent(
            E,
            alpha,
            Y,
            evaluate_driving_force_gradient_wrt_engineering(strain));
    }

    void commit(InternalVariablesT& alpha, const KinematicT& strain) const {
        const double kappa_trial =
            std::max(alpha.kappa, evaluate_driving_force(strain));
        alpha.kappa = kappa_trial;
        alpha.damage = damage_evolution_.damage(kappa_trial);
    }

    [[nodiscard]] ConjugateT compute_response(
        const fall_n::kin::ConstitutiveKinematics<dim>& kin) const
    {
        return compute_response(kin, embedded_state_);
    }

    [[nodiscard]] TangentT tangent(
        const fall_n::kin::ConstitutiveKinematics<dim>& kin) const
    {
        return tangent(kin, embedded_state_);
    }

    [[nodiscard]] ConjugateT compute_response(
        const fall_n::kin::ConstitutiveKinematics<dim>& kin,
        const InternalVariablesT& alpha) const
    {
        const auto S_eff =
            undamaged_second_piola(kin.green_lagrange_strain) * degradation(alpha);

        if (kin.conjugate_stress_measure == fall_n::kin::StressMeasureKind::second_piola_kirchhoff) {
            return tensor_to_stress<dim>(S_eff);
        }

        return tensor_to_stress<dim>(fall_n::math::cauchy_stress(S_eff, kin.F));
    }

    [[nodiscard]] TangentT tangent(
        const fall_n::kin::ConstitutiveKinematics<dim>& kin,
        const InternalVariablesT& alpha) const
    {
        const auto C_ref = consistent_reference_tangent(
            kin.green_lagrange_strain,
            alpha,
            driving_force_(kin),
            evaluate_driving_force_gradient_wrt_engineering(kin));

        if (kin.conjugate_stress_measure == fall_n::kin::StressMeasureKind::second_piola_kirchhoff) {
            return C_ref;
        }

        return fall_n::math::spatial_tangent(fall_n::math::Tensor4<dim>{C_ref}, kin.F).matrix();
    }

    void commit(
        InternalVariablesT& alpha,
        const fall_n::kin::ConstitutiveKinematics<dim>& kin) const
    {
        const double kappa_trial =
            std::max(alpha.kappa, driving_force_(kin));
        alpha.kappa = kappa_trial;
        alpha.damage = damage_evolution_.damage(kappa_trial);
    }

    [[nodiscard]] const Model& model() const noexcept { return model_; }
    [[nodiscard]] const DrivingForceT& driving_force() const noexcept { return driving_force_; }
    [[nodiscard]] const DamageEvolutionT& damage_evolution() const noexcept {
        return damage_evolution_;
    }

private:
    // The continuum path is the primary one for this relation.  The legacy
    // Strain<N> overload remains available so existing small-strain callers can
    // still talk to the law without manufacturing a full continuum carrier.
    [[nodiscard]] double evaluate_driving_force(const KinematicT& strain) const {
        if constexpr (requires { driving_force_(strain); }) {
            return driving_force_(strain);
        } else {
            return driving_force_(make_reference_kinematics(strain_eng_to_tensor<dim>(strain)));
        }
    }

    [[nodiscard]] GradientVectorT evaluate_driving_force_gradient_wrt_engineering(
        const KinematicT& strain) const
    {
        if constexpr (requires {
            driving_force_.gradient_wrt_engineering(strain);
        }) {
            return driving_force_.gradient_wrt_engineering(strain);
        } else {
            return evaluate_driving_force_gradient_wrt_engineering(
                make_reference_kinematics(strain_eng_to_tensor<dim>(strain)));
        }
    }

    [[nodiscard]] GradientVectorT evaluate_driving_force_gradient_wrt_engineering(
        const fall_n::kin::ConstitutiveKinematics<dim>& kin) const
    {
        if constexpr (requires {
            driving_force_.gradient_wrt_engineering(kin);
        }) {
            return driving_force_.gradient_wrt_engineering(kin);
        } else if constexpr (requires {
            driving_force_.gradient(kin);
        }) {
            return driving_force_.gradient(kin).voigt();
        } else {
            return GradientVectorT::Zero();
        }
    }

    [[nodiscard]] double degradation(const InternalVariablesT& alpha) const {
        return damage_evolution_.degradation(alpha.damage);
    }

    [[nodiscard]] static fall_n::kin::ConstitutiveKinematics<dim> make_reference_kinematics(
        const fall_n::math::SymmetricTensor2<dim>& E)
    {
        fall_n::kin::ConstitutiveKinematics<dim> kin;
        kin.active_strain_measure = fall_n::kin::StrainMeasureKind::green_lagrange;
        kin.conjugate_stress_measure = fall_n::kin::StressMeasureKind::second_piola_kirchhoff;
        kin.engineering_strain = E.voigt_engineering();
        kin.green_lagrange_strain = E;
        kin.infinitesimal_strain = E;
        kin.almansi_strain = E;
        kin.F = fall_n::math::Tensor2<dim>::identity();
        kin.detF = 1.0;
        return kin;
    }

    [[nodiscard]] bool is_active_damage_loading(
        double driving_force,
        const InternalVariablesT& alpha) const
    {
        const double tol = 1.0e-10 * std::max(
            1.0,
            std::max(std::abs(driving_force), std::abs(alpha.kappa)));
        return alpha.kappa > damage_evolution_.threshold() + tol &&
               std::abs(alpha.kappa - driving_force) <= tol;
    }

    [[nodiscard]] TangentT consistent_reference_tangent(
        const fall_n::math::SymmetricTensor2<dim>& E,
        const InternalVariablesT& alpha,
        double driving_force,
        const GradientVectorT& driving_force_gradient) const
    {
        TangentT tangent = degradation(alpha) *
                           undamaged_material_tangent(E).matrix();

        if constexpr (damage::DifferentiableDamageDrivingForcePolicy<DrivingForceT, dim> &&
                      damage::DifferentiableDamageEvolutionPolicy<DamageEvolutionT>) {
            if (is_active_damage_loading(driving_force, alpha)) {
                const auto S0 = undamaged_second_piola(E).voigt();
                const double dg_dk =
                    damage_evolution_.degradation_derivative(alpha.damage) *
                    damage_evolution_.damage_derivative(alpha.kappa);

                // S = g(d(kappa(E))) S0(E); during active loading the scalar
                // correction is rank-one in engineering-Voigt form.
                tangent += dg_dk * (S0 * driving_force_gradient.transpose());
            }
        }

        return tangent;
    }

    [[nodiscard]] fall_n::math::SymmetricTensor2<dim> undamaged_second_piola(
        const fall_n::math::SymmetricTensor2<dim>& E) const
    {
        return model_.second_piola_kirchhoff(E);
    }

    [[nodiscard]] fall_n::math::Tensor4<dim> undamaged_material_tangent(
        const fall_n::math::SymmetricTensor2<dim>& E) const
    {
        return model_.material_tangent(E);
    }

    Model model_{};
    DrivingForceT driving_force_{};
    DamageEvolutionT damage_evolution_{};
    InternalVariablesT embedded_state_{};
};

template <std::size_t dim>
using NeoHookeanDamageRelation = FiniteStrainDamageRelation<CompressibleNeoHookean<dim>>;

template <std::size_t dim>
using SVKDamageRelation = FiniteStrainDamageRelation<SaintVenantKirchhoff<dim>>;

static_assert(ConstitutiveRelation<NeoHookeanDamageRelation<3>>);
static_assert(InelasticConstitutiveRelation<NeoHookeanDamageRelation<3>>);
static_assert(ExternallyStateDrivenConstitutiveRelation<NeoHookeanDamageRelation<3>>);
static_assert(ContinuumKinematicsAwareConstitutiveRelation<NeoHookeanDamageRelation<3>>);
static_assert(ExternallyStateDrivenContinuumRelation<NeoHookeanDamageRelation<3>>);
static_assert(
    ContinuumLocalProblemPolicy<
        damage::RateIndependentDamageLocalProblem,
        NeoHookeanDamageRelation<3>>);

} // namespace continuum

#endif // FALL_N_FINITE_STRAIN_DAMAGE_RELATION_HH
