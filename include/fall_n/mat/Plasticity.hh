// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::Plasticity, the rate-independent small-strain plasticity law composed from a yield
/// criterion, a hardening law, a flow rule, a yield function and a return algorithm, for the
/// three-dimensional space (6 Voigt components) and uniaxial stress (1 component). Implements
/// the elastic predictor, the plastic corrector and the consistent tangent of J₂ flow theory
/// with isotropic hardening [SimoHughes1998_ComputationalInelasticity,
/// SimoTaylor1985_ConsistentTangent]. J2Plasticity and J2State name the von Mises
/// composition with linear isotropic hardening and associated flow, and its state.

#include <cmath>
#include <concepts>
#include <cstddef>
#include <format>
#include <iostream>
#include <type_traits>

#include <Eigen/Dense>

#include <fall_n/Error.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/Law.hh>

#include <fall_n/mat/YieldCriterion.hh>
#include <fall_n/mat/VonMises.hh>
#include <fall_n/mat/LinearIsotropicHardening.hh>
#include <fall_n/mat/AssociatedFlow.hh>
#include <fall_n/mat/YieldFunction.hh>
#include <fall_n/mat/ConsistencyResidual.hh>
#include <fall_n/mat/ReturnMapping.hh>
#include <fall_n/mat/detail/poisson_ratio.hh>

namespace fall_n::mat::detail {

/// Whether a hardening state carries a back stress β, the center of the yield surface.
///
/// A state with a member `backstress` convertible to Eigen::VectorXd (a deviator in tensor Voigt
/// components, [F/L²]) makes Plasticity::effective_trial evaluate the criterion on s − β instead
/// of s. The return map and its tangent hold for a β that evolve leaves unchanged. Known
/// limitation: evolve does not receive the flow direction, so β cannot follow the plastic flow
/// and kinematic hardening cannot be expressed. No hardening law of the library has such a
/// state, so the shift is compiled out.
///
/// \tparam HardeningState  the state_type of a HardeningLaw
template <typename HardeningState>
concept HasBackstress = requires(const HardeningState& s) {
    { s.backstress } -> std::convertible_to<Eigen::VectorXd>;
};

} // namespace fall_n::mat::detail

namespace fall_n::mat {

/// Composition whose return map and consistent tangent are the closed forms of Plasticity.
///
/// consistency_modulus, corrected_stress and consistent_tangent are written for the von Mises
/// criterion, plastic flow along its normal and a yield function with unit slopes in q and σ_y
/// [SimoHughes1998_ComputationalInelasticity]. The criterion and the flow rule are VonMises and
/// AssociatedFlow or types derived from them.
///
/// Known limitation: a criterion whose normal turns along the return, a non-associative flow or
/// a yield function of another form needs its own corrector and tangent, which the parts of
/// Plasticity do not provide.
///
/// \tparam CriterionPolicy  the yield criterion
/// \tparam FlowPolicy       the flow rule
/// \tparam YieldPolicy      the yield function
template <typename CriterionPolicy, typename FlowPolicy, typename YieldPolicy>
concept VonMisesComposition =
    std::derived_from<CriterionPolicy, VonMises> && std::derived_from<FlowPolicy, AssociatedFlow> &&
    UnitSlopeYield<YieldPolicy>;

/// Constants of a Plasticity law with a two-constant hardening law, such as
/// LinearIsotropicHardening.
///
/// The fields follow the order of use: the elastic constants, then the initial yield stress and
/// the hardening modulus. The defaults are zero; a law built from them is rejected, because
/// E must be positive.
struct PlasticityParameters {
    /// Young's modulus E > 0 [F/L²]; 0 by default.
    double E{0.0};
    /// Poisson's ratio ν, −1 < ν < ½ in three dimensions [-]; 0 by default.
    double nu{0.0};
    /// Initial yield stress σ_y0 [F/L²]; 0 by default.
    double sigma_y{0.0};
    /// Hardening modulus H [F/L²]; 0 by default, perfect plasticity.
    double H{0.0};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const PlasticityParameters&) const = default;
};

/// Rate-independent small-strain plasticity law assembled from interchangeable parts.
///
/// stress(ε, α) and tangent(ε, α) run the return map from the committed state α at the total
/// strain ε and return the stress σ and the consistent tangent D = dσ/dε of the algorithm, the
/// derivative of the discrete update rather than of the rate equations
/// [SimoTaylor1985_ConsistentTangent]. commit(α, ε) stores the state of that return map in α.
/// The overloads without α read and update the state the law owns (state()). Evaluation never
/// changes a state, so trial evaluations during a global iteration leave the committed state
/// intact.
///
/// The parts are template arguments that inject behavior (policies): CriterionPolicy gives the
/// equivalent stress q and the normal of the surface, HardeningPolicy the yield stress σ_y(α)
/// and its modulus H, FlowPolicy the unit flow direction n̂, YieldPolicy the overstress f, and
/// ReturnPolicy the algorithm that solves the consistency condition.
/// The law itself holds the isotropic elasticity and the members a return algorithm calls:
/// elastic_predictor, yield_value, flow_direction, corrected_stress, evolve_state and
/// consistent_tangent.
///
/// Constitutive spaces. With 6 components the strain is engineering Voigt
/// {ε₁₁, ε₂₂, ε₃₃, γ₂₃, γ₁₃, γ₁₂} with γ = 2ε, and the stress holds tensor components in the
/// same order. With 1 component the state is uniaxial stress: the lateral strains are free, the
/// elastic stiffness is E, the equivalent stress is |σ| and the axial plastic strain grows by
/// √(2/3)·Δγ·sign(σ), which equals the increment of the equivalent plastic strain ε̄ᵖ. Plane
/// spaces fail a static_assert: plane strain needs the out-of-plane stress, which three Voigt
/// components do not carry, and plane stress needs a return whose flow direction changes
/// during the correction, which the radial return does not provide.
///
/// Supported compositions. corrected_stress, consistency_modulus and consistent_tangent are the
/// closed forms of the von Mises criterion with associative flow and isotropic hardening
/// [SimoHughes1998_ComputationalInelasticity], and the concept VonMisesComposition admits only
/// the criteria, flow rules and yield functions they hold for. The hardening law is free: any
/// σ_y(ε̄ᵖ) with NewtonReturn, and a LinearHardening also with RadialReturn.
///
/// The J₂ composition in three dimensions models Law, InelasticLaw and DrivenLaw (checked by
/// the static assertions at the end of this file).
///
/// \tparam Space            ContinuumSpace<6> (Solid3D) or ContinuumSpace<1> (Uniaxial)
///                          (checked by a static_assert)
/// \tparam CriterionPolicy  models YieldCriterion for num_components components: VonMises
/// \tparam HardeningPolicy  models HardeningLaw, e.g. LinearIsotropicHardening
/// \tparam FlowPolicy       models FlowRule for num_components and CriterionPolicy:
///                          AssociatedFlow
/// \tparam YieldPolicy      models YieldFunction for num_components, CriterionPolicy and
///                          HardeningPolicy, and UnitSlopeYield; EquivalentYield
///                          (f = q − σ_y) by default
/// \tparam ReturnPolicy     models ReturnMapping for this law (checked where stress, tangent
///                          or commit is instantiated); RadialReturn by default, which needs
///                          a LinearHardening
template <class Space,
          typename CriterionPolicy,
          typename HardeningPolicy,
          typename FlowPolicy = AssociatedFlow,
          typename YieldPolicy = EquivalentYield,
          typename ReturnPolicy = RadialReturn>
    requires YieldCriterion<CriterionPolicy, Space::strain_type::num_components> &&
             HardeningLaw<HardeningPolicy> &&
             FlowRule<FlowPolicy, Space::strain_type::num_components, CriterionPolicy> &&
             YieldFunction<YieldPolicy,
                           Space::strain_type::num_components,
                           CriterionPolicy,
                           HardeningPolicy> &&
             VonMisesComposition<CriterionPolicy, FlowPolicy, YieldPolicy>
class Plasticity {

    static_assert(Space::strain_type::num_components == 6 ||
                      Space::strain_type::num_components == 1,
                  "Plasticity supports the three-dimensional space "
                  "(6 Voigt components) and uniaxial stress (1 component). "
                  "Plane strain needs the out-of-plane stress and plane "
                  "stress a non-radial return, and three Voigt components "
                  "carry neither.");

public:
    /// Constitutive space of the law, Space.
    using space_type = Space;

    /// Strain the law reads, Strain<N> in engineering Voigt form (shear γ = 2ε) [-].
    using strain_type = typename Space::strain_type;
    /// Stress the law returns, Stress<N> in tensor Voigt components [F/L²].
    using stress_type = typename Space::stress_type;
    /// N × N matrix of the tangent D, mapping engineering strain to stress [F/L²].
    using tangent_type = TangentMatrix<strain_type, stress_type>;

    /// Hardening law, the template argument; RadialReturn requires it to model LinearHardening.
    using hardening_type = HardeningPolicy;
    /// State type of the hardening law, HardeningPolicy::state_type.
    using hardening_state_type = typename HardeningPolicy::state_type;
    /// Internal variables α: plastic strain εᵖ and hardening state (PlasticState).
    using state_type = PlasticState<strain_type::num_components, hardening_state_type>;
    /// Internal variables of the law: the plastic strain and the hardening state.
    using variables_type = state_type;
    /// Constants of the law with a two-constant hardening law.
    using parameters_type = PlasticityParameters;

    /// Number of Voigt components N: 6 in three dimensions, 1 in uniaxial stress.
    static constexpr std::size_t num_components = strain_type::num_components;
    /// Spatial dimension of the strain: 3 for N = 6, 1 for N = 1.
    static constexpr std::size_t dim = strain_type::dim;

    /// Elastic trial state the return algorithms pass around (ElasticTrial<N>).
    using trial_type = ElasticTrial<num_components>;
    /// Fixed-size Eigen vector of N Voigt components: strain, stress or flow direction.
    using vector_type = Eigen::Vector<double, num_components>;

    /// Result of one return map at a strain and a committed state.
    struct Response {
        /// Stress σ in tensor Voigt components [F/L²].
        vector_type stress = vector_type::Zero();
        /// Consistent tangent D = dσ/dε of the update [F/L²]; Dᵉ for an elastic step.
        tangent_type tangent = tangent_type::Zero();
        /// State α after the update; equal to the committed state for an elastic step.
        state_type state{};
        /// True when the trial state violated the yield condition and was corrected.
        bool plastic{false};
        /// False when the return algorithm did not accept its local solve. The other members
        /// then hold its last iterate.
        bool accepted{true};
    };

    /// Return-map result type the ReturnMapping concept requires (Response).
    using response_type = Response;

private:
    /// Young's modulus E [F/L²].
    double E_{0.0};
    /// Poisson's ratio ν [-].
    double nu_{0.0};
    /// Shear modulus G = E / (2(1 + ν)) [F/L²].
    double G_{0.0};
    /// Bulk modulus κ = E / (3(1 − 2ν)) [F/L²].
    double K_bulk_{0.0};
    /// Lamé constant λ = νE / ((1 + ν)(1 − 2ν)) [F/L²].
    double lam_{0.0};

    /// Elastic tangent Dᵉ, set by the constructor from E and ν [F/L²].
    tangent_type De_ = tangent_type::Zero();

    /// Yield criterion (equivalent stress and normal).
    [[no_unique_address]] CriterionPolicy criterion_{};
    /// Hardening law (yield stress, modulus, evolution of its state).
    HardeningPolicy hardening_{};
    /// Flow rule (unit flow direction).
    [[no_unique_address]] FlowPolicy flow_{};
    /// Yield function (overstress f from criterion and hardening).
    [[no_unique_address]] YieldPolicy yield_{};
    /// Return algorithm that solves the consistency condition.
    [[no_unique_address]] ReturnPolicy return_{};

    /// State the law owns, read by the overloads without α and changed only by commit(ε).
    state_type alpha_{};

    /// Symmetric fourth-order identity in the mixed Voigt map, engineering strain to tensor
    /// components: 1 on the normal diagonal, ½ on the shear diagonal. [1] for N = 1.
    [[nodiscard]] static tangent_type I_sym()
    {
        tangent_type I = tangent_type::Zero();
        if constexpr (num_components == 6) {
            for (int i = 0; i < 3; ++i)
                I(i, i) = 1.0;
            for (int i = 3; i < 6; ++i)
                I(i, i) = 0.5;
        } else {
            I(0, 0) = 1.0;
        }
        return I;
    }

    /// Tensor product 1 ⊗ 1 of the second-order identity in Voigt form. [1] for N = 1.
    [[nodiscard]] static tangent_type I_otimes_I()
    {
        tangent_type IxI = tangent_type::Zero();
        if constexpr (num_components == 6) {
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    IxI(i, j) = 1.0;
        } else {
            IxI(0, 0) = 1.0;
        }
        return IxI;
    }

    /// Deviatoric projector P_dev = I_sym − ⅓ 1 ⊗ 1 in the mixed Voigt map of I_sym.
    [[nodiscard]] static tangent_type P_dev() { return I_sym() - (1.0 / 3.0) * I_otimes_I(); }

    /// Sets Dᵉ = 2G I_sym + λ 1 ⊗ 1 in three dimensions (shear diagonal G), and E in uniaxial
    /// stress.
    void build_elastic_tangent()
    {
        if constexpr (num_components == 1) {
            // Uniaxial stress leaves the lateral strains free, so the axial
            // stiffness is E and not λ + 2G.
            De_(0, 0) = E_;
        } else {
            De_ = 2.0 * G_ * I_sym() + lam_ * I_otimes_I();
        }
    }

    /// Strain components as an N-vector; wraps the scalar of Strain<1> [-].
    [[nodiscard]] static Eigen::Vector<double, num_components>
    kinematic_components(const strain_type& strain)
    {
        if constexpr (num_components == 1) {
            Eigen::Vector<double, 1> out;
            out[0] = strain.components();
            return out;
        } else {
            return strain.components();
        }
    }

    /// Writes an N-vector of stress components into a stress_type [F/L²].
    static void assign_conjugate(stress_type& stress,
                                 const Eigen::Vector<double, num_components>& components)
    {
        if constexpr (num_components == 1) {
            stress.set_components(components[0]);
        } else {
            stress.set_components(components);
        }
    }

    /// Deviator s = σ − p 1 with p = tr σ / 3 for N = 6 [F/L²]. For N = 1 it returns σ
    /// unchanged, the convention VonMises reads as q = |σ|.
    [[nodiscard]] static Eigen::Vector<double, num_components>
    deviatoric(const Eigen::Vector<double, num_components>& sigma)
    {
        Eigen::Vector<double, num_components> s = sigma;
        if constexpr (num_components == 6) {
            double p = (sigma[0] + sigma[1] + sigma[2]) / 3.0;
            s[0] -= p;
            s[1] -= p;
            s[2] -= p;
        }
        // N == 1 (uniaxial stress) keeps the axial stress, whose absolute
        // value VonMises takes as the equivalent stress.
        return s;
    }

    /// Mean stress p = tr σ / 3, which is σ / 3 for N = 1 [F/L²].
    [[nodiscard]] static double hydrostatic(const Eigen::Vector<double, num_components>& sigma)
    {
        if constexpr (num_components == 6) {
            return (sigma[0] + sigma[1] + sigma[2]) / 3.0;
        } else {
            return sigma[0] / 3.0;
        }
    }

    /// Tensor norm ‖s‖ = √(s : s) of a deviator in tensor Voigt components [F/L²]:
    /// ‖s‖² = s₁² + s₂² + s₃² + 2(s₄² + s₅² + s₆²). |s₁| for N = 1.
    [[nodiscard]] static double
    voigt_deviatoric_norm(const Eigen::Vector<double, num_components>& s)
    {
        if constexpr (num_components == 6) {
            return std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2] +
                             2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]));
        } else {
            return std::abs(s[0]);
        }
    }

    /// Plastic strain per unit Δγ along the unit flow direction n̂, in the engineering Voigt
    /// convention of the total strain it is subtracted from [-].
    ///
    /// In three dimensions n̂ holds tensor components, so its shear components are doubled. In
    /// uniaxial stress the axial component of the three-dimensional unit normal is
    /// √(2/3)·sign(σ), so the axial plastic strain grows by √(2/3)·Δγ, the increment of ε̄ᵖ that
    /// the hardening law applies.
    [[nodiscard]] static vector_type plastic_flow(const vector_type& flow_direction)
    {
        if constexpr (num_components == 1) {
            return std::sqrt(2.0 / 3.0) * flow_direction;
        } else {
            vector_type engineering = flow_direction;
            engineering.template tail<3>() *= 2.0;
            return engineering;
        }
    }

public:
    /// Elastic predictor: σ_trial = Dᵉ (ε − εᵖ) with its deviator, norm and mean stress.
    ///
    /// \param total_strain  total strain ε, engineering Voigt [-]
    /// \param alpha         committed state, whose plastic strain εᵖ is frozen in the trial
    /// \return the trial state without the back-stress shift (see effective_trial)
    [[nodiscard]] trial_type elastic_predictor(const vector_type& total_strain,
                                               const state_type& alpha) const
    {
        trial_type trial;
        vector_type elastic_strain = total_strain - alpha.plastic_strain;
        trial.stress = De_ * elastic_strain;
        trial.deviatoric = deviatoric(trial.stress);
        trial.deviatoric_norm = voigt_deviatoric_norm(trial.deviatoric);
        trial.hydrostatic = hydrostatic(trial.stress);
        return trial;
    }

    /// Trial-state bundle of an arbitrary stress: σ, its deviator, norm and mean stress.
    ///
    /// Consistency residuals use it to evaluate the yield function at a corrected stress with
    /// the same deviatoric split as the predictor. No back-stress shift is applied; pass the
    /// result through effective_trial with the matching state.
    ///
    /// \param stress  stress σ in tensor Voigt components [F/L²]
    [[nodiscard]] trial_type make_trial(const vector_type& stress) const
    {
        trial_type trial;
        trial.stress = stress;
        trial.deviatoric = deviatoric(stress);
        trial.deviatoric_norm = voigt_deviatoric_norm(trial.deviatoric);
        trial.hydrostatic = hydrostatic(stress);
        return trial;
    }

    /// Trial state seen by the criterion: the deviator shifted by the back stress, s − β.
    ///
    /// When the hardening state models detail::HasBackstress, deviatoric and deviatoric_norm are
    /// replaced by those of s − β, so the surface translates without changing CriterionPolicy;
    /// stress and hydrostatic stay. Otherwise the trial is returned unchanged.
    ///
    /// \param trial  trial state from elastic_predictor or make_trial
    /// \param alpha  state that holds β
    [[nodiscard]] trial_type effective_trial(const trial_type& trial, const state_type& alpha) const
    {
        if constexpr (detail::HasBackstress<hardening_state_type>) {
            trial_type eff = trial;
            eff.deviatoric -= alpha.hardening.backstress;
            eff.deviatoric_norm = voigt_deviatoric_norm(eff.deviatoric);
            return eff;
        } else {
            return trial;
        }
    }

public:
    /// Overstress f of YieldPolicy at a trial state and a state α [F/L²]; f ≤ 0 is admissible.
    ///
    /// \param trial  effective trial state (see effective_trial)
    /// \param alpha  state whose hardening part gives σ_y
    [[nodiscard]] double yield_value(const trial_type& trial, const state_type& alpha) const
    {
        return yield_.value(criterion_, trial, hardening_, alpha.hardening);
    }

    /// Hardening modulus H = dσ_y/dε̄ᵖ at the hardening state of α [F/L²].
    [[nodiscard]] double hardening_modulus(const state_type& alpha) const noexcept
    {
        return hardening_.modulus(alpha.hardening);
    }

    /// Unit flow direction n̂ of FlowPolicy at an effective trial state, in tensor Voigt
    /// components [-].
    [[nodiscard]] vector_type flow_direction(const trial_type& trial) const
    {
        return flow_.direction(criterion_, trial);
    }

    /// Slope of the overstress along the return, −df/dΔγ [F/L²].
    ///
    /// For von Mises with isotropic hardening and f in equivalent-stress form,
    /// f(Δγ) = f_trial − √(2/3)(3G + H)·Δγ in three dimensions and
    /// f(Δγ) = f_trial − √(2/3)(E + H)·Δγ in uniaxial stress; the function returns the factor
    /// of Δγ [SimoHughes1998_ComputationalInelasticity].
    ///
    /// \param hardening_modulus  H [F/L²]
    [[nodiscard]] double consistency_modulus(double hardening_modulus) const noexcept
    {
        const double elastic_modulus = (num_components == 1) ? E_ : 3.0 * G_;
        return std::sqrt(2.0 / 3.0) * (elastic_modulus + hardening_modulus);
    }

    /// Closed-form multiplier Δγ = f_trial / consistency_modulus(H) [-].
    ///
    /// It is the root of the consistency condition for linear hardening and the first Newton
    /// iterate from Δγ = 0 otherwise.
    ///
    /// \param yield_overstress   f_trial > 0 [F/L²]
    /// \param hardening_modulus  H [F/L²]
    /// \pre consistency_modulus(H) > 0; the constructor checks it at the virgin state, which
    ///      covers every state of a LinearHardening
    [[nodiscard]] double consistency_increment(double yield_overstress,
                                               double hardening_modulus) const noexcept
    {
        return yield_overstress / consistency_modulus(hardening_modulus);
    }

    /// Plastic corrector σ = σ_trial − Dᵉ Δγ·plastic_flow(n̂) [F/L²].
    ///
    /// That is σ_trial − 2G Δγ n̂ in three dimensions and σ_trial − E √(2/3) Δγ n̂ in uniaxial
    /// stress [SimoHughes1998_ComputationalInelasticity].
    ///
    /// \param trial           trial state whose stress is σ_trial (not the shifted one)
    /// \param delta_gamma     consistency parameter Δγ ≥ 0 [-]
    /// \param flow_direction  unit flow direction n̂ [-]
    [[nodiscard]] vector_type corrected_stress(const trial_type& trial,
                                               double delta_gamma,
                                               const vector_type& flow_direction) const
    {
        if constexpr (num_components == 1) {
            return trial.stress - (E_ * delta_gamma) * plastic_flow(flow_direction);
        } else {
            return trial.stress - (2.0 * G_ * delta_gamma) * flow_direction;
        }
    }

    /// State after a plastic correction: εᵖ + Δγ·plastic_flow(n̂) and the hardening state
    /// evolved by Δγ.
    ///
    /// \param alpha           committed state α (left unchanged)
    /// \param delta_gamma     consistency parameter Δγ [-]
    /// \param flow_direction  unit flow direction n̂ [-]
    /// \return the updated copy of alpha
    [[nodiscard]] state_type evolve_state(const state_type& alpha,
                                          double delta_gamma,
                                          const vector_type& flow_direction) const
    {
        state_type alpha_next = alpha;
        alpha_next.plastic_strain =
            alpha.plastic_strain + delta_gamma * plastic_flow(flow_direction);
        alpha_next.hardening = hardening_.evolve(alpha.hardening, delta_gamma);
        return alpha_next;
    }

    /// Consistent tangent D = dσ/dε of the von Mises return map with isotropic hardening
    /// [F/L²].
    ///
    /// In three dimensions, with ‖s‖ the trial deviator norm,
    /// D = Dᵉ − (2G)²(Δγ/‖s‖) P_dev + (2G)²(Δγ/‖s‖ − 1/(2G + ⅔H)) n̂ ⊗ n̂,
    /// which is κ 1 ⊗ 1 + 2Gθ P_dev − 2Gθ̄ n̂ ⊗ n̂ with θ = 1 − 2GΔγ/‖s‖ and
    /// θ̄ = 1/(1 + H/(3G)) − (1 − θ) [SimoHughes1998_ComputationalInelasticity,
    /// SimoTaylor1985_ConsistentTangent]. The tangent is symmetric and maps engineering
    /// strain to stress. A deviator norm at or below 1e-30 [F/L²] sets Δγ/‖s‖ to zero; a
    /// plastic von Mises point with σ_y > 0 never has one, so the guard only protects the
    /// division. In uniaxial stress D = E H / (E + H), independent of Δγ.
    ///
    /// \param effective_trial_state  effective trial state, whose deviatoric_norm is ‖s‖
    /// \param delta_gamma            consistency parameter Δγ [-]
    /// \param hardening_modulus      H at the updated state [F/L²]
    /// \param flow_direction         unit flow direction n̂ [-]
    /// \pre 3G + H > 0 in three dimensions and E + H > 0 in uniaxial stress, the precondition of
    ///      consistency_increment
    [[nodiscard]] tangent_type
    consistent_tangent([[maybe_unused]] const trial_type& effective_trial_state,
                       [[maybe_unused]] double delta_gamma,
                       double hardening_modulus,
                       [[maybe_unused]] const vector_type& flow_direction) const
    {
        if constexpr (num_components == 1) {
            // In uniaxial stress dσ/dε = E·H / (E + H).
            return tangent_type::Constant(E_ * hardening_modulus / (E_ + hardening_modulus));
        } else {
            const double two_G = 2.0 * G_;
            const double s_norm = effective_trial_state.deviatoric_norm;
            const double ratio = (s_norm > 1e-30) ? (delta_gamma / s_norm) : 0.0;
            const double factor_dev = two_G * two_G * ratio;
            const double denom_tangent = 2.0 * G_ + (2.0 / 3.0) * hardening_modulus;
            const double factor_nn = two_G * two_G * (ratio - 1.0 / denom_tangent);

            tangent_type nn = flow_direction * flow_direction.transpose();
            return De_ - factor_dev * P_dev() + factor_nn * nn;
        }
    }

    /// Response of an elastic step: σ_trial, Dᵉ, the state unchanged and plastic = false.
    ///
    /// \param trial  trial state from elastic_predictor
    /// \param alpha  committed state, copied into the response
    [[nodiscard]] response_type elastic_response(const trial_type& trial,
                                                 const state_type& alpha) const
    {
        response_type out{};
        out.stress = trial.stress;
        out.tangent = De_;
        out.state = alpha;
        out.plastic = false;
        return out;
    }

private:
    /// Return map of a trial state through ReturnPolicy::integrate.
    ///
    /// \throws fall_n::DomainError  when ReturnPolicy reports an unacceptable local solve
    ///         (ProblemReturn and NewtonReturn do)
    [[nodiscard]] response_type integrate(const vector_type& total_strain,
                                          const state_type& alpha) const
    {
        static_assert(ReturnMapping<ReturnPolicy, Plasticity>,
                      "ReturnPolicy cannot integrate this law. RadialReturn, the default, is the "
                      "closed form of linear hardening; for a hardening law whose modulus "
                      "varies pass NewtonReturn<> as the return algorithm.");
        return return_.integrate(*this, total_strain, alpha);
    }

    /// Return map of a state the global solver has accepted.
    ///
    /// An algorithm whose integrate() throws on a local solve that stops early offers
    /// integrate_committed(), which keeps the iterate instead, so a commit cannot fail; that
    /// member is used when present and integrate() otherwise.
    [[nodiscard]] response_type committed_return(const vector_type& total_strain,
                                                 const state_type& alpha) const
    {
        if constexpr (TolerantReturn<ReturnPolicy, Plasticity>) {
            return return_.integrate_committed(*this, total_strain, alpha);
        } else {
            return return_.integrate(*this, total_strain, alpha);
        }
    }

public:
    /// Response at a strain from the committed variables. See mat::ConstitutiveLaw.
    ///
    /// One return map gives the stress, the tangent and the variables after the increment, which
    /// are those that commit writes.
    ///
    /// \param in   strain ε, engineering Voigt [-], and committed state α
    /// \param out  stress σ [F/L²], state after the increment and, when requested, the consistent
    ///             tangent [F/L²]
    /// \return  LawStatus::no_solution when ReturnPolicy does not accept its local solve; the
    ///          outputs then hold its last iterate
    /// \throws fall_n::DomainError  when a ReturnPolicy without a tolerant form rejects its solve
    LawStatus respond(const LawInput<Plasticity>& in, LawOutput<Plasticity>& out) const
    {
        const response_type result =
            committed_return(kinematic_components(in.strain), in.variables);
        assign_conjugate(out.stress, result.stress);
        out.variables = result.state;
        if (out.tangent != nullptr) {
            *out.tangent = result.tangent;
        }
        return result.accepted ? LawStatus::solved : LawStatus::no_solution;
    }

    /// Stress σ of the return map at strain ε from the committed state α [F/L²].
    ///
    /// \param strain  total strain ε, engineering Voigt [-]
    /// \param alpha   committed state (not modified)
    /// \throws fall_n::DomainError  when ReturnPolicy rejects the local solve
    [[nodiscard]] stress_type stress(const strain_type& strain, const state_type& alpha) const
    {
        stress_type stress;
        assign_conjugate(stress, integrate(kinematic_components(strain), alpha).stress);
        return stress;
    }

    /// Consistent tangent D of the return map at strain ε from the committed state α [F/L²].
    ///
    /// \param strain  total strain ε, engineering Voigt [-]
    /// \param alpha   committed state (not modified)
    /// \throws fall_n::DomainError  when ReturnPolicy rejects the local solve
    [[nodiscard]] tangent_type tangent(const strain_type& strain, const state_type& alpha) const
    {
        return integrate(kinematic_components(strain), alpha).tangent;
    }

    /// Replaces α by the state of the return map at strain ε from α.
    ///
    /// Uses integrate_committed when ReturnPolicy offers it, so the commit of an accepted step
    /// does not throw for a local solve that stops early.
    ///
    /// \param alpha   committed state, overwritten with the updated one
    /// \param strain  converged total strain ε, engineering Voigt [-]
    void commit(state_type& alpha, const strain_type& strain) const
    {
        alpha = committed_return(kinematic_components(strain), alpha).state;
    }

    /// Stress σ of the return map at strain ε from the state the law owns [F/L²].
    ///
    /// \throws fall_n::DomainError  when ReturnPolicy rejects the local solve
    [[nodiscard]] stress_type stress(const strain_type& strain) const
    {
        const auto strain_vec = kinematic_components(strain);
        auto result = integrate(strain_vec, alpha_);
        stress_type stress{};
        assign_conjugate(stress, result.stress);
        return stress;
    }

    /// Consistent tangent D at strain ε from the state the law owns [F/L²].
    ///
    /// \throws fall_n::DomainError  when ReturnPolicy rejects the local solve
    [[nodiscard]] tangent_type tangent(const strain_type& strain) const
    {
        const auto strain_vec = kinematic_components(strain);
        return integrate(strain_vec, alpha_).tangent;
    }

    /// Advances the state the law owns to the return map at the converged strain ε.
    void commit(const strain_type& strain) { commit(alpha_, strain); }

    /// State the law owns, the one the overloads without α read.
    [[nodiscard]] const state_type& state() const { return alpha_; }

    /// Yield criterion part.
    [[nodiscard]] const CriterionPolicy& yield_criterion() const noexcept { return criterion_; }
    /// Hardening law part.
    [[nodiscard]] const HardeningPolicy& hardening() const noexcept { return hardening_; }
    /// Flow rule part.
    [[nodiscard]] const FlowPolicy& flow() const noexcept { return flow_; }
    /// Yield function part.
    [[nodiscard]] const YieldPolicy& yield() const noexcept { return yield_; }
    /// Return algorithm part.
    [[nodiscard]] const ReturnPolicy& return_mapping() const noexcept { return return_; }

    /// Young's modulus E [F/L²].
    [[nodiscard]] double young_modulus() const noexcept { return E_; }
    /// Poisson's ratio ν [-].
    [[nodiscard]] double poisson_ratio() const noexcept { return nu_; }
    /// Shear modulus G [F/L²].
    [[nodiscard]] double shear_modulus() const noexcept { return G_; }
    /// Bulk modulus κ [F/L²].
    [[nodiscard]] double bulk_modulus() const noexcept { return K_bulk_; }
    /// Elastic tangent Dᵉ [F/L²].
    [[nodiscard]] const tangent_type& elastic_tangent() const noexcept { return De_; }

    /// Yield stress σ_y at the hardening state of α [F/L²].
    [[nodiscard]] double yield_stress(const state_type& alpha) const noexcept
    {
        return hardening_.yield_stress(alpha.hardening);
    }

    /// Yield stress σ_y at the state the law owns [F/L²].
    [[nodiscard]] double yield_stress() const noexcept { return yield_stress(alpha_); }

    /// Yield stress σ_y of the virgin material, at the default hardening state [F/L²].
    [[nodiscard]] double initial_yield_stress() const noexcept
    {
        return hardening_.yield_stress(hardening_state_type{});
    }

    /// Hardening modulus H at the state the law owns [F/L²].
    [[nodiscard]] double hardening_modulus() const noexcept
    {
        return hardening_.modulus(alpha_.hardening);
    }

    /// Law from isotropic elastic constants and its parts, with a virgin owned state.
    ///
    /// Softening as steep as the elastic unloading, H ≤ −3G in three dimensions or H ≤ −E in
    /// uniaxial stress, leaves the consistency condition without a root Δγ > 0: the overstress
    /// does not decrease along the return. The constructor rejects such an H at the virgin
    /// state. A hardening law whose modulus falls that low later is not detected here.
    ///
    /// \param E                 Young's modulus [F/L²]
    /// \param nu                Poisson's ratio ν [-]; the uniaxial response does not depend on it
    /// \param hardening         hardening law
    /// \param yield             yield criterion
    /// \param flow              flow rule
    /// \param yield_function    yield function
    /// \param return_algorithm  return algorithm
    /// \throws fall_n::Error of kind input unless E > 0, −1 < ν < ½ in three dimensions, and
    ///         3G + H > 0 (E + H > 0 in uniaxial stress) at the virgin state
    constexpr Plasticity(double E,
                         double nu,
                         HardeningPolicy hardening,
                         CriterionPolicy yield = CriterionPolicy{},
                         FlowPolicy flow = FlowPolicy{},
                         YieldPolicy yield_function = YieldPolicy{},
                         ReturnPolicy return_algorithm = ReturnPolicy{})
        : E_{E},
          nu_{nu},
          G_{E / (2.0 * (1.0 + nu))},
          K_bulk_{E / (3.0 * (1.0 - 2.0 * nu))},
          lam_{nu * E / ((1.0 + nu) * (1.0 - 2.0 * nu))},
          criterion_{std::move(yield)},
          hardening_{std::move(hardening)},
          flow_{std::move(flow)},
          yield_{std::move(yield_function)},
          return_{std::move(return_algorithm)}
    {
        if (!(E > 0.0)) {
            throw Error{
                ErrorKind::input,
                std::format("fall_n::mat::Plasticity: Young's modulus is {} and must be positive",
                            E)};
        }
        if constexpr (num_components == 6) {
            detail::require_poisson_ratio("fall_n::mat::Plasticity", nu);
        }
        const double H = hardening_.modulus(hardening_state_type{});
        if (!(consistency_modulus(H) > 0.0)) {
            throw Error{
                ErrorKind::input,
                std::format(
                    "fall_n::mat::Plasticity: the hardening modulus {} softens as fast as the elastic "
                    "unloading or faster, and the stress cannot return to the yield surface; use a "
                    "modulus above {}",
                    H, num_components == 1 ? -E_ : -3.0 * G_)};
        }
        build_elastic_tangent();
    }

    /// Law from its constants, with HardeningPolicy{σ_y0, H} and default-constructed parts, for
    /// example J2Plasticity<Solid3D>{{.E = 200.0, .nu = 0.3, .sigma_y = 0.25, .H = 10.0}}.
    ///
    /// Available when HardeningPolicy is constructible from two doubles, as
    /// LinearIsotropicHardening is, and CriterionPolicy and FlowPolicy are
    /// default-constructible.
    ///
    /// \param parameters  E, ν, σ_y0 and H
    /// \throws fall_n::Error of kind input as the constructor from the parts does
    constexpr explicit Plasticity(const PlasticityParameters& parameters)
        requires std::constructible_from<HardeningPolicy, double, double> &&
                 std::default_initializable<CriterionPolicy> &&
                 std::default_initializable<FlowPolicy>
        : Plasticity(parameters.E, parameters.nu, HardeningPolicy{parameters.sigma_y, parameters.H})
    {
    }

    /// Law with zero moduli and default parts; assign a constructed law before evaluating it
    /// (not checked).
    constexpr Plasticity() = default;
    /// Destroys the law and its owned state.
    ~Plasticity() = default;

    /// Copy and move carry the owned state with the parameters, so each copy is an
    /// independent material point.
    Plasticity(const Plasticity&) = default;
    /// Move constructor; see the copy constructor.
    Plasticity(Plasticity&&) noexcept = default;
    /// Copy assignment; see the copy constructor.
    Plasticity& operator=(const Plasticity&) = default;
    /// Move assignment; see the copy constructor.
    Plasticity& operator=(Plasticity&&) noexcept = default;

    /// Writes E, ν, G, κ, σ_y and, when the state has one, ε̄ᵖ of the owned state to a
    /// stream.
    ///
    /// \param os  stream that receives the text, std::cout by default
    void print_parameters(std::ostream& os = std::cout) const
    {
        os << "=== Plasticity ===" << std::endl;
        os << "E  = " << E_ << ",  ν = " << nu_ << std::endl;
        os << "G  = " << G_ << ",  K = " << K_bulk_ << std::endl;
        os << "σ_y(current) = " << yield_stress() << std::endl;
        if constexpr (EquivalentPlasticStrain<state_type>) {
            os << "ε̄^p = " << alpha_.eps_bar_p() << std::endl;
        }
    }
};

// Compile-time checks of the J₂ composition: AssociatedFlow with VonMises models FlowRule for
// 6 and 3 components, RadialReturn models ReturnMapping, and the law models Law, InelasticLaw
// and DrivenLaw.

static_assert(FlowRule<AssociatedFlow, 6, VonMises>,
              "AssociatedFlow must satisfy FlowRule<6, VonMises>");
static_assert(FlowRule<AssociatedFlow, 3, VonMises>,
              "AssociatedFlow must satisfy FlowRule<3, VonMises>");

} // namespace fall_n::mat

// J₂ composition: short names of mat::Plasticity with von Mises yield, linear isotropic
// hardening, associated flow and radial return, and of its state.

namespace fall_n::mat {

/// J₂ plasticity: mat::Plasticity with VonMises, LinearIsotropicHardening and AssociatedFlow.
///
/// The yield function is EquivalentYield (f = q − σ_y) and the return algorithm RadialReturn,
/// the defaults of mat::Plasticity. The law is constructible as
/// J2Plasticity<P>{{.E = E, .nu = ν, .sigma_y = σ_y0, .H = H}}.
///
/// \tparam Space  Solid3D (ContinuumSpace<6>) or Uniaxial (ContinuumSpace<1>)
template <class Space>
using J2Plasticity = fall_n::mat::Plasticity<Space,
                                             fall_n::mat::VonMises,
                                             fall_n::mat::LinearIsotropicHardening,
                                             fall_n::mat::AssociatedFlow>;

/// State of J2Plasticity: plastic strain εᵖ and the equivalent plastic strain ε̄ᵖ.
///
/// alpha.plastic_strain and alpha.eps_p() give εᵖ in engineering Voigt form;
/// alpha.hardening.eps_bar_p and alpha.eps_bar_p() give ε̄ᵖ.
///
/// \tparam N  number of Voigt components, 6 or 1
template <std::size_t N>
using J2State = fall_n::mat::PlasticState<N, IsotropicHardeningState>;

// Compile-time checks: J2Plasticity<Solid3D> models Law, InelasticLaw and DrivenLaw, and
// RadialReturn integrates it.

static_assert(ReturnMapping<RadialReturn, J2Plasticity<Solid3D>>,
              "RadialReturn must satisfy ReturnMapping for J2");

static_assert(fall_n::mat::Law<J2Plasticity<fall_n::mat::Solid3D>>,
              "J2Plasticity<3D> must satisfy Law");

static_assert(fall_n::mat::InelasticLaw<J2Plasticity<fall_n::mat::Solid3D>>,
              "J2Plasticity<3D> must satisfy InelasticLaw");

static_assert(DrivenLaw<J2Plasticity<Solid3D>>, "J2Plasticity<3D> must satisfy DrivenLaw");

static_assert(ConstitutiveLaw<J2Plasticity<Solid3D>> && ConstitutiveLaw<J2Plasticity<Uniaxial>>,
              "J2Plasticity must satisfy ConstitutiveLaw");

} // namespace fall_n::mat
