// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The scalar consistency equation r(Δγ) = 0 of a return map and its derivative, as policies
/// separate from the solver: the concepts ConsistencyResidual and ConsistencyJacobian,
/// mat::YieldResidual (the yield function at the corrected state), mat::AnalyticJacobian (the
/// closed-form derivative) and mat::FdJacobian (a finite difference)
/// [SimoHughes1998_ComputationalInelasticity].

#include <concepts>
#include <cmath>

namespace fall_n::mat {

/// Residual r(Δγ) of the consistency condition of a return map [F/L²].
///
/// residual.value(relation, trial, alpha, Δγ, n̂) returns r at the consistency parameter Δγ,
/// for the trial state, the committed state α and the flow direction n̂ held fixed during the
/// solve. The return map seeks Δγ ≥ 0 with r(Δγ) = 0.
///
/// \tparam R        the residual policy
/// \tparam LawType  a law with trial_type, variables_type and vector_type, such as
///                  mat::Plasticity
template <typename R, typename LawType>
concept ConsistencyResidual = requires(const R& residual,
                                       const LawType& relation,
                                       const typename LawType::trial_type& trial,
                                       const typename LawType::variables_type& alpha,
                                       double delta_gamma,
                                       const typename LawType::vector_type& flow_direction) {
    {
        residual.value(relation, trial, alpha, delta_gamma, flow_direction)
    } -> std::convertible_to<double>;
};

/// Derivative dr/dΔγ of a consistency residual [F/L²].
///
/// jacobian.value(relation, residual, trial, alpha, Δγ, n̂) returns dr/dΔγ at Δγ. The residual
/// policy is an argument so that a numerical derivative can evaluate it.
///
/// \tparam J         the Jacobian policy
/// \tparam Residual  the residual policy it differentiates
/// \tparam LawType   as in ConsistencyResidual
template <typename J, typename Residual, typename LawType>
concept ConsistencyJacobian = requires(const J& jacobian,
                                       const Residual& residual,
                                       const LawType& relation,
                                       const typename LawType::trial_type& trial,
                                       const typename LawType::variables_type& alpha,
                                       double delta_gamma,
                                       const typename LawType::vector_type& flow_direction) {
    {
        jacobian.value(relation, residual, trial, alpha, delta_gamma, flow_direction)
    } -> std::convertible_to<double>;
};

/// Consistency residual r(Δγ) = f(σ(Δγ), α(Δγ)), the yield function at the corrected state.
///
/// σ(Δγ) is relation.corrected_stress(trial, Δγ, n̂), α(Δγ) is relation.evolve_variables(α, Δγ, n̂),
/// and f is relation.yield_value at the effective (back-stress-shifted) corrected state. The
/// flow direction stays at its trial value n̂, which is exact for the von Mises radial return,
/// where the deviator keeps its direction during the correction
/// [SimoHughes1998_ComputationalInelasticity], the only one mat::Plasticity admits
/// (VonMisesComposition). The yield function is evaluated afresh rather than through a
/// closed-form slope, so the residual holds for any hardening law.
struct YieldResidual {
    /// r(Δγ) [F/L²].
    ///
    /// \param relation        relation that provides the corrector and the yield function
    /// \param trial           elastic trial state (unshifted)
    /// \param alpha           committed state α
    /// \param delta_gamma     consistency parameter Δγ [-]
    /// \param flow_direction  unit flow direction n̂ [-]
    template <typename LawType>
    [[nodiscard]] double value(const LawType& relation,
                               const typename LawType::trial_type& trial,
                               const typename LawType::variables_type& alpha,
                               double delta_gamma,
                               const typename LawType::vector_type& flow_direction) const
    {
        const auto corrected_stress = relation.corrected_stress(trial, delta_gamma, flow_direction);
        const auto alpha_next = relation.evolve_variables(alpha, delta_gamma, flow_direction);
        const auto corrected_trial = relation.make_trial(corrected_stress);
        const auto effective_trial = relation.effective_trial(corrected_trial, alpha_next);
        return relation.yield_value(effective_trial, alpha_next);
    }
};

/// Closed-form derivative dr/dΔγ = −consistency_modulus(H(α(Δγ))) [F/L²].
///
/// That is −√(2/3)(3G + H) in three dimensions and −√(2/3)(E + H) in uniaxial stress, with H
/// evaluated at the evolved state, so it is the exact derivative of YieldResidual for von
/// Mises with associative flow and isotropic hardening, linear or not.
struct AnalyticJacobian {
    /// dr/dΔγ at Δγ [F/L²]; the residual policy and the trial state are not read.
    ///
    /// \param relation        relation that provides consistency_modulus and the hardening
    /// \param alpha           committed state α
    /// \param delta_gamma     consistency parameter Δγ [-]
    /// \param flow_direction  unit flow direction n̂ [-]
    template <typename LawType, typename ResidualPolicy>
    [[nodiscard]] double value(const LawType& relation,
                               const ResidualPolicy&,
                               const typename LawType::trial_type&,
                               const typename LawType::variables_type& alpha,
                               double delta_gamma,
                               const typename LawType::vector_type& flow_direction) const
    {
        const auto alpha_next = relation.evolve_variables(alpha, delta_gamma, flow_direction);
        return -relation.consistency_modulus(relation.hardening_modulus(alpha_next));
    }
};

/// Finite-difference derivative dr/dΔγ with an error O(h²) [F/L²].
///
/// It serves any residual policy and is the reference against which an analytic derivative
/// can be checked:
///     dr/dΔγ ≈ (r(Δγ + h) − r(Δγ − h)) / (2h)               for Δγ ≥ h
///     dr/dΔγ ≈ (−3 r(Δγ) + 4 r(Δγ + h) − r(Δγ + 2h)) / (2h)  for Δγ < h
/// so the residual is evaluated only at admissible multipliers, Δγ ≥ 0. The step is
/// h = Δγ₀/StepScale, where Δγ₀ = consistency_increment(q_trial, 0) is the multiplier that takes
/// the trial stress to the hydrostatic axis. It bounds the multiplier of every return to a
/// surface with σ_y ≥ 0, so h follows the size of Δγ and not the units of stress or a fixed
/// strain. With the default step the round-off error is about 1e-9 of the slope.
///
/// \tparam StepScale  ratio Δγ₀/h, > 0 (checked at compile time)
template <int StepScale = 1000000>
struct FdJacobian {
    static_assert(StepScale > 0, "FdJacobian needs StepScale > 0");

    /// dr/dΔγ at Δγ by two or three evaluations of the residual policy [F/L²].
    ///
    /// \param relation        relation passed to the residual; its criterion gives q_trial
    /// \param residual        residual policy to differentiate
    /// \param trial           elastic trial state, with q_trial > 0
    /// \param alpha           committed state α
    /// \param delta_gamma     consistency parameter Δγ [-]
    /// \param flow_direction  unit flow direction n̂ [-]
    template <typename LawType, typename ResidualPolicy>
    [[nodiscard]] double value(const LawType& relation,
                               const ResidualPolicy& residual,
                               const typename LawType::trial_type& trial,
                               const typename LawType::variables_type& alpha,
                               double delta_gamma,
                               const typename LawType::vector_type& flow_direction) const
    {
        const double q_trial = relation.yield_criterion().equivalent_stress(trial);
        const double h =
            relation.consistency_increment(q_trial, 0.0) / static_cast<double>(StepScale);
        const auto r = [&](double multiplier) -> double {
            return residual.value(relation, trial, alpha, multiplier, flow_direction);
        };

        if (delta_gamma < h) {
            return (-3.0 * r(delta_gamma) + 4.0 * r(delta_gamma + h) - r(delta_gamma + 2.0 * h)) /
                   (2.0 * h);
        }
        return (r(delta_gamma + h) - r(delta_gamma - h)) / (2.0 * h);
    }
};

} // namespace fall_n::mat
