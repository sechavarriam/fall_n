// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The plastic consistency equation r(Δγ) = 0 of a return map as a PointProblem with the
/// scalar unknown Δγ: mat::ConsistencyContext (the trial data held fixed during the solve) and
/// mat::ConsistencyProblem (residual and Jacobian policies, closed-form initial guess and the
/// projection Δγ ≥ 0) [SimoHughes1998_ComputationalInelasticity].

#include <algorithm>
#include <cmath>

#include <fall_n/mat/PointProblem.hh>
#include <fall_n/mat/ConsistencyResidual.hh>

namespace fall_n::mat {

/// Data of one return map held fixed while the consistency equation is solved.
///
/// ProblemReturn fills it in the order trial, effective_trial, alpha, flow_direction,
/// trial_overstress.
///
/// \tparam Relation  relation with trial_type, state_type and vector_type, such as
///                   mat::Plasticity
template <typename Relation>
struct ConsistencyContext {
    /// Trial-state type of the relation.
    using trial_type = typename Relation::trial_type;
    /// Internal-variable type of the relation.
    using state_type = typename Relation::state_type;
    /// Voigt vector type of the relation.
    using vector_type = typename Relation::vector_type;

    /// Elastic trial state σ_trial = Dᵉ (ε − εᵖ), without back-stress shift.
    trial_type trial{};
    /// Trial state seen by the criterion (shifted by the back stress, if any). Carried for
    /// problems that need it; ConsistencyProblem does not read it.
    trial_type effective_trial{};
    /// Committed state α from which the return starts.
    state_type alpha{};
    /// Unit flow direction n̂ at the effective trial state, tensor Voigt components [-].
    vector_type flow_direction = vector_type::Zero();
    /// Trial overstress f_trial > 0 at the effective trial state and α [F/L²].
    double trial_overstress{0.0};
};

/// The consistency equation r(Δγ) = 0 as a PointProblem with a scalar unknown.
///
/// The unknown is the consistency parameter Δγ [-], the residual r [F/L²] and its derivative
/// dr/dΔγ [F/L²]. Newton starts from the closed-form radial-return multiplier and projects
/// each iterate onto Δγ ≥ 0. Convergence is judged against the yield stress (residual_scale),
/// so it does not depend on the units of stress.
///
/// \tparam ResidualPolicy  models ConsistencyResidual; YieldResidual by default
/// \tparam JacobianPolicy  models ConsistencyJacobian for ResidualPolicy; AnalyticJacobian
///                          by default
template <typename ResidualPolicy = YieldResidual, typename JacobianPolicy = AnalyticJacobian>
struct ConsistencyProblem {
    /// Unknown x = Δγ [-].
    using unknown_type = double;
    /// Residual r(Δγ) [F/L²].
    using residual_type = double;
    /// Derivative dr/dΔγ [F/L²].
    using jacobian_type = double;

    /// Policy that evaluates r(Δγ).
    [[no_unique_address]] ResidualPolicy residual_{};
    /// Policy that evaluates dr/dΔγ.
    [[no_unique_address]] JacobianPolicy jacobian_{};

    /// Context type for a relation, ConsistencyContext<Relation>.
    template <typename Relation>
    using context_type = ConsistencyContext<Relation>;

    /// Initial guess Δγ₀ = f_trial / consistency_modulus(H(α)) [-].
    ///
    /// It is the closed-form radial-return multiplier, the root itself for linear hardening.
    template <typename Relation>
        requires ConsistencyResidual<ResidualPolicy, Relation> &&
                 ConsistencyJacobian<JacobianPolicy, ResidualPolicy, Relation>
    [[nodiscard]] double initial_guess(const Relation& relation,
                                       const context_type<Relation>& context) const
    {
        return relation.consistency_increment(context.trial_overstress,
                                              relation.hardening_modulus(context.alpha));
    }

    /// Scale of the residual, max(σ_y(α), f_trial) [F/L²].
    ///
    /// r is a difference of stresses, the equivalent stress and the yield stress, neither of
    /// which exceeds twice this value along the return. It stays positive for a law whose
    /// σ_y has softened to zero, because f_trial > 0.
    ///
    /// \param relation  relation that provides yield_stress
    /// \param context   context of the return map
    template <typename Relation>
    [[nodiscard]] double residual_scale(const Relation& relation,
                                        const context_type<Relation>& context) const
    {
        return std::max(static_cast<double>(relation.yield_stress(context.alpha)),
                        context.trial_overstress);
    }

    /// Norm |r| of the residual, compared with the solver tolerance [F/L²].
    [[nodiscard]] double residual_norm(double residual) const noexcept
    {
        return std::abs(residual);
    }

    /// r(Δγ) from the residual policy at the context's trial state, α and n̂ [F/L²].
    template <typename Relation>
        requires ConsistencyResidual<ResidualPolicy, Relation>
    [[nodiscard]] double residual(const Relation& relation,
                                  const context_type<Relation>& context,
                                  double delta_gamma) const
    {
        return residual_.value(relation, context.trial, context.alpha, delta_gamma,
                               context.flow_direction);
    }

    /// dr/dΔγ from the Jacobian policy at the context's trial state, α and n̂ [F/L²].
    template <typename Relation>
        requires ConsistencyJacobian<JacobianPolicy, ResidualPolicy, Relation>
    [[nodiscard]] double jacobian(const Relation& relation,
                                  const context_type<Relation>& context,
                                  double delta_gamma) const
    {
        return jacobian_.value(relation, residual_, context.trial, context.alpha, delta_gamma,
                               context.flow_direction);
    }

    /// Projection of a Newton iterate onto Δγ ≥ 0: a negative Δγ becomes zero.
    ///
    /// Δγ ≥ 0 is the loading condition of rate-independent plasticity: the plastic strain
    /// cannot run against the flow direction [SimoHughes1998_ComputationalInelasticity].
    ///
    /// \param delta_gamma  iterate Δγ [-]
    /// \return max(Δγ, 0) [-]
    [[nodiscard]] double project(double delta_gamma) const noexcept
    {
        return delta_gamma < 0.0 ? 0.0 : delta_gamma;
    }
};

} // namespace fall_n::mat
