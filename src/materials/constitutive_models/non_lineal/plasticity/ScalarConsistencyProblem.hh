#ifndef FALL_N_SCALAR_CONSISTENCY_PROBLEM_HH
#define FALL_N_SCALAR_CONSISTENCY_PROBLEM_HH

#include <cmath>

#include "../../../local_problem/LocalNonlinearProblem.hh"
#include "ConsistencyFunction.hh"

// =============================================================================
//  ScalarConsistencyProblem.hh
// =============================================================================
//
//  Adapter that turns the current scalar plastic consistency equation into a
//  first-class LocalNonlinearProblem.  This is the compatibility bridge between
//  the legacy J2 return-map and the more general local-problem architecture.
//
//  The local unknown is:
//
//      x = Δγ,
//
//  but the important part is the surrounding contract.  Once finite-strain or
//  damage models need a vector of local unknowns, they can define a different
//  Problem type and reuse the same NewtonLocalSolver without changing
//  PlasticityRelation or Material<>.
//
// =============================================================================

namespace fall_n::mat {

template <typename Relation>
struct ConsistencyContext {
    using trial_type = typename Relation::trial_type;
    using state_type = typename Relation::state_type;
    using vector_type = typename Relation::vector_type;

    trial_type trial{};
    trial_type effective_trial{};
    state_type alpha{};
    vector_type flow_direction = vector_type::Zero();
    double trial_overstress{0.0};
};

template <
    typename ResidualPolicyT = YieldResidual,
    typename JacobianPolicyT = AnalyticJacobian
>
struct ConsistencyProblem {
    using unknown_type = double;
    using residual_type = double;
    using jacobian_type = double;

    [[no_unique_address]] ResidualPolicyT residual_{};
    [[no_unique_address]] JacobianPolicyT jacobian_{};

    template <typename Relation>
    using context_type = ConsistencyContext<Relation>;

    template <typename Relation>
        requires ConsistencyResidual<ResidualPolicyT, Relation> &&
                 ConsistencyJacobian<JacobianPolicyT, ResidualPolicyT, Relation>
    [[nodiscard]] double initial_guess(
        const Relation& relation,
        const context_type<Relation>& context) const
    {
        return relation.consistency_increment(
            context.trial_overstress,
            relation.hardening_modulus(context.alpha));
    }

    [[nodiscard]] double residual_norm(double residual) const noexcept
    {
        return std::abs(residual);
    }

    template <typename Relation>
        requires ConsistencyResidual<ResidualPolicyT, Relation>
    [[nodiscard]] double residual(
        const Relation& relation,
        const context_type<Relation>& context,
        double delta_gamma) const
    {
        return residual_.value(
            relation,
            context.trial,
            context.alpha,
            delta_gamma,
            context.flow_direction);
    }

    template <typename Relation>
        requires ConsistencyJacobian<JacobianPolicyT, ResidualPolicyT, Relation>
    [[nodiscard]] double jacobian(
        const Relation& relation,
        const context_type<Relation>& context,
        double delta_gamma) const
    {
        return jacobian_.value(
            relation,
            residual_,
            context.trial,
            context.alpha,
            delta_gamma,
            context.flow_direction);
    }

    // The plastic multiplier must remain admissible for classical
    // rate-independent return-mapping.  More general local problems can choose
    // a different projection or none at all.
    void project(double& delta_gamma) const noexcept
    {
        if (delta_gamma < 0.0) {
            delta_gamma = 0.0;
        }
    }
};

}  // namespace fall_n::mat

#endif // FALL_N_SCALAR_CONSISTENCY_PROBLEM_HH
