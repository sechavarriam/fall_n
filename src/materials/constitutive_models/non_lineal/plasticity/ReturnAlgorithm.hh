#ifndef FN_RETURN_ALGORITHM_HH
#define FN_RETURN_ALGORITHM_HH

#include <concepts>
#include <cmath>

#include "../../../local_problem/NewtonLocalSolver.hh"
#include "PlasticityConcepts.hh"
#include "ConsistencyFunction.hh"
#include "ScalarConsistencyProblem.hh"

// =============================================================================
//  ReturnAlgorithmPolicy<A, Relation>
// =============================================================================
//
//  Separates the local constitutive integration algorithm from the constitutive
//  ingredients that define the plasticity model itself:
//
//    - YieldCriterion   : geometry of the admissible surface
//    - HardeningLaw     : evolution of admissibility
//    - FlowRule         : plastic flow direction
//    - YieldFunction    : scalar overstress evaluation
//    - ReturnAlgorithm  : local nonlinear solve / correction strategy
//
//  The policy acts on a concrete PlasticityRelation kernel and an explicit
//  algorithmic state alpha.  This keeps the hot path fully static and avoids
//  virtual dispatch in local constitutive updates.
//
// =============================================================================

namespace fall_n::mat {

template <typename A, typename Relation>
concept ReturnMapping = requires(
    const A& algorithm,
    const Relation& relation,
    const typename Relation::vector_type& total_strain,
    const typename Relation::state_type& alpha)
{
    { algorithm.integrate(relation, total_strain, alpha) }
        -> std::same_as<typename Relation::response_type>;
};


// =============================================================================
//  StandardRadialReturnAlgorithm
// =============================================================================
//
//  Default backward-Euler radial return used by the existing J2 path.  The
//  algorithm is now factored out of PlasticityRelation so that alternative local
//  schemes such as substepping, cutting-plane, viscoplastic updates, or capped
//  corrections can be added as compile-time policies without changing the law.
//
// =============================================================================

struct RadialReturn {
    template <typename Relation>
    [[nodiscard]] auto integrate(
        const Relation& relation,
        const typename Relation::vector_type& total_strain,
        const typename Relation::state_type& alpha) const
        -> typename Relation::response_type
    {
        auto trial = relation.elastic_predictor(total_strain, alpha);
        auto eff = relation.effective_trial(trial, alpha);
        const double f_trial = relation.yield_value(eff, alpha);

        if (f_trial <= 0.0) {
            return relation.elastic_response(trial, alpha);
        }

        const double H_mod = relation.hardening_modulus(alpha);
        const double delta_gamma = relation.consistency_increment(f_trial, H_mod);
        const auto n_hat = relation.flow_direction(eff);

        typename Relation::response_type out{};
        out.stress = relation.corrected_stress(trial, delta_gamma, n_hat);
        out.tangent = relation.consistent_tangent(eff, delta_gamma, H_mod, n_hat);
        out.state = relation.evolve_state(alpha, delta_gamma, n_hat);
        out.plastic = true;
        return out;
    }
};


// =============================================================================
//  LocalNonlinearReturnAlgorithm
// =============================================================================
//
//  Generic bridge between a constitutive return-mapping context and an abstract
//  local nonlinear problem.  The current scalar consistency update is one
//  instance through ScalarConsistencyProblem<...>, but the same return wrapper
//  is meant to survive when the local unknown becomes vector-valued in
//  finite-strain plasticity or damage.
//
// =============================================================================

template <
    typename LocalProblemT = ConsistencyProblem<>,
    typename LocalSolverT = Newton<>
>
struct ProblemReturn {
    [[no_unique_address]] LocalProblemT problem{};
    [[no_unique_address]] LocalSolverT solver{};

    /// Return map of a trial state. A local solve that ends without an
    /// acceptable solution (see local_solve_acceptable) throws
    /// fall_n::DomainError, so the global solver shortens the step instead of
    /// using the iterate.
    template <typename Relation>
        requires PointProblem<
                     LocalProblemT,
                     Relation,
                     typename LocalProblemT::template context_type<Relation>> &&
                 ProblemSolver<
                     LocalSolverT,
                     LocalProblemT,
                     Relation,
                     typename LocalProblemT::template context_type<Relation>>
    [[nodiscard]] auto integrate(
        const Relation& relation,
        const typename Relation::vector_type& total_strain,
        const typename Relation::state_type& alpha) const
        -> typename Relation::response_type
    {
        return integrate_(relation, total_strain, alpha, /*report_failure=*/true);
    }

    /// Return map of a state the global solver has accepted (commit). It
    /// throws nothing for a local solve that stops early and keeps the
    /// iterate: the commit of a converged step cannot fail.
    template <typename Relation>
        requires PointProblem<
                     LocalProblemT,
                     Relation,
                     typename LocalProblemT::template context_type<Relation>> &&
                 ProblemSolver<
                     LocalSolverT,
                     LocalProblemT,
                     Relation,
                     typename LocalProblemT::template context_type<Relation>>
    [[nodiscard]] auto integrate_committed(
        const Relation& relation,
        const typename Relation::vector_type& total_strain,
        const typename Relation::state_type& alpha) const
        -> typename Relation::response_type
    {
        return integrate_(relation, total_strain, alpha, /*report_failure=*/false);
    }

private:
    template <typename Relation>
    [[nodiscard]] auto integrate_(
        const Relation& relation,
        const typename Relation::vector_type& total_strain,
        const typename Relation::state_type& alpha,
        bool report_failure) const
        -> typename Relation::response_type
    {
        auto trial = relation.elastic_predictor(total_strain, alpha);
        auto eff = relation.effective_trial(trial, alpha);
        const double f_trial = relation.yield_value(eff, alpha);

        if (f_trial <= 0.0) {
            return relation.elastic_response(trial, alpha);
        }

        const auto n_hat = relation.flow_direction(eff);
        typename LocalProblemT::template context_type<Relation> context{
            trial, eff, alpha, n_hat, f_trial
        };

        const auto solve_result =
            solver.solve(problem, relation, context);
        if (report_failure && !local_solve_acceptable(solve_result)) {
            throw_failure("plastic consistency return", solve_result);
        }
        const double delta_gamma = solve_result.solution;
        const auto alpha_new =
            relation.evolve_state(alpha, delta_gamma, n_hat);
        const double H_mod = relation.hardening_modulus(alpha_new);

        typename Relation::response_type out{};
        out.stress = relation.corrected_stress(trial, delta_gamma, n_hat);
        out.tangent = relation.consistent_tangent(eff, delta_gamma, H_mod, n_hat);
        out.state = alpha_new;
        out.plastic = true;
        return out;
    }
};


// =============================================================================
//  NewtonConsistencyReturnAlgorithm
// =============================================================================
//
//  Generic Newton solver for the local scalar consistency equation:
//
//      r(Δγ) = 0
//
//  This algorithm is intentionally separate from the residual and Jacobian
//  definitions.  That is the architectural point of this file: new material
//  models should be free to keep the same nonlinear solver while changing the
//  local equation, or to keep the same equation while changing the solver.
//
//  The default initial guess reuses the closed-form estimate from the current
//  J2 radial-return path.  This gives good behaviour for the existing models
//  while leaving the surrounding contract open for more general future laws.
//
// =============================================================================

template <
    typename ResidualPolicyT = YieldResidual,
    typename JacobianPolicyT = AnalyticJacobian,
    int MaxIterations = 20
>
struct NewtonReturn {
    using problem_type =
        ConsistencyProblem<ResidualPolicyT, JacobianPolicyT>;
    using solver_type = Newton<MaxIterations>;

    [[no_unique_address]] problem_type problem{};
    [[no_unique_address]] solver_type solver{};

    template <typename Relation>
    [[nodiscard]] auto integrate(
        const Relation& relation,
        const typename Relation::vector_type& total_strain,
        const typename Relation::state_type& alpha) const
        -> typename Relation::response_type
    {
        return ProblemReturn<problem_type, solver_type>{
            problem, solver
        }.integrate(relation, total_strain, alpha);
    }

    template <typename Relation>
    [[nodiscard]] auto integrate_committed(
        const Relation& relation,
        const typename Relation::vector_type& total_strain,
        const typename Relation::state_type& alpha) const
        -> typename Relation::response_type
    {
        return ProblemReturn<problem_type, solver_type>{
            problem, solver
        }.integrate_committed(relation, total_strain, alpha);
    }
};

}  // namespace fall_n::mat

#endif // FN_RETURN_ALGORITHM_HH
