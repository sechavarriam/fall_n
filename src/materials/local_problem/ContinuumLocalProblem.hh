#ifndef FALL_N_CONTINUUM_LOCAL_PROBLEM_HH
#define FALL_N_CONTINUUM_LOCAL_PROBLEM_HH

#include <concepts>
#include <type_traits>
#include <variant>

#include "../DeformationLaw.hh"
#include "../ConstitutiveRelation.hh"
#include "LocalNonlinearProblem.hh"
#include "NewtonLocalSolver.hh"

// =============================================================================
//  ContinuumLocalProblem.hh
// =============================================================================
//
//  General local-problem layer for continuum constitutive updates driven by the
//  rich continuum carrier `ConstitutiveKinematics<dim>`.
//
//  The scalar small-strain plasticity path already proved that a local
//  nonlinear problem R(x)=0 is the right abstraction.  The next step toward
//  finite-strain inelasticity is to make that abstraction continuum-aware
//  without hard-coding any particular constitutive model.
//
//  This header therefore adds:
//
//    1. a reusable context carrier that stores
//         - the continuum kinematics,
//         - the committed algorithmic state,
//         - optional trial / auxiliary data;
//
//    2. a reusable result carrier for constitutive local updates;
//
//    3. a concept that constrains continuum-local problems;
//
//    4. a generic integration algorithm that delegates the nonlinear solve to
//       any injected `LocalNonlinearSolverPolicy`.
//
//  The architectural point is that finite-strain plasticity, damage, or mixed
//  constitutive updates should only specialize:
//    - the local unknown x,
//    - the residual R(x),
//    - the Jacobian K(x),
//    - the map from the solved unknown back to stress/tangent/state.
//
//  The nonlinear solve itself remains a separately injected policy.
//
// =============================================================================

namespace fall_n::mat {



template <
    typename Relation,
    typename TrialStateT = std::monostate,
    typename AuxiliaryT = std::monostate
>
struct ProblemContext {
    static constexpr std::size_t dim = Relation::space_type::dim;

    using measures_type = fall_n::kin::Measures<dim>;
    using state_type = typename Relation::state_type;
    using trial_type = TrialStateT;
    using auxiliary_type = AuxiliaryT;

    measures_type measures{};
    state_type committed_state{};
    [[no_unique_address]] TrialStateT trial_state{};
    [[no_unique_address]] AuxiliaryT auxiliary{};
};

template <typename Relation>
struct Response {
    using stress_type = typename Relation::stress_type;
    using tangent_type = typename Relation::tangent_type;
    using state_type = typename Relation::state_type;

    stress_type stress{};
    tangent_type tangent{};
    state_type state{};
    bool inelastic{false};
};



template <typename Problem, typename Relation>
concept ContinuumProblem =
    DrivenDeformationLaw<Relation> &&
    requires {
        typename Problem::unknown_type;
        typename Problem::residual_type;
        typename Problem::jacobian_type;
        typename Problem::template context_type<Relation>;
        typename Problem::template result_type<Relation>;
    } &&
    PointProblem<Problem, Relation, typename Problem::template context_type<Relation>> &&
    requires(const typename Problem::template context_type<Relation>& context) {
        requires std::same_as<
            std::remove_cvref_t<decltype(context.measures)>,
            fall_n::kin::Measures<Relation::space_type::dim>>;
        requires std::same_as<
            std::remove_cvref_t<decltype(context.committed_state)>,
            typename Relation::state_type>;
    } &&
    requires(
        const Problem& problem,
        const Relation& relation,
        const typename Problem::template context_type<Relation>& context,
        const typename Problem::unknown_type& unknown,
        const fall_n::kin::Measures<Relation::space_type::dim>& kin,
        const typename Relation::state_type& alpha)
    {
        { problem.make_context(relation, kin, alpha) }
            -> std::same_as<typename Problem::template context_type<Relation>>;
        { problem.is_inelastic(relation, context) } -> std::convertible_to<bool>;
        { problem.elastic_result(relation, context) }
            -> std::same_as<typename Problem::template result_type<Relation>>;
        { problem.finalize(relation, context, unknown) }
            -> std::same_as<typename Problem::template result_type<Relation>>;
    };

template <
    typename LocalProblemT,
    typename LocalSolverT = Newton<>
>
struct ContinuumLocalIntegrationAlgorithm {
    [[no_unique_address]] LocalProblemT problem{};
    [[no_unique_address]] LocalSolverT solver{};

    /// Local update of a trial state. A local solve that ends without an
    /// acceptable solution (see local_solve_acceptable) throws
    /// fall_n::DomainError, so the global solver shortens the step instead of
    /// using the iterate.
    template <typename Relation>
        requires ContinuumProblem<LocalProblemT, Relation> &&
                 ProblemSolver<
                     LocalSolverT,
                     LocalProblemT,
                     Relation,
                     typename LocalProblemT::template context_type<Relation>>
    [[nodiscard]] auto integrate(
        const Relation& relation,
        const fall_n::kin::Measures<Relation::space_type::dim>& kin,
        const typename Relation::state_type& alpha) const
        -> typename LocalProblemT::template result_type<Relation>
    {
        return integrate_(relation, kin, alpha, /*report_failure=*/true);
    }

    /// Local update of a state the global solver has accepted (commit). It
    /// throws nothing for a local solve that stops early and keeps the
    /// iterate: the commit of a converged step cannot fail.
    template <typename Relation>
        requires ContinuumProblem<LocalProblemT, Relation> &&
                 ProblemSolver<
                     LocalSolverT,
                     LocalProblemT,
                     Relation,
                     typename LocalProblemT::template context_type<Relation>>
    [[nodiscard]] auto integrate_committed(
        const Relation& relation,
        const fall_n::kin::Measures<Relation::space_type::dim>& kin,
        const typename Relation::state_type& alpha) const
        -> typename LocalProblemT::template result_type<Relation>
    {
        return integrate_(relation, kin, alpha, /*report_failure=*/false);
    }

private:
    template <typename Relation>
    [[nodiscard]] auto integrate_(
        const Relation& relation,
        const fall_n::kin::Measures<Relation::space_type::dim>& kin,
        const typename Relation::state_type& alpha,
        bool report_failure) const
        -> typename LocalProblemT::template result_type<Relation>
    {
        const auto context = problem.make_context(relation, kin, alpha);
        if (!problem.is_inelastic(relation, context)) {
            return problem.elastic_result(relation, context);
        }

        const auto solve_result =
            solver.solve(problem, relation, context);
        if (report_failure && !local_solve_acceptable(solve_result)) {
            throw_failure("continuum local problem", solve_result);
        }
        return problem.finalize(relation, context, solve_result.solution);
    }
};

}  // namespace fall_n::mat

#endif // FALL_N_CONTINUUM_LOCAL_PROBLEM_HH
