// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Return algorithms of mat::Plasticity as policies: the concept ReturnMapping,
/// mat::RadialReturn (closed-form multiplier), mat::ProblemReturn (any PointProblem solved by a
/// ProblemSolver) and mat::NewtonReturn (Newton on the scalar consistency equation). They
/// implement the elastic-predictor, plastic-corrector return map of
/// [SimoHughes1998_ComputationalInelasticity].

#include <concepts>
#include <cmath>

#include <fall_n/mat/Newton.hh>
#include <fall_n/mat/YieldCriterion.hh>
#include <fall_n/mat/ConsistencyResidual.hh>
#include <fall_n/mat/ConsistencyProblem.hh>

namespace fall_n::mat {

namespace detail {

/// A response of a return map that says whether its local solve was accepted, the member
/// accepted.
template <class Response>
concept ReportsAcceptance = requires(Response& out) { out.accepted; };

} // namespace detail

/// An algorithm that integrates a plasticity relation over one step.
///
/// algorithm.integrate(relation, ε, α) returns the relation's response_type at total strain ε
/// from the committed state α: stress, consistent tangent, updated state and plastic flag. The
/// relation and α are taken by const reference, and the algorithm is static, without virtual
/// dispatch. An algorithm may also offer integrate_committed, which mat::Plasticity uses to
/// commit.
///
/// \tparam A        the algorithm
/// \tparam LawType  law with vector_type, variables_type and response_type, such as
///                  mat::Plasticity
template <typename A, typename LawType>
concept ReturnMapping = requires(const A& algorithm,
                                 const LawType& relation,
                                 const typename LawType::vector_type& total_strain,
                                 const typename LawType::variables_type& alpha) {
    {
        algorithm.integrate(relation, total_strain, alpha)
    } -> std::same_as<typename LawType::response_type>;
};

/// An algorithm that also offers integrate_committed(relation, ε, α), on a const algorithm,
/// which keeps the last iterate of a local solve that stops early instead of throwing, so that
/// a commit cannot fail.
///
/// mat::Plasticity commits through it when the algorithm models it, and through integrate
/// otherwise. ProblemReturn and NewtonReturn model it, RadialReturn does not.
///
/// \tparam A        the algorithm
/// \tparam LawType  law with vector_type and variables_type, such as mat::Plasticity
template <typename A, typename LawType>
concept TolerantReturn = requires(const A& algorithm,
                                  const LawType& relation,
                                  const typename LawType::vector_type& total_strain,
                                  const typename LawType::variables_type& alpha) {
    algorithm.integrate_committed(relation, total_strain, alpha);
};

/// Backward-Euler radial return with the closed-form multiplier, the default of mat::Plasticity.
///
/// Elastic predictor σ_trial = Dᵉ (ε − εᵖ); if f_trial ≤ 0 the step is elastic. Otherwise
/// Δγ = f_trial / consistency_modulus(H(α)), n̂ is the flow direction at the effective trial
/// state, and stress, consistent tangent and state follow from the relation's corrector
/// [SimoHughes1998_ComputationalInelasticity]. The multiplier is the root of the consistency
/// condition only where f is linear in Δγ, so the algorithm accepts a relation whose hardening
/// models LinearHardening. NewtonReturn integrates any other hardening law. Never throws.
///
/// \ingroup return_policies
struct RadialReturn {
    /// Return map at total strain ε from the committed state α.
    ///
    /// \tparam LawType     law whose hardening_type models LinearHardening
    /// \param relation      the plasticity relation
    /// \param total_strain  total strain ε, engineering Voigt [-]
    /// \param alpha         committed state α (not modified)
    /// \return stress, tangent, updated state and plastic flag
    template <typename LawType>
        requires LinearHardening<typename LawType::hardening_type>
    [[nodiscard]] auto integrate(const LawType& relation,
                                 const typename LawType::vector_type& total_strain,
                                 const typename LawType::variables_type& alpha) const ->
        typename LawType::response_type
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

        typename LawType::response_type out{};
        out.stress = relation.corrected_stress(trial, delta_gamma, n_hat);
        out.tangent = relation.consistent_tangent(eff, delta_gamma, H_mod, n_hat);
        out.variables = relation.evolve_variables(alpha, delta_gamma, n_hat);
        out.plastic = true;
        return out;
    }
};

/// Return map whose plastic correction solves a local problem with an injected solver.
///
/// After the elastic predictor and the trial check, it builds the problem's context from
/// (trial, effective trial, α, n̂, f_trial), in that order, solves for Δγ, and assembles the
/// response from the relation's corrector, with the consistent tangent at H(α(Δγ)). The local
/// unknown is the scalar Δγ: the solution is passed to the relation as a double.
///
/// \tparam ProblemPolicy  models PointProblem for the relation and its context_type; its
///                        context must be aggregate-initializable from the five values above.
///                        ConsistencyProblem<> by default
/// \tparam SolverPolicy   models ProblemSolver for ProblemPolicy; Newton<> by default
///
/// \ingroup return_policies
template <typename ProblemPolicy = ConsistencyProblem<>, typename SolverPolicy = Newton<>>
struct ProblemReturn {
    /// Local problem, the consistency equation and its policies.
    [[no_unique_address]] ProblemPolicy problem{};
    /// Local nonlinear solver.
    [[no_unique_address]] SolverPolicy solver{};

    /// Return map of a trial state.
    ///
    /// \param relation      the plasticity relation
    /// \param total_strain  total strain ε, engineering Voigt [-]
    /// \param alpha         committed state α (not modified)
    /// \throws fall_n::DomainError  when the local solve ends without an acceptable
    ///         solution (see local_solve_acceptable), so the global solver shortens the step
    ///         instead of using the iterate
    template <typename LawType>
        requires PointProblem<ProblemPolicy,
                              LawType,
                              typename ProblemPolicy::template context_type<LawType>> &&
                 ProblemSolver<SolverPolicy,
                               ProblemPolicy,
                               LawType,
                               typename ProblemPolicy::template context_type<LawType>>
    [[nodiscard]] auto integrate(const LawType& relation,
                                 const typename LawType::vector_type& total_strain,
                                 const typename LawType::variables_type& alpha) const ->
        typename LawType::response_type
    {
        return integrate_(relation, total_strain, alpha, /*report_failure=*/true);
    }

    /// Return map of a state the global solver has accepted (the commit).
    ///
    /// A local solve that stops early keeps its last iterate and throws nothing, so the commit
    /// of a converged step cannot fail.
    ///
    /// \param relation      the plasticity relation
    /// \param total_strain  converged total strain ε, engineering Voigt [-]
    /// \param alpha         committed state α (not modified)
    template <typename LawType>
        requires PointProblem<ProblemPolicy,
                              LawType,
                              typename ProblemPolicy::template context_type<LawType>> &&
                 ProblemSolver<SolverPolicy,
                               ProblemPolicy,
                               LawType,
                               typename ProblemPolicy::template context_type<LawType>>
    [[nodiscard]] auto integrate_committed(const LawType& relation,
                                           const typename LawType::vector_type& total_strain,
                                           const typename LawType::variables_type& alpha) const ->
        typename LawType::response_type
    {
        return integrate_(relation, total_strain, alpha, /*report_failure=*/false);
    }

private:
    /// Body of integrate and integrate_committed; report_failure selects whether an
    /// unacceptable local solve throws fall_n::DomainError.
    template <typename LawType>
    [[nodiscard]] auto integrate_(const LawType& relation,
                                  const typename LawType::vector_type& total_strain,
                                  const typename LawType::variables_type& alpha,
                                  bool report_failure) const -> typename LawType::response_type
    {
        auto trial = relation.elastic_predictor(total_strain, alpha);
        auto eff = relation.effective_trial(trial, alpha);
        const double f_trial = relation.yield_value(eff, alpha);

        if (f_trial <= 0.0) {
            return relation.elastic_response(trial, alpha);
        }

        const auto n_hat = relation.flow_direction(eff);
        typename ProblemPolicy::template context_type<LawType> context{trial, eff, alpha, n_hat,
                                                                       f_trial};

        const auto solve_result = solver.solve(problem, relation, context);
        if (report_failure && !local_solve_acceptable(solve_result)) {
            throw_failure("plastic consistency return", solve_result);
        }
        const double delta_gamma = solve_result.solution;
        const auto alpha_next = relation.evolve_variables(alpha, delta_gamma, n_hat);
        const double H_mod = relation.hardening_modulus(alpha_next);

        typename LawType::response_type out{};
        out.stress = relation.corrected_stress(trial, delta_gamma, n_hat);
        out.tangent = relation.consistent_tangent(eff, delta_gamma, H_mod, n_hat);
        out.variables = alpha_next;
        out.plastic = true;
        if constexpr (detail::ReportsAcceptance<typename LawType::response_type>) {
            out.accepted = local_solve_acceptable(solve_result);
        }
        return out;
    }
};

/// Return map that solves the scalar consistency equation r(Δγ) = 0 by Newton.
///
/// It is ProblemReturn over ConsistencyProblem<ResidualPolicy, JacobianPolicy> with
/// Newton<MaxIterations>, so the equation and the solver can be changed independently. Newton
/// starts from the closed-form radial-return multiplier, the root for linear hardening.
///
/// \tparam ResidualPolicy  models ConsistencyResidual; YieldResidual by default
/// \tparam JacobianPolicy  models ConsistencyJacobian; AnalyticJacobian by default
/// \tparam MaxIterations    Newton iteration cap, > 0 (checked at compile time by Newton)
///
/// \ingroup return_policies
template <typename ResidualPolicy = YieldResidual,
          typename JacobianPolicy = AnalyticJacobian,
          int MaxIterations = 20>
struct NewtonReturn {
    /// Local problem, ConsistencyProblem<ResidualPolicy, JacobianPolicy>.
    using problem_type = ConsistencyProblem<ResidualPolicy, JacobianPolicy>;
    /// Local solver, Newton<MaxIterations> with direct solve and full step.
    using solver_type = Newton<MaxIterations>;

    /// Local problem instance.
    [[no_unique_address]] problem_type problem{};
    /// Local solver instance, whose rtol and atol set the residual tolerance.
    [[no_unique_address]] solver_type solver{};

    /// Return map of a trial state; see ProblemReturn::integrate.
    ///
    /// \throws fall_n::DomainError  when the local solve ends without an acceptable
    ///         solution
    template <typename LawType>
    [[nodiscard]] auto integrate(const LawType& relation,
                                 const typename LawType::vector_type& total_strain,
                                 const typename LawType::variables_type& alpha) const ->
        typename LawType::response_type
    {
        return ProblemReturn<problem_type, solver_type>{problem, solver}.integrate(
            relation, total_strain, alpha);
    }

    /// Return map of an accepted state; see ProblemReturn::integrate_committed. Never throws
    /// for a local solve that stops early.
    template <typename LawType>
    [[nodiscard]] auto integrate_committed(const LawType& relation,
                                           const typename LawType::vector_type& total_strain,
                                           const typename LawType::variables_type& alpha) const ->
        typename LawType::response_type
    {
        return ProblemReturn<problem_type, solver_type>{problem, solver}.integrate_committed(
            relation, total_strain, alpha);
    }
};

} // namespace fall_n::mat
