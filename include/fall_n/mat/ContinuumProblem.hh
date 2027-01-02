// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Local problems of continuum laws that read the kinematic carrier kin::Measures: the context
/// mat::ProblemContext, the result mat::Response, the concept ContinuumProblem and the driver
/// mat::ProblemIntegrator, which solves such a problem with an injected
/// ProblemSolver. A problem defines x, r(x), ∂r/∂x and the map from the solved x back to
/// stress, tangent and state; the finite-strain damage update models it.

#include <concepts>
#include <type_traits>
#include <variant>

#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/make_strain.hh>
#include <fall_n/mat/PointProblem.hh>
#include <fall_n/mat/Newton.hh>

namespace fall_n::mat {

/// Data of one continuum local update held fixed during the solve.
///
/// \tparam LawType    the law, with space_type::dim and internal variables
/// \tparam Trial      problem-defined trial quantities; std::monostate when unused
/// \tparam Auxiliary  other problem-defined data; std::monostate when unused
template <typename LawType, typename Trial = std::monostate, typename Auxiliary = std::monostate>
struct ProblemContext {
    /// Spatial dimension of the law's constitutive space.
    static constexpr std::size_t dim = LawType::space_type::dim;

    /// Kinematic carrier kin::Measures<dim>.
    using measures_type = fall_n::kin::Measures<dim>;
    /// Internal-variable type of the law.
    using variables_type = VariablesOf<LawType>;
    /// Trial-quantity type, Trial.
    using trial_type = Trial;
    /// Auxiliary-data type, Auxiliary.
    using auxiliary_type = Auxiliary;

    /// Kinematics of the point for this update (strain measures, F, det F).
    measures_type measures{};
    /// State accepted at the end of the previous step, from which the update starts.
    variables_type committed_variables{};
    /// Problem-defined trial quantities; no storage when std::monostate.
    [[no_unique_address]] Trial trial_state{};
    /// Problem-defined auxiliary data; no storage when std::monostate.
    [[no_unique_address]] Auxiliary auxiliary{};
};

/// Result of a continuum local update.
///
/// \tparam LawType  the law, with stress_type, tangent_type and internal variables
template <typename LawType>
struct Response {
    /// Stress type of the law.
    using stress_type = typename LawType::stress_type;
    /// Tangent type of the law.
    using tangent_type = typename LawType::tangent_type;
    /// Internal-variable type of the law.
    using variables_type = VariablesOf<LawType>;

    /// Stress in the measure the law returns [F/L²].
    stress_type stress{};
    /// Tangent D of the update, the derivative of stress with respect to the strain [F/L²].
    tangent_type tangent{};
    /// State after the update, stored by a commit.
    variables_type variables{};
    /// True when the inelastic correction ran.
    bool inelastic{false};
};

/// A local problem of a continuum law that reads kin::Measures.
///
/// LawType models ConstitutiveLaw and reads the kinematic carrier. The problem models
/// PointProblem with context_type<LawType>, whose members measures and committed_variables are a
/// kin::Measures of the law's dimension and the law's internal variables. It also declares
/// result_type<LawType> and
/// provides make_context(relation, kin, α), which builds the context from the kinematics and
/// the committed state; is_inelastic(relation, context), true when the trial state leaves the
/// elastic domain; elastic_result(relation, context), the result of an elastic update; and
/// finalize(relation, context, x), the result built from the solved unknown.
///
/// \tparam Problem  the local problem
/// \tparam LawType  the continuum law
template <typename Problem, typename LawType>
concept ContinuumProblem =
    ConstitutiveLaw<LawType> &&
    std::same_as<MeasuresOf<LawType>, fall_n::kin::Measures<LawType::space_type::dim>> &&
    requires {
        typename Problem::unknown_type;
        typename Problem::residual_type;
        typename Problem::jacobian_type;
        typename Problem::template context_type<LawType>;
        typename Problem::template result_type<LawType>;
    } && PointProblem<Problem, LawType, typename Problem::template context_type<LawType>> &&
    requires(const typename Problem::template context_type<LawType>& context) {
        requires std::same_as<std::remove_cvref_t<decltype(context.measures)>,
                              fall_n::kin::Measures<LawType::space_type::dim>>;
        requires std::same_as<std::remove_cvref_t<decltype(context.committed_variables)>,
                              VariablesOf<LawType>>;
    } &&
    requires(const Problem& problem,
             const LawType& relation,
             const typename Problem::template context_type<LawType>& context,
             const typename Problem::unknown_type& unknown,
             const fall_n::kin::Measures<LawType::space_type::dim>& kin,
             const VariablesOf<LawType>& alpha) {
        {
            problem.make_context(relation, kin, alpha)
        } -> std::same_as<typename Problem::template context_type<LawType>>;
        { problem.is_inelastic(relation, context) } -> std::convertible_to<bool>;
        {
            problem.elastic_result(relation, context)
        } -> std::same_as<typename Problem::template result_type<LawType>>;
        {
            problem.finalize(relation, context, unknown)
        } -> std::same_as<typename Problem::template result_type<LawType>>;
    };

/// Local update of a continuum law: an elastic result, or the solve of a ContinuumProblem.
///
/// It builds the context, returns elastic_result when is_inelastic is false, and otherwise
/// solves the problem and returns finalize at the solution.
///
/// \tparam ProblemPolicy  models ContinuumProblem for the law
/// \tparam SolverPolicy   models ProblemSolver for ProblemPolicy; Newton<> by default
template <typename ProblemPolicy, typename SolverPolicy = Newton<>>
struct ProblemIntegrator {
    /// Local problem.
    [[no_unique_address]] ProblemPolicy problem{};
    /// Local nonlinear solver.
    [[no_unique_address]] SolverPolicy solver{};

    /// Local update of a trial state.
    ///
    /// \param relation  the continuum law
    /// \param kin       kinematics of the point
    /// \param alpha     committed state (not modified)
    /// \throws fall_n::DomainError  when the local solve ends without an acceptable
    ///         solution (see local_solve_acceptable), so the global solver shortens the step
    ///         instead of using the iterate
    template <typename LawType>
        requires ContinuumProblem<ProblemPolicy, LawType> &&
                 ProblemSolver<SolverPolicy,
                               ProblemPolicy,
                               LawType,
                               typename ProblemPolicy::template context_type<LawType>>
    [[nodiscard]] auto integrate(const LawType& relation,
                                 const fall_n::kin::Measures<LawType::space_type::dim>& kin,
                                 const VariablesOf<LawType>& alpha) const ->
        typename ProblemPolicy::template result_type<LawType>
    {
        return integrate_(relation, kin, alpha, /*report_failure=*/true);
    }

    /// Local update of a state the global solver has accepted (the commit).
    ///
    /// A local solve that stops early keeps its last iterate and throws nothing, so the commit
    /// of a converged step cannot fail.
    ///
    /// \param relation  the continuum law
    /// \param kin       converged kinematics of the point
    /// \param alpha     committed state (not modified)
    template <typename LawType>
        requires ContinuumProblem<ProblemPolicy, LawType> &&
                 ProblemSolver<SolverPolicy,
                               ProblemPolicy,
                               LawType,
                               typename ProblemPolicy::template context_type<LawType>>
    [[nodiscard]] auto
    integrate_committed(const LawType& relation,
                        const fall_n::kin::Measures<LawType::space_type::dim>& kin,
                        const VariablesOf<LawType>& alpha) const ->
        typename ProblemPolicy::template result_type<LawType>
    {
        return integrate_(relation, kin, alpha, /*report_failure=*/false);
    }

private:
    /// Body of integrate and integrate_committed; report_failure selects whether an
    /// unacceptable local solve throws fall_n::DomainError.
    template <typename LawType>
    [[nodiscard]] auto integrate_(const LawType& relation,
                                  const fall_n::kin::Measures<LawType::space_type::dim>& kin,
                                  const VariablesOf<LawType>& alpha,
                                  bool report_failure) const ->
        typename ProblemPolicy::template result_type<LawType>
    {
        const auto context = problem.make_context(relation, kin, alpha);
        if (!problem.is_inelastic(relation, context)) {
            return problem.elastic_result(relation, context);
        }

        const auto solve_result = solver.solve(problem, relation, context);
        if (report_failure && !local_solve_acceptable(solve_result)) {
            throw_failure("continuum local problem", solve_result);
        }
        return problem.finalize(relation, context, solve_result.solution);
    }
};

} // namespace fall_n::mat
