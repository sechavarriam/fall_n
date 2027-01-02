// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::ProblemLaw, a law answered by solving a local nonlinear problem of another law at a
/// continuum point: the problem poses the unknowns, the residual and the Jacobian, and a solver
/// such as mat::Newton finds the root [SimoHughes1998_ComputationalInelasticity].

#include <concepts>
#include <utility>

#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/ContinuumProblem.hh>
#include <fall_n/mat/Newton.hh>

namespace fall_n::mat {

/// A law whose response at a continuum point is the solution of a local problem of LawType.
///
/// At the kinematic carrier of a point, respond builds the context of the problem from the
/// carrier and the committed variables. When the problem says that the step is elastic it gives
/// the elastic result. Otherwise the solver finds the unknowns and the problem maps them to the
/// stress, the tangent and the variables after the increment. A solve that ends without an
/// acceptable solution gives LawStatus::no_solution with the last iterate in the outputs.
///
/// At a strain alone there is no carrier to pose the problem on, and LawType answers.
///
/// \code
/// const Material damage{ProblemLaw<NeoHookeanDamage<3>, DamageProblem>{law}};
/// \endcode
///
/// \tparam LawType        the law, which reads the kinematic carrier and keeps variables
/// \tparam ProblemPolicy  local problem of that law: unknowns, residual, Jacobian and the map back
///                        to the stress, the tangent and the variables
/// \tparam SolverPolicy   nonlinear solver of the local problem, Newton<> by default
template <class LawType, class ProblemPolicy, class SolverPolicy = Newton<>>
    requires ConstitutiveLaw<LawType> && ContinuumProblem<ProblemPolicy, LawType> &&
             ProblemSolver<SolverPolicy,
                           ProblemPolicy,
                           LawType,
                           typename ProblemPolicy::template context_type<LawType>> &&
             std::same_as<HostContextOf<LawType>, Absent> &&
             (!std::same_as<MeasuresOf<LawType>, Absent>)
class ProblemLaw {
public:
    /// Constitutive space of the law.
    using space_type = typename LawType::space_type;
    /// Internal variables α, those of the law.
    using variables_type = VariablesOf<LawType>;
    /// Kinematic carrier that the problem reads.
    using measures_type = MeasuresOf<LawType>;

    /// A law answered through a problem and a solver.
    ///
    /// \param law      the law
    /// \param problem  the local problem
    /// \param solver   the solver of the local problem
    explicit ProblemLaw(LawType law, ProblemPolicy problem = {}, SolverPolicy solver = {})
        : law_{std::move(law)}, problem_{std::move(problem)}, solver_{std::move(solver)}
    {
    }

    /// The law.
    [[nodiscard]] const LawType& law() const noexcept { return law_; }
    /// The local problem.
    [[nodiscard]] const ProblemPolicy& problem() const noexcept { return problem_; }
    /// The solver of the local problem.
    [[nodiscard]] const SolverPolicy& solver() const noexcept { return solver_; }

    /// Response at a cause from the committed variables. See mat::ConstitutiveLaw.
    ///
    /// \param in   strain, committed variables and, when the cause carries them, the measures
    /// \param out  stress, variables after the increment and, when requested, the tangent
    /// \return  LawStatus::no_solution when the solver ends without an acceptable solution
    LawStatus respond(const LawInput<ProblemLaw>& in, LawOutput<ProblemLaw>& out) const
    {
        if (in.measures == nullptr) {
            TrialDataOf<LawType> unused{};
            LawOutput<LawType> inner{out.stress, out.variables, unused, out.tangent};
            return law_.respond(
                LawInput<LawType>{LawCause<space_type>{in.strain}, in.variables, Absent{}}, inner);
        }
        const auto context = problem_.make_context(law_, *in.measures, in.variables);
        if (!problem_.is_inelastic(law_, context)) {
            write(problem_.elastic_result(law_, context), out);
            return LawStatus::solved;
        }
        const auto report = solver_.solve(problem_, law_, context);
        write(problem_.finalize(law_, context, report.solution), out);
        return local_solve_acceptable(report) ? LawStatus::solved : LawStatus::no_solution;
    }

private:
    template <class Result>
    static void write(const Result& result, LawOutput<ProblemLaw>& out)
    {
        out.stress = result.stress;
        out.variables = result.variables;
        if (out.tangent != nullptr) {
            *out.tangent = result.tangent;
        }
    }

    LawType law_;
    [[no_unique_address]] ProblemPolicy problem_;
    [[no_unique_address]] SolverPolicy solver_;
};

} // namespace fall_n::mat
