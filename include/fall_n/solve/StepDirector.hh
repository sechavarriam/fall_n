// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Step directors: StepVerdict and StepDirector, the callable that a steppable engine
/// evaluates after every converged step to keep stepping, pause or stop, with the factories
/// pause_at, pause_every, pause_on, stop_on and compose. The engines evaluate a director after
/// the commit and the observer notification of the step, so the model it reads is consistent.

#include <algorithm>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <vector>

#include <fall_n/solve/Observer.hh>

namespace fall_n::solve {

/// Outcome of a step director, ordered by severity: proceed < pause < stop.
///
/// detail::strictest compares the enumerators, so their declaration order is the severity
/// order.
enum class StepVerdict {
    proceed, ///< keep stepping
    pause,   ///< return control to the caller; a later step_until or step_n resumes
    stop     ///< end the run; also the verdict of an engine whose step failed
};

} // namespace fall_n::solve

namespace fall_n::solve::detail {

/// The more severe of two verdicts: stop over pause over proceed.
constexpr StepVerdict strictest(StepVerdict a, StepVerdict b) noexcept
{
    return (a > b) ? a : b;
}

} // namespace fall_n::solve::detail

namespace fall_n::solve {

/// Director evaluated after every converged step: director(event, model) returns a verdict.
///
/// DynamicAnalysis and NonlinearAnalysis call it in step_until and step_n; any verdict other
/// than proceed makes them return that verdict at once. A director may keep state between
/// calls (pause_at does), and a copy of the std::function copies that state.
///
/// \tparam ModelType  model type of the analysis
template <typename ModelType>
using StepDirector = std::function<StepVerdict(const StepEvent&, const ModelType&)>;

/// Director that pauses when the time reaches each breakpoint, once per breakpoint.
///
/// The breakpoints are sorted. A step pauses when its time is at least the next unconsumed
/// breakpoint minus tol, and consumes that breakpoint; a step that passes several breakpoints
/// consumes one, and the following steps pause for the others.
///
/// \tparam ModelType  model type of the analysis
/// \param times    breakpoints, on the time axis of the engine
/// \param tol      tolerance below a breakpoint that still counts as reaching it
/// \return the director; it owns the sorted breakpoints and the index of the next one
template <typename ModelType>
StepDirector<ModelType> pause_at(std::vector<double> times, double tol = 1e-12)
{
    std::sort(times.begin(), times.end());
    return [times = std::move(times), tol, idx = std::size_t{0}](
               const StepEvent& ev, [[maybe_unused]] const ModelType&) mutable -> StepVerdict {
        if (idx < times.size() && ev.time >= times[idx] - tol) {
            ++idx;
            return StepVerdict::pause;
        }
        return StepVerdict::proceed;
    };
}

/// Director that pauses at every step whose number is a positive multiple of interval.
///
/// \tparam ModelType   model type of the analysis
/// \param interval  number of converged steps between pauses [-]
/// \return the director
/// \pre interval > 0 (not checked; zero divides by zero)
template <typename ModelType>
StepDirector<ModelType> pause_every(PetscInt interval)
{
    return [interval](const StepEvent& ev, [[maybe_unused]] const ModelType&) -> StepVerdict {
        return (ev.step > 0 && ev.step % interval == 0) ? StepVerdict::pause : StepVerdict::proceed;
    };
}

/// Director that pauses at every step where pred(event, model) is true.
///
/// \code
/// auto dir = fall_n::solve::pause_on([](const auto& ev, const auto& model) {
///     return some_condition(ev, model);
/// });
/// \endcode
///
/// \tparam F   callable with bool(const StepEvent&, const ModelType&)
/// \param pred the predicate, moved or copied into the director
/// \return a generic callable, convertible to StepDirector<ModelType>
template <typename F>
auto pause_on(F&& pred)
{
    return [pred = std::forward<F>(pred)](const auto& ev, const auto& model) -> StepVerdict {
        return pred(ev, model) ? StepVerdict::pause : StepVerdict::proceed;
    };
}

/// Director that stops the run at the first step where pred(event, model) is true.
///
/// \tparam F   callable with bool(const StepEvent&, const ModelType&)
/// \param pred the predicate, moved or copied into the director
/// \return a generic callable, convertible to StepDirector<ModelType>
template <typename F>
auto stop_on(F&& pred)
{
    return [pred = std::forward<F>(pred)](const auto& ev, const auto& model) -> StepVerdict {
        return pred(ev, model) ? StepVerdict::stop : StepVerdict::proceed;
    };
}

/// Director that evaluates every director of the list and returns the most severe verdict.
///
/// Every director is called at every step, also after one has returned pause or stop, so the
/// state of each (such as the breakpoints of pause_at) advances in every step.
///
/// \tparam ModelType     model type of the analysis
/// \param directors   the directors, in evaluation order; an empty list always proceeds
/// \return the composed director, which owns the list
/// \pre no director of the list is empty (not checked; calling one throws std::bad_function_call)
template <typename ModelType>
StepDirector<ModelType> compose(std::vector<StepDirector<ModelType>> directors)
{
    return
        [dirs = std::move(directors)](const StepEvent& ev, const ModelType& model) -> StepVerdict {
            StepVerdict result = StepVerdict::proceed;
            for (auto& d : dirs) {
                result = detail::strictest(result, d(ev, model));
            }
            return result;
        };
}

/// compose for directors given as separate arguments.
///
/// \tparam ModelType  model type of the analysis, given explicitly
/// \tparam Dirs    callables convertible to StepDirector<ModelType>
/// \param dirs     the directors, in evaluation order
/// \return the composed director
template <typename ModelType, typename... Dirs>
StepDirector<ModelType> compose(Dirs&&... dirs)
{
    std::vector<StepDirector<ModelType>> v;
    (v.emplace_back(std::forward<Dirs>(dirs)), ...);
    return compose<ModelType>(std::move(v));
}

} // namespace fall_n::solve
