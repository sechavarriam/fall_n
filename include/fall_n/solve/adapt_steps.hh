#pragma once

/// \file
/// Adaptive step control along a prescribed control path: adapt_steps with AdaptiveOptions,
/// Observables, AdaptiveRecord, AdaptiveResult and AdaptiveStatus. A step is redone with a shorter
/// pseudo-time increment when a weighted, scaled norm of the increment of three caller-sampled
/// observables exceeds its target. It is not an arc-length method: the path stays prescribed, and
/// the bordered kernels of solve/bordered carry their own constraint row instead of this norm.

#include <array>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

#include <fall_n/solve/Steppable.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::solve {

/// Outcome of adapt_steps.
enum class AdaptiveStatus {
    completed,  ///< the solver reached AdaptiveOptions::time_end
    stopped,    ///< the run ended early: cuts exhausted, increment at min_dt, or max_steps reached
    invalid     ///< the options failed their check; nothing was solved
};

/// Label table of AdaptiveStatus, the text that to_string writes for each value.
///
/// The labels are part of the output format of the drivers, so they stay fixed even where they
/// differ from the enumerator names.
[[nodiscard]] constexpr std::array<fall_n::util::Label<AdaptiveStatus>, 3> labels(AdaptiveStatus) noexcept
{
    using enum AdaptiveStatus;
    return {{{completed, "completed"},
             {stopped, "stopped"},
             {invalid, "invalid_configuration"}}};
}
static_assert(fall_n::util::is_complete(labels(AdaptiveStatus{})));

/// Label of an AdaptiveStatus value, taken from labels(AdaptiveStatus).
[[nodiscard]] constexpr std::string_view to_string(AdaptiveStatus status) noexcept
{
    return fall_n::util::to_string(status);
}

/// Values of the three observables q that the sampler of adapt_steps reads after a step.
///
/// Their units are the caller's; MixedControlArcLengthScales gives the scale of each.
struct Observables {
    double control{0.0};   ///< controlled quantity, such as an imposed drift [L]
    double reaction{0.0};  ///< reaction conjugate to the control, such as a base shear [F]
    double internal{0.0};  ///< any internal quantity the caller tracks
};

/// Scales c₀, r₀, i₀ that make the observable increments dimensionless, in the observables' units.
///
/// A scale that is not finite or not positive counts as 1.
struct MixedControlArcLengthScales {
    double control{1.0};   ///< scale c₀ of the control increment
    double reaction{1.0};  ///< scale r₀ of the reaction increment
    double internal{1.0};  ///< scale i₀ of the internal increment
};

/// Weights w_c, w_r, w_i of the three scaled increments in the observable norm [-].
///
/// A weight that is not finite or not positive leaves its observable out of the norm.
struct MixedControlArcLengthWeights {
    double control{1.0};   ///< weight w_c of the control increment [-]
    double reaction{1.0};  ///< weight w_r of the reaction increment [-]
    double internal{0.0};  ///< weight w_i of the internal increment; 0 leaves it out [-]
};

/// Pseudo-time range, increment bounds and acceptance thresholds of adapt_steps.
///
/// Each step measures the observable increment norm
///
///     ‖Δq‖ = √( w_c (Δcontrol / c₀)² + w_r (Δreaction / r₀)² + w_i (Δinternal / i₀)² )
///
/// against target_norm. adapt_steps clamps the values into the ranges stated on the members.
struct AdaptiveOptions {
    double time_end{1.0};       ///< final pseudo-time, positive (checked) [-]
    double dt{0.02};            ///< first pseudo-time step, clamped to [min_dt, max_dt] [-]
    double min_dt{1.0e-5};      ///< smallest pseudo-time step, positive (checked) [-]
    double max_dt{0.02};        ///< largest pseudo-time step, at least min_dt (checked) [-]
    double target_norm{0.10};   ///< target of ‖Δq‖ per step, positive (checked) [-]
    double reject_ratio{1.50};  ///< a step is redone when ‖Δq‖ > target_norm·reject_ratio;
                                ///< at least 1 [-]
    double grow_ratio{0.45};    ///< the next step grows when ‖Δq‖ < target_norm·grow_ratio;
                                ///< clamped to [0, 1] [-]
    double cut_factor{0.50};    ///< step multiplier per cut, clamped to [0.05, 0.95] [-]
    double grow_factor{1.25};   ///< step multiplier on growth, at least 1 [-]
    int max_cuts{10};           ///< cuts allowed within one step, at least 0
    int max_steps{10000};       ///< accepted steps allowed, at least 1
    /// Pseudo-times that steps must land on exactly; adapt_steps sorts them and drops duplicates.
    std::vector<double> breakpoints{};
    MixedControlArcLengthScales scales{};    ///< scales c₀, r₀, i₀ of the observables
    MixedControlArcLengthWeights weights{};  ///< weights w_c, w_r, w_i of the observables
};

/// One attempted step that the solver completed, accepted or redone; drivers write it as a row.
///
/// The normalized increments are signed: √w Δq / q₀ for each observable.
struct AdaptiveRecord {
    int step{0};                                 ///< one-based index of the step being attempted
    double time_start{0.0};                      ///< pseudo-time at the start of the step [-]
    double time_target{0.0};                     ///< pseudo-time requested from the solver [-]
    double time_reached{0.0};                    ///< pseudo-time the solver reached [-]
    double dt{0.0};                              ///< time_target − time_start [-]
    double norm{0.0};                            ///< observable increment norm ‖Δq‖ [-]
    double normalized_control_increment{0.0};    ///< √w_c Δcontrol / c₀ [-]
    double normalized_reaction_increment{0.0};   ///< √w_r Δreaction / r₀ [-]
    double normalized_internal_increment{0.0};   ///< √w_i Δinternal / i₀ [-]
    int num_cuts{0};                             ///< cuts within this step before this attempt
    bool accepted{false};                        ///< true when the step was kept
    /// True when ‖Δq‖ exceeded target_norm·reject_ratio and the step was redone shorter.
    bool rejected_by_arc_length{false};
};

/// Result of adapt_steps: status, counters, pseudo-time reached and the attempt records.
struct AdaptiveResult {
    AdaptiveStatus status{
        AdaptiveStatus::invalid};  ///< outcome of the run
    int num_accepted{0};           ///< accepted steps
    int num_failed{0};             ///< solver attempts that did not reach their target
    int num_rejected{0};           ///< completed attempts redone because ‖Δq‖ was too large
    int num_cuts{0};               ///< cuts of the step, num_failed + num_rejected
    double time{0.0};              ///< pseudo-time of the solver at the end [-]
    double max_norm{0.0};          ///< largest ‖Δq‖ of an accepted step [-]
    double mean_norm{0.0};         ///< mean ‖Δq‖ over the accepted steps [-]
    /// One record per completed attempt, accepted or redone; failed solver attempts leave none.
    std::vector<AdaptiveRecord> records{};

    /// True when status is AdaptiveStatus::completed.
    [[nodiscard]] bool is_complete() const noexcept
    {
        return status == AdaptiveStatus::completed;
    }
};

namespace detail {

/// value when it is finite and positive, 1 otherwise.
[[nodiscard]] inline double positive_or_one(double value) noexcept
{
    return std::isfinite(value) && value > 0.0 ? value : 1.0;
}

/// Scale and weight of one observable in the norm ‖Δq‖ of adapt_steps.
///
/// The fields follow the order of use, for example {.scale = 0.01, .weight = 1.0}.
struct Normalization {
    /// Scale q₀ of the observable, in its units; 1 by default. A scale that is not finite or not
    /// positive counts as 1.
    double scale{1.0};
    /// Weight w of the observable [-]; 1 by default. A weight that is not finite or not positive
    /// leaves the observable out of the norm.
    double weight{1.0};
};

/// Weighted, scaled increment √w · delta / q₀ of one observable; 0 when the weight is not finite
/// or not positive, and a scale that is not finite or not positive counts as 1.
///
/// \param delta          increment of the observable, in its units
/// \param normalization  scale q₀ and weight w of the observable
/// \return √w · delta / q₀ [-]
[[nodiscard]] inline double scaled_delta(
    double delta,
    Normalization normalization) noexcept
{
    if (!(std::isfinite(normalization.weight) && normalization.weight > 0.0)) {
        return 0.0;
    }
    return std::sqrt(normalization.weight) * delta / positive_or_one(normalization.scale);
}

/// Record with the normalized increments and ‖Δq‖ between two samples; the other fields are 0.
[[nodiscard]] inline AdaptiveRecord
make_record(
    const Observables& before,
    const Observables& after,
    const AdaptiveOptions& settings)
{
    AdaptiveRecord record{};
    record.normalized_control_increment =
        scaled_delta(
            after.control - before.control,
            {.scale = settings.scales.control, .weight = settings.weights.control});
    record.normalized_reaction_increment =
        scaled_delta(
            after.reaction - before.reaction,
            {.scale = settings.scales.reaction, .weight = settings.weights.reaction});
    record.normalized_internal_increment =
        scaled_delta(
            after.internal - before.internal,
            {.scale = settings.scales.internal, .weight = settings.weights.internal});

    record.norm = std::sqrt(
        record.normalized_control_increment *
            record.normalized_control_increment +
        record.normalized_reaction_increment *
            record.normalized_reaction_increment +
        record.normalized_internal_increment *
            record.normalized_internal_increment);
    return record;
}

/// Sets the solver's own pseudo-time step to increment when it is StepSizeSettable, so that
/// step_to covers the attempt in one increment; does nothing otherwise.
template <typename SolverT>
void try_set_step(SolverT& solver, double increment)
{
    if constexpr (StepSizeSettable<SolverT>) {
        solver.set_time_step(increment);
    }
}

} // namespace detail

/// Advances a checkpointable solver to time_end, sizing each pseudo-time step by the observable
/// increment norm ‖Δq‖ of AdaptiveOptions.
///
/// The control path stays the one the solver prescribes; only the step length adapts. Each step
/// starts from a checkpoint, aims at p_target = min(p + dt, time_end), shortened to the first
/// breakpoint inside the step, sets the solver's own step to max(p_target − p, min_dt) when it
/// can, and calls step_to(p_target).
///
/// - A completed attempt (verdict proceed and p_target reached within 1e-14) is sampled and
///   ‖Δq‖ measured from the last accepted sample. If ‖Δq‖ > target_norm·reject_ratio and the
///   step is longer than min_dt, the checkpoint is restored and the step redone with
///   dt = max(step·cut_factor, min_dt). Otherwise the step is accepted, on_accepted_step is
///   called, and the next dt is the step times grow_factor when ‖Δq‖ < target_norm·grow_ratio,
///   or the step itself, both taken at least min_dt and at most max_dt.
/// - A failed attempt (any other verdict, pause included, or p_target not reached) restores the
///   checkpoint and cuts dt by cut_factor, down to min_dt.
/// - The run stops when a step has used more than max_cuts cuts, when a failed attempt was
///   already at min_dt, or after max_steps accepted steps.
///
/// Known limitations. A step at min_dt is accepted whatever its ‖Δq‖. A step shortened by a
/// breakpoint makes the next step start from that shorter length. The solver keeps the last step
/// set by try_set_step after the run.
///
/// \tparam SolverT models solve::Checkpointable (checked); a set_time_step(double) member is
///                 used when present
/// \tparam SamplerT callable with no arguments that returns Observables for the current state
/// \tparam AcceptedStepCallbackT callable with a const AdaptiveRecord&
/// \param solver            solver to advance; restored to the step checkpoint after a failed
///                          or redone attempt
/// \param sampler           reads the observables; called once at the start and after every
///                          completed attempt
/// \param settings          pseudo-time range, increment bounds and thresholds, clamped as
///                          stated on their members
/// \param on_accepted_step  called with the record of every accepted step, before the next step
/// \return the result; status invalid, with the solver untouched, when the options fail their
///         check
/// \pre time_end, target_norm and min_dt are finite and positive, and max_dt ≥ min_dt (checked)
template <typename SolverT, typename SamplerT, typename AcceptedStepCallbackT>
requires Checkpointable<SolverT>
[[nodiscard]] AdaptiveResult
adapt_steps(
    SolverT& solver,
    SamplerT&& sampler,
    AdaptiveOptions settings,
    AcceptedStepCallbackT&& on_accepted_step)
{
    AdaptiveResult result{};

    const auto invalid = [&]() {
        result.status = AdaptiveStatus::invalid;
        result.time = solver.time();
        return result;
    };

    if (!(std::isfinite(settings.time_end) && settings.time_end > 0.0) ||
        !(std::isfinite(settings.target_norm) &&
          settings.target_norm > 0.0) ||
        !(std::isfinite(settings.min_dt) &&
          settings.min_dt > 0.0) ||
        !(std::isfinite(settings.max_dt) &&
          settings.max_dt >= settings.min_dt))
    {
        return invalid();
    }

    settings.dt = std::clamp(
        settings.dt,
        settings.min_dt,
        settings.max_dt);
    settings.cut_factor = std::clamp(settings.cut_factor, 0.05, 0.95);
    settings.grow_factor = std::max(settings.grow_factor, 1.0);
    settings.reject_ratio =
        std::max(settings.reject_ratio, 1.0);
    settings.grow_ratio =
        std::clamp(settings.grow_ratio, 0.0, 1.0);
    settings.max_cuts =
        std::max(settings.max_cuts, 0);
    settings.max_steps = std::max(settings.max_steps, 1);
    // Absolute tolerance on pseudo-time comparisons, near the round-off of values of order 1.
    constexpr double p_tol = 1.0e-14;
    std::ranges::sort(settings.breakpoints);
    settings.breakpoints.erase(
        std::ranges::unique(settings.breakpoints).begin(),
        settings.breakpoints.end());

    // First breakpoint strictly after p_start and before p_trial, or p_trial itself.
    auto clamp_to_next_guard_point = [&](double p_start, double p_trial) {
        const auto next_guard = std::ranges::upper_bound(
            settings.breakpoints,
            p_start + p_tol);
        if (next_guard != settings.breakpoints.end() &&
            *next_guard < p_trial - p_tol)
        {
            return *next_guard;
        }
        if (next_guard != settings.breakpoints.end() &&
            std::abs(*next_guard - p_trial) <= p_tol)
        {
            return *next_guard;
        }
        return p_trial;
    };

    auto&& sample_observation = sampler;
    auto previous = sample_observation();
    double increment = settings.dt;
    int step = 0;
    double arc_sum = 0.0;

    while (solver.time() < settings.time_end - p_tol &&
           step < settings.max_steps)
    {
        const double p_start = solver.time();
        const auto checkpoint = solver.checkpoint();
        int cutbacks = 0;
        bool accepted = false;

        while (!accepted) {
            const double trial_increment = std::min(
                increment,
                settings.time_end - p_start);
            const double p_target = clamp_to_next_guard_point(
                p_start,
                std::min(
                    p_start + trial_increment,
                    settings.time_end));
            const double actual_increment = p_target - p_start;

            detail::try_set_step(
                solver,
                std::max(actual_increment, settings.min_dt));

            const auto verdict = solver.step_to(p_target);
            if (verdict == StepVerdict::proceed &&
                solver.time() >= p_target - p_tol)
            {
                auto current = sample_observation();
                auto record = detail::make_record(
                    previous,
                    current,
                    settings);
                record.step = step + 1;
                record.time_start = p_start;
                record.time_target = p_target;
                record.time_reached = solver.time();
                record.dt = actual_increment;
                record.num_cuts = cutbacks;

                // Redo a step whose observables moved too far, unless it is already at min_dt.
                const bool arc_too_large =
                    record.norm >
                        settings.target_norm *
                            settings.reject_ratio &&
                    actual_increment > settings.min_dt * (1.0 + p_tol);

                if (arc_too_large) {
                    solver.restore(checkpoint);
                    ++result.num_rejected;
                    ++result.num_cuts;
                    ++cutbacks;
                    record.rejected_by_arc_length = true;
                    result.records.push_back(record);
                    if (cutbacks > settings.max_cuts) {
                        result.status = AdaptiveStatus::stopped;
                        result.time = solver.time();
                        result.mean_norm =
                            result.num_accepted > 0
                                ? arc_sum /
                                      static_cast<double>(result.num_accepted)
                                : 0.0;
                        return result;
                    }
                    increment = std::max(
                        actual_increment * settings.cut_factor,
                        settings.min_dt);
                    continue;
                }

                record.accepted = true;
                result.records.push_back(record);
                on_accepted_step(record);
                ++result.num_accepted;
                ++step;
                result.max_norm =
                    std::max(result.max_norm, record.norm);
                arc_sum += record.norm;
                previous = current;

                if (record.norm <
                    settings.target_norm *
                        settings.grow_ratio)
                {
                    increment = std::min(
                        std::max(actual_increment, settings.min_dt) *
                            settings.grow_factor,
                        settings.max_dt);
                } else {
                    increment = std::min(
                        std::max(actual_increment, settings.min_dt),
                        settings.max_dt);
                }
                accepted = true;
                continue;
            }

            // The solver did not reach p_target: roll back and cut the step.
            solver.restore(checkpoint);
            ++result.num_failed;
            ++result.num_cuts;
            ++cutbacks;
            if (cutbacks > settings.max_cuts ||
                increment <= settings.min_dt * (1.0 + p_tol))
            {
                result.status = AdaptiveStatus::stopped;
                result.time = solver.time();
                result.mean_norm =
                    result.num_accepted > 0
                        ? arc_sum / static_cast<double>(result.num_accepted)
                        : 0.0;
                return result;
            }

            increment = std::max(
                increment * settings.cut_factor,
                settings.min_dt);
        }
    }

    result.time = solver.time();
    result.mean_norm =
        result.num_accepted > 0
            ? arc_sum / static_cast<double>(result.num_accepted)
            : 0.0;
    result.status =
        result.time >= settings.time_end - p_tol
            ? AdaptiveStatus::completed
            : AdaptiveStatus::stopped;
    return result;
}

/// adapt_steps without a callback for accepted steps.
///
/// \tparam SolverT  models solve::Checkpointable (checked)
/// \tparam SamplerT callable with no arguments that returns Observables
/// \param solver    solver to advance
/// \param sampler   reads the observables
/// \param settings  pseudo-time range, increment bounds and thresholds
/// \return the result of the four-argument overload
template <typename SolverT, typename SamplerT>
requires Checkpointable<SolverT>
[[nodiscard]] AdaptiveResult
adapt_steps(
    SolverT& solver,
    SamplerT&& sampler,
    AdaptiveOptions settings)
{
    auto noop = [](const AdaptiveRecord&) {};
    return adapt_steps(
        solver,
        std::forward<SamplerT>(sampler),
        settings,
        noop);
}

}  // namespace fall_n::solve
