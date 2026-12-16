#ifndef FALL_N_SRC_ANALYSIS_MIXED_CONTROL_ARC_LENGTH_CONTINUATION_HH
#define FALL_N_SRC_ANALYSIS_MIXED_CONTROL_ARC_LENGTH_CONTINUATION_HH

// =============================================================================
//  MixedControlArcLengthContinuation
// =============================================================================
//
//  This header implements a lightweight continuation layer for displacement-
//  driven nonlinear analyses.  It is intentionally different from
//  ArcLengthSolver.hh:
//
//    * ArcLengthSolver traces a load-proportional equilibrium path in
//      (u, lambda) by solving an augmented Riks/Crisfield system.
//    * MixedControlArcLengthContinuation keeps an imposed-control protocol
//      (for example a cyclic Dirichlet drift) but adapts and, if necessary,
//      rejects converged steps using a scaled observable arc length.
//
//  The second route is the correct first closure for the XFEM reduced-column
//  benchmark because the experiment is driven by prescribed top-face motion
//  plus axial load.  It does not pretend that a Dirichlet path is a
//  load-proportional arc-length problem.  Instead, it introduces a scaled
//  observable arc-length norm (the bordered mixed-control Newton kernels in
//  BorderedMixedControlNewton.hh and PetscBorderedMixedControlNewton.hh carry
//  their own constraint row and do not use it):
//
//      ||Delta q||_mix^2 =
//          wc (Delta control / c0)^2
//        + wr (Delta reaction / r0)^2
//        + wi (Delta internal / i0)^2
//
//  where q is supplied by the caller.  The driver only needs a checkpointable
//  steppable solver, so it can wrap static, dynamic, local, or multiscale
//  engines without touching PETSc assembly kernels.
//
// =============================================================================

#include <array>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

#include "SteppableSolver.hh"
#include <fall_n/util/Label.hh>

namespace fall_n::solve {

enum class AdaptiveStatus {
    completed,
    stopped,
    invalid
};

[[nodiscard]] constexpr std::array<fall_n::util::Label<AdaptiveStatus>, 3> labels(AdaptiveStatus) noexcept
{
    using enum AdaptiveStatus;
    return {{{completed, "completed"},
             {stopped, "stopped"},
             {invalid, "invalid_configuration"}}};
}
static_assert(fall_n::util::is_complete(labels(AdaptiveStatus{})));

[[nodiscard]] constexpr std::string_view to_string(AdaptiveStatus status) noexcept
{
    return fall_n::util::to_string(status);
}

struct Observables {
    // Raw observable values.  Settings provide the physical scales.
    double control{0.0};
    double reaction{0.0};
    double internal{0.0};
};

struct MixedControlArcLengthScales {
    double control{1.0};
    double reaction{1.0};
    double internal{1.0};
};

struct MixedControlArcLengthWeights {
    double control{1.0};
    double reaction{1.0};
    double internal{0.0};
};

struct AdaptiveOptions {
    double time_end{1.0};
    double dt{0.02};
    double min_dt{1.0e-5};
    double max_dt{0.02};
    double target_norm{0.10};
    double reject_ratio{1.50};
    double grow_ratio{0.45};
    double cut_factor{0.50};
    double grow_factor{1.25};
    int max_cuts{10};
    int max_steps{10000};
    std::vector<double> breakpoints{};
    MixedControlArcLengthScales scales{};
    MixedControlArcLengthWeights weights{};
};

struct AdaptiveRecord {
    int step{0};
    double time_start{0.0};
    double time_target{0.0};
    double time_reached{0.0};
    double dt{0.0};
    double norm{0.0};
    double normalized_control_increment{0.0};
    double normalized_reaction_increment{0.0};
    double normalized_internal_increment{0.0};
    int num_cuts{0};
    bool accepted{false};
    bool rejected_by_arc_length{false};
};

struct AdaptiveResult {
    AdaptiveStatus status{
        AdaptiveStatus::invalid};
    int num_accepted{0};
    int num_failed{0};
    int num_rejected{0};
    int num_cuts{0};
    double time{0.0};
    double max_norm{0.0};
    double mean_norm{0.0};
    std::vector<AdaptiveRecord> records{};

    [[nodiscard]] bool is_complete() const noexcept
    {
        return status == AdaptiveStatus::completed;
    }
};

namespace detail {

[[nodiscard]] inline double positive_or_one(double value) noexcept
{
    return std::isfinite(value) && value > 0.0 ? value : 1.0;
}

[[nodiscard]] inline double scaled_delta(
    double delta,
    double scale,
    double weight) noexcept
{
    if (!(std::isfinite(weight) && weight > 0.0)) {
        return 0.0;
    }
    return std::sqrt(weight) * delta / positive_or_one(scale);
}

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
            settings.scales.control,
            settings.weights.control);
    record.normalized_reaction_increment =
        scaled_delta(
            after.reaction - before.reaction,
            settings.scales.reaction,
            settings.weights.reaction);
    record.normalized_internal_increment =
        scaled_delta(
            after.internal - before.internal,
            settings.scales.internal,
            settings.weights.internal);

    record.norm = std::sqrt(
        record.normalized_control_increment *
            record.normalized_control_increment +
        record.normalized_reaction_increment *
            record.normalized_reaction_increment +
        record.normalized_internal_increment *
            record.normalized_internal_increment);
    return record;
}

template <typename SolverT>
void try_set_step(SolverT& solver, double increment)
{
    if constexpr (requires { solver.set_time_step(increment); }) {
        solver.set_time_step(increment);
    }
}

} // namespace detail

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
    constexpr double p_tol = 1.0e-14;
    std::ranges::sort(settings.breakpoints);
    settings.breakpoints.erase(
        std::ranges::unique(settings.breakpoints).begin(),
        settings.breakpoints.end());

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

#endif // FALL_N_SRC_ANALYSIS_MIXED_CONTROL_ARC_LENGTH_CONTINUATION_HH
