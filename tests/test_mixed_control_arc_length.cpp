// Tests that the mixed-control arc-length continuation rejects steps whose observable jump is too large.

#include "src/analysis/MixedControlArcLengthContinuation.hh"

#include <petsc.h>

#include "doctest.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

struct FakeCheckpoint {
    double p{0.0};
    int step{0};
    double increment{0.0};
};

// A solver that converges for any increment up to 0.20 and stops above it.
class FakeMixedControlSolver {
public:
    using checkpoint_type = FakeCheckpoint;

    bool step()
    {
        return step_to(std::min(p_ + increment_, 1.0)) ==
               fall_n::solve::StepVerdict::proceed;
    }

    fall_n::solve::StepVerdict step_to(double target)
    {
        const double dp = target - p_;
        if (dp <= 0.0) {
            return fall_n::solve::StepVerdict::proceed;
        }
        if (dp > fail_above_increment_) {
            return fall_n::solve::StepVerdict::stop;
        }
        p_ = target;
        ++step_;
        return fall_n::solve::StepVerdict::proceed;
    }

    fall_n::solve::StepVerdict step_n(int n)
    {
        for (int i = 0; i < n; ++i) {
            if (!step()) {
                return fall_n::solve::StepVerdict::stop;
            }
        }
        return fall_n::solve::StepVerdict::proceed;
    }

    [[nodiscard]] double time() const noexcept { return p_; }
    [[nodiscard]] PetscInt num_steps() const noexcept
    {
        return static_cast<PetscInt>(step_);
    }

    [[nodiscard]] checkpoint_type checkpoint() const noexcept
    {
        return checkpoint_type{p_, step_, increment_};
    }

    void restore(const checkpoint_type& checkpoint) noexcept
    {
        p_ = checkpoint.p;
        step_ = checkpoint.step;
        increment_ = checkpoint.increment;
    }

    void set_time_step(double increment) noexcept
    {
        increment_ = increment;
    }

private:
    double p_{0.0};
    int step_{0};
    double increment_{0.10};
    double fail_above_increment_{0.20};
};

static_assert(fall_n::solve::Checkpointable<FakeMixedControlSolver>);

} // namespace

TEST_CASE("mixed arc length rejects large observable jumps") {
    FakeMixedControlSolver solver;
    int accepted_callback_count = 0;
    std::vector<double> accepted_targets;

    // The reaction slope grows fourfold past p = 0.48.
    auto sampler = [&]() {
        const double p = solver.time();
        const double snap_like_reaction =
            p < 0.48 ? p : p + 3.0 * (p - 0.48);
        return fall_n::solve::Observables{
            .control = 200.0 * p,
            .reaction = snap_like_reaction,
            .internal = std::max(0.0, p - 0.48)};
    };

    const auto result =
        fall_n::solve::adapt_steps(
            solver,
            sampler,
            fall_n::solve::AdaptiveOptions{
                .time_end = 1.0,
                .dt = 0.20,
                .min_dt = 1.0e-4,
                .max_dt = 0.20,
                .target_norm = 0.12,
                .reject_ratio = 1.20,
                .max_cuts = 16,
                .scales = {
                    .control = 200.0,
                    .reaction = 1.0,
                    .internal = 1.0},
                .weights = {
                    .control = 1.0,
                    .reaction = 1.0,
                    .internal = 0.0}},
            [&](const fall_n::solve::AdaptiveRecord& record) {
                ++accepted_callback_count;
                accepted_targets.push_back(record.time_reached);
            });

    // The continuation reaches the target.
    CHECK(result.is_complete());
    // The accepted-step callback runs only for accepted steps.
    CHECK(result.num_accepted == accepted_callback_count);
    // Large observable jumps are rejected even though the solver converged.
    CHECK(result.num_rejected > 0);
    // Accepted records respect the declared mixed arc bound.
    CHECK(result.max_norm <= 0.12 * 1.20 + 1.0e-12);
    // The last accepted target is the requested final control point.
    CHECK((!accepted_targets.empty() &&
           std::abs(accepted_targets.back() - 1.0) < 1.0e-12));
}
