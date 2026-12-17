// Tests the local subproblem runtime of the multiscale analysis: adaptive activation,
// seed-state reuse, the seed-cache budget, hysteresis and cost accounting.

#include <array>
#include <cmath>
#include <optional>
#include <vector>

#include <Eigen/Dense>

#include "doctest.h"

#include "src/analysis/MultiscaleAnalysis.hh"
#include "src/analysis/MultiscaleCoordinator.hh"

namespace {

using namespace fall_n;

struct RuntimeSolverCheckpoint {
    int committed_step{0};
    int trial_step{0};
    double committed_time{0.0};
    double trial_time{0.0};
    bool auto_commit{true};
};

struct RuntimeSolver {
    using checkpoint_type = RuntimeSolverCheckpoint;

    int committed_step{0};
    int trial_step{0};
    double committed_time{0.0};
    double trial_time{0.0};
    bool auto_commit{true};

    bool step()
    {
        if (auto_commit) {
            ++committed_step;
            committed_time += 1.0;
            trial_step = committed_step;
            trial_time = committed_time;
        } else {
            trial_step = committed_step + 1;
            trial_time = committed_time + 1.0;
        }
        return true;
    }

    [[nodiscard]] solve::StepVerdict step_n(int n)
    {
        for (int i = 0; i < n; ++i) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }
        }
        return solve::StepVerdict::proceed;
    }

    [[nodiscard]] solve::StepVerdict step_to(double target)
    {
        while (time() + 1.0e-12 < target) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }
        }
        return solve::StepVerdict::proceed;
    }

    void set_commit_rule(bool enabled)
    {
        auto_commit = enabled;
        if (enabled) {
            trial_step = committed_step;
            trial_time = committed_time;
        }
    }

    void commit()
    {
        committed_step = trial_step;
        committed_time = trial_time;
    }

    [[nodiscard]] checkpoint_type checkpoint() const
    {
        return {
            committed_step,
            trial_step,
            committed_time,
            trial_time,
            auto_commit
        };
    }

    void restore(const checkpoint_type& checkpoint)
    {
        committed_step = checkpoint.committed_step;
        trial_step = checkpoint.trial_step;
        committed_time = checkpoint.committed_time;
        trial_time = checkpoint.trial_time;
        auto_commit = checkpoint.auto_commit;
    }

    [[nodiscard]] double time() const noexcept
    {
        return auto_commit ? committed_time : trial_time;
    }

    [[nodiscard]] int num_steps() const noexcept
    {
        return auto_commit ? committed_step : trial_step;
    }

    [[nodiscard]] int converged_reason() const noexcept { return 4; }
    [[nodiscard]] int num_iter() const noexcept { return 1; }
    [[nodiscard]] double residual_norm() const noexcept { return 0.0; }
};

struct RuntimeBridge {
    RuntimeSolver* solver{nullptr};
    std::vector<Eigen::Vector<double, 6>> strains{};
    std::vector<std::optional<fe2::SectionHomogenizedResponse>> injected{};

    explicit RuntimeBridge(RuntimeSolver* solver_in, std::size_t sites)
        : solver{solver_in}
        , strains(sites, Eigen::Vector<double, 6>::Zero())
        , injected(sites)
    {}

    [[nodiscard]] fe2::ElementKinematics
    extract_element_kinematics(std::size_t element_id) const
    {
        fe2::ElementKinematics ek;
        ek.element_id = element_id;
        ek.kin_A.eps_0 = 0.25 * solver->time();
        ek.kin_B.eps_0 = 0.75 * solver->time();
        return ek;
    }

    [[nodiscard]] fe2::MacroSectionState
    extract_section_state(const fe2::CouplingSite& site) const
    {
        fe2::MacroSectionState state;
        state.site = site;
        state.strain = strains.at(site.section_gp);
        state.forces = 10.0 * state.strain;
        return state;
    }

    void inject_response(const fe2::SectionHomogenizedResponse& response)
    {
        injected.at(response.site.section_gp) = response;
    }

    void clear_response(const fe2::CouplingSite& site)
    {
        injected.at(site.section_gp).reset();
    }
};

struct RuntimeLocalResult {
    bool converged{true};
};

struct RuntimeLocalCheckpoint {
    int solve_calls{0};
    int commit_trial_calls{0};
    int end_calls{0};
    bool auto_commit{true};
};

struct RuntimeLocalModel {
    using checkpoint_type = RuntimeLocalCheckpoint;

    std::size_t parent_id{0};
    int solve_calls{0};
    int commit_trial_calls{0};
    int end_calls{0};
    bool auto_commit{true};
    bool solve_converged{true};
    fe2::SectionKinematics kin_a{};
    fe2::SectionKinematics kin_b{};

    void update_kinematics(
        const fe2::SectionKinematics& a,
        const fe2::SectionKinematics& b)
    {
        kin_a = a;
        kin_b = b;
    }

    [[nodiscard]] RuntimeLocalResult solve_step(double)
    {
        ++solve_calls;
        return {.converged = solve_converged};
    }

    [[nodiscard]] fe2::SectionHomogenizedResponse
    section_response(double, double, double) const
    {
        fe2::SectionHomogenizedResponse response;
        response.status =
            solve_converged ? fe2::ResponseStatus::Ok : fe2::ResponseStatus::SolveFailed;
        response.forces =
            Eigen::Vector<double, 6>::Constant(static_cast<double>(solve_calls));
        response.tangent =
            (1.0 + static_cast<double>(parent_id)) *
            Eigen::Matrix<double, 6, 6>::Identity();
        fe2::refresh_section_operator_diagnostics(response);
        return response;
    }

    [[nodiscard]] Eigen::Matrix<double, 6, 6>
    section_tangent(double w, double h, double p) const
    {
        return section_response(w, h, p).tangent;
    }

    [[nodiscard]] Eigen::Vector<double, 6>
    section_forces(double w, double h) const
    {
        return section_response(w, h, 0.0).forces;
    }

    void commit_state() {}
    void revert_state() {}
    void commit_trial_state() { ++commit_trial_calls; }
    void end_of_step(double) { ++end_calls; }
    void set_auto_commit(bool enabled) { auto_commit = enabled; }

    [[nodiscard]] checkpoint_type capture_checkpoint() const
    {
        return {solve_calls, commit_trial_calls, end_calls, auto_commit};
    }

    void restore_checkpoint(const checkpoint_type& checkpoint)
    {
        solve_calls = checkpoint.solve_calls;
        commit_trial_calls = checkpoint.commit_trial_calls;
        end_calls = checkpoint.end_calls;
        auto_commit = checkpoint.auto_commit;
    }

    [[nodiscard]] std::size_t parent_element_id() const
    {
        return parent_id;
    }
};

using RuntimeModel = fe2::MultiscaleModel<RuntimeBridge, RuntimeLocalModel>;
using RuntimeAnalysis =
    fe2::MultiscaleAnalysis<RuntimeSolver, RuntimeBridge, RuntimeLocalModel>;

[[nodiscard]] RuntimeModel make_runtime_model(
    RuntimeSolver& solver,
    std::size_t site_count)
{
    RuntimeModel model{RuntimeBridge{&solver, site_count}};
    for (std::size_t i = 0; i < site_count; ++i) {
        model.register_local_model(
            fe2::CouplingSite{
                .macro_element_id = i,
                .section_gp = i,
                .xi = 0.0},
            RuntimeLocalModel{.parent_id = i});
    }
    return model;
}

} // namespace

TEST_CASE("adaptive activation skips low-demand sites")
{
    RuntimeSolver solver;
    auto model = make_runtime_model(solver, 2);
    model.macro_bridge().strains[0] =
        Eigen::Vector<double, 6>::Constant(0.01);
    model.macro_bridge().strains[1] =
        Eigen::Vector<double, 6>::Constant(0.50);

    RuntimeAnalysis analysis(
        solver,
        std::move(model),
        std::make_unique<fe2::LaggedFeedbackCoupling>(),
        std::make_unique<fe2::ForceAndTangentConvergence>(),
        std::make_unique<fe2::NoRelaxation>());
    analysis.set_coupling_start_step(1);
    analysis.set_local_subproblem_runtime_settings(
        fe2::LocalSubproblemRuntimeSettings{
            .adaptive_activation_enabled = true,
            .activation_generalized_strain_norm = 0.50});

    const bool ok = analysis.step();

    // The lagged FE2 step tolerates adaptive local activation.
    CHECK(ok);
    // Only the high-demand site runs the local solve; the other is counted as skipped.
    CHECK(analysis.last_report().local_runtime_solve_attempts == 1);
    CHECK(analysis.last_report().local_runtime_skipped_by_activation == 1);
    CHECK(analysis.last_report().local_runtime_active_sites == 1);
    CHECK(analysis.last_report().local_runtime_inactive_sites == 1);
    // The inactive site still receives a fallback operator, marked degraded
    // rather than exact.
    REQUIRE(analysis.model().macro_bridge().injected[0].has_value());
    CHECK(
        analysis.model().macro_bridge().injected[0]->status ==
            fe2::ResponseStatus::Degraded);
}

TEST_CASE("seed reuse restores the last accepted local checkpoint")
{
    RuntimeSolver solver;
    auto model = make_runtime_model(solver, 1);
    model.macro_bridge().strains[0] =
        Eigen::Vector<double, 6>::Constant(1.0);

    RuntimeAnalysis analysis(
        solver,
        std::move(model),
        std::make_unique<fe2::LaggedFeedbackCoupling>(),
        std::make_unique<fe2::ForceAndTangentConvergence>(),
        std::make_unique<fe2::NoRelaxation>());
    analysis.set_coupling_start_step(1);
    analysis.set_local_subproblem_runtime_settings(
        fe2::LocalSubproblemRuntimeSettings{
            .seed_state_reuse_enabled = true,
            .restore_seed_before_solve = true});

    // The first step saves one accepted local checkpoint.
    CHECK(analysis.step());
    CHECK(analysis.last_report().local_runtime_checkpoint_saves == 1);

    // Pollute the trial state; restoring the seed must keep it out of the next solve.
    analysis.model().local_models()[0].solve_calls = 123;
    CHECK(analysis.step());

    CHECK(analysis.last_report().local_runtime_seed_restores == 1);
    CHECK(analysis.model().local_models()[0].solve_calls == 2);
}

TEST_CASE("seed cache budget evicts the oldest inactive seed")
{
    fe2::detail::LocalSubproblemRuntimeManager<RuntimeLocalModel> runtime;
    runtime.resize(3);
    runtime.set_settings(
        fe2::LocalSubproblemRuntimeSettings{
            .seed_state_reuse_enabled = true,
            .restore_seed_before_solve = true,
            .max_cached_seed_states = 2});

    std::array<RuntimeLocalModel, 3> locals{};
    for (std::size_t i = 0; i < locals.size(); ++i) {
        locals[i].solve_calls = static_cast<int>(10 + i);

        fe2::MacroSectionState macro_state;
        macro_state.site.section_gp = i;
        macro_state.strain =
            Eigen::Vector<double, 6>::Constant(static_cast<double>(i + 1));

        fe2::SectionHomogenizedResponse response;
        response.site = macro_state.site;
        response.status = fe2::ResponseStatus::Ok;
        response.forces =
            Eigen::Vector<double, 6>::Constant(static_cast<double>(i + 1));
        response.tangent =
            Eigen::Matrix<double, 6, 6>::Identity();
        fall_n::fe2::refresh_section_operator_diagnostics(response);

        runtime.save_accepted_state(i, locals[i], response, macro_state);
    }

    // The summary reports the budget, one deterministic eviction and the limit.
    const auto summary = runtime.summary();
    CHECK(summary.cached_seed_states == 2);
    CHECK(summary.seed_evictions == 1);
    CHECK(summary.seed_cache_capacity_limited);

    // The oldest seed is gone; the two newer seeds can warm-start their sites.
    RuntimeLocalModel restored0;
    RuntimeLocalModel restored1;
    RuntimeLocalModel restored2;
    CHECK(!runtime.restore_seed_before_solve(0, restored0));
    CHECK(runtime.restore_seed_before_solve(1, restored1));
    CHECK(runtime.restore_seed_before_solve(2, restored2));
}

TEST_CASE("adaptive activation uses deactivation hysteresis")
{
    fe2::detail::LocalSubproblemRuntimeManager<RuntimeLocalModel> runtime;
    runtime.resize(1);
    runtime.set_settings(
        fe2::LocalSubproblemRuntimeSettings{
            .adaptive_activation_enabled = true,
            .keep_active_once_triggered = false,
            .deactivation_metric_threshold = 0.40,
            .activation_generalized_strain_norm = 1.0});

    // Activates above the upper gate.
    fe2::MacroSectionState macro_state;
    macro_state.strain.setZero();
    macro_state.strain[0] = 1.20;
    CHECK(runtime.should_solve(0, macro_state));

    // Stays active inside the hysteresis band.
    macro_state.strain[0] = 0.60;
    CHECK(runtime.should_solve(0, macro_state));

    // Deactivates only below the lower gate.
    macro_state.strain[0] = 0.20;
    CHECK(!runtime.should_solve(0, macro_state));
}

TEST_CASE("runtime summary reports accumulated site costs")
{
    fe2::detail::LocalSubproblemRuntimeManager<RuntimeLocalModel> runtime;
    runtime.resize(3);
    runtime.set_settings(fe2::LocalSubproblemRuntimeSettings{
        .profiling_enabled = true});

    runtime.record_solve_attempt(0, 1.0, true);
    runtime.record_solve_attempt(0, 2.0, true);
    runtime.record_solve_attempt(1, 4.0, true);

    // Totals over all attempts; the mean and maximum are per solved site.
    const auto summary = runtime.summary();
    CHECK(summary.solve_attempts == 3);
    CHECK(std::abs(summary.total_solve_seconds - 7.0) < 1.0e-12);
    CHECK(std::abs(summary.mean_site_solve_seconds - 3.5) < 1.0e-12);
    CHECK(std::abs(summary.max_site_solve_seconds - 4.0) < 1.0e-12);
}
