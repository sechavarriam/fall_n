// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the local subproblem runtime of the multiscale analysis: adaptive activation,
// seed-state reuse, the seed-cache budget, hysteresis, cost accounting and the local passes
// under a concurrent executor.

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/fe2/Analysis.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/Executor.hh>

namespace {

using namespace fall_n;

struct SolverCheckpoint {
    int committed_step{0};
    int trial_step{0};
    double committed_time{0.0};
    double trial_time{0.0};
    bool auto_commit{true};
};

struct RuntimeSolver {
    using checkpoint_type = SolverCheckpoint;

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

    [[nodiscard]] solve::StepVerdict step_until(double target)
    {
        while (time() + 1.0e-12 < target) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }
        }
        return solve::StepVerdict::proceed;
    }

    void set_commit_rule(fall_n::solve::CommitRule rule)
    {
        const bool enabled = rule == fall_n::solve::CommitRule::automatic;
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
        return {committed_step, trial_step, committed_time, trial_time, auto_commit};
    }

    void restore(const checkpoint_type& checkpoint)
    {
        committed_step = checkpoint.committed_step;
        trial_step = checkpoint.trial_step;
        committed_time = checkpoint.committed_time;
        trial_time = checkpoint.trial_time;
        auto_commit = checkpoint.auto_commit;
    }

    [[nodiscard]] double time() const noexcept { return auto_commit ? committed_time : trial_time; }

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
    std::vector<std::optional<fe2::SectionResponse>> injected{};

    explicit RuntimeBridge(RuntimeSolver* solver_in, std::size_t sites)
        : solver{solver_in}, strains(sites, Eigen::Vector<double, 6>::Zero()), injected(sites)
    {
    }

    [[nodiscard]] fe2::BeamEnds extract_ends(std::size_t element_id) const
    {
        fe2::BeamEnds ek;
        ek.element_id = element_id;
        ek.face_a.eps_0 = 0.25 * solver->time();
        ek.face_b.eps_0 = 0.75 * solver->time();
        return ek;
    }

    [[nodiscard]] fe2::SectionState extract(const fe2::Site& site) const
    {
        fe2::SectionState state;
        state.site = site;
        state.strain = strains.at(site.section_point);
        state.forces = 10.0 * state.strain;
        return state;
    }

    void inject(const fe2::SectionResponse& response)
    {
        injected.at(response.site.section_point) = response;
    }

    void clear(const fe2::Site& site) { injected.at(site.section_point).reset(); }
};

struct RuntimeLocalResult {
    bool converged{true};
};

struct LocalCheckpoint {
    int solve_calls{0};
    int commit_calls{0};
    int end_calls{0};
    bool auto_commit{true};
};

struct RuntimeLocalModel {
    using checkpoint_type = LocalCheckpoint;

    std::size_t parent_id{0};
    int solve_calls{0};
    int commit_calls{0};
    int end_calls{0};
    bool auto_commit{true};
    bool solve_converged{true};
    fe2::SectionKinematics kin_a{};
    fe2::SectionKinematics kin_b{};

    void drive(const fe2::SectionKinematics& a, const fe2::SectionKinematics& b)
    {
        kin_a = a;
        kin_b = b;
    }

    [[nodiscard]] RuntimeLocalResult solve_step(double)
    {
        ++solve_calls;
        return {.converged = solve_converged};
    }

    [[nodiscard]] fe2::SectionResponse response(double, double, double) const
    {
        fe2::SectionResponse response;
        response.status =
            solve_converged ? fe2::ResponseStatus::ok : fe2::ResponseStatus::solve_failed;
        response.forces = Eigen::Vector<double, 6>::Constant(static_cast<double>(solve_calls));
        response.tangent =
            (1.0 + static_cast<double>(parent_id)) * Eigen::Matrix<double, 6, 6>::Identity();
        fe2::refresh_spectrum(response);
        return response;
    }

    [[nodiscard]] Eigen::Matrix<double, 6, 6> tangent(double w, double h, double p) const
    {
        return response(w, h, p).tangent;
    }

    [[nodiscard]] Eigen::Vector<double, 6> resultants(double w, double h) const
    {
        return response(w, h, 0.0).forces;
    }

    void commit() { ++commit_calls; }
    void revert() {}
    void finish_step(double) { ++end_calls; }
    void set_commit_rule(fall_n::solve::CommitRule rule)
    {
        auto_commit = rule == fall_n::solve::CommitRule::automatic;
    }

    [[nodiscard]] checkpoint_type checkpoint() const
    {
        return {solve_calls, commit_calls, end_calls, auto_commit};
    }

    void restore(const checkpoint_type& checkpoint)
    {
        solve_calls = checkpoint.solve_calls;
        commit_calls = checkpoint.commit_calls;
        end_calls = checkpoint.end_calls;
        auto_commit = checkpoint.auto_commit;
    }

    [[nodiscard]] std::size_t element_id() const { return parent_id; }
};

} // namespace

// The local model makes no PETSc call and its instances share nothing.
template <>
inline constexpr bool fall_n::fe2::thread_safe_local<RuntimeLocalModel> = true;

namespace {

/// Executor that visits the sites from the last to the first: an order that threads may
/// produce, without their chance.
struct ReverseExecutor {
    template <typename Fn>
    void for_each(std::size_t count, Fn&& fn) const
    {
        for (std::size_t i = count; i-- > 0;) {
            fn(i);
        }
    }
};

/// Number of threads inside a bridge, now and at most.
struct Occupancy {
    std::atomic<int> now{0};
    std::atomic<int> most{0};
};

/// Bridge that counts the threads that read it at the same time.
struct CountingBridge : RuntimeBridge {
    std::shared_ptr<Occupancy> occupancy{std::make_shared<Occupancy>()};

    using RuntimeBridge::RuntimeBridge;

    /// Stays inside the bridge long enough for another thread to come in.
    void linger() const
    {
        const int inside = ++occupancy->now;
        int most = occupancy->most.load();
        while (inside > most && !occupancy->most.compare_exchange_weak(most, inside)) {
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        --occupancy->now;
    }

    [[nodiscard]] fe2::BeamEnds extract_ends(std::size_t element_id) const
    {
        linger();
        return RuntimeBridge::extract_ends(element_id);
    }

    [[nodiscard]] fe2::SectionState extract(const fe2::Site& site) const
    {
        linger();
        return RuntimeBridge::extract(site);
    }
};

using RuntimeModel = fe2::CoupledModel<RuntimeBridge, RuntimeLocalModel>;
using RuntimeAnalysis = fe2::Analysis<RuntimeSolver, RuntimeBridge, RuntimeLocalModel>;

[[nodiscard]] RuntimeModel make_runtime_model(RuntimeSolver& solver, std::size_t site_count)
{
    RuntimeModel model{RuntimeBridge{&solver, site_count}};
    for (std::size_t i = 0; i < site_count; ++i) {
        model.add(fe2::Site{.element_id = i, .section_point = i, .xi = 0.0},
                  RuntimeLocalModel{.parent_id = i});
    }
    return model;
}

/// Runtime with one cached seed per site, saved in the order of the sites.
[[nodiscard]] fe2::detail::Runtime<RuntimeLocalModel> make_seeded_runtime(std::size_t site_count)
{
    fe2::detail::Runtime<RuntimeLocalModel> runtime;
    runtime.resize(site_count);
    for (std::size_t i = 0; i < site_count; ++i) {
        fe2::SectionState macro_state;
        macro_state.site.section_point = i;
        runtime.save_accepted(i, RuntimeLocalModel{.parent_id = i}, fe2::SectionResponse{},
                              macro_state);
    }
    return runtime;
}

/// Sites that hold a seed, in increasing order.
[[nodiscard]] std::vector<std::size_t>
seeded_sites(const fe2::detail::Runtime<RuntimeLocalModel>& runtime)
{
    std::vector<std::size_t> sites;
    for (const auto& record : runtime.counters()) {
        if (record.has_seed) {
            sites.push_back(record.site_index);
        }
    }
    return sites;
}

} // namespace

TEST_CASE("adaptive activation skips low-demand sites")
{
    RuntimeSolver solver;
    auto model = make_runtime_model(solver, 2);
    model.bridge().strains[0] = Eigen::Vector<double, 6>::Constant(0.01);
    model.bridge().strains[1] = Eigen::Vector<double, 6>::Constant(0.50);

    RuntimeAnalysis analysis(
        solver, std::move(model),
        {.coupling = fe2::Coupling::lagged,
         .relaxation = fe2::NoRelaxation{},
         .start_step = 1,
         .runtime = {.activation = fall_n::fe2::ActivationRule{.triggers = {.strain = 0.50}}}});

    const bool ok = analysis.step();

    // The lagged FE2 step tolerates adaptive local activation.
    CHECK(ok);
    // Only the high-demand site runs the local solve; the other is counted as skipped.
    CHECK(analysis.report().runtime.num_solves == 1);
    CHECK(analysis.report().runtime.num_skipped == 1);
    CHECK(analysis.report().runtime.num_active == 1);
    CHECK(analysis.report().runtime.num_inactive == 1);
    // The inactive site still receives a fallback operator, marked degraded
    // rather than exact.
    REQUIRE(analysis.model().bridge().injected[0].has_value());
    CHECK(analysis.model().bridge().injected[0]->status == fe2::ResponseStatus::degraded);
}

TEST_CASE("seed reuse restores the last accepted local checkpoint")
{
    RuntimeSolver solver;
    auto model = make_runtime_model(solver, 1);
    model.bridge().strains[0] = Eigen::Vector<double, 6>::Constant(1.0);

    RuntimeAnalysis analysis(solver, std::move(model),
                             {.coupling = fe2::Coupling::lagged,
                              .relaxation = fe2::NoRelaxation{},
                              .start_step = 1,
                              .runtime = {.seeds = fall_n::fe2::SeedCache{.restore = true}}});

    // The first step saves one accepted local checkpoint.
    CHECK(analysis.step());
    CHECK(analysis.report().runtime.num_saves == 1);

    // Pollute the trial state; restoring the seed must keep it out of the next solve.
    analysis.model().locals()[0].solve_calls = 123;
    CHECK(analysis.step());

    CHECK(analysis.report().runtime.num_restores == 1);
    CHECK(analysis.model().locals()[0].solve_calls == 2);
}

TEST_CASE("seed cache budget evicts the oldest inactive seed")
{
    fall_n::fe2::detail::Runtime<RuntimeLocalModel> runtime;
    runtime.resize(3);
    runtime.set_options(fall_n::fe2::RuntimeOptions{
        .seeds = fall_n::fe2::SeedCache{.restore = true, .capacity = 2}});

    std::array<RuntimeLocalModel, 3> locals{};
    for (std::size_t i = 0; i < locals.size(); ++i) {
        locals[i].solve_calls = static_cast<int>(10 + i);

        fall_n::fe2::SectionState macro_state;
        macro_state.site.section_point = i;
        macro_state.strain = Eigen::Vector<double, 6>::Constant(static_cast<double>(i + 1));

        fall_n::fe2::SectionResponse response;
        response.site = macro_state.site;
        response.status = fe2::ResponseStatus::ok;
        response.forces = Eigen::Vector<double, 6>::Constant(static_cast<double>(i + 1));
        response.tangent = Eigen::Matrix<double, 6, 6>::Identity();
        fall_n::fe2::refresh_spectrum(response);

        runtime.save_accepted(i, locals[i], response, macro_state);
    }

    // The summary reports the budget, one deterministic eviction and the limit.
    const auto report = runtime.report();
    CHECK(report.num_seeds == 2);
    CHECK(report.num_evictions == 1);
    CHECK(report.capacity > 0);

    // The oldest seed is gone; the two newer seeds can warm-start their sites.
    RuntimeLocalModel restored0;
    RuntimeLocalModel restored1;
    RuntimeLocalModel restored2;
    CHECK(!runtime.restore_seed(0, restored0));
    CHECK(runtime.restore_seed(1, restored1));
    CHECK(runtime.restore_seed(2, restored2));
}

// The even sites are restored in one pass, so they are more recent than the odd ones and the
// budget drops the odd sites first and then the lowest even ones, whatever the order in which
// the executor called restore_seed.
TEST_CASE("the eviction order does not depend on the schedule of the restores")
{
    constexpr std::size_t num_sites = 64;
    const auto evict_after_restores = [](const auto& executor) {
        auto runtime = make_seeded_runtime(num_sites);
        std::vector<RuntimeLocalModel> locals(num_sites);
        executor.for_each(num_sites, [&](std::size_t i) {
            if (i % 2 == 0) {
                runtime.restore_seed(i, locals[i]);
            }
        });
        runtime.set_options({.seeds = fe2::SeedCache{.capacity = 8}});
        CHECK(runtime.report().num_restores == num_sites / 2);
        CHECK(runtime.report().num_evictions == num_sites - 8);
        return seeded_sites(runtime);
    };

    const std::vector<std::size_t> expected{48, 50, 52, 54, 56, 58, 60, 62};
    CHECK(evict_after_restores(fe2::SerialExecutor{}) == expected);
    CHECK(evict_after_restores(ReverseExecutor{}) == expected);
    CHECK(evict_after_restores(fe2::OpenMPExecutor{4}) == expected);
}

TEST_CASE("a restore of an earlier pass is older than one of a later pass")
{
    auto runtime = make_seeded_runtime(2);
    RuntimeLocalModel local;
    CHECK(runtime.restore_seed(1, local));
    runtime.reset_records();
    CHECK(runtime.restore_seed(0, local));
    runtime.set_options({.seeds = fe2::SeedCache{.capacity = 1}});
    CHECK(seeded_sites(runtime) == std::vector<std::size_t>{0});
}

// Eight sites share five seeds, so every step restores seeds and evicts others while it saves
// the accepted states. The responses and the counters of the runtime are those of the serial
// run for every executor.
TEST_CASE("a concurrent pass with a seed budget reproduces the serial one")
{
    constexpr std::size_t num_sites = 8;
    const auto run = [](auto executor) {
        RuntimeSolver solver;
        fe2::Analysis<RuntimeSolver, RuntimeBridge, RuntimeLocalModel, decltype(executor)> analysis(
            solver, make_runtime_model(solver, num_sites),
            {.coupling = fe2::Coupling::lagged,
             .relaxation = fe2::NoRelaxation{},
             .start_step = 1,
             .runtime = {.seeds = fe2::SeedCache{.capacity = 5}}},
            executor);

        std::vector<int> trace;
        for (int step = 0; step < 4; ++step) {
            REQUIRE(analysis.step());
            for (std::size_t i = 0; i < num_sites; ++i) {
                const auto& injected = analysis.model().bridge().injected[i];
                REQUIRE(injected.has_value());
                trace.push_back(static_cast<int>(injected->forces[0]));
                // A site without a seed keeps this mark in the count of its next solve.
                analysis.model().locals()[i].solve_calls = 1000;
            }
            const auto& runtime = analysis.report().runtime;
            trace.push_back(runtime.num_restores);
            trace.push_back(runtime.num_evictions);
            trace.push_back(static_cast<int>(runtime.num_seeds));
        }
        return trace;
    };

    const auto serial = run(fe2::SerialExecutor{});
    // The last step restored the five seeds of the step before it.
    CHECK(serial[serial.size() - 3] == 5);
    CHECK(run(ReverseExecutor{}) == serial);
    CHECK(run(fe2::OpenMPExecutor{4}) == serial);
}

TEST_CASE("a concurrent pass reads the bridge one thread at a time")
{
    constexpr std::size_t num_sites = 8;
    for (const auto coupling : {fe2::Coupling::lagged, fe2::Coupling::two_way}) {
        RuntimeSolver solver;
        fe2::CoupledModel<CountingBridge, RuntimeLocalModel> model{
            CountingBridge{&solver, num_sites}};
        for (std::size_t i = 0; i < num_sites; ++i) {
            model.add(fe2::Site{.element_id = i, .section_point = i, .xi = 0.0},
                      RuntimeLocalModel{.parent_id = i});
        }
        const auto occupancy = model.bridge().occupancy;

        fe2::Analysis<RuntimeSolver, CountingBridge, RuntimeLocalModel, fe2::OpenMPExecutor>
            analysis(solver, std::move(model),
                     {.coupling = coupling, .relaxation = fe2::NoRelaxation{}, .start_step = 1},
                     fe2::OpenMPExecutor{4});
        (void)analysis.step();
        CHECK(analysis.report().runtime.num_solves >= static_cast<int>(num_sites));
        CHECK(occupancy->most.load() == 1);
    }
}

TEST_CASE("adaptive activation uses deactivation hysteresis")
{
    fall_n::fe2::detail::Runtime<RuntimeLocalModel> runtime;
    runtime.resize(1);
    runtime.set_options(fall_n::fe2::RuntimeOptions{
        .activation =
            fall_n::fe2::ActivationRule{.release_below = 0.40, .triggers = {.strain = 1.0}}});

    // Activates above the upper gate.
    fall_n::fe2::SectionState macro_state;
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
    fall_n::fe2::detail::Runtime<RuntimeLocalModel> runtime;
    runtime.resize(3);
    runtime.set_options(fall_n::fe2::RuntimeOptions{.timing = true});

    runtime.record_solve_attempt(0, 1.0, true);
    runtime.record_solve_attempt(0, 2.0, true);
    runtime.record_solve_attempt(1, 4.0, true);

    // Totals over all attempts; the mean and maximum are per solved site.
    const auto report = runtime.report();
    CHECK(report.num_solves == 3);
    CHECK(std::abs(report.total_seconds - 7.0) < 1.0e-12);
    CHECK(std::abs(report.mean_seconds - 3.5) < 1.0e-12);
    CHECK(std::abs(report.max_seconds - 4.0) < 1.0e-12);
}
