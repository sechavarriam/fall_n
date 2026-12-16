// Tests the AnalysisDirector phase orchestrator: state threading between phases,
// static-to-dynamic hand-over, failure modes, phase gates, report queries and timing.
//
// Mesh: single hex8 element, unit cube [0,1]³, 8 nodes.
// BCs: x=0 face clamped, x=1 face loaded.

#include <cmath>
#include <cstring>
#include <memory>
#include <vector>
#include <array>

#include <petsc.h>

#include "doctest.h"

#include "header_files.hh"

// ── Constants ─────────────────────────────────────────────────────────────────

static constexpr std::size_t DIM  = 3;
static constexpr std::size_t NDOF = DIM;

// ── Helpers ───────────────────────────────────────────────────────────────────

static void create_unit_cube(fall_n::Domain<DIM>& D) {
    D.preallocate_node_capacity(8);
    D.add_node(0, 0.0, 0.0, 0.0);
    D.add_node(1, 1.0, 0.0, 0.0);
    D.add_node(2, 0.0, 1.0, 0.0);
    D.add_node(3, 1.0, 1.0, 0.0);
    D.add_node(4, 0.0, 0.0, 1.0);
    D.add_node(5, 1.0, 0.0, 1.0);
    D.add_node(6, 0.0, 1.0, 1.0);
    D.add_node(7, 1.0, 1.0, 1.0);

    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    D.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(
        fall_n::gauss::Legendre<2, 2, 2>{}, 0, conn.data());
    D.build();
}

using Policy = fall_n::mat::Solid3D;
using NLA    = fall_n::NonlinearAnalysis<Policy, fall_n::kin::SmallStrain>;
using ModelT = fall_n::Model<Policy, fall_n::kin::SmallStrain, NDOF>;
using DynA   = fall_n::DynamicAnalysis<Policy>;

/// NL fixture: elastic unit cube, x=0 clamped, x=1 loaded.
struct NLFixture {
    fall_n::Domain<DIM>                               domain;
    fall_n::mat::ContinuumIsotropicElasticMaterial         mat_site{200.0, 0.3};
    fall_n::Material<Policy>                          mat{mat_site, fall_n::mat::ElasticUpdate{}};
    std::unique_ptr<ModelT>                   model;

    NLFixture() {
        create_unit_cube(domain);
        model = std::make_unique<ModelT>(domain, mat);
        model->fix_x(0.0);
        model->setup();

        const double f_per_node = 1.0 / 4.0;
        for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
            model->add_load(id, f_per_node, 0.0, 0.0);
    }
};

/// Dynamic fixture: elastic unit cube with mass, x=0 clamped.
struct DynFixture {
    fall_n::Domain<DIM>                               domain;
    fall_n::mat::ContinuumIsotropicElasticMaterial         mat_site{1000.0, 0.0};
    fall_n::Material<Policy>                          mat{mat_site, fall_n::mat::ElasticUpdate{}};
    std::unique_ptr<fall_n::Model<Policy>>            model;

    DynFixture() {
        create_unit_cube(domain);
        model = std::make_unique<fall_n::Model<Policy>>(domain, mat);
        model->fix_x(0.0);
        model->setup();
        model->set_density(1.0);
    }
};

// Checks inside phase callbacks use CHECK only: the director runs the
// callbacks, and an exception from REQUIRE would cross it.


// =============================================================================
//  Empty director
// =============================================================================

TEST_CASE("empty director returns an empty report") {
    fall_n::solve::AnalysisDirector director;
    CHECK(director.num_phases() == 0);

    auto report = director.run();
    CHECK(report.phases.empty());
    // An empty report does not count as all succeeded.
    CHECK(!report.all_succeeded());
    CHECK(report.num_succeeded() == 0);
    CHECK(report.num_failed() == 0);
}


// =============================================================================
//  Single phase (static)
// =============================================================================

TEST_CASE("single static phase") {
    NLFixture f;

    fall_n::solve::AnalysisDirector director;
    director.add_phase("gravity", [&](const fall_n::solve::AnalysisState&) {
        NLA nl{f.model.get()};
        bool ok = nl.solve_incremental(5);
        CHECK(ok);
        return nl.get_analysis_state();
    });

    CHECK(director.num_phases() == 1);

    auto report = director.run();
    CHECK(report.all_succeeded());
    REQUIRE(report.phases.size() == 1);
    CHECK(report.phases[0].status == fall_n::solve::PhaseStatus::Succeeded);
    CHECK(report.phases[0].state.displacement != nullptr);
    // A static phase has no velocity and ends at the full load.
    CHECK(report.phases[0].state.velocity == nullptr);
    CHECK(std::abs(report.phases[0].state.time - 1.0) < 1e-12);
}


// =============================================================================
//  Two-phase state threading
// =============================================================================

TEST_CASE("two phases thread the state") {
    NLFixture f;

    // Phase 1 applies 50% load, phase 2 continues to 100%.
    // Both share the same model so state carries naturally.

    double phase1_time = 0.0;

    fall_n::solve::AnalysisDirector director;
    director.add_phase("phase1", [&](const fall_n::solve::AnalysisState&) {
        NLA nl{f.model.get()};
        nl.begin_incremental(10);  // dp = 0.1
        nl.step_to(0.5);
        auto st = nl.get_analysis_state();
        phase1_time = st.time;
        return st;
    });

    director.add_phase("phase2", [&](const fall_n::solve::AnalysisState& prev) {
        // Phase 2 receives the displacement and time of phase 1.
        CHECK(prev.displacement != nullptr);
        CHECK(std::abs(prev.time - 0.5) < 1e-12);

        NLA nl{f.model.get()};
        nl.begin_incremental(10);
        // Continue from where phase1 left off (model state persists)
        nl.step_to(1.0);
        return nl.get_analysis_state();
    });

    auto report = director.run();
    CHECK(report.all_succeeded());
    REQUIRE(report.phases.size() == 2);
    CHECK(std::abs(phase1_time - 0.5) < 1e-12);
    CHECK(std::abs(report.phases[1].state.time - 1.0) < 1e-12);
}


// =============================================================================
//  Static preload → Dynamic excitation (multi-engine)
// =============================================================================

TEST_CASE("static preload followed by dynamic excitation") {
    // Both engines share the SAME domain/model so displacement vectors
    // are compatible for state transfer.
    //
    // IMPORTANT: The NLA solver must remain alive while phase 2 reads
    // its state, because AnalysisState holds borrowed Vec references.
    // We achieve this by constructing the NLA outside the callbacks.

    fall_n::Domain<DIM>                       domain;
    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{200.0, 0.3};
    fall_n::Material<Policy>                  mat{mat_site, fall_n::mat::ElasticUpdate{}};

    create_unit_cube(domain);
    auto model = std::make_unique<ModelT>(domain, mat);
    model->fix_x(0.0);
    model->setup();
    model->set_density(1.0);

    const double f_per_node = 0.25;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        model->add_load(id, f_per_node, 0.0, 0.0);

    auto* raw_model = model.get();

    // Keep NLA alive across both phases so its Vec is valid in phase 2.
    NLA nl{raw_model};

    fall_n::solve::AnalysisDirector director;

    director.add_phase("preload", [&](const fall_n::solve::AnalysisState&) {
        bool ok = nl.solve_incremental(5);
        CHECK(ok);
        return nl.get_analysis_state();
    });

    director.add_phase("dynamic", [&](const fall_n::solve::AnalysisState& prev) {
        CHECK(prev.displacement != nullptr);

        DynA dyn{raw_model};
        dyn.set_initial_displacement(prev.displacement);
        dyn.set_time_step(0.01);

        dyn.step_n(5);

        auto state = dyn.get_analysis_state();
        CHECK(state.displacement != nullptr);
        CHECK(state.velocity != nullptr);
        CHECK(state.time > 0.0);
        CHECK(state.step == 5);
        return state;
    });

    auto report = director.run();
    CHECK(report.all_succeeded());
    // Only the dynamic phase carries a velocity.
    CHECK(report.phases[0].state.velocity == nullptr);
    CHECK(report.phases[1].state.velocity != nullptr);
}


// =============================================================================
//  Abort-on-failure
// =============================================================================

TEST_CASE("director aborts after a failing phase") {
    fall_n::solve::AnalysisDirector director;

    // Phase 1: fails (returns nullptr displacement)
    director.add_phase("failing", [](const fall_n::solve::AnalysisState&) {
        return fall_n::solve::AnalysisState{};  // displacement == nullptr → failure
    });

    // Phase 2: should never run
    bool phase2_ran = false;
    director.add_phase("skipped", [&](const fall_n::solve::AnalysisState&) {
        phase2_ran = true;
        return fall_n::solve::AnalysisState{};
    });

    auto report = director.run();
    CHECK(!report.all_succeeded());
    CHECK(report.num_failed() == 1);
    // Only the failing phase is recorded and the second one never runs.
    CHECK(report.phases.size() == 1);
    CHECK(!phase2_ran);
}


// =============================================================================
//  Continue-on-failure mode
// =============================================================================

TEST_CASE("director continues after a failing phase when asked to") {
    fall_n::solve::AnalysisDirector director;
    director.set_continue_on_failure(true);

    // Phase 1: fails
    director.add_phase("failing", [](const fall_n::solve::AnalysisState&) {
        return fall_n::solve::AnalysisState{};
    });

    // Phase 2: succeeds
    NLFixture f;
    director.add_phase("recovery", [&](const fall_n::solve::AnalysisState&) {
        NLA nl{f.model.get()};
        nl.solve_incremental(3);
        return nl.get_analysis_state();
    });

    auto report = director.run();
    CHECK(!report.all_succeeded());
    REQUIRE(report.phases.size() == 2);
    CHECK(report.num_failed() == 1);
    CHECK(report.num_succeeded() == 1);
    CHECK(report.phases[0].status == fall_n::solve::PhaseStatus::Failed);
    CHECK(report.phases[1].status == fall_n::solve::PhaseStatus::Succeeded);
}


// =============================================================================
//  Phase gate callback — conditional skip
// =============================================================================

TEST_CASE("phase gate runs or skips a phase") {
    NLFixture f;

    fall_n::solve::AnalysisDirector director;

    director.add_phase("preload", [&](const fall_n::solve::AnalysisState&) {
        NLA nl{f.model.get()};
        nl.solve_incremental(3);
        return nl.get_analysis_state();
    });

    // Phase 2: gate checks if preload reached p >= 0.9.
    // Since the preload is 3 increments → p=1.0, gate passes.
    bool gated_ran = false;
    director.add_phase(
        "optional_analysis",
        [&](const fall_n::solve::AnalysisState& prev) {
            gated_ran = true;
            return prev;  // just pass through
        },
        [](const fall_n::solve::PhaseOutcome& prev_outcome) {
            return prev_outcome.state.time >= 0.9;  // gate: only if p >= 0.9
        });

    auto report = director.run();
    CHECK(report.all_succeeded());
    CHECK(gated_ran);

    // A gate that blocks:
    NLFixture f2;

    fall_n::solve::AnalysisDirector director2;
    director2.add_phase("partial_load", [&](const fall_n::solve::AnalysisState&) {
        NLA nl{f2.model.get()};
        nl.begin_incremental(10);
        nl.step_to(0.3);  // only reach p=0.3
        return nl.get_analysis_state();
    });

    bool blocked_ran = false;
    director2.add_phase(
        "blocked_phase",
        [&](const fall_n::solve::AnalysisState&) {
            blocked_ran = true;
            return fall_n::solve::AnalysisState{};
        },
        [](const fall_n::solve::PhaseOutcome& prev) {
            return prev.state.time >= 0.9;  // p=0.3 < 0.9 → skip
        });

    auto report2 = director2.run();
    CHECK(!blocked_ran);
    REQUIRE(report2.phases.size() == 2);
    CHECK(report2.phases[1].status == fall_n::solve::PhaseStatus::Skipped);
}


// =============================================================================
//  DirectorReport summary queries
// =============================================================================

TEST_CASE("report summary counts succeeded and failed phases") {
    NLFixture f1, f2;

    fall_n::solve::AnalysisDirector director;
    director.set_continue_on_failure(true);

    director.add_phase("ok1", [&](const fall_n::solve::AnalysisState&) {
        NLA nl{f1.model.get()};
        nl.solve_incremental(3);
        return nl.get_analysis_state();
    });

    // Failing phase
    director.add_phase("fail", [](const fall_n::solve::AnalysisState&) {
        return fall_n::solve::AnalysisState{};
    });

    director.add_phase("ok2", [&](const fall_n::solve::AnalysisState&) {
        NLA nl{f2.model.get()};
        nl.solve_incremental(3);
        return nl.get_analysis_state();
    });

    auto report = director.run();
    CHECK(report.phases.size() == 3);
    CHECK(report.num_succeeded() == 2);
    CHECK(report.num_failed() == 1);
    CHECK(!report.all_succeeded());
}


// =============================================================================
//  Three-phase pipeline (preload → excite → redistribute)
// =============================================================================

TEST_CASE("three-phase pipeline") {
    // All three phases share the same domain/model so vectors are compatible.
    fall_n::Domain<DIM>                       domain;
    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{200.0, 0.3};
    fall_n::Material<Policy>                  mat{mat_site, fall_n::mat::ElasticUpdate{}};

    create_unit_cube(domain);
    auto model = std::make_unique<ModelT>(domain, mat);
    model->fix_x(0.0);
    model->setup();
    model->set_density(1.0);

    const double f_per_node = 0.25;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        model->add_load(id, f_per_node, 0.0, 0.0);

    auto* raw = model.get();

    // Keep solvers alive so borrowed Vec references remain valid.
    NLA  nl_pre{raw};
    DynA dyn{raw};
    NLA  nl_post{raw};

    fall_n::solve::AnalysisDirector director;

    // Phase 1: static preload
    director.add_phase("preload", [&](const fall_n::solve::AnalysisState&) {
        nl_pre.solve_incremental(5);
        return nl_pre.get_analysis_state();
    });

    // Phase 2: dynamic excitation
    director.add_phase("excitation", [&](const fall_n::solve::AnalysisState& prev) {
        if (prev.displacement)
            dyn.set_initial_displacement(prev.displacement);
        dyn.set_time_step(0.01);
        dyn.step_n(3);
        return dyn.get_analysis_state();
    });

    // Phase 3: static redistribution
    director.add_phase("redistribution", [&](const fall_n::solve::AnalysisState& prev) {
        // The dynamic phase hands over displacement and velocity.
        CHECK(prev.displacement != nullptr);
        CHECK(prev.velocity != nullptr);

        nl_post.solve_incremental(3);
        return nl_post.get_analysis_state();
    });

    auto report = director.run();
    CHECK(report.all_succeeded());
    REQUIRE(report.phases.size() == 3);

    // Verify phase names
    CHECK(report.phases[0].name == "preload");
    CHECK(report.phases[1].name == "excitation");
    CHECK(report.phases[2].name == "redistribution");
}


// =============================================================================
//  Phase timing — elapsed_seconds > 0
// =============================================================================

TEST_CASE("phase timing is positive for real computation") {
    NLFixture f;

    fall_n::solve::AnalysisDirector director;
    director.add_phase("timed", [&](const fall_n::solve::AnalysisState&) {
        NLA nl{f.model.get()};
        nl.solve_incremental(5);
        return nl.get_analysis_state();
    });

    auto report = director.run();
    CHECK(report.phases[0].elapsed_seconds > 0.0);
}
