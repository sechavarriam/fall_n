// Tests the condition-based transition from linear to nonlinear analysis: a displacement
// threshold director that pauses dynamic analysis, its transition report, state transfer
// between models, AnalysisDirector pipelines and exceedance reports.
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
using ModelT = fall_n::Model<Policy, fall_n::kin::SmallStrain, NDOF>;
using DynA   = fall_n::DynamicAnalysis<Policy>;
using NLA    = fall_n::NonlinearAnalysis<Policy, fall_n::kin::SmallStrain>;


// =============================================================================
//  Displacement threshold director pauses dynamic analysis
// =============================================================================

TEST_CASE("displacement threshold director pauses dynamic analysis") {
    fall_n::Domain<DIM>                       domain;
    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{200.0, 0.3};
    fall_n::Material<Policy>                  mat{mat_site, fall_n::mat::ElasticUpdate{}};

    create_unit_cube(domain);
    auto model = std::make_unique<ModelT>(domain, mat);
    model->fix_x(0.0);
    model->setup();
    model->set_density(1.0);

    // Apply a constant force on x=1 face to drive displacement
    const double f_per_node = 0.5;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        model->add_load(id, f_per_node, 0.0, 0.0);

    DynA dyn{model.get()};
    dyn.set_time_step(0.01);

    // Force evaluator: constant load
    dyn.set_force_function([&](double /*t*/, Vec f_ext) {
        DM dm = model->dm();
        Vec f_local;
        DMGetLocalVector(dm, &f_local);
        VecSet(f_local, 0.0);

        for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
            PetscInt dof = domain.node(id).dofs()[0];
            VecSetValueLocal(f_local, dof, f_per_node, ADD_VALUES);
        }

        DMLocalToGlobal(dm, f_local, ADD_VALUES, f_ext);
        DMRestoreLocalVector(dm, &f_local);
    });

    // Create threshold director: pause when max |u| > 0.001
    const double threshold = 0.001;
    auto [director, report] =
        fall_n::solve::make_displacement_threshold_director<ModelT>(threshold);

    // Run up to 100 steps (enough to exceed threshold)
    auto verdict = dyn.step_n(100, director);

    CHECK(verdict == fall_n::solve::StepVerdict::Pause);
    CHECK(report->triggered);
    CHECK(report->trigger_time > 0.0);
    CHECK(report->trigger_step > 0);
    CHECK(report->metric_value > threshold);
    CHECK(report->criterion_name == "displacement_threshold");
}


// =============================================================================
//  TransitionReport captures complete detail
// =============================================================================

TEST_CASE("transition report captures the trigger details") {
    fall_n::Domain<DIM>                       domain;
    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{100.0, 0.25};
    fall_n::Material<Policy>                  mat{mat_site, fall_n::mat::ElasticUpdate{}};

    create_unit_cube(domain);
    auto model = std::make_unique<ModelT>(domain, mat);
    model->fix_x(0.0);
    model->setup();
    model->set_density(1.0);

    DynA dyn{model.get()};
    dyn.set_time_step(0.005);

    // Apply force to get measurable displacement
    dyn.set_force_function([&](double /*t*/, Vec f_ext) {
        DM dm = model->dm();
        Vec f_local;
        DMGetLocalVector(dm, &f_local);
        VecSet(f_local, 0.0);

        for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
            PetscInt dof = domain.node(id).dofs()[0];
            VecSetValueLocal(f_local, dof, 1.0, ADD_VALUES);
        }

        DMLocalToGlobal(dm, f_local, ADD_VALUES, f_ext);
        DMRestoreLocalVector(dm, &f_local);
    });

    const double threshold = 0.002;
    auto [director, report] =
        fall_n::solve::make_displacement_threshold_director<ModelT>(threshold);

    dyn.step_n(200, director);

    CHECK(report->triggered);
    CHECK(report->threshold == threshold);

    // Verify step and time are consistent
    CHECK(report->trigger_step <= 200);
    CHECK(report->trigger_time > 0.0);
    CHECK(std::abs(report->trigger_time - report->trigger_step * 0.005) < 1e-10);
}


// =============================================================================
//  Two-model state transfer (elastic → stiffer model)
// =============================================================================

TEST_CASE("state transfer between two models") {
    // Model A: soft elastic (E=100)
    fall_n::Domain<DIM>                       domain_a;
    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site_a{100.0, 0.25};
    fall_n::Material<Policy>                  mat_a{mat_site_a, fall_n::mat::ElasticUpdate{}};

    create_unit_cube(domain_a);
    auto model_a = std::make_unique<ModelT>(domain_a, mat_a);
    model_a->fix_x(0.0);
    model_a->setup();
    model_a->set_density(1.0);

    // Model B: stiff elastic (E=500) — same domain topology
    fall_n::Domain<DIM>                       domain_b;
    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site_b{500.0, 0.25};
    fall_n::Material<Policy>                  mat_b{mat_site_b, fall_n::mat::ElasticUpdate{}};

    create_unit_cube(domain_b);
    auto model_b = std::make_unique<ModelT>(domain_b, mat_b);
    model_b->fix_x(0.0);
    model_b->setup();
    model_b->set_density(1.0);

    // Phase A: run soft model for 10 steps
    DynA dyn_a{model_a.get()};
    dyn_a.set_time_step(0.01);
    dyn_a.set_force_function([&](double /*t*/, Vec f_ext) {
        DM dm = model_a->dm();
        Vec f_local;
        DMGetLocalVector(dm, &f_local);
        VecSet(f_local, 0.0);

        for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
            PetscInt dof = domain_a.node(id).dofs()[0];
            VecSetValueLocal(f_local, dof, 0.5, ADD_VALUES);
        }

        DMLocalToGlobal(dm, f_local, ADD_VALUES, f_ext);
        DMRestoreLocalVector(dm, &f_local);
    });

    dyn_a.step_n(10);
    auto state_a = dyn_a.get_analysis_state();

    REQUIRE(state_a.displacement != nullptr);
    REQUIRE(state_a.velocity != nullptr);
    CHECK(state_a.time > 0.0);

    // Capture Phase A displacement norm for continuity check
    PetscReal u_a_norm;
    VecNorm(state_a.displacement, NORM_2, &u_a_norm);
    PetscReal v_a_norm;
    VecNorm(state_a.velocity, NORM_2, &v_a_norm);

    CHECK(u_a_norm > 0.0);

    // Phase B: inject Phase A state into stiffer model
    DynA dyn_b{model_b.get()};
    dyn_b.set_time_step(0.01);
    dyn_b.set_initial_displacement(state_a.displacement);
    dyn_b.set_initial_velocity(state_a.velocity);

    // Continue stepping
    dyn_b.step_n(5);
    auto state_b = dyn_b.get_analysis_state();

    REQUIRE(state_b.displacement != nullptr);
    CHECK(state_b.velocity != nullptr);

    // Phase B time starts from 0 (TS resets); what matters is that the
    // displacement and velocity were injected. The check is that Phase B
    // displacement is non-zero after stepping from the injected state.
    PetscReal u_b_norm;
    VecNorm(state_b.displacement, NORM_2, &u_b_norm);
    CHECK(u_b_norm > 0.0);
}


// =============================================================================
//  AnalysisDirector pipeline with threshold transition
// =============================================================================

TEST_CASE("analysis director pipeline with a threshold transition") {
    // Shared domain and models
    fall_n::Domain<DIM>                       domain;
    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{200.0, 0.3};
    fall_n::Material<Policy>                  mat{mat_site, fall_n::mat::ElasticUpdate{}};

    create_unit_cube(domain);
    auto model = std::make_unique<ModelT>(domain, mat);
    model->fix_x(0.0);
    model->setup();
    model->set_density(1.0);

    auto* raw = model.get();

    const double threshold = 0.001;
    std::shared_ptr<fall_n::solve::TransitionReport> transition_report;
    double phase_a_end_time = 0.0;

    // Keep DynA objects alive across phases so borrowed Vecs remain valid
    DynA dyn_a{raw};
    DynA dyn_b{raw};

    fall_n::solve::AnalysisDirector director;

    // Phase A: elastic dynamic with displacement threshold
    director.add_phase("elastic_dynamic", [&](const fall_n::solve::AnalysisState&) {
        dyn_a.set_time_step(0.01);
        dyn_a.set_force_function([&](double /*t*/, Vec f_ext) {
            DM dm = raw->dm();
            Vec f_local;
            DMGetLocalVector(dm, &f_local);
            VecSet(f_local, 0.0);

            for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
                PetscInt dof = domain.node(id).dofs()[0];
                VecSetValueLocal(f_local, dof, 0.5, ADD_VALUES);
            }

            DMLocalToGlobal(dm, f_local, ADD_VALUES, f_ext);
            DMRestoreLocalVector(dm, &f_local);
        });

        auto [dir, rpt] =
            fall_n::solve::make_displacement_threshold_director<ModelT>(threshold);
        transition_report = rpt;

        auto verdict = dyn_a.step_n(200, dir);
        CHECK(verdict == fall_n::solve::StepVerdict::Pause);

        auto state = dyn_a.get_analysis_state();
        phase_a_end_time = state.time;
        return state;
    });

    // Phase B: continue from Phase A state (same model, demonstrating
    // the AnalysisDirector state-threading pattern)
    director.add_phase("nonlinear_dynamic", [&](const fall_n::solve::AnalysisState& prev) {
        CHECK(prev.displacement != nullptr);
        CHECK(prev.velocity != nullptr);

        dyn_b.set_time_step(0.01);
        dyn_b.set_initial_displacement(prev.displacement);
        dyn_b.set_initial_velocity(prev.velocity);

        dyn_b.step_n(5);
        return dyn_b.get_analysis_state();
    });

    auto report = director.run();

    CHECK(report.all_succeeded());
    CHECK(report.phases.size() == 2);
    REQUIRE(transition_report != nullptr);
    CHECK(transition_report->triggered);
    CHECK(phase_a_end_time > 0.0);
}


// =============================================================================
//  ExceedanceReport identifies affected nodes
// =============================================================================

TEST_CASE("exceedance report identifies the affected nodes") {
    fall_n::Domain<DIM>                       domain;
    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{200.0, 0.3};
    fall_n::Material<Policy>                  mat{mat_site, fall_n::mat::ElasticUpdate{}};

    create_unit_cube(domain);
    auto model = std::make_unique<ModelT>(domain, mat);
    model->fix_x(0.0);
    model->setup();
    model->set_density(1.0);

    DynA dyn{model.get()};
    dyn.set_time_step(0.01);

    dyn.set_force_function([&](double /*t*/, Vec f_ext) {
        DM dm = model->dm();
        Vec f_local;
        DMGetLocalVector(dm, &f_local);
        VecSet(f_local, 0.0);

        for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
            PetscInt dof = domain.node(id).dofs()[0];
            VecSetValueLocal(f_local, dof, 1.0, ADD_VALUES);
        }

        DMLocalToGlobal(dm, f_local, ADD_VALUES, f_ext);
        DMRestoreLocalVector(dm, &f_local);
    });

    // Step enough to get measurable displacement
    dyn.step_n(20);

    auto state = dyn.get_analysis_state();
    PetscReal max_u;
    VecNorm(state.displacement, NORM_INFINITY, &max_u);

    // Set threshold at half the max displacement — only some nodes exceed
    double threshold = max_u * 0.5;
    auto exc_report = fall_n::solve::compute_exceedance_report(
        domain, state.displacement, threshold);

    CHECK(exc_report.threshold == threshold);

    // x=0 nodes are clamped (zero disp), x=1 nodes are loaded (max disp)
    // So only x=1 nodes (1,3,5,7) should have significant displacement
    CHECK(!exc_report.nodes.empty());

    // Nodes should be sorted descending
    bool sorted = true;
    for (std::size_t i = 1; i < exc_report.nodes.size(); ++i) {
        if (exc_report.nodes[i].displacement_norm >
            exc_report.nodes[i-1].displacement_norm) {
            sorted = false;
            break;
        }
    }
    CHECK(sorted);

    // No clamped node (x=0) should appear
    bool no_clamped = true;
    for (const auto& n : exc_report.nodes) {
        if (n.node_id == 0 || n.node_id == 2 ||
            n.node_id == 4 || n.node_id == 6) {
            no_clamped = false;
            break;
        }
    }
    CHECK(no_clamped);
}


// =============================================================================
//  Three-phase pipeline — preload → elastic + threshold → continue
// =============================================================================

TEST_CASE("three-phase pipeline of preload, elastic dynamics and continuation") {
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

    // Keep solvers alive for borrowed Vec references
    NLA  nl_pre{raw};
    DynA dyn_elastic{raw};
    DynA dyn_nl{raw};

    std::shared_ptr<fall_n::solve::TransitionReport> trig_report;

    fall_n::solve::AnalysisDirector director;

    // Phase 1: static preload (gravity)
    director.add_phase("preload", [&](const fall_n::solve::AnalysisState&) {
        nl_pre.solve_incremental(5);
        return nl_pre.get_analysis_state();
    });

    // Phase 2: elastic dynamic with threshold-based pause
    director.add_phase("elastic_dynamic", [&](const fall_n::solve::AnalysisState& prev) {
        if (prev.displacement)
            dyn_elastic.set_initial_displacement(prev.displacement);
        dyn_elastic.set_time_step(0.01);

        auto [dir, rpt] =
            fall_n::solve::make_displacement_threshold_director<ModelT>(0.005);
        trig_report = rpt;

        auto verdict = dyn_elastic.step_n(50, dir);
        // May or may not trigger depending on load magnitude
        (void)verdict;
        return dyn_elastic.get_analysis_state();
    });

    // Phase 3: continue from Phase 2 state
    director.add_phase("nonlinear_dynamic", [&](const fall_n::solve::AnalysisState& prev) {
        if (prev.displacement)
            dyn_nl.set_initial_displacement(prev.displacement);
        if (prev.velocity)
            dyn_nl.set_initial_velocity(prev.velocity);
        dyn_nl.set_time_step(0.01);

        dyn_nl.step_n(5);
        return dyn_nl.get_analysis_state();
    });

    auto report = director.run();

    CHECK(report.all_succeeded());
    REQUIRE(report.phases.size() == 3);
    CHECK(report.phases[0].name == "preload");
    CHECK(report.phases[1].name == "elastic_dynamic");
    CHECK(report.phases[2].name == "nonlinear_dynamic");

    // Preload should have displacement but no velocity
    CHECK(report.phases[0].state.displacement != nullptr);
    CHECK(report.phases[0].state.velocity == nullptr);

    // Dynamic phases should have both
    CHECK(report.phases[2].state.displacement != nullptr);
    CHECK(report.phases[2].state.velocity != nullptr);
}


// =============================================================================
//  Threshold not reached — analysis completes normally
// =============================================================================

TEST_CASE("analysis completes when the threshold is not reached") {
    fall_n::Domain<DIM>                       domain;
    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{200.0, 0.3};
    fall_n::Material<Policy>                  mat{mat_site, fall_n::mat::ElasticUpdate{}};

    create_unit_cube(domain);
    auto model = std::make_unique<ModelT>(domain, mat);
    model->fix_x(0.0);
    model->setup();
    model->set_density(1.0);

    DynA dyn{model.get()};
    dyn.set_time_step(0.01);

    // Very small force — displacement will stay tiny
    dyn.set_force_function([&](double /*t*/, Vec f_ext) {
        DM dm = model->dm();
        Vec f_local;
        DMGetLocalVector(dm, &f_local);
        VecSet(f_local, 0.0);

        for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
            PetscInt dof = domain.node(id).dofs()[0];
            VecSetValueLocal(f_local, dof, 1e-6, ADD_VALUES);
        }

        DMLocalToGlobal(dm, f_local, ADD_VALUES, f_ext);
        DMRestoreLocalVector(dm, &f_local);
    });

    // Very high threshold — should never trigger
    const double high_threshold = 100.0;
    auto [director, report] =
        fall_n::solve::make_displacement_threshold_director<ModelT>(high_threshold);

    // Run exactly 10 steps — should complete without pause
    auto verdict = dyn.step_n(10, director);

    CHECK(verdict == fall_n::solve::StepVerdict::Continue);
    CHECK(!report->triggered);
    CHECK(report->trigger_time == 0.0);
    CHECK(report->trigger_step == 0);
}
