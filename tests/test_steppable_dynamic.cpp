// Tests the single-step control API of DynamicAnalysis and the step directors on one hex8 element.
//
// Mesh: single hex8 element, unit cube [0,1]³, 8 nodes.
// BCs: x=0 face clamped, x=1 face free with an initial displacement.

#include <cmath>
#include <cstring>
#include <memory>
#include <vector>
#include <array>

#include <petsc.h>

#include "doctest.h"

#include "header_files.hh"

// ── Constants ─────────────────────────────────────────────────────────────────

static constexpr std::size_t DIM = 3;

static constexpr double E_mod = 1000.0;
static constexpr double nu    = 0.0;
static constexpr double rho   = 1.0;

static const double omega_est =
    M_PI / 2.0 * std::sqrt(E_mod / rho);
static const double T_est = 2.0 * M_PI / omega_est;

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

/// Unit-cube model with clamped x=0 face and density, ready for a DynamicAnalysis.
struct TestFixture {
    fall_n::Domain<DIM>                       domain;
    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{E_mod, nu};
    fall_n::Material<Policy>                  mat{mat_site, fall_n::mat::ElasticUpdate{}};
    std::unique_ptr<fall_n::Model<Policy>>    model;

    TestFixture() {
        create_unit_cube(domain);
        model = std::make_unique<fall_n::Model<Policy>>(domain, mat);
        model->fix_x(0.0);
        model->setup();
        model->set_density(rho);
    }
};

static constexpr double u0 = 0.001;

static void apply_ic(fall_n::DynamicAnalysis<Policy>& dyn) {
    fall_n::bc::Pattern<DIM> bcs;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
        bcs.add_initial_condition({id, {u0, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    }
    dyn.set_initial_conditions(bcs);
}


TEST_CASE("step advances a single time step") {
    TestFixture fix;
    fall_n::DynamicAnalysis<Policy> dyn(fix.model.get());
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    CHECK(dyn.current_time() == 0.0);

    bool ok = dyn.step();
    REQUIRE(ok);
    CHECK(dyn.current_time() > 0.0);
    CHECK(dyn.current_step() == 1);

    auto u = dyn.get_nodal_displacement(1);
    CHECK(std::abs(u[0]) > 1e-12);
}


TEST_CASE("step_n advances exactly n steps") {
    TestFixture fix;
    fall_n::DynamicAnalysis<Policy> dyn(fix.model.get());
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    auto verdict = dyn.step_n(10);
    CHECK(verdict == fall_n::solve::StepVerdict::Continue);
    CHECK(dyn.current_step() == 10);

    double expected_t = 10.0 * dt;
    CHECK(std::abs(dyn.current_time() - expected_t) < 1e-10);
}


TEST_CASE("step_to advances to the target time") {
    TestFixture fix;
    fall_n::DynamicAnalysis<Policy> dyn(fix.model.get());
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    double t_target = 0.5 * T_est;
    auto verdict = dyn.step_to(t_target);

    CHECK(verdict == fall_n::solve::StepVerdict::Continue);
    CHECK(dyn.current_time() >= t_target - 1e-10);

    // Non-zero displacement at half a period
    auto u = dyn.get_nodal_displacement(1);
    CHECK(std::abs(u[0]) > 1e-12);
}


TEST_CASE("step_to pauses at a breakpoint time and resumes") {
    TestFixture fix;
    fall_n::DynamicAnalysis<Policy> dyn(fix.model.get());
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    double t_pause = 0.25 * T_est;
    double t_final = T_est;

    auto dir = fall_n::solve::pause_at_times<
        fall_n::Model<Policy>>({t_pause});

    // Pauses at t_pause, before the final target
    auto v1 = dyn.step_to(t_final, dir);
    CHECK(v1 == fall_n::solve::StepVerdict::Pause);
    CHECK(dyn.current_time() >= t_pause - dt);
    CHECK(dyn.current_time() < t_final - dt);

    // Resumes to the final time; the breakpoint is consumed.
    auto v2 = dyn.step_to(t_final, dir);
    CHECK(v2 == fall_n::solve::StepVerdict::Continue);
    CHECK(dyn.current_time() >= t_final - 1e-10);
}


TEST_CASE("step_n pauses every n steps") {
    TestFixture fix;
    fall_n::DynamicAnalysis<Policy> dyn(fix.model.get());
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    auto dir = fall_n::solve::pause_every_n<
        fall_n::Model<Policy>>(5);

    // Pauses after 5 steps
    auto v1 = dyn.step_n(20, dir);
    CHECK(v1 == fall_n::solve::StepVerdict::Pause);
    CHECK(dyn.current_step() == 5);

    // Resuming for 20 more pauses again at step 10
    auto v2 = dyn.step_n(20, dir);
    CHECK(v2 == fall_n::solve::StepVerdict::Pause);
    CHECK(dyn.current_step() == 10);
}


TEST_CASE("pause_on pauses on a custom condition") {
    TestFixture fix;
    fall_n::DynamicAnalysis<Policy> dyn(fix.model.get());
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    // Pause when the displacement exceeds a threshold
    double threshold = 0.0008;
    auto dir = fall_n::solve::pause_on(
        [&dyn, threshold](const fall_n::solve::StepEvent&,
                          [[maybe_unused]] const fall_n::Model<Policy>&) {
            auto u = dyn.get_nodal_displacement(1);
            return std::abs(u[0]) > threshold;
        });

    fall_n::solve::StepDirector<fall_n::Model<Policy>> typed_dir = dir;
    auto v = dyn.step_to(T_est, typed_dir);
    CHECK(v == fall_n::solve::StepVerdict::Pause);

    auto u = dyn.get_nodal_displacement(1);
    CHECK(std::abs(u[0]) > threshold);
}


TEST_CASE("composed directors take the most restrictive verdict") {
    TestFixture fix;
    fall_n::DynamicAnalysis<Policy> dyn(fix.model.get());
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    using M = fall_n::Model<Policy>;

    // Director 1: pause at T/4
    auto d1 = fall_n::solve::pause_at_times<M>({0.25 * T_est});
    // Director 2: pause every 20 steps
    auto d2 = fall_n::solve::pause_every_n<M>(20);

    auto composed = fall_n::solve::compose<M>(d1, d2);

    // d1 fires first, around step 12-13.
    auto v = dyn.step_to(T_est, composed);
    CHECK(v == fall_n::solve::StepVerdict::Pause);
    CHECK(dyn.current_time() >= 0.25 * T_est - dt);
}


TEST_CASE("time step can be changed between steps") {
    TestFixture fix;
    fall_n::DynamicAnalysis<Policy> dyn(fix.model.get());
    apply_ic(dyn);

    double dt1 = T_est / 50.0;
    dyn.set_time_step(dt1);
    CHECK(std::abs(dyn.get_time_step() - dt1) < 1e-15);

    // A few steps at dt1
    dyn.step_n(5);
    double t_after_5 = dyn.current_time();

    // Halve the time step
    double dt2 = dt1 / 2.0;
    dyn.set_time_step(dt2);
    CHECK(std::abs(dyn.get_time_step() - dt2) < 1e-15);

    // Five more steps at dt2
    dyn.step_n(5);
    double t_after_10 = dyn.current_time();
    double advance = t_after_10 - t_after_5;

    // The time advance is about 5 * dt2.
    CHECK(std::abs(advance - 5.0 * dt2) < dt2 * 0.5);
}


TEST_CASE("step-by-step and batch solve agree") {
    double dt = T_est / 50.0;
    double t_final = 0.5 * T_est;

    // Batch solve
    TestFixture fix1;
    fall_n::DynamicAnalysis<Policy> dyn1(fix1.model.get());
    apply_ic(dyn1);
    dyn1.solve(t_final, dt);
    auto u_batch = dyn1.get_nodal_displacement(1);

    // step_to solve
    TestFixture fix2;
    fall_n::DynamicAnalysis<Policy> dyn2(fix2.model.get());
    apply_ic(dyn2);
    dyn2.set_time_step(dt);
    dyn2.step_to(t_final);
    auto u_step = dyn2.get_nodal_displacement(1);

    INFO("batch u_x = " << u_batch[0] << ", step_to u_x = " << u_step[0]);

    // The batch solve runs TSSolve, which calls TSStep in a loop with the
    // monitor registered. The step_to path calls TSStep itself with the
    // monitor also running, so post_step_ runs twice per step (monitor and
    // step()). The commit is idempotent, but the displacements may differ
    // slightly through the TS internal state.

    CHECK(std::abs(u_step[0]) > 1e-10);
    CHECK(std::abs(u_batch[0]) > 1e-10);

    // The two approaches are reasonably close.
    double rel_diff = std::abs(u_batch[0] - u_step[0]) /
                      std::max(std::abs(u_batch[0]), 1e-15);
    CHECK(rel_diff < 0.1);
}


TEST_CASE("stop_on director returns Stop") {
    TestFixture fix;
    fall_n::DynamicAnalysis<Policy> dyn(fix.model.get());
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    // Stop once the step number reaches 3
    auto dir = fall_n::solve::stop_on(
        []([[maybe_unused]] const fall_n::solve::StepEvent& ev,
           [[maybe_unused]] const fall_n::Model<Policy>&) {
            return ev.step >= 3;
        });

    fall_n::solve::StepDirector<fall_n::Model<Policy>> typed_dir = dir;
    auto v = dyn.step_to(T_est, typed_dir);
    CHECK(v == fall_n::solve::StepVerdict::Stop);
    CHECK(dyn.current_step() <= 3);
}


TEST_CASE("declared nonlinear solve profile reaches the TS SNES") {
    TestFixture fix;
    fall_n::DynamicAnalysis<Policy> dyn(fix.model.get());
    apply_ic(dyn);

    dyn.set_nonlinear_solve_profiles({
        fall_n::solve::NonlinearSolveProfile{
            .label = "dynamic_trust_region",
            .method_kind =
                fall_n::solve::NonlinearSolveMethodKind::newton_trust_region,
            .linesearch_kind = fall_n::solve::NonlinearLineSearchKind::none,
            .rtol = 1.0e-8,
            .atol = 1.0e-10,
            .stol = 1.0e-12,
            .max_iterations = 80,
            .max_function_evaluations = PETSC_DEFAULT,
            .ksp_type = KSPPREONLY,
            .pc_type = PCLU,
            .factor_solver_type = ""}});

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    REQUIRE(dyn.nonlinear_solve_profiles().size() == 1);
    CHECK(dyn.active_nonlinear_solve_profile().label == "dynamic_trust_region");

    bool ok = dyn.step();
    CHECK(ok);

    SNES snes{nullptr};
    FALL_N_PETSC_CHECK(TSGetSNES(dyn.get_ts(), &snes));
    REQUIRE(snes != nullptr);

    SNESType snes_type{nullptr};
    FALL_N_PETSC_CHECK(SNESGetType(snes, &snes_type));
    REQUIRE(snes_type != nullptr);
    CHECK(std::strcmp(snes_type, SNESNEWTONTR) == 0);
}
