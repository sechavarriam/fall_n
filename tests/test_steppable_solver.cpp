// Tests for the SteppableSolver interface of the nonlinear, dynamic and arc-length analyses.
//
//  Mesh: single hex8 element, unit cube [0,1]³, 8 nodes.
//  BCs: x=0 face clamped, x=1 face loaded.

#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
#include <array>

#include <petsc.h>

#include "doctest.h"

#include "tests/support/library.hh"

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
using LinA   = fall_n::LinearAnalysis<Policy, fall_n::kin::SmallStrain>;
using NLA    = fall_n::NonlinearAnalysis<Policy, fall_n::kin::SmallStrain>;
using NLA_TL = fall_n::NonlinearAnalysis<Policy, fall_n::kin::TotalLagrangian>;
using NLA_UL = fall_n::NonlinearAnalysis<Policy, fall_n::kin::UpdatedLagrangian>;
using ModelT = fall_n::Model<Policy, fall_n::kin::SmallStrain, NDOF>;
using ModelTL = fall_n::Model<Policy, fall_n::kin::TotalLagrangian, NDOF>;
using ModelUL = fall_n::Model<Policy, fall_n::kin::UpdatedLagrangian, NDOF>;
using DynA   = fall_n::DynamicAnalysis<Policy>;
using DynTL  = fall_n::DynamicAnalysis<Policy, fall_n::kin::TotalLagrangian>;
using ArcTL  = fall_n::solve::ArcLength<Policy, fall_n::kin::TotalLagrangian>;

using ContSmallElem = fall_n::elem::Continuum<Policy, NDOF, fall_n::kin::SmallStrain>;
using ContTLElem    = fall_n::elem::Continuum<Policy, NDOF, fall_n::kin::TotalLagrangian>;
using ContULElem    = fall_n::elem::Continuum<Policy, NDOF, fall_n::kin::UpdatedLagrangian>;
using BeamCRElem    = fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::Corotational>;
using BeamSRElem    = fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::SmallRotation>;
using ShellSRElem   = fall_n::elem::MITC4<>;
using ShellCRElem   = fall_n::elem::MITC4<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational>;
using BeamCRPolicy  = SingleElementPolicy<BeamCRElem>;
using BeamSRPolicy  = SingleElementPolicy<BeamSRElem>;
using ShellSRPolicy = SingleElementPolicy<ShellSRElem>;
using ShellCRPolicy = SingleElementPolicy<ShellCRElem>;
using BeamSRModel   = fall_n::Model<fall_n::mat::Timoshenko3D, fall_n::kin::beam::SmallRotation, 6, BeamSRPolicy>;
using BeamCRModel   = fall_n::Model<fall_n::mat::Timoshenko3D, fall_n::kin::beam::Corotational, 6, BeamCRPolicy>;
using ShellSRModel  = fall_n::Model<fall_n::mat::Shell3D, fall_n::kin::shell::SmallRotation, 6, ShellSRPolicy>;
using ShellCRModel  = fall_n::Model<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational, 6, ShellCRPolicy>;
using BeamSRLin     = fall_n::LinearAnalysis<fall_n::mat::Timoshenko3D, fall_n::kin::beam::SmallRotation, 6, BeamSRPolicy>;
using BeamCRNLA     = fall_n::NonlinearAnalysis<fall_n::mat::Timoshenko3D, fall_n::kin::beam::Corotational, 6, BeamCRPolicy>;
using ShellSRLin    = fall_n::LinearAnalysis<fall_n::mat::Shell3D, fall_n::kin::shell::SmallRotation, 6, ShellSRPolicy>;
using ShellCRNLA    = fall_n::NonlinearAnalysis<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational, 6, ShellCRPolicy>;

// The analyses hand PETSc pointers into themselves as callback contexts
// (SNES function/Jacobian, TS I2Function/I2Jacobian/monitor), so they are
// built in place and can be neither copied nor moved.
template <typename AnalysisT>
inline constexpr bool pinned_analysis_v =
    !std::is_copy_constructible_v<AnalysisT>
    && !std::is_copy_assignable_v<AnalysisT>
    && !std::is_move_constructible_v<AnalysisT>
    && !std::is_move_assignable_v<AnalysisT>;

static_assert(pinned_analysis_v<LinA>);
static_assert(pinned_analysis_v<NLA>);
static_assert(pinned_analysis_v<NLA_TL>);
static_assert(pinned_analysis_v<NLA_UL>);
static_assert(pinned_analysis_v<DynA>);
static_assert(pinned_analysis_v<DynTL>);
static_assert(pinned_analysis_v<BeamSRLin>);
static_assert(pinned_analysis_v<BeamCRNLA>);
static_assert(pinned_analysis_v<ShellSRLin>);
static_assert(pinned_analysis_v<ShellCRNLA>);

/// Create a fresh Model with unit cube, BCs, and forces.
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

/// Create a fixture for DynamicAnalysis (reuse from steppable_dynamic tests).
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

struct ArcFixture {
    fall_n::Domain<DIM>                               domain;
    fall_n::mat::ContinuumIsotropicElasticMaterial         mat_site{200.0, 0.3};
    fall_n::Material<Policy>                          mat{mat_site, fall_n::mat::ElasticUpdate{}};
    std::unique_ptr<ModelTL>                  model;

    ArcFixture() {
        create_unit_cube(domain);
        model = std::make_unique<ModelTL>(domain, mat);
        model->fix_x(0.0);
        model->setup();

        const double f_per_node = 1.0 / 4.0;
        for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
            model->add_load(id, f_per_node, 0.0, 0.0);
    }
};

// =============================================================================
//  SteppableSolver concept satisfaction (compile-time)
// =============================================================================

// The static_asserts carry these checks; each CHECK(true) marks a group that compiled.
TEST_CASE("solver, element and model types satisfy the audited concepts") {
    // NonlinearAnalysis
    static_assert(fall_n::solve::Steppable<NLA>,
        "NonlinearAnalysis must satisfy SteppableSolver");
    CHECK(true);

    // DynamicAnalysis
    static_assert(fall_n::solve::Steppable<DynA>,
        "DynamicAnalysis must satisfy SteppableSolver");
    CHECK(true);

    static_assert(fall_n::solve::AnalysisRouteTaggedSolver<LinA>);
    static_assert(fall_n::solve::AnalysisRouteTaggedSolver<NLA>);
    static_assert(fall_n::solve::AnalysisRouteTaggedSolver<NLA_TL>);
    static_assert(fall_n::solve::AnalysisRouteTaggedSolver<DynA>);
    static_assert(fall_n::solve::AnalysisRouteTaggedSolver<DynTL>);
    static_assert(fall_n::solve::AnalysisRouteTaggedSolver<ArcTL>);
    static_assert(fall_n::solve::solver_analysis_route_kind_v<LinA> ==
                  fall_n::solve::AnalysisRouteKind::linear_static);
    static_assert(fall_n::solve::solver_analysis_route_kind_v<NLA> ==
                  fall_n::solve::AnalysisRouteKind::nonlinear_incremental_newton);
    static_assert(fall_n::solve::solver_analysis_route_kind_v<DynTL> ==
                  fall_n::solve::AnalysisRouteKind::implicit_second_order_dynamics);
    static_assert(fall_n::solve::solver_analysis_route_kind_v<ArcTL> ==
                  fall_n::solve::AnalysisRouteKind::arc_length_continuation);
    static_assert(fall_n::solve::solver_analysis_route_audit_scope_v<NLA_TL>.supports_checkpoint_restart);
    static_assert(!fall_n::solve::solver_analysis_route_audit_scope_v<ArcTL>.supports_checkpoint_restart);
    // Analysis solvers expose audited route tags.
    CHECK(true);
}

// =============================================================================
//  NL begin_incremental + step(), single-step advance
// =============================================================================

TEST_CASE("nonlinear analysis advances one step at a time") {
    NLFixture f;
    NLA nl{f.model.get()};

    nl.begin_incremental(5);  // 5 steps → dp = 0.2

    bool ok = nl.step();
    CHECK(ok);
    CHECK(nl.num_steps() == 1);
    CHECK(std::abs(nl.time() - 0.2) < 1e-12);

    ok = nl.step();
    CHECK(ok);
    CHECK(nl.num_steps() == 2);
    CHECK(std::abs(nl.time() - 0.4) < 1e-12);
}

// =============================================================================
//  NL step_n(n)
// =============================================================================

TEST_CASE("nonlinear analysis step_n advances n increments") {
    NLFixture f;
    NLA nl{f.model.get()};

    nl.begin_incremental(10);  // dp = 0.1

    auto verdict = nl.step_n(5);
    CHECK(verdict == fall_n::solve::StepVerdict::proceed);
    CHECK(nl.num_steps() == 5);
    CHECK(std::abs(nl.time() - 0.5) < 1e-12);

    verdict = nl.step_n(5);
    CHECK(verdict == fall_n::solve::StepVerdict::proceed);
    CHECK(nl.num_steps() == 10);
    CHECK(std::abs(nl.time() - 1.0) < 1e-12);
}

// =============================================================================
//  NL step_to(p)
// =============================================================================

TEST_CASE("nonlinear analysis step_to advances to a control parameter") {
    NLFixture f;
    NLA nl{f.model.get()};

    nl.begin_incremental(10);  // dp = 0.1

    auto verdict = nl.step_to(0.3);
    CHECK(verdict == fall_n::solve::StepVerdict::proceed);
    CHECK(nl.num_steps() == 3);
    CHECK(std::abs(nl.time() - 0.3) < 1e-12);

    verdict = nl.step_to(1.0);
    CHECK(verdict == fall_n::solve::StepVerdict::proceed);
    CHECK(nl.num_steps() == 10);
    CHECK(std::abs(nl.time() - 1.0) < 1e-12);
}

// =============================================================================
//  NL step_to + pause_at_times
// =============================================================================

TEST_CASE("nonlinear analysis pauses at requested times") {
    NLFixture f;
    NLA nl{f.model.get()};

    nl.begin_incremental(10);  // dp = 0.1

    // Pause at p = 0.3 and p = 0.7
    auto dir = fall_n::solve::pause_at<ModelT>({0.3, 0.7});

    auto verdict = nl.step_to(1.0, dir);
    CHECK(verdict == fall_n::solve::StepVerdict::pause);
    CHECK(std::abs(nl.time() - 0.3) < 1e-12);

    // Resume
    verdict = nl.step_to(1.0, dir);
    CHECK(verdict == fall_n::solve::StepVerdict::pause);
    CHECK(std::abs(nl.time() - 0.7) < 1e-12);

    // Resume to completion
    verdict = nl.step_to(1.0, dir);
    CHECK(verdict == fall_n::solve::StepVerdict::proceed);
    CHECK(std::abs(nl.time() - 1.0) < 1e-12);
}

// =============================================================================
//  NL step_to + pause_on (custom condition)
// =============================================================================

TEST_CASE("nonlinear analysis pauses on a custom condition") {
    NLFixture f;
    NLA nl{f.model.get()};

    nl.begin_incremental(10);  // dp = 0.1

    // Pause when step count reaches 4
    auto dir = fall_n::solve::pause_on(
        [](const fall_n::solve::StepEvent& ev, [[maybe_unused]] const ModelT&) {
            return ev.step >= 4;
        });

    auto verdict = nl.step_to(1.0, dir);
    CHECK(verdict == fall_n::solve::StepVerdict::pause);
    CHECK(nl.num_steps() == 4);
}

// =============================================================================
//  NL set_increment_size, runtime dp change
// =============================================================================

TEST_CASE("nonlinear analysis increment size changes at runtime") {
    NLFixture f;
    NLA nl{f.model.get()};

    nl.begin_incremental(10);  // dp = 0.1
    CHECK(std::abs(nl.time_step() - 0.1) < 1e-14);

    // Take 2 steps at dp = 0.1  →  p = 0.2
    nl.step_n(2);

    // Change to dp = 0.2
    nl.set_time_step(0.2);
    CHECK(std::abs(nl.time_step() - 0.2) < 1e-14);

    // Take 1 step at dp = 0.2  →  p = 0.4
    nl.step();
    CHECK(std::abs(nl.time() - 0.4) < 1e-12);
    CHECK(nl.num_steps() == 3);
}

TEST_CASE("nonlinear analysis step_to clamps the target under a large increment") {
    NLFixture f;
    NLA nl{f.model.get()};

    nl.begin_incremental(10);  // nominal dp = 0.1
    nl.set_time_step(0.25);

    const auto verdict = nl.step_to(0.3);
    CHECK(verdict == fall_n::solve::StepVerdict::proceed);
    // No overshoot of the requested target, in as many logical steps as needed.
    CHECK(std::abs(nl.time() - 0.3) < 1e-12);
    CHECK(nl.num_steps() == 2);
}

// =============================================================================
//  NL equivalence, step-by-step vs solve_incremental
// =============================================================================

TEST_CASE("step-by-step nonlinear analysis matches solve_incremental") {
    const int N = 5;

    // ── Batch solve ─────────────────────────────────────────────
    NLFixture f1;
    NLA nl1{f1.model.get()};
    bool ok1 = nl1.solve_incremental(N);
    CHECK(ok1);

    PetscReal norm1;
    VecNorm(f1.model->displacement(), NORM_2, &norm1);

    // ── Step-by-step solve ──────────────────────────────────────
    NLFixture f2;
    NLA nl2{f2.model.get()};
    nl2.begin_incremental(N);
    for (int i = 0; i < N; ++i) {
        bool ok = nl2.step();
        INFO("step " << i + 1);
        CHECK(ok);
    }

    PetscReal norm2;
    VecNorm(f2.model->displacement(), NORM_2, &norm2);

    double diff = std::abs(norm1 - norm2);
    INFO("batch norm = " << norm1 << ", step norm = " << norm2 << ", diff = " << diff);
    CHECK(diff < 1e-10);
}

// =============================================================================
//  NL get_analysis_state
// =============================================================================

TEST_CASE("nonlinear analysis state snapshot") {
    NLFixture f;
    NLA nl{f.model.get()};

    nl.begin_incremental(5);
    nl.step_n(3);

    auto state = nl.handoff();
    REQUIRE(state.displacement != nullptr);
    // Static analysis: no velocity
    CHECK(state.velocity == nullptr);
    CHECK(std::abs(state.time - 0.6) < 1e-12);
    CHECK(state.step == 3);

    PetscReal norm;
    VecNorm(state.displacement, NORM_2, &norm);
    CHECK(norm > 1e-12);
}

// =============================================================================
//  Dynamic get_analysis_state
// =============================================================================

TEST_CASE("dynamic analysis state snapshot") {
    DynFixture f;
    using DynA = fall_n::DynamicAnalysis<Policy>;
    DynA dyn{f.model.get()};

    // Apply a small initial displacement
    DM dm = f.model->dm();
    Vec u_local;
    DMGetLocalVector(dm, &u_local);
    VecSet(u_local, 0.0);

    // Push node 1 in x
    auto& node1 = f.domain.node(1);
    auto idx = node1.dofs();
    double val = 0.001;
    VecSetValue(u_local, idx[0], val, INSERT_VALUES);
    VecAssemblyBegin(u_local); VecAssemblyEnd(u_local);

    Vec u_global;
    DMCreateGlobalVector(dm, &u_global);
    VecSet(u_global, 0.0);
    DMLocalToGlobal(dm, u_local, INSERT_VALUES, u_global);
    DMRestoreLocalVector(dm, &u_local);

    dyn.set_initial_displacement(u_global);
    VecDestroy(&u_global);

    // Step a few times
    dyn.step_n(3);

    auto state = dyn.handoff();
    CHECK(state.displacement != nullptr);
    // Dynamic analysis: velocity is present
    CHECK(state.velocity != nullptr);
    CHECK(state.step == 3);
    CHECK(state.time > 0.0);
}

// =============================================================================
//  Arc-length continuation hooks
// =============================================================================

TEST_CASE("arc-length solver runs its residual and Jacobian hooks") {
    ArcFixture f;
    ArcTL arc{f.model.get()};
    arc.set_arc_length(1.0e-3);
    arc.set_psi(1.0);
    arc.set_max_iterations(20);
    arc.set_tolerances(1.0e-8, 1.0e-10);

    int local_residual_calls = 0;
    int global_residual_calls = 0;
    int jacobian_calls = 0;

    arc.set_residual_hook(
        [&](Vec, Vec, DM) { ++local_residual_calls; });
    arc.set_global_hook(
        [&](Vec, Vec, DM) { ++global_residual_calls; });
    arc.set_jacobian_hook(
        [&](Vec, Mat, DM) { ++jacobian_calls; });

    const auto result = arc.step();
    // The step converges on the elastic TL cube and advances the load parameter.
    CHECK(result.converged);
    CHECK(std::abs(result.lambda) > 0.0);
    // The local residual, global residual and Jacobian hooks all run.
    CHECK(local_residual_calls > 0);
    CHECK(global_residual_calls > 0);
    CHECK(jacobian_calls > 0);
}
