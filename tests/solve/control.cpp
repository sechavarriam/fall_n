// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the injectable incremental control schemes of NonlinearAnalysis: load control,
// displacement control, custom control, the small-residual acceptance policy and the
// trial residual and tangent evaluation API.

#include <cmath>
#include <vector>
#include <array>
#include <cstddef>
#include <ranges>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/io/query.hh>

// ── Constants ─────────────────────────────────────────────────────────────────

static constexpr std::size_t dim = 3;

// ── Helper: create a single-hex unit cube domain ──────────────────────────────

static void create_unit_cube(fall_n::Domain<dim>& D)
{
    D.reserve_nodes(8);
    D.add_node(0, 0.0, 0.0, 0.0);
    D.add_node(1, 1.0, 0.0, 0.0);
    D.add_node(2, 0.0, 1.0, 0.0);
    D.add_node(3, 1.0, 1.0, 0.0);
    D.add_node(4, 0.0, 0.0, 1.0);
    D.add_node(5, 1.0, 0.0, 1.0);
    D.add_node(6, 0.0, 1.0, 1.0);
    D.add_node(7, 1.0, 1.0, 1.0);

    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    D.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                   conn.data());
    D.build();
}

using Space = fall_n::mat::Solid3D;

// =============================================================================
//  LoadControl
// =============================================================================

TEST_CASE("default load control solves the load steps")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D elastic{200.0, 0.3};
    fall_n::Material<Space> mat{elastic};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    const double f_per_node = 1.0 / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.add_load(id, f_per_node, 0.0, 0.0);

    fall_n::NonlinearAnalysis nl{M};

    // The overload without a scheme uses pure load scaling.
    bool ok = nl.solve_incremental({.count = 3});
    CHECK(ok);

    PetscReal norm;
    VecNorm(M.displacement(), NORM_2, &norm);
    CHECK(norm > 1e-12);
}

TEST_CASE("explicit load control solves the load steps")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D elastic{200.0, 0.3};
    fall_n::Material<Space> mat{elastic};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    const double f_per_node = 1.0 / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.add_load(id, f_per_node, 0.0, 0.0);

    fall_n::NonlinearAnalysis nl{M};

    bool ok = nl.solve_incremental({.count = 3, .max_bisections = 4}, fall_n::solve::LoadControl{});
    CHECK(ok);

    PetscReal norm;
    VecNorm(M.displacement(), NORM_2, &norm);
    CHECK(norm > 1e-12);
}

// =============================================================================
//  DisplacementControl
// =============================================================================

TEST_CASE("the step notifications of a nonlinear analysis have their own switch")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D elastic{200.0, 0.3};
    fall_n::Material<Space> mat{elastic};
    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.prescribe(1, 0, 0.0);
    M.setup();

    fall_n::NonlinearAnalysis nl{M};
    nl.set_log(fall_n::solve::Trace::off);
    int calls = 0;
    nl.set_step_callback([&](int /*step*/, double /*p*/, const auto& /*model*/) { ++calls; });

    // The commit rule does not silence the callback: a step under the manual rule notifies,
    // with its solution as the trial state of the model.
    nl.set_commit_rule(fall_n::solve::CommitRule::manual);
    nl.begin_incremental({.count = 4},
                         fall_n::solve::DisplacementControl{{.node = 1, .dof = 0, .value = 0.005}});
    REQUIRE(nl.step());
    CHECK(calls == 1);

    // The switch does.
    nl.set_notifications(fall_n::solve::Notification::off);
    REQUIRE(nl.step());
    CHECK(calls == 1);
    nl.set_notifications(fall_n::solve::Notification::on);
    REQUIRE(nl.step());
    CHECK(calls == 2);
}

TEST_CASE("displacement control on a single dof")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D elastic{200.0, 0.3};
    fall_n::Material<Space> mat{elastic};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};

    // Fix left face (x = 0)
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});

    // Pre-constrain the controlled DOF (node 1, dof 0 = x-direction)
    // with initial value 0.0 — the actual value is set by the scheme.
    M.prescribe(1, 0, 0.0);

    M.setup();

    // No external forces — pure displacement control
    fall_n::NonlinearAnalysis nl{M};

    const double target_disp = 0.005;
    std::vector<double> state_mismatch;
    nl.set_step_callback([&](int /*step*/, double p, const auto& model) {
        // At every converged step the imposed value and the total state
        // follow the incremental target.
        const double expected = p * target_disp;
        const double imposed = model.prescribed_value(1, 0);
        const double total_state = fall_n::io::nodal_dof_value(model, model.displacement(), 1, 0);
        state_mismatch.push_back(std::abs(imposed - total_state));
        CHECK(std::abs(imposed - expected) < 1e-10);
        CHECK(std::abs(total_state - expected) < 1e-10);
    });
    bool ok = nl.solve_incremental(
        {.count = 5, .max_bisections = 4},
        fall_n::solve::DisplacementControl{{.node = 1, .dof = 0, .value = target_disp}});
    CHECK(ok);

    // The state is non-trivial under displacement control.
    PetscReal norm;
    VecNorm(M.displacement(), NORM_2, &norm);
    CHECK(norm > 1e-14);

    // The imposed solution holds the target displacement.
    const PetscScalar* vals;
    VecGetArrayRead(M.prescribed(), &vals);

    const auto dof_idx = M.node(1).dofs();
    double imposed_x = std::abs(vals[dof_idx[0]]);

    VecRestoreArrayRead(M.prescribed(), &vals);

    CHECK(std::abs(imposed_x - target_disp) < 1e-10);

    // The committed total state matches the imposed displacement.
    const double total_state_x = fall_n::io::nodal_dof_value(M, M.displacement(), 1, 0);
    CHECK(std::abs(total_state_x - target_disp) < 1e-10);
    // The step callback ran, and every converged step kept the imposed and
    // total constrained state aligned.
    CHECK(!state_mismatch.empty());
    CHECK(std::ranges::all_of(state_mismatch, [](double err) { return err < 1e-10; }));
}

TEST_CASE("displacement control on several dofs")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D elastic{200.0, 0.3};
    fall_n::Material<Space> mat{elastic};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};

    // Fix left face
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});

    // Pre-constrain the controlled DOFs
    M.prescribe(1, 0, 0.0);
    M.prescribe(3, 0, 0.0);

    M.setup();

    const double target = 0.003;
    fall_n::solve::DisplacementControl dc{{{1, 0, target}, {3, 0, target}}};

    fall_n::NonlinearAnalysis nl{M};
    bool ok = nl.solve_incremental({.count = 4, .max_bisections = 4}, dc);
    CHECK(ok);

    PetscReal norm;
    VecNorm(M.displacement(), NORM_2, &norm);
    CHECK(norm > 1e-14);
}

TEST_CASE("a constrained dof removes one PETSc global unknown")
{
    fall_n::Domain<dim> D_ref;
    create_unit_cube(D_ref);
    fall_n::mat::LinearElastic3D elastic{200.0, 0.3};
    fall_n::Material<Space> mat{elastic};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M_ref{D_ref, mat};
    M_ref.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M_ref.setup();

    Vec u_ref = nullptr;
    DMCreateGlobalVector(M_ref.dm(), &u_ref);
    PetscInt n_ref = 0;
    VecGetSize(u_ref, &n_ref);
    VecDestroy(&u_ref);

    fall_n::Domain<dim> D_ctrl;
    create_unit_cube(D_ctrl);
    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M_ctrl{D_ctrl, mat};
    M_ctrl.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M_ctrl.prescribe(1, 0, 0.0);
    M_ctrl.setup();

    Vec u_ctrl = nullptr;
    DMCreateGlobalVector(M_ctrl.dm(), &u_ctrl);
    PetscInt n_ctrl = 0;
    VecGetSize(u_ctrl, &n_ctrl);
    VecDestroy(&u_ctrl);

    CHECK(n_ref - n_ctrl == 1);
}

TEST_CASE("batched imposed-value edits are visible after one finalization")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D elastic{200.0, 0.3};
    fall_n::Material<Space> mat{elastic};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.prescribe(1, 0, 0.0);
    M.prescribe(3, 0, 0.0);
    M.setup();

    M.queue_prescribed(1, 0, 0.0015);
    M.queue_prescribed(3, 0, 0.0025);
    M.flush_prescribed();

    const auto imposed_1 = fall_n::io::nodal_dof_value(M, M.prescribed(), 1, 0);
    const auto imposed_3 = fall_n::io::nodal_dof_value(M, M.prescribed(), 3, 0);

    CHECK(std::abs(imposed_1 - 0.0015) < 1e-12);
    CHECK(std::abs(imposed_3 - 0.0025) < 1e-12);
}

// =============================================================================
//  CustomControl via make_control (lambda)
// =============================================================================

TEST_CASE("custom control from a lambda")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D elastic{200.0, 0.3};
    fall_n::Material<Space> mat{elastic};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    const double f_per_node = 1.0 / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.add_load(id, f_per_node, 0.0, 0.0);

    fall_n::NonlinearAnalysis nl{M};

    // Custom: sqrt ramping of the load
    auto scheme = fall_n::solve::make_control(
        [](double p, auto* model) { model->set_load_factor(std::sqrt(p)); });

    bool ok = nl.solve_incremental({.count = 5, .max_bisections = 4}, scheme);
    CHECK(ok);

    PetscReal norm;
    VecNorm(M.displacement(), NORM_2, &norm);
    CHECK(norm > 1e-12);
}

// =============================================================================
//  Typed small-residual acceptance policy
// =============================================================================

TEST_CASE("small-residual acceptance policy")
{
    auto profile = fall_n::solve::Profile::newton_backtracking();
    profile.atol = 1.0e-10;
    profile.acceptance = {.atol = 0.0,
                          .atol_factor = 100.0,
                          .admitted = {.line_search = true, .tr_delta = false, .dtol = false}};

    // A line-search divergence with a tiny ||F|| is accepted as an override,
    // with the threshold resolved from the profile atol.
    const auto accepted = profile.assess(SNES_DIVERGED_LINE_SEARCH, 4.0e-9);
    CHECK(accepted.accepted);
    CHECK(accepted.by_residual);
    CHECK(std::abs(accepted.residual_limit - 1.0e-8) < 1.0e-18);

    // Unlisted negative SNES reasons are not accepted.
    const auto rejected = profile.assess(SNES_DIVERGED_DTOL, 4.0e-9);
    CHECK(!rejected.accepted);

    // Large residuals are still rejected.
    const auto rejected_large = profile.assess(SNES_DIVERGED_LINE_SEARCH, 1.0e-4);
    CHECK(!rejected_large.accepted);

    // A stop by the size of the step is a positive reason that says nothing of the residual: it
    // needs its flag and a small residual.
    CHECK(!fall_n::solve::Profile{}.assess(SNES_CONVERGED_SNORM_RELATIVE, 0.0).accepted);
    CHECK(!profile.assess(SNES_CONVERGED_SNORM_RELATIVE, 4.0e-9).accepted);
    profile.acceptance.admitted.step_size = true;
    const auto small_step = profile.assess(SNES_CONVERGED_SNORM_RELATIVE, 4.0e-9);
    CHECK(small_step.accepted);
    CHECK(small_step.by_residual);
    CHECK(!profile.assess(SNES_CONVERGED_SNORM_RELATIVE, 1.0e-4).accepted);

    // The other positive reasons are those of a residual within its tolerances.
    const auto converged = profile.assess(SNES_CONVERGED_FNORM_RELATIVE, 1.0);
    CHECK(converged.accepted);
    CHECK(!converged.by_residual);
}

TEST_CASE("a solve that stops by the size of its step is not accepted by itself")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);
    using Solid = fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>;
    fall_n::Model<Solid> M{
        D, fall_n::mat::J2Plasticity<Space>{{.E = 200.0, .nu = 0.3, .sigma_y = 0.25, .H = 10.0}}};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
        M.add_load(id, 0.1, 0.0, 0.0); // a traction of 0.4, past the yield stress
    }

    // Any step is small next to 10³ times the solution, so the solve stops at its first one.
    fall_n::solve::Profile stalled;
    stalled.label = "stalled";
    stalled.atol = 1.0e-30;
    stalled.rtol = 1.0e-30;
    stalled.step_rtol = 1.0e3;

    fall_n::NonlinearAnalysis nl{M};
    nl.set_profiles({stalled});
    CHECK_FALSE(nl.solve());
    CHECK(nl.report().last.reason == static_cast<int>(SNES_CONVERGED_SNORM_RELATIVE));
    CHECK(nl.report().last.residual_norm > 1.0e-6);
    PetscReal norm = 1.0;
    REQUIRE(VecNorm(M.displacement(), NORM_2, &norm) == PETSC_SUCCESS);
    CHECK(norm == 0.0); // nothing was committed

    // The next profile of the list takes the step.
    nl.set_profiles({stalled, fall_n::solve::Profile{}});
    CHECK(nl.solve_incremental({.count = 2, .max_bisections = 0}));
    CHECK(nl.report().num_attempts == 2);
    CHECK(nl.report().num_failures == 0);

    // A limit that the residual meets accepts the stop.
    stalled.acceptance = {.atol = 1.0e3, .admitted = {.step_size = true}};
    nl.set_profiles({stalled});
    CHECK(nl.solve());
    CHECK(nl.report().by_residual);
    CHECK(nl.report().residual_limit == 1.0e3);
}

// =============================================================================
//  Trial residual/tangent evaluation API
// =============================================================================

TEST_CASE("trial residual and tangent evaluation")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D elastic{200.0, 0.3};
    fall_n::Material<Space> mat{elastic};

    fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    const double f_per_node = 1.0 / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.add_load(id, f_per_node, 0.0, 0.0);

    fall_n::NonlinearAnalysis nl{M};
    nl.begin_incremental({.count = 4, .max_bisections = 2}, fall_n::solve::LoadControl{});

    auto trial_u = nl.copy_solution();
    auto residual = nl.make_vector();
    auto tangent = nl.make_K_T();

    nl.apply_control(0.5);
    nl.assemble_residual(trial_u, residual);
    nl.assemble_K_T(trial_u, tangent.get());

    PetscReal residual_norm = 0.0;
    PetscReal tangent_norm = 0.0;
    VecNorm(residual.get(), NORM_2, &residual_norm);
    MatNorm(tangent.get(), NORM_FROBENIUS, &tangent_norm);

    // The residual sees the applied half-load and the tangent assembles
    // through the same DMPlex algebra.
    CHECK(residual_norm > 1.0e-12);
    CHECK(tangent_norm > 1.0e-12);
    // Trial evaluation does not advance the incremental clock.
    CHECK(std::abs(nl.time()) < 1.0e-14);
}

// =============================================================================
//  Concept satisfaction (compile-time checks)
// =============================================================================

TEST_CASE("control schemes satisfy the incremental control concept")
{
    using ModelType = fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>>;

    // LoadControl
    static_assert(fall_n::solve::Control<fall_n::solve::LoadControl, ModelType>,
                  "LoadControl must satisfy Control");

    // DisplacementControl
    static_assert(fall_n::solve::Control<fall_n::solve::DisplacementControl, ModelType>,
                  "DisplacementControl must satisfy Control");

    // CustomControl with lambda
    auto lam = [](double, fall_n::petsc::Unknowns, fall_n::petsc::Unknowns, auto*) {};
    using CC = fall_n::solve::CustomControl<decltype(lam)>;
    static_assert(fall_n::solve::Control<CC, ModelType>,
                  "CustomControl<lambda> must satisfy Control");

    // One runtime marker per static_assert above.
    CHECK(true);
    CHECK(true);
    CHECK(true);
}
