// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the single-step control API of DynamicAnalysis and the step directors on one hex8 element.
//
// Mesh: single hex8 element, unit cube [0,1]³, 8 nodes.
// BCs: x=0 face clamped, x=1 face free with an initial displacement.

#include <cmath>
#include <numbers>
#include <cstring>
#include <memory>
#include <vector>
#include <array>
#include <algorithm>
#include <cstddef>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/io/query.hh>
#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/solve/StepDirector.hh>

// ── Constants ─────────────────────────────────────────────────────────────────

static constexpr std::size_t dim = 3;

static constexpr double E_mod = 1000.0;
static constexpr double nu = 0.0;
static constexpr double rho = 1.0;

static const double omega_est = std::numbers::pi / 2.0 * std::sqrt(E_mod / rho);
static const double T_est = 2.0 * std::numbers::pi / omega_est;

// ── Helpers ───────────────────────────────────────────────────────────────────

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

/// Unit-cube model with clamped x=0 face and density, ready for a DynamicAnalysis.
struct TestFixture {
    fall_n::Domain<dim> domain;
    fall_n::mat::LinearElastic3D mat_site{E_mod, nu};
    fall_n::Material<Space> mat{mat_site};
    std::unique_ptr<fall_n::Model<fall_n::elem::Continuum<Space>>> model;

    TestFixture()
    {
        create_unit_cube(domain);
        model = std::make_unique<fall_n::Model<fall_n::elem::Continuum<Space>>>(domain, mat);
        model->fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        model->setup();
        model->set_density(rho);
    }
};

static constexpr double u0 = 0.001;

static void apply_ic(fall_n::DynamicAnalysis<fall_n::Model<fall_n::elem::Continuum<Space>>>& dyn)
{
    fall_n::bc::Pattern<dim> bcs;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
        bcs.add_initial_condition({id, {u0, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    }
    dyn.model().set_pattern(bcs);
}

namespace {

/// The degrees of freedom of one node in the accepted displacement of a model, prescribed
/// values included.
template <typename ModelType>
std::vector<double> nodal_displacement(const ModelType& model, std::size_t node_id)
{
    const std::size_t count = model.domain().node(node_id).num_dofs();
    std::vector<double> values(count);
    for (std::size_t dof = 0; dof < count; ++dof) {
        values[dof] = fall_n::io::nodal_dof_value(model, model.displacement(), node_id, dof);
    }
    return values;
}

} // namespace

TEST_CASE("step advances a single time step")
{
    TestFixture fix;
    fall_n::DynamicAnalysis dyn(*fix.model);
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    CHECK(dyn.time() == 0.0);

    bool ok = dyn.step();
    REQUIRE(ok);
    CHECK(dyn.time() > 0.0);
    CHECK(dyn.num_steps() == 1);

    auto u = nodal_displacement(dyn.model(), 1);
    CHECK(std::abs(u[0]) > 1e-12);
}

TEST_CASE("step_n advances exactly n steps")
{
    TestFixture fix;
    fall_n::DynamicAnalysis dyn(*fix.model);
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    auto verdict = dyn.step_n(10);
    CHECK(verdict == fall_n::solve::StepVerdict::proceed);
    CHECK(dyn.num_steps() == 10);

    double expected_t = 10.0 * dt;
    CHECK(std::abs(dyn.time() - expected_t) < 1e-10);
}

TEST_CASE("step_until advances to the target time")
{
    TestFixture fix;
    fall_n::DynamicAnalysis dyn(*fix.model);
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    double t_target = 0.5 * T_est;
    auto verdict = dyn.step_until(t_target);

    CHECK(verdict == fall_n::solve::StepVerdict::proceed);
    CHECK(dyn.time() >= t_target - 1e-10);

    // Non-zero displacement at half a period
    auto u = nodal_displacement(dyn.model(), 1);
    CHECK(std::abs(u[0]) > 1e-12);
}

TEST_CASE("step_until pauses at a breakpoint time and resumes")
{
    TestFixture fix;
    fall_n::DynamicAnalysis dyn(*fix.model);
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    double t_pause = 0.25 * T_est;
    double t_final = T_est;

    auto dir = fall_n::solve::pause_at<fall_n::Model<fall_n::elem::Continuum<Space>>>({t_pause});

    // Pauses at t_pause, before the final target
    auto first = dyn.step_until(t_final, dir);
    CHECK(first == fall_n::solve::StepVerdict::pause);
    CHECK(dyn.time() >= t_pause - dt);
    CHECK(dyn.time() < t_final - dt);

    // Resumes to the final time; the breakpoint is consumed.
    auto second = dyn.step_until(t_final, dir);
    CHECK(second == fall_n::solve::StepVerdict::proceed);
    CHECK(dyn.time() >= t_final - 1e-10);
}

TEST_CASE("step_n pauses every n steps")
{
    TestFixture fix;
    fall_n::DynamicAnalysis dyn(*fix.model);
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    auto dir = fall_n::solve::pause_every<fall_n::Model<fall_n::elem::Continuum<Space>>>(5);

    // Pauses after 5 steps
    auto first = dyn.step_n(20, dir);
    CHECK(first == fall_n::solve::StepVerdict::pause);
    CHECK(dyn.num_steps() == 5);

    // Resuming for 20 more pauses again at step 10
    auto second = dyn.step_n(20, dir);
    CHECK(second == fall_n::solve::StepVerdict::pause);
    CHECK(dyn.num_steps() == 10);
}

TEST_CASE("pause_on pauses on a custom condition")
{
    TestFixture fix;
    fall_n::DynamicAnalysis dyn(*fix.model);
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    // Pause when the displacement exceeds a threshold
    double threshold = 0.0008;
    auto dir = fall_n::solve::pause_on(
        [&dyn, threshold](const fall_n::solve::StepEvent&,
                          [[maybe_unused]] const fall_n::Model<fall_n::elem::Continuum<Space>>&) {
            auto u = nodal_displacement(dyn.model(), 1);
            return std::abs(u[0]) > threshold;
        });

    fall_n::solve::StepDirector<fall_n::Model<fall_n::elem::Continuum<Space>>> typed_dir = dir;
    auto v = dyn.step_until(T_est, typed_dir);
    CHECK(v == fall_n::solve::StepVerdict::pause);

    auto u = nodal_displacement(dyn.model(), 1);
    CHECK(std::abs(u[0]) > threshold);
}

TEST_CASE("composed directors take the most restrictive verdict")
{
    TestFixture fix;
    fall_n::DynamicAnalysis dyn(*fix.model);
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    using M = fall_n::Model<fall_n::elem::Continuum<Space>>;

    // Director 1: pause at T/4
    auto d1 = fall_n::solve::pause_at<M>({0.25 * T_est});
    // Director 2: pause every 20 steps
    auto d2 = fall_n::solve::pause_every<M>(20);

    auto composed = fall_n::solve::compose<M>(d1, d2);

    // d1 fires first, around step 12-13.
    auto v = dyn.step_until(T_est, composed);
    CHECK(v == fall_n::solve::StepVerdict::pause);
    CHECK(dyn.time() >= 0.25 * T_est - dt);
}

TEST_CASE("time step can be changed between steps")
{
    TestFixture fix;
    fall_n::DynamicAnalysis dyn(*fix.model);
    apply_ic(dyn);

    double dt1 = T_est / 50.0;
    dyn.set_time_step(dt1);
    CHECK(std::abs(dyn.time_step() - dt1) < 1e-15);

    // A few steps at dt1
    dyn.step_n(5);
    double t_after_5 = dyn.time();

    // Halve the time step
    double dt2 = dt1 / 2.0;
    dyn.set_time_step(dt2);
    CHECK(std::abs(dyn.time_step() - dt2) < 1e-15);

    // Five more steps at dt2
    dyn.step_n(5);
    double t_after_10 = dyn.time();
    double advance = t_after_10 - t_after_5;

    // The time advance is about 5 * dt2.
    CHECK(std::abs(advance - 5.0 * dt2) < dt2 * 0.5);
}

TEST_CASE("step-by-step and batch solve agree")
{
    double dt = T_est / 50.0;
    double t_final = 0.5 * T_est;

    // Batch solve
    TestFixture fix1;
    fall_n::DynamicAnalysis dyn1(*fix1.model);
    apply_ic(dyn1);
    dyn1.solve({.end = t_final, .dt = dt});
    auto u_batch = nodal_displacement(dyn1.model(), 1);

    // step_until solve
    TestFixture fix2;
    fall_n::DynamicAnalysis dyn2(*fix2.model);
    apply_ic(dyn2);
    dyn2.set_time_step(dt);
    dyn2.step_until(t_final);
    auto u_step = nodal_displacement(dyn2.model(), 1);

    INFO("batch u_x = " << u_batch[0] << ", step_until u_x = " << u_step[0]);

    // The batch solve runs TSSolve, which calls TSStep in a loop with the
    // monitor registered. The step_until path calls TSStep itself with the
    // monitor also running, so post_step_ runs twice per step (monitor and
    // step()). The commit is idempotent, but the displacements may differ
    // slightly through the TS internal state.

    CHECK(std::abs(u_step[0]) > 1e-10);
    CHECK(std::abs(u_batch[0]) > 1e-10);

    // The two approaches are reasonably close.
    double rel_diff = std::abs(u_batch[0] - u_step[0]) / std::max(std::abs(u_batch[0]), 1e-15);
    CHECK(rel_diff < 0.1);
}

TEST_CASE("stop_on director returns Stop")
{
    TestFixture fix;
    fall_n::DynamicAnalysis dyn(*fix.model);
    apply_ic(dyn);

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    // Stop once the step number reaches 3
    auto dir = fall_n::solve::stop_on(
        []([[maybe_unused]] const fall_n::solve::StepEvent& ev,
           [[maybe_unused]] const fall_n::Model<fall_n::elem::Continuum<Space>>&) {
            return ev.step >= 3;
        });

    fall_n::solve::StepDirector<fall_n::Model<fall_n::elem::Continuum<Space>>> typed_dir = dir;
    auto v = dyn.step_until(T_est, typed_dir);
    CHECK(v == fall_n::solve::StepVerdict::stop);
    CHECK(dyn.num_steps() <= 3);
}

TEST_CASE("declared nonlinear solve profile reaches the TS SNES")
{
    TestFixture fix;
    fall_n::DynamicAnalysis dyn(*fix.model);
    apply_ic(dyn);

    dyn.set_profiles({fall_n::solve::Profile{.label = "dynamic_trust_region",
                                             .method = fall_n::solve::Method::trust_region,
                                             .line_search = fall_n::solve::LineSearch::none,
                                             .rtol = 1.0e-8,
                                             .atol = 1.0e-10,
                                             .step_rtol = 1.0e-12,
                                             .max_iter = 80,
                                             .max_evals = PETSC_DEFAULT,
                                             .ksp_type = KSPPREONLY,
                                             .pc_type = PCLU,
                                             .factor_solver_type = ""}});

    double dt = T_est / 50.0;
    dyn.set_time_step(dt);

    REQUIRE(dyn.profiles().size() == 1);
    CHECK(dyn.profile().label == "dynamic_trust_region");

    bool ok = dyn.step();
    CHECK(ok);

    SNES snes{nullptr};
    FALL_N_PETSC_CHECK(TSGetSNES(dyn.ts(), &snes));
    REQUIRE(snes != nullptr);

    SNESType snes_type{nullptr};
    FALL_N_PETSC_CHECK(SNESGetType(snes, &snes_type));
    REQUIRE(snes_type != nullptr);
    CHECK(std::strcmp(snes_type, SNESNEWTONTR) == 0);
}
