// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for the solve::Steppable interface of the nonlinear, dynamic and arc-length analyses.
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
#include <cstddef>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/TotalLagrangian.hh>
#include <fall_n/kin/UpdatedLagrangian.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/kin/shell/Corotational.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/ArcLength.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/solve/Steppable.hh>

// ── Constants ─────────────────────────────────────────────────────────────────

static constexpr std::size_t dim = 3;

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
using ModelType = fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>>;
using TotalModel = fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::TotalLagrangian>>;
using UpdatedModel = fall_n::Model<fall_n::elem::Continuum<Space, fall_n::kin::UpdatedLagrangian>>;
using LinA = fall_n::LinearAnalysis<ModelType>;
using NLA = fall_n::NonlinearAnalysis<ModelType>;
using TotalAnalysis = fall_n::NonlinearAnalysis<TotalModel>;
using UpdatedAnalysis = fall_n::NonlinearAnalysis<UpdatedModel>;
using DynA = fall_n::DynamicAnalysis<ModelType>;
using TotalDynamics = fall_n::DynamicAnalysis<TotalModel>;
using TotalArcLength = fall_n::solve::ArcLength<TotalModel>;

using SmallContinuum = fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>;
using TotalContinuum = fall_n::elem::Continuum<Space, fall_n::kin::TotalLagrangian>;
using UpdatedContinuum = fall_n::elem::Continuum<Space, fall_n::kin::UpdatedLagrangian>;
using CorotationalBeam =
    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::Corotational>;
using SmallRotationBeam =
    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::SmallRotation>;
using SmallRotationShell = fall_n::elem::MITC4<>;
using CorotationalShell =
    fall_n::elem::MITC4<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational>;
using BeamSRModel = fall_n::Model<SmallRotationBeam>;
using BeamCRModel = fall_n::Model<CorotationalBeam>;
using ShellSRModel = fall_n::Model<SmallRotationShell>;
using ShellCRModel = fall_n::Model<CorotationalShell>;
using BeamSRLin = fall_n::LinearAnalysis<BeamSRModel>;
using BeamCRNLA = fall_n::NonlinearAnalysis<BeamCRModel>;
using ShellSRLin = fall_n::LinearAnalysis<ShellSRModel>;
using ShellCRNLA = fall_n::NonlinearAnalysis<ShellCRModel>;

// The analyses hand PETSc pointers into themselves as callback contexts
// (SNES function/Jacobian, TS I2Function/I2Jacobian/monitor), so they are
// built in place and can be neither copied nor moved.
template <typename AnalysisType>
inline constexpr bool pinned_analysis_v =
    !std::is_copy_constructible_v<AnalysisType> && !std::is_copy_assignable_v<AnalysisType> &&
    !std::is_move_constructible_v<AnalysisType> && !std::is_move_assignable_v<AnalysisType>;

static_assert(pinned_analysis_v<LinA>);
static_assert(pinned_analysis_v<NLA>);
static_assert(pinned_analysis_v<TotalAnalysis>);
static_assert(pinned_analysis_v<UpdatedAnalysis>);
static_assert(pinned_analysis_v<DynA>);
static_assert(pinned_analysis_v<TotalDynamics>);
static_assert(pinned_analysis_v<BeamSRLin>);
static_assert(pinned_analysis_v<BeamCRNLA>);
static_assert(pinned_analysis_v<ShellSRLin>);
static_assert(pinned_analysis_v<ShellCRNLA>);
static_assert(pinned_analysis_v<TotalArcLength>);

/// Create a fresh Model with unit cube, BCs, and forces.
struct NLFixture {
    fall_n::Domain<dim> domain;
    fall_n::mat::LinearElastic3D mat_site{200.0, 0.3};
    fall_n::Material<Space> mat{mat_site};
    std::unique_ptr<ModelType> model;

    NLFixture()
    {
        create_unit_cube(domain);
        model = std::make_unique<ModelType>(domain, mat);
        model->fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        model->setup();

        const double f_per_node = 1.0 / 4.0;
        for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
            model->add_load(id, f_per_node, 0.0, 0.0);
    }
};

/// Create a fixture for DynamicAnalysis (reuse from steppable_dynamic tests).
struct DynFixture {
    fall_n::Domain<dim> domain;
    fall_n::mat::LinearElastic3D mat_site{1000.0, 0.0};
    fall_n::Material<Space> mat{mat_site};
    std::unique_ptr<fall_n::Model<fall_n::elem::Continuum<Space>>> model;

    DynFixture()
    {
        create_unit_cube(domain);
        model = std::make_unique<fall_n::Model<fall_n::elem::Continuum<Space>>>(domain, mat);
        model->fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        model->setup();
        model->set_density(1.0);
    }
};

struct ArcFixture {
    fall_n::Domain<dim> domain;
    fall_n::mat::LinearElastic3D mat_site{200.0, 0.3};
    fall_n::Material<Space> mat{mat_site};
    std::unique_ptr<TotalModel> model;

    ArcFixture()
    {
        create_unit_cube(domain);
        model = std::make_unique<TotalModel>(domain, mat);
        model->fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        model->setup();

        const double f_per_node = 1.0 / 4.0;
        for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
            model->add_load(id, f_per_node, 0.0, 0.0);
    }
};

// =============================================================================
//  solve::Steppable concept satisfaction (compile-time)
// =============================================================================

// The static_asserts carry these checks; each CHECK(true) marks a group that compiled.
TEST_CASE("the incremental analyses satisfy Steppable")
{
    // NonlinearAnalysis
    static_assert(fall_n::solve::Steppable<NLA>, "NonlinearAnalysis must satisfy Steppable");
    CHECK(true);

    // DynamicAnalysis
    static_assert(fall_n::solve::Steppable<DynA>, "DynamicAnalysis must satisfy Steppable");
    CHECK(true);

    // solve::ArcLength, whose position is the length travelled
    static_assert(fall_n::solve::Steppable<TotalArcLength>, "ArcLength must satisfy Steppable");
    CHECK(true);
}

// =============================================================================
//  NL begin_incremental + step(), single-step advance
// =============================================================================

TEST_CASE("nonlinear analysis advances one step at a time")
{
    NLFixture f;
    NLA nl{*f.model};

    nl.begin_incremental({.count = 5}); // 5 steps → dp = 0.2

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

TEST_CASE("nonlinear analysis step_n advances n increments")
{
    NLFixture f;
    NLA nl{*f.model};

    nl.begin_incremental({.count = 10}); // dp = 0.1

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
//  NL step_until(p)
// =============================================================================

TEST_CASE("nonlinear analysis step_until advances to a control parameter")
{
    NLFixture f;
    NLA nl{*f.model};

    nl.begin_incremental({.count = 10}); // dp = 0.1

    auto verdict = nl.step_until(0.3);
    CHECK(verdict == fall_n::solve::StepVerdict::proceed);
    CHECK(nl.num_steps() == 3);
    CHECK(std::abs(nl.time() - 0.3) < 1e-12);

    verdict = nl.step_until(1.0);
    CHECK(verdict == fall_n::solve::StepVerdict::proceed);
    CHECK(nl.num_steps() == 10);
    CHECK(std::abs(nl.time() - 1.0) < 1e-12);
}

// =============================================================================
//  NL step_until + solve::pause_at
// =============================================================================

TEST_CASE("nonlinear analysis pauses at requested times")
{
    NLFixture f;
    NLA nl{*f.model};

    nl.begin_incremental({.count = 10}); // dp = 0.1

    // Pause at p = 0.3 and p = 0.7
    auto dir = fall_n::solve::pause_at<ModelType>({0.3, 0.7});

    auto verdict = nl.step_until(1.0, dir);
    CHECK(verdict == fall_n::solve::StepVerdict::pause);
    CHECK(std::abs(nl.time() - 0.3) < 1e-12);

    // Resume
    verdict = nl.step_until(1.0, dir);
    CHECK(verdict == fall_n::solve::StepVerdict::pause);
    CHECK(std::abs(nl.time() - 0.7) < 1e-12);

    // Resume to completion
    verdict = nl.step_until(1.0, dir);
    CHECK(verdict == fall_n::solve::StepVerdict::proceed);
    CHECK(std::abs(nl.time() - 1.0) < 1e-12);
}

// =============================================================================
//  NL step_until + pause_on (custom condition)
// =============================================================================

TEST_CASE("nonlinear analysis pauses on a custom condition")
{
    NLFixture f;
    NLA nl{*f.model};

    nl.begin_incremental({.count = 10}); // dp = 0.1

    // Pause when step count reaches 4
    auto dir =
        fall_n::solve::pause_on([](const fall_n::solve::StepEvent& ev,
                                   [[maybe_unused]] const ModelType&) { return ev.step >= 4; });

    auto verdict = nl.step_until(1.0, dir);
    CHECK(verdict == fall_n::solve::StepVerdict::pause);
    CHECK(nl.num_steps() == 4);
}

// =============================================================================
//  NL set_time_step, runtime dp change
// =============================================================================

TEST_CASE("nonlinear analysis increment size changes at runtime")
{
    NLFixture f;
    NLA nl{*f.model};

    nl.begin_incremental({.count = 10}); // dp = 0.1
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

TEST_CASE("nonlinear analysis step_until clamps the target under a large increment")
{
    NLFixture f;
    NLA nl{*f.model};

    nl.begin_incremental({.count = 10}); // nominal dp = 0.1
    nl.set_time_step(0.25);

    const auto verdict = nl.step_until(0.3);
    CHECK(verdict == fall_n::solve::StepVerdict::proceed);
    // No overshoot of the requested target, in as many logical steps as needed.
    CHECK(std::abs(nl.time() - 0.3) < 1e-12);
    CHECK(nl.num_steps() == 2);
}

// =============================================================================
//  NL equivalence, step-by-step vs solve_incremental
// =============================================================================

TEST_CASE("step-by-step nonlinear analysis matches solve_incremental")
{
    const int N = 5;

    // ── Batch solve ─────────────────────────────────────────────
    NLFixture f1;
    NLA nl1{*f1.model};
    bool ok1 = nl1.solve_incremental({.count = N});
    CHECK(ok1);

    PetscReal norm1;
    VecNorm(f1.model->displacement(), NORM_2, &norm1);

    // ── Step-by-step solve ──────────────────────────────────────
    NLFixture f2;
    NLA nl2{*f2.model};
    nl2.begin_incremental({.count = N});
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
//  NL handoff
// =============================================================================

TEST_CASE("nonlinear analysis state snapshot")
{
    NLFixture f;
    NLA nl{*f.model};

    nl.begin_incremental({.count = 5});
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
//  Dynamic handoff
// =============================================================================

TEST_CASE("dynamic analysis state snapshot")
{
    DynFixture f;
    using DynA = fall_n::DynamicAnalysis<fall_n::Model<fall_n::elem::Continuum<Space>>>;
    DynA dyn{*f.model};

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
    VecAssemblyBegin(u_local);
    VecAssemblyEnd(u_local);

    Vec u_global;
    DMCreateGlobalVector(dm, &u_global);
    VecSet(u_global, 0.0);
    DMLocalToGlobal(dm, u_local, INSERT_VALUES, u_global);
    DMRestoreLocalVector(dm, &u_local);

    dyn.set_initial_displacement(fall_n::petsc::Unknowns{u_global});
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
//  Arc-length continuation and the terms of the model
// =============================================================================

namespace {

/// A term that adds nothing and counts how often the model evaluates it.
struct CountingTerm {
    int* forces;
    int* tangents;

    void add_K(Mat /*K*/) const {}
    void add_internal_force(fall_n::petsc::DofField /*u*/, fall_n::petsc::DofField /*f*/) const
    {
        ++*forces;
    }
    void add_K_T(fall_n::petsc::DofField /*u*/, Mat /*K*/) const { ++*tangents; }
    void commit(fall_n::petsc::DofField /*u*/) const {}
    void revert() const {}
};

} // namespace

TEST_CASE("arc-length solver evaluates the terms of the model")
{
    ArcFixture f;
    int forces = 0;
    int tangents = 0;
    f.model->add_term(CountingTerm{&forces, &tangents});

    TotalArcLength arc{*f.model};
    arc.set_arc_length(1.0e-3);
    arc.set_psi(1.0);
    arc.set_max_iterations(20);
    arc.set_tolerances(1.0e-8, 1.0e-10);

    // The step converges on the elastic TL cube and advances the load factor.
    CHECK(arc.step());
    CHECK(arc.report().converged);
    CHECK(arc.load_factor() > 0.0);
    // The residual and the tangent of the step went through the term.
    CHECK(forces > 0);
    CHECK(tangents > 0);
}
