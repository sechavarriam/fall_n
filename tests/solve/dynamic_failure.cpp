// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests what a dynamic analysis does with a step that fails, with a law that has a history.
// The profiles are tried in their order over the same step, and a step that no profile solves
// is split in halves. A step tried again starts from the accepted state, its acceleration
// included, so it gives the state of a run that took the good path at once. A step that still
// fails is undone as a whole. The same comparison covers restore(), and a run of solve() that
// goes on after a step of its own was split.
//
// The body is a block of J2 plasticity, clamped at its base and launched along its axis, which
// yields. The checks compare vectors entry by entry, bit for bit, and the time steps are powers
// of two so that the sums of the times are exact. The integrator has numerical dissipation,
// with which the next step depends on the acceleration of the last one; in the trapezoidal rule
// it cancels.

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Error.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/solve/StepReport.hh>
#include <fall_n/solve/TimeSpan.hh>

namespace {

namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;

using Space = fall_n::mat::Solid3D;
using Solid = fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

constexpr double dt = 1.0 / 128.0; // time step [T]
constexpr double launch = 0.05;    // initial velocity, about three times the one that yields
constexpr double radius = 0.8;     // spectral radius of the integrator at infinity [-]

double largest(Vec v)
{
    PetscReal norm = 0.0;
    REQUIRE(VecNorm(v, NORM_INFINITY, &norm) == PETSC_SUCCESS);
    return static_cast<double>(norm);
}

/// A term without a force that refuses some evaluations with a DomainError, as a material does
/// for a state outside its domain.
struct Barrier {
    int* refusals; ///< evaluations still to refuse, whatever the state
    double* limit; ///< largest displacement that it admits [L]

    void add_K(Mat /*K*/) const {}
    void add_internal_force(petsc::DofField u, petsc::DofField /*f*/) const
    {
        if (*refusals > 0) {
            --*refusals;
            throw fall_n::DomainError{"barrier: the test refuses this evaluation"};
        }
        PetscReal size = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(u, NORM_INFINITY, &size));
        if (size > *limit) {
            throw fall_n::DomainError{"barrier: the displacement is past the limit"};
        }
    }
    void add_K_T(petsc::DofField /*u*/, Mat /*K*/) const {}
    void commit(petsc::DofField /*u*/) const {}
    void revert() const {}
};
static_assert(fall_n::elem::ResidualTerm<Barrier>);

/// A block launched upward, its dynamic analysis, and a barrier in its model.
struct Launch {
    std::pair<fall_n::Domain<3>, fall_n::mesh::BoxGrid> mesh; ///< domain and grid of the block
    SolidModel model;
    fall_n::DynamicAnalysis<SolidModel> dynamics{model};
    int refusals{0};                                       ///< see Barrier
    double limit{std::numeric_limits<double>::infinity()}; ///< see Barrier

    explicit Launch(double rho = radius)
        : mesh{fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                            .height = 1.0,
                                                            .length = 1.0,
                                                            .num_cells_x = 1,
                                                            .num_cells_y = 1,
                                                            .num_cells_z = 2})},
          model{mesh.first, fall_n::mat::J2Plasticity<Space>{
                                {.E = 200.0, .nu = 0.3, .sigma_y = 0.25, .H = 10.0}}}
    {
        model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        model.set_density(1.0);
        model.setup();
        model.add_term(Barrier{&refusals, &limit});
        const petsc::OwnedUnknowns start = model.make_vector();
        REQUIRE(VecSet(start, launch) == PETSC_SUCCESS);
        dynamics.set_initial_velocity(start);
        dynamics.set_time_step(dt);
        REQUIRE(TSAlpha2SetRadius(dynamics.ts(), rho) == PETSC_SUCCESS);
    }

    /// Runs n steps, each of which must converge.
    void advance(int n)
    {
        for (int i = 0; i < n; ++i) {
            REQUIRE(dynamics.step());
        }
    }
};

/// A copy of a vector of unknowns.
petsc::OwnedUnknowns copy_of(petsc::Unknowns v)
{
    petsc::OwnedUnknowns out = petsc::duplicate(v);
    REQUIRE(VecCopy(v, out) == PETSC_SUCCESS);
    return out;
}

/// True when the two vectors hold the same values, entry by entry.
bool same(Vec a, Vec b)
{
    PetscBool equal = PETSC_FALSE;
    REQUIRE(VecEqual(a, b, &equal) == PETSC_SUCCESS);
    return equal == PETSC_TRUE;
}

/// True when two runs are at the same state: the time, u, u̇ and the state of the model.
bool agree(const Launch& a, const Launch& b)
{
    return a.dynamics.time() == b.dynamics.time() && a.model.time() == b.model.time() &&
           same(a.dynamics.solution(), b.dynamics.solution()) &&
           same(a.dynamics.velocity(), b.dynamics.velocity()) &&
           same(a.model.displacement(), b.model.displacement());
}

/// A profile that no nonlinear step of the block satisfies: one iteration and a tight tolerance.
solve::Profile make_hopeless()
{
    solve::Profile profile;
    profile.label = "hopeless";
    profile.max_iter = 1;
    profile.atol = 1.0e-30;
    profile.rtol = 1.0e-30;
    profile.step_rtol = 0.0;
    return profile;
}

} // namespace

TEST_CASE("a step that fails is split in halves, which give the direct path")
{
    // The step refused is the first one, where the integrator estimates the acceleration, or a
    // later one, where the acceleration comes from the step before. The radius 1 is the default,
    // the trapezoidal rule.
    for (const auto& [before, rho] : {std::pair{0, radius}, {3, radius}, {3, 1.0}}) {
        CAPTURE(before);
        CAPTURE(rho);
        Launch split{rho};
        std::vector<double> heard;
        split.dynamics.set_monitor([&heard](PetscInt /*step*/, double t, petsc::Unknowns /*u*/,
                                            petsc::Unknowns /*v*/) { heard.push_back(t); });
        split.advance(before);
        heard.clear();
        split.refusals = 1;
        REQUIRE(split.dynamics.step());
        CHECK(split.refusals == 0);

        const solve::StepReport& report = split.dynamics.report();
        CHECK(report.converged);
        CHECK(report.num_failures == 1);
        CHECK(report.num_attempts == 3);
        CHECK(report.num_substeps == 2);
        CHECK(report.bisection_depth == 1);
        CHECK(report.time_start == before * dt);
        CHECK(report.time_target == (before + 1) * dt);

        // One step was requested: its number, its Δt and its notice are those of one step.
        CHECK(split.dynamics.num_steps() == before + 1);
        CHECK(split.dynamics.time_step() == dt);
        REQUIRE(heard.size() == 1);
        CHECK(heard[0] == (before + 1) * dt);

        // The direct path: two steps of half the size.
        Launch direct{rho};
        direct.advance(before);
        direct.dynamics.set_time_step(0.5 * dt);
        direct.advance(2);
        direct.dynamics.set_time_step(dt);
        CHECK(agree(split, direct));

        // The acceleration and the history are the same too: so are the next steps.
        split.advance(3);
        direct.advance(3);
        CHECK(agree(split, direct));
        CHECK(largest(split.dynamics.solution()) > 0.0);
    }
}

TEST_CASE("the profiles are tried in order before the step is split")
{
    Launch retried;
    retried.dynamics.set_profiles({make_hopeless(), solve::Profile{}});
    Launch direct;
    for (int i = 0; i < 4; ++i) {
        REQUIRE(retried.dynamics.step());
        CHECK(retried.dynamics.report().num_attempts == 2);
        CHECK(retried.dynamics.report().bisection_depth == 0);
        CHECK(retried.dynamics.report().last.profile.label == solve::Profile{}.label);
        CHECK(retried.dynamics.profile_index() == 0); // the next step starts with the first one
        REQUIRE(direct.dynamics.step());
        CHECK(agree(retried, direct));
    }
}

TEST_CASE("a stage that stops by the size of its step fails unless its residual is admitted")
{
    // Any step is small next to 10³ times the solution, so the SNES stops at its first one.
    solve::Profile stalled = make_hopeless();
    stalled.label = "stalled";
    stalled.max_iter = 50;
    stalled.step_rtol = 1.0e3;

    // The next profile takes every step, the first one included, where the integrator solves a
    // stage of its own to estimate the acceleration.
    Launch retried;
    retried.dynamics.set_profiles({stalled, solve::Profile{}});
    Launch direct;
    for (int i = 0; i < 3; ++i) {
        REQUIRE(retried.dynamics.step());
        CHECK(retried.dynamics.report().num_attempts == 2);
        REQUIRE(direct.dynamics.step());
        CHECK(agree(retried, direct));
    }

    // Alone it does not close a step, which is undone.
    Launch stopped;
    stopped.dynamics.set_profiles({stalled});
    stopped.dynamics.set_max_bisections(0);
    CHECK_FALSE(stopped.dynamics.step());
    CHECK_FALSE(stopped.dynamics.report().converged);
    CHECK(stopped.dynamics.report().last.reason == static_cast<int>(SNES_CONVERGED_SNORM_RELATIVE));
    CHECK(stopped.dynamics.time() == 0.0);
    CHECK(largest(stopped.model.displacement()) == 0.0);

    // A limit that the residual meets accepts it.
    stalled.acceptance = {.atol = 1.0e3, .admitted = {.step_size = true}};
    Launch admitted;
    admitted.dynamics.set_profiles({stalled});
    admitted.dynamics.set_max_bisections(0);
    CHECK(admitted.dynamics.step());
    CHECK(admitted.dynamics.report().by_residual);
    CHECK(admitted.dynamics.report().residual_limit == 1.0e3);
}

TEST_CASE("a step that still fails is undone as a whole")
{
    Launch stopped;
    stopped.advance(2);
    const petsc::OwnedUnknowns u = copy_of(stopped.dynamics.solution());
    const petsc::OwnedUnknowns v = copy_of(stopped.dynamics.velocity());

    // The whole step is refused once. The barrier stands a little past the state at t + Δt/2,
    // which the first half reaches and no part of the second one can leave.
    Launch direct;
    direct.advance(2);
    direct.dynamics.set_time_step(0.5 * dt);
    direct.advance(1);
    const double middle = largest(direct.model.displacement());
    direct.advance(1);
    const double end = largest(direct.model.displacement());
    REQUIRE(end > middle);
    stopped.limit = middle + 0.15 * (end - middle);
    stopped.refusals = 1;

    // The model shows the failed iterate to the callback, at the end of the interval.
    int warnings = 0;
    stopped.dynamics.set_failure_callback(
        [&](const SolidModel& model, const solve::StepReport& report) {
            ++warnings;
            CHECK(report.num_failures == warnings);
            CHECK_FALSE(report.converged);
            CHECK(model.time() == report.last.p_start); // the first half was committed
            CHECK(model.trial_time() == report.last.p_target);
            CHECK(report.last.p_target == (warnings < 3 ? 3.0 : 2.75) * dt);
        });
    stopped.dynamics.set_max_bisections(2);
    CHECK_FALSE(stopped.dynamics.step());
    CHECK(warnings == 3); // the step, its second half, and the first quarter of that half
    CHECK(stopped.dynamics.report().num_substeps == 1);
    CHECK(stopped.dynamics.report().bisection_depth == 2);
    CHECK_FALSE(stopped.dynamics.report().converged);

    CHECK(stopped.dynamics.time() == 2 * dt);
    CHECK(stopped.dynamics.num_steps() == 2);
    CHECK(stopped.dynamics.time_step() == dt);
    CHECK(stopped.model.time() == 2 * dt);
    CHECK(stopped.model.trial_time() == 2 * dt);
    CHECK(same(stopped.dynamics.solution(), u));
    CHECK(same(stopped.dynamics.velocity(), v));

    // The history and the acceleration were undone too: without the barrier the run goes on as
    // one that never met it.
    stopped.limit = std::numeric_limits<double>::infinity();
    stopped.advance(3);
    Launch clean;
    clean.advance(5);
    CHECK(agree(stopped, clean));
}

TEST_CASE("the first step can be undone, and the step size does not change by itself")
{
    Launch stopped;
    stopped.dynamics.set_max_bisections(0);
    stopped.refusals = 1;
    CHECK_FALSE(stopped.dynamics.step());
    CHECK(stopped.dynamics.report().num_attempts == 1);
    CHECK(stopped.dynamics.time() == 0.0);
    CHECK(stopped.dynamics.time_step() == dt); // PETSc by itself would go on with a quarter
    CHECK(largest(stopped.dynamics.solution()) == 0.0);

    // With halves, and undone after the first one.
    stopped.dynamics.set_max_bisections(1);
    Launch direct;
    direct.dynamics.set_time_step(0.5 * dt);
    direct.advance(1);
    const double middle = largest(direct.model.displacement());
    direct.advance(1);
    stopped.limit = middle + 0.15 * (largest(direct.model.displacement()) - middle);
    stopped.refusals = 1;
    CHECK_FALSE(stopped.dynamics.step());
    CHECK(stopped.dynamics.report().num_substeps == 1);
    CHECK(stopped.dynamics.num_steps() == 0);
    CHECK(largest(stopped.dynamics.solution()) == 0.0);

    stopped.limit = std::numeric_limits<double>::infinity();
    stopped.advance(4);
    Launch clean;
    clean.advance(4);
    CHECK(agree(stopped, clean));

    CHECK(stopped.dynamics.max_bisections() == 1);
    CHECK_THROWS_AS(stopped.dynamics.set_max_bisections(-1), fall_n::Error);
}

TEST_CASE("a run goes on after a step that was split")
{
    // A step is refused in the middle of the run, at its start, and as its last one.
    for (const PetscInt before : {0, 3, 7}) {
        CAPTURE(before);
        Launch run;
        std::vector<double> heard;
        bool ended = false;
        run.dynamics.set_observer(solve::detail::Callbacks<SolidModel>{
            .on_start = {},
            .on_step =
                [&](const solve::StepEvent& event, const SolidModel& /*model*/) {
                    heard.push_back(event.time);
                    if (event.step == before) {
                        run.refusals = 1;
                    }
                },
            .on_end = [&](const SolidModel& /*model*/) { ended = true; }});
        REQUIRE(run.dynamics.solve({.end = 8 * dt, .dt = dt}));
        CHECK(run.refusals == 0);
        CHECK(ended);
        REQUIRE(heard.size() == 9); // the state at the start and the eight steps
        for (std::size_t i = 0; i < heard.size(); ++i) {
            CHECK(heard[i] == static_cast<double>(i) * dt);
        }
        CHECK(run.dynamics.num_steps() == 8);

        Launch direct;
        direct.advance(static_cast<int>(before));
        direct.dynamics.set_time_step(0.5 * dt);
        direct.advance(2);
        direct.dynamics.set_time_step(dt);
        direct.advance(static_cast<int>(7 - before));
        CHECK(agree(run, direct));
    }

    // A step that fails for good ends the run at the last state that converged. The residual is
    // evaluated inside the step, so a barrier at the state of the third step stops the fourth.
    Launch stopped;
    Launch direct;
    direct.advance(3);
    stopped.limit = largest(direct.model.displacement());
    stopped.dynamics.set_max_bisections(0);
    CHECK_FALSE(stopped.dynamics.solve({.end = 8 * dt, .dt = dt}));
    CHECK(stopped.dynamics.num_steps() == 3);
    CHECK(agree(stopped, direct));
}

TEST_CASE("a restored run follows the path that it followed before")
{
    // From the start, where no acceleration exists yet, and from a later step.
    for (const int before : {0, 4}) {
        CAPTURE(before);
        Launch run;
        run.dynamics.setup();
        run.advance(before);
        const auto kept = run.dynamics.checkpoint();
        run.advance(5);
        const petsc::OwnedUnknowns u = copy_of(run.dynamics.solution());
        const petsc::OwnedUnknowns v = copy_of(run.dynamics.velocity());
        run.dynamics.restore(kept);
        CHECK(run.dynamics.time() == before * dt);
        run.advance(5);
        CHECK(same(run.dynamics.solution(), u));
        CHECK(same(run.dynamics.velocity(), v));
    }
}

TEST_CASE("a run after single steps reaches its end")
{
    Launch run;
    run.advance(2);
    REQUIRE(run.dynamics.solve({.end = 6 * dt, .dt = dt}));
    CHECK(run.dynamics.time() == 6 * dt);
    CHECK(run.dynamics.num_steps() == 6);
    Launch clean;
    clean.advance(6);
    CHECK(agree(run, clean));
}

TEST_CASE("a program can ask PETSc to throw at the first failure")
{
    Launch run;
    run.advance(1);
    REQUIRE(TSSetErrorIfStepFails(run.dynamics.ts(), PETSC_TRUE) == PETSC_SUCCESS);
    run.refusals = 1;
    REQUIRE(PetscPushErrorHandler(PetscReturnErrorHandler, nullptr) == PETSC_SUCCESS);
    CHECK_THROWS_AS(run.dynamics.step(), fall_n::petsc::Error);
    REQUIRE(PetscPopErrorHandler() == PETSC_SUCCESS);
}
