// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the arc-length analysis solve::ArcLength on a shallow arch of two bars, whose
// equilibrium path has a closed form with two limit points. The analysis follows it through
// both, and back when it is turned around. A soft column between the load and the arch makes
// the path snap back: the load and the displacement under it fall together.
//
// The protocol of a step is checked on an arch of steel that yields, so that the history of the
// bars takes part: a step that fails is split in halves, a step that still fails leaves nothing
// behind, and a checkpoint gives the same path bit by bit. The last cases cover a sustained load
// next to the one that grows, the target and the director of a run, its observers, and the
// errors of use.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/LoadCombination.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/truss/TotalLagrangian.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/ArcLength.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/Steps.hh>

namespace {

namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;

using Bar = fall_n::elem::Truss<2, 2, fall_n::kin::truss::TotalLagrangian>;
using BarModel = fall_n::Model<Bar>;
using Uniaxial = fall_n::Material<fall_n::mat::Uniaxial>;

static_assert(solve::Checkpointable<solve::ArcLength<BarModel>>);

constexpr double young = 2.0e5;  // modulus of the bars [F/L²]
constexpr double area = 0.01;    // section of the bars [L²]
constexpr double span = 1.0;     // half of the span of the arch [L]
constexpr double rise = 0.1;     // height of the apex over the supports [L]
constexpr double column = 250.0; // length of the column that carries the load, when there is one

constexpr std::size_t apex = 1; // node where the two bars meet
constexpr std::size_t top = 3;  // upper node of the column

/// Load P on the apex that balances a descent w of the apex, for elastic bars. The two bars have
/// the Green strain (z² − h²) / (2 L²) with z = h − w, so P = E A (h² − z²) z / L³.
double arch_load(double w)
{
    const double z = rise - w;
    const double L = std::sqrt(span * span + rise * rise);
    return young * area * (rise * rise - z * z) * z / (L * L * L);
}

/// Compression of the column when its ends come nearer by d.
double column_load(double d)
{
    const double lambda = 1.0 - d / column;
    return 0.5 * young * area * (1.0 - lambda * lambda) * lambda;
}

/// Load at the limit points, which are at z = ± h / √3.
double peak()
{
    return arch_load(rise * (1.0 - 1.0 / std::sqrt(3.0)));
}

/// The two bars, with the column over the apex or without it.
fall_n::Domain<2> make_arch(bool with_column)
{
    fall_n::Domain<2> domain;
    domain.add_node(0, -span, 0.0);
    domain.add_node(apex, 0.0, rise);
    domain.add_node(2, span, 0.0);
    std::vector<std::array<PetscInt, 2>> bars{{0, 1}, {1, 2}};
    if (with_column) {
        domain.add_node(top, 0.0, rise + column);
        bars.push_back({1, 3});
    }
    for (std::size_t c = 0; c < bars.size(); ++c) {
        domain.add_cell<fall_n::mesh::Lagrange<2, 2>>(fall_n::gauss::Legendre<2>{}, c,
                                                      bars[c].data());
    }
    domain.build();
    return domain;
}

/// Bars of a linear law.
Uniaxial elastic()
{
    return Uniaxial{fall_n::mat::LinearElastic1D{young}};
}

/// Bars of a steel that yields before the arch reaches its limit point.
Uniaxial steel()
{
    return Uniaxial{fall_n::mat::MenegottoPinto{{.E = young, .fy = 200.0, .b = 0.01}}};
}

/// A term without a force that refuses some evaluations with a DomainError, as a material does
/// for a state outside its domain.
struct Barrier {
    int* refusals; ///< tangents still to refuse, whatever the state
    double* limit; ///< largest displacement that it admits [L]

    void add_K(Mat /*K*/) const {}
    void add_internal_force(petsc::DofField u, petsc::DofField /*f*/) const
    {
        PetscReal size = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(u, NORM_INFINITY, &size));
        if (size > *limit) {
            throw fall_n::DomainError{"barrier: the displacement is past the limit"};
        }
    }
    void add_K_T(petsc::DofField /*u*/, Mat /*K*/) const
    {
        if (*refusals > 0) {
            --*refusals;
            throw fall_n::DomainError{"barrier: the test refuses this tangent"};
        }
    }
    void commit(petsc::DofField /*u*/) const {}
    void revert() const {}
};
static_assert(fall_n::elem::ResidualTerm<Barrier>);

/// Vertical displacement of a node, positive downward, in a field of the model.
double descent(const BarModel& model, petsc::DofField u, std::size_t node)
{
    const PetscInt dof = model.domain().node(node).dofs()[1];
    PetscScalar value = 0.0;
    REQUIRE(VecGetValues(u, 1, &dof, &value) == PETSC_SUCCESS);
    return -static_cast<double>(value);
}

/// The arch with its supports, the analysis of its path, and a barrier in its model.
struct Arch {
    fall_n::Domain<2> domain;
    BarModel model;
    solve::ArcLength<BarModel> path{model};
    int refusals{0};                                       ///< see Barrier
    double limit{std::numeric_limits<double>::infinity()}; ///< see Barrier

    explicit Arch(const Uniaxial& law, bool with_column = false)
        : domain{make_arch(with_column)}, model{domain, law, area}
    {
        model.fix(0);
        model.fix(2);
        if (with_column) {
            model.prescribe(top, 0, 0.0);
        }
        model.setup();
        model.add_term(Barrier{&refusals, &limit});
    }

    /// Descent of a node in the accepted state [L].
    [[nodiscard]] double descent_of(std::size_t node) const
    {
        return descent(model, model.displacement(), node);
    }

    /// Runs n steps, each of which must be accepted.
    void advance(int n)
    {
        for (int i = 0; i < n; ++i) {
            REQUIRE(path.step());
        }
    }
};

/// An arch of steel under a unit load, with the arc length of its steps set.
struct SteelArch : Arch {
    static constexpr double length = 1.0 / 128.0; ///< arc length of a step [L]

    SteelArch() : Arch{steel()}
    {
        model.add_load(apex, 0.0, -1.0);
        path.set_arc_length(length);
    }
};

/// True when the two vectors hold the same values, entry by entry.
bool same(Vec a, Vec b)
{
    PetscBool equal = PETSC_FALSE;
    REQUIRE(VecEqual(a, b, &equal) == PETSC_SUCCESS);
    return equal == PETSC_TRUE;
}

/// True when two runs are at the same state: the length travelled, λ, u and the model.
bool agree(const Arch& a, const Arch& b)
{
    return a.path.path_length() == b.path.path_length() &&
           a.path.load_factor() == b.path.load_factor() &&
           a.model.load_factor() == b.model.load_factor() &&
           same(a.path.solution(), b.path.solution()) &&
           same(a.model.displacement(), b.model.displacement());
}

/// Counts the notices of a run.
struct Listener {
    int starts{0};                 ///< calls of on_start
    int ends{0};                   ///< calls of on_end
    std::vector<double> lengths{}; ///< length travelled at each step [L]

    void on_start(const BarModel& /*model*/) { ++starts; }
    void on_step(const solve::StepEvent& event, const BarModel& model)
    {
        lengths.push_back(event.time);
        CHECK(event.step == static_cast<PetscInt>(lengths.size()));
        CHECK(static_cast<Vec>(event.displacement) != nullptr);
        CHECK(static_cast<Vec>(event.velocity) == nullptr);
        CHECK(model.load_factor() == model.trial_load_factor()); // committed before the notice
    }
    void on_end(const BarModel& /*model*/) { ++ends; }
};

/// Checks that a call is refused as an error of use.
template <typename F>
void check_usage(F&& call)
{
    try {
        call();
        FAIL("the call must throw");
    } catch (const fall_n::Error& error) {
        CHECK(error.kind() == fall_n::ErrorKind::usage);
    }
}

} // namespace

TEST_CASE("the path of an arch goes through both limit points and back")
{
    constexpr double length = 0.0075;
    constexpr int num_steps = 32; // to a descent of 2.4 h, past the second equilibrium at rest

    for (const auto constraint :
         {solve::ArcConstraint::spherical, solve::ArcConstraint::normal_plane}) {
        CAPTURE(static_cast<int>(constraint));
        Arch arch{elastic()};
        arch.model.add_load(apex, 0.0, -1.0);
        arch.path.set_constraint(constraint);
        arch.path.set_arc_length(length);

        double highest = 0.0;
        double lowest = 0.0;
        for (int i = 1; i <= num_steps; ++i) {
            CAPTURE(i);
            REQUIRE(arch.path.step());
            // The apex is the only node that moves, and it moves down: the length travelled is
            // its descent. The load is the one of the closed form.
            const double w = arch.descent_of(apex);
            CHECK(w == doctest::Approx(i * length).epsilon(1.0e-6));
            CHECK(std::abs(arch.path.load_factor() - arch_load(w)) <= 1.0e-7 * peak());
            CHECK(arch.model.load_factor() == arch.path.load_factor());
            CHECK(arch.path.path_length() == doctest::Approx(i * length));
            CHECK(arch.path.report().converged);
            CHECK(arch.path.report().num_substeps == 1);
            CHECK(arch.path.report().num_failures == 0);
            CHECK(arch.path.report().arc_length == doctest::Approx(length).epsilon(1.0e-6));
            if (w < rise) { // past the flat position the load ends by growing without a bound
                highest = std::max(highest, arch.path.load_factor());
            }
            lowest = std::min(lowest, arch.path.load_factor());
        }
        CHECK(highest > 0.99 * peak());
        CHECK(highest <= (1.0 + 1.0e-7) * peak());
        CHECK(lowest < -0.99 * peak());
        CHECK(lowest >= -(1.0 + 1.0e-7) * peak());
        CHECK(arch.path.load_factor() > peak()); // it hardens past the second one

        // Turned around, it goes back over the same states to where it began.
        arch.path.reverse();
        REQUIRE(arch.path.step_n(num_steps) == solve::StepVerdict::proceed);
        CHECK(std::abs(arch.descent_of(apex)) <= 1.0e-6 * rise);
        CHECK(std::abs(arch.path.load_factor()) <= 1.0e-4 * peak());
        CHECK(arch.path.path_length() == doctest::Approx(2 * num_steps * length));
        CHECK(arch.path.num_steps() == 2 * num_steps);
    }
}

TEST_CASE("the first step goes towards a falling load when the path is reversed")
{
    Arch arch{elastic()};
    arch.model.add_load(apex, 0.0, -1.0);
    arch.path.set_arc_length(0.01);
    arch.path.reverse();
    REQUIRE(arch.path.step());
    CHECK(arch.path.load_factor() < 0.0);
    CHECK(arch.path.load_factor() == doctest::Approx(arch_load(-0.01)).epsilon(1.0e-6));
}

TEST_CASE("the path of an arch under a soft column snaps back")
{
    // The column carries the load to the apex. Its stiffness E A / 250 is less than half of the
    // one that the arch loses at its flat position, E A h² / L³, so past the limit point the
    // column gives back more than the apex goes down.
    constexpr double length = 0.01;

    for (const auto constraint :
         {solve::ArcConstraint::spherical, solve::ArcConstraint::normal_plane}) {
        CAPTURE(static_cast<int>(constraint));
        Arch arch{elastic(), true};
        arch.model.add_load(top, 0.0, -1.0);
        arch.path.set_constraint(constraint);
        arch.path.set_arc_length(length);

        double furthest = 0.0; // of the top, before the snap-back
        double nearest = 0.0;  // of the top, where it turns again
        double before = 0.0;   // descent of the apex at the step before
        int steps = 0;
        while (before < 2.0 * rise) {
            REQUIRE(++steps < 200);
            REQUIRE(arch.path.step());
            CHECK(arch.path.report().num_failures == 0);
            const double w = arch.descent_of(apex);
            const double w_top = arch.descent_of(top);
            const double P = arch.path.load_factor();
            CHECK(std::abs(P - arch_load(w)) <= 1.0e-7 * peak());
            CHECK(std::abs(P - column_load(w_top - w)) <= 1.0e-7 * peak());
            CHECK(w > before); // the apex always goes on
            before = w;
            if (w < rise) {
                furthest = std::max(furthest, w_top);
                nearest = furthest;
            } else {
                nearest = std::min(nearest, w_top);
            }
        }
        // At the turns the arch loses the stiffness of the column: z = ± 0.0445, where the
        // descent of the top is 0.143 and 0.057.
        CHECK(furthest == doctest::Approx(0.1434).epsilon(0.02));
        CHECK(nearest == doctest::Approx(0.0566).epsilon(0.05));
    }
}

TEST_CASE("a step that fails is split in halves, which give the path of shorter steps")
{
    for (const int before : {0, 4}) {
        CAPTURE(before);
        SteelArch split;
        Listener listener;
        split.path.set_observer(listener);
        split.advance(before);
        split.refusals = 1;
        REQUIRE(split.path.step());
        CHECK(split.refusals == 0);

        const solve::ArcReport& report = split.path.report();
        CHECK(report.converged);
        CHECK(report.num_failures == 1);
        CHECK(report.num_substeps == 2);
        CHECK(report.bisection_depth == 1);
        CHECK(report.arc_length == doctest::Approx(SteelArch::length).epsilon(1.0e-6));
        CHECK(report.lambda == split.path.load_factor());

        // One step was requested: its number, its length and its notice are those of one step.
        CHECK(split.path.num_steps() == before + 1);
        CHECK(split.path.arc_length() == SteelArch::length);
        CHECK(listener.lengths.size() == static_cast<std::size_t>(before) + 1);
        CHECK(listener.lengths.back() == (before + 1) * SteelArch::length);

        SteelArch direct;
        direct.advance(before);
        direct.path.set_arc_length(0.5 * SteelArch::length);
        direct.advance(2);
        direct.path.set_arc_length(SteelArch::length);
        CHECK(agree(split, direct));

        // The direction and the history of the bars are the same too: so are the next steps.
        split.advance(4);
        direct.advance(4);
        CHECK(agree(split, direct));
    }
}

TEST_CASE("a step of the path that still fails is undone as a whole")
{
    constexpr int before = 4;
    SteelArch stopped;
    stopped.advance(before);
    const double start = stopped.descent_of(apex);
    const double lambda = stopped.path.load_factor();
    const double travelled = stopped.path.path_length();

    // The barrier stands a little past the middle of the step, which the first half reaches and
    // no part of the second one can leave.
    stopped.limit = start + 0.575 * SteelArch::length;
    stopped.path.set_max_bisections(2);

    int warnings = 0;
    stopped.path.set_failure_callback([&](const BarModel& model, const solve::ArcReport& report) {
        ++warnings;
        CHECK(report.num_failures == warnings);
        CHECK_FALSE(report.converged);
        // The failed iterate is the trial state of the model, with its load factor.
        CHECK(descent(model, model.trial_displacement(), apex) > stopped.limit);
        CHECK(descent(model, model.displacement(), apex) < stopped.limit);
        CHECK(model.trial_load_factor() != model.load_factor());
    });
    CHECK_FALSE(stopped.path.step());
    CHECK(warnings == 3); // the step, its second half, and the first quarter of that half
    CHECK_FALSE(stopped.path.report().converged);
    CHECK(stopped.path.report().num_substeps == 1);
    CHECK(stopped.path.report().bisection_depth == 2);
    CHECK(stopped.path.report().lambda == lambda);
    CHECK(stopped.path.report().dlambda == 0.0);
    CHECK(stopped.path.report().arc_length == 0.0);

    CHECK(stopped.path.path_length() == travelled);
    CHECK(stopped.path.num_steps() == before);
    CHECK(stopped.path.load_factor() == lambda);
    CHECK(stopped.model.load_factor() == lambda);
    CHECK(stopped.model.trial_load_factor() == lambda);
    CHECK(stopped.descent_of(apex) == start);

    // A run ends at the step that fails.
    stopped.path.set_failure_callback({});
    CHECK(stopped.path.step_n(3) == solve::StepVerdict::stop);
    CHECK(stopped.path.step_until(1.0) == solve::StepVerdict::stop);
    CHECK_FALSE(stopped.path.solve(3));
    CHECK(stopped.path.num_steps() == before);

    // The history of the bars and the direction were undone too: without the barrier the path
    // goes on as one that never met it.
    stopped.limit = std::numeric_limits<double>::infinity();
    stopped.advance(5);
    SteelArch clean;
    clean.advance(before + 5);
    CHECK(agree(stopped, clean));

    CHECK(stopped.path.max_bisections() == 2);
    check_usage([&] { stopped.path.set_max_bisections(-1); });
}

TEST_CASE("a checkpoint gives the same path again")
{
    for (const int before : {0, 5}) {
        CAPTURE(before);
        SteelArch arch;
        arch.path.setup();
        arch.advance(before);
        const auto kept = arch.path.checkpoint();

        SteelArch clean;
        clean.advance(before + 6);
        arch.advance(6);
        REQUIRE(agree(arch, clean));

        // Away from there, the other way and with another length, and back to the checkpoint.
        arch.path.reverse();
        arch.path.set_arc_length(0.3 * SteelArch::length);
        arch.advance(2);
        arch.path.restore(kept);
        CHECK(arch.path.num_steps() == before);
        CHECK(arch.path.arc_length() == SteelArch::length);
        arch.advance(6);
        CHECK(agree(arch, clean));
        CHECK(arch.path.num_steps() == before + 6);
    }
}

TEST_CASE("a sustained load stays while another one grows along the path")
{
    const double held = 0.3 * peak();
    Arch arch{elastic()};
    arch.model.load_case("dead").add_load(apex, 0.0, -held);
    arch.model.load_case("push").add_load(apex, 0.0, -2.0);

    fall_n::NonlinearAnalysis gravity{arch.model};
    gravity.set_log(solve::Trace::off);
    REQUIRE(gravity.solve_incremental({.count = 2}, solve::LoadControl{{{"dead", 1.0}}}));

    arch.path.set_arc_length(0.005);
    // Every case cannot grow together from here, with one of them already at 1.
    check_usage([&] { arch.path.step(); });

    // The coefficient of the combination scales λ: the load that grows is 0.5 λ times 2.
    arch.path.set_combination({{"push", 0.5}});
    double highest = 0.0;
    for (int i = 0; i < 40; ++i) {
        REQUIRE(arch.path.step());
        const double lambda = arch.path.load_factor();
        CHECK(std::abs(held + lambda - arch_load(arch.descent_of(apex))) <= 1.0e-7 * peak());
        CHECK(arch.model.load_factor("dead") == 1.0);
        CHECK(arch.model.load_factor("push") == doctest::Approx(0.5 * lambda));
        highest = std::max(highest, lambda);
    }
    CHECK(highest == doctest::Approx(peak() - held).epsilon(0.01));
    CHECK(arch.descent_of(apex) > 2.0 * rise);

    check_usage([&] {
        arch.path.set_combination({{"wind", 1.0}});
        arch.path.step();
    });
}

TEST_CASE("a path goes on from the level that load control reached")
{
    Arch arch{elastic()};
    arch.model.load_case("dead").add_load(apex, 0.0, -0.1);
    arch.model.load_case("live").add_load(apex, 0.0, -0.2);
    const fall_n::bc::LoadCombination factored{{"dead", 1.2}, {"live", 1.6}};

    fall_n::NonlinearAnalysis analysis{arch.model};
    analysis.set_log(solve::Trace::off);
    REQUIRE(analysis.solve_incremental({.count = 2}, solve::LoadControl{factored}));

    arch.path.set_combination(factored);
    arch.path.set_arc_length(0.005);
    arch.path.setup();
    CHECK(arch.path.load_factor() == doctest::Approx(1.0));
    REQUIRE(arch.path.step());
    CHECK(arch.path.load_factor() > 1.0);
    const double load = arch.path.load_factor() * (1.2 * 0.1 + 1.6 * 0.2);
    CHECK(std::abs(load - arch_load(arch.descent_of(apex))) <= 1.0e-7 * peak());
}

TEST_CASE("a target and a director end a run")
{
    constexpr double length = 0.01;
    Arch arch{elastic()};
    arch.model.add_load(apex, 0.0, -1.0);
    arch.path.set_arc_length(length);

    // The last step is shortened to the target, and the arc length that was set stays.
    REQUIRE(arch.path.step_until(2.5 * length) == solve::StepVerdict::proceed);
    CHECK(arch.path.num_steps() == 3);
    CHECK(arch.path.time() == doctest::Approx(2.5 * length));
    CHECK(arch.descent_of(apex) == doctest::Approx(2.5 * length).epsilon(1.0e-6));
    CHECK(arch.path.arc_length() == length);

    // A director ends the run past the limit point, where the load falls.
    double before = arch.path.load_factor();
    const solve::StepDirector<BarModel> falling =
        solve::stop_on([&before](const auto& /*event*/, const auto& model) {
            const bool falls = model.load_factor() < before;
            before = model.load_factor();
            return falls;
        });
    CHECK(arch.path.step_n(100, falling) == solve::StepVerdict::stop);
    CHECK(arch.path.num_steps() < 10);
    CHECK(arch.descent_of(apex) > rise * (1.0 - 1.0 / std::sqrt(3.0)));

    // solve() runs with the director that was set, and a director is not a failure.
    arch.path.set_director(solve::stop_on(
        [](const auto& /*event*/, const auto& model) { return model.load_factor() < 0.0; }));
    CHECK(arch.path.solve(100));
    CHECK(arch.path.load_factor() < 0.0);
    CHECK(arch.path.num_steps() < 14);
}

TEST_CASE("the observer of a path hears its steps and its ends")
{
    SteelArch arch;
    Listener listener;
    arch.path.set_observer(listener);
    REQUIRE(arch.path.solve(4));
    CHECK(listener.starts == 1);
    CHECK(listener.ends == 1);
    REQUIRE(listener.lengths.size() == 4);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(listener.lengths[i] == static_cast<double>(i + 1) * SteelArch::length);
    }
}

TEST_CASE("an arc-length analysis reports the errors of use")
{
    Arch arch{elastic()};
    check_usage([&] { arch.path.set_arc_length(0.0); });
    check_usage([&] { arch.path.set_arc_length(-0.1); });
    check_usage([&] { arch.path.step(); }); // no arc length

    arch.path.set_arc_length(0.01);
    check_usage([&] { arch.path.step(); }); // no load
    CHECK(arch.path.num_steps() == 0);

    arch.model.add_load(apex, 0.0, -1.0);
    CHECK(arch.path.step());
}
