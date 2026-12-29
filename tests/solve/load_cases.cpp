// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the load cases of a model under the analyses. A linear analysis solves a load
// combination, and for an elastic model its solution is the combination of the solutions of the
// cases. A load control moves the cases of its combination and holds the others, so a case that
// an earlier run loaded stays sustained. A displacement control does not touch the load factors
// unless it is given a combination.

#include <cstddef>
#include <utility>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/LoadCombination.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/Steps.hh>

namespace {

namespace petsc = fall_n::petsc;
namespace bc = fall_n::bc;
namespace solve = fall_n::solve;

using Solid = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

constexpr double drift = 2.0e-3; // prescribed x displacement of one top node [L]

/// An elastic bar of four cells along z, clamped at z = 0, with two load cases: "gravity", a
/// pull along z on one top node, and "push", a force along x on another. The x displacement of
/// a third top node is prescribed, at zero.
struct Bar {
    std::pair<fall_n::Domain<3>, fall_n::mesh::BoxGrid> mesh; ///< domain and grid of the bar
    SolidModel model;

    Bar()
        : mesh{fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                            .height = 1.0,
                                                            .length = 4.0,
                                                            .num_cells_x = 1,
                                                            .num_cells_y = 1,
                                                            .num_cells_z = 4})},
          model{mesh.first, fall_n::mat::LinearElastic3D{200.0, 0.3}}
    {
        model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
        model.prescribe(top(0, 0), 0, 0.0);
        model.setup();
        model.load_case("gravity").add_load(top(1, 1), 0.0, 0.0, 2.0);
        model.load_case("push").add_load(top(1, 0), 0.5, 0.0, 0.0);
    }

    /// Node of the top face.
    [[nodiscard]] std::size_t top(int i, int j) const
    {
        return static_cast<std::size_t>(mesh.second.node_id(i, j, 4));
    }
};

double largest(Vec v)
{
    PetscReal norm = 0.0;
    REQUIRE(VecNorm(v, NORM_INFINITY, &norm) == PETSC_SUCCESS);
    return static_cast<double>(norm);
}

/// A copy of the accepted displacement of a model.
petsc::OwnedDofField accepted(const SolidModel& model)
{
    petsc::OwnedDofField out = petsc::duplicate(model.displacement());
    REQUIRE(VecCopy(model.displacement(), out) == PETSC_SUCCESS);
    return out;
}

/// Largest entry of a − b, two fields of the same layout.
double apart(petsc::DofField a, petsc::DofField b)
{
    const petsc::OwnedDofField gap = petsc::duplicate(a);
    REQUIRE(VecWAXPY(gap, -1.0, a, b) == PETSC_SUCCESS);
    return largest(gap);
}

} // namespace

TEST_CASE("a linear analysis solves a combination, the combination of the solutions of its cases")
{
    Bar gravity;
    fall_n::LinearAnalysis only_gravity{gravity.model};
    REQUIRE(only_gravity.solve(bc::LoadCombination{{"gravity", 1.0}}));
    CHECK(gravity.model.load_factor("gravity") == 1.0);
    CHECK(gravity.model.load_factor("push") == 0.0);
    const petsc::OwnedDofField u_gravity = accepted(gravity.model);

    Bar push;
    fall_n::LinearAnalysis only_push{push.model};
    REQUIRE(only_push.solve(bc::LoadCombination{{"push", 1.0}}));
    const petsc::OwnedDofField u_push = accepted(push.model);
    CHECK(largest(u_gravity) > 0.0);
    CHECK(largest(u_push) > 0.0);

    Bar both;
    fall_n::LinearAnalysis combined{both.model};
    REQUIRE(combined.solve(bc::LoadCombination{{"gravity", 1.2}, {"push", 1.6}}));
    CHECK(both.model.load_factor("gravity") == 1.2);
    CHECK(both.model.load_factor("push") == 1.6);

    const petsc::OwnedDofField expected = petsc::duplicate(u_gravity);
    REQUIRE(VecSet(expected, 0.0) == PETSC_SUCCESS);
    REQUIRE(VecAXPY(expected, 1.2, u_gravity) == PETSC_SUCCESS);
    REQUIRE(VecAXPY(expected, 1.6, u_push) == PETSC_SUCCESS);
    const double scale = largest(expected);
    CHECK(apart(both.model.displacement(), expected) <= 1.0e-12 * scale);

    // A combination is solved alone: a case that it does not name enters at 0, whatever an
    // earlier solve left in the model.
    REQUIRE(combined.solve(bc::LoadCombination{{"push", 1.0}}));
    CHECK(both.model.load_factor("gravity") == 0.0);
    CHECK(both.model.load_factor("push") == 1.0);
    CHECK(apart(both.model.displacement(), u_push) <= 1.0e-12 * largest(u_push));

    // Without a combination a linear analysis applies every case at the factor 1.
    Bar whole;
    fall_n::LinearAnalysis every_case{whole.model};
    REQUIRE(every_case.solve());
    CHECK(whole.model.load_factor("gravity") == 1.0);
    CHECK(whole.model.load_factor("push") == 1.0);
    const petsc::OwnedDofField sum = petsc::duplicate(u_gravity);
    REQUIRE(VecSet(sum, 0.0) == PETSC_SUCCESS);
    REQUIRE(VecAXPY(sum, 1.0, u_gravity) == PETSC_SUCCESS);
    REQUIRE(VecAXPY(sum, 1.0, u_push) == PETSC_SUCCESS);
    CHECK(apart(whole.model.displacement(), sum) <= 1.0e-12 * largest(sum));
}

TEST_CASE("a linear analysis that keeps its stiffness factorizes it once")
{
    // A term that counts how many times the linear stiffness is assembled.
    struct Counter {
        int* calls;
        void add_K(Mat /*K*/) const { ++*calls; }
        void add_internal_force(petsc::DofField /*u*/, petsc::DofField /*f*/) const {}
        void add_K_T(petsc::DofField /*u*/, Mat /*K*/) const {}
        void commit(petsc::DofField /*u*/) const {}
        void revert() const {}
    };
    const std::array<bc::LoadCombination, 3> combinations{
        bc::LoadCombination{{"gravity", 1.2}, {"push", 1.6}}, bc::LoadCombination{{"gravity", 1.4}},
        bc::LoadCombination{{"push", 1.0}}};
    int kept_calls = 0;
    int fresh_calls = 0;
    Bar kept;
    Bar fresh;
    kept.model.add_term(Counter{&kept_calls});
    fresh.model.add_term(Counter{&fresh_calls});
    fall_n::LinearAnalysis once{kept.model};
    fall_n::LinearAnalysis always{fresh.model};
    once.keep_stiffness(true);
    for (const auto& combination : combinations) {
        REQUIRE(once.solve(combination));
        REQUIRE(always.solve(combination));
        CHECK(apart(kept.model.displacement(), fresh.model.displacement()) == 0.0);
    }
    CHECK(kept_calls == 1);
    CHECK(fresh_calls == 3);

    // The same call again drops the stiffness that was kept.
    once.keep_stiffness(true);
    REQUIRE(once.solve(combinations[0]));
    CHECK(kept_calls == 2);
}

TEST_CASE("a load control moves the cases of its combination and holds the others")
{
    Bar bar;
    auto& model = bar.model;
    fall_n::NonlinearAnalysis analysis{model};
    analysis.set_log(solve::Trace::off);

    // First run: gravity grows from 0 to 1 and push stays at 0.
    REQUIRE(analysis.solve_incremental({.count = 2}, solve::LoadControl{{{"gravity", 1.0}}}));
    CHECK(model.load_factor("gravity") == 1.0);
    CHECK(model.load_factor("push") == 0.0);

    // Second run, from that equilibrium: push grows and gravity stays sustained at 1. Half way
    // the model holds the whole gravity and half the push.
    analysis.begin_incremental({.count = 2}, solve::LoadControl{{{"push", 1.0}}},
                               solve::Start::converged);
    REQUIRE(analysis.step());
    CHECK(model.load_factor("gravity") == 1.0);
    CHECK(model.load_factor("push") == 0.5);
    REQUIRE(analysis.step());
    CHECK(model.load_factor("gravity") == 1.0);
    CHECK(model.load_factor("push") == 1.0);

    // The model is elastic, so the two runs end where one linear solve of every case ends.
    Bar reference;
    fall_n::LinearAnalysis linear{reference.model};
    REQUIRE(linear.solve());
    const double scale = largest(reference.model.displacement());
    CHECK(scale > 0.0);
    CHECK(apart(model.displacement(), reference.model.displacement()) <= 1.0e-9 * scale);
}

TEST_CASE("a load control without a combination moves every case")
{
    Bar bar;
    auto& model = bar.model;
    fall_n::NonlinearAnalysis analysis{model};
    analysis.set_log(solve::Trace::off);
    analysis.begin_incremental({.count = 4});
    REQUIRE(analysis.step());
    CHECK(model.load_factor("gravity") == 0.25);
    CHECK(model.load_factor("push") == 0.25);
    CHECK(model.load_factor() == 0.25);
}

TEST_CASE("a displacement control holds the load that an earlier run left accepted")
{
    Bar bar;
    auto& model = bar.model;
    fall_n::NonlinearAnalysis analysis{model};
    analysis.set_log(solve::Trace::off);

    REQUIRE(analysis.solve_incremental({.count = 2}, solve::LoadControl{{{"gravity", 1.0}}}));
    const solve::DisplacementControl::Target target{
        .node = bar.top(0, 0), .dof = 0, .value = drift};
    REQUIRE(analysis.solve_incremental({.count = 2}, solve::DisplacementControl{target},
                                       solve::Start::converged));
    CHECK(model.load_factor("gravity") == 1.0);
    CHECK(model.load_factor("push") == 0.0);

    // One run that grows the same gravity with the same drift ends in the same elastic state.
    Bar together;
    fall_n::NonlinearAnalysis single{together.model};
    single.set_log(solve::Trace::off);
    const solve::DisplacementControl::Target same{
        .node = together.top(0, 0), .dof = 0, .value = drift};
    REQUIRE(single.solve_incremental(
        {.count = 2}, solve::DisplacementControl{same, bc::LoadCombination{{"gravity", 1.0}}}));
    CHECK(together.model.load_factor("gravity") == 1.0);

    const double scale = largest(together.model.displacement());
    CHECK(scale >= drift);
    CHECK(apart(model.displacement(), together.model.displacement()) <= 1.0e-9 * scale);

    // Without the gravity the state is another one, so the comparison above does see the load.
    Bar unloaded;
    fall_n::NonlinearAnalysis bare{unloaded.model};
    bare.set_log(solve::Trace::off);
    const solve::DisplacementControl::Target alone{
        .node = unloaded.top(0, 0), .dof = 0, .value = drift};
    REQUIRE(bare.solve_incremental({.count = 2}, solve::DisplacementControl{alone}));
    CHECK(apart(model.displacement(), unloaded.model.displacement()) > 1.0e-3 * scale);
}
