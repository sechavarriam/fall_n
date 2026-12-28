// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the state of a model in its two slots. Model::displacement() is the accepted
// displacement, which only a commit writes. Model::trial_displacement() is the field of the last
// evaluation through the unknowns, or the one that set_trial left: a commit accepts it with the
// history of the terms, and a revert discards it. An analysis with solve::CommitRule::manual
// leaves its solution as the trial state, and a checkpoint brings back the accepted state across
// any number of commits.

#include <cstddef>
#include <utility>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Steppable.hh>

namespace {

namespace petsc = fall_n::petsc;

using Solid = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

constexpr double pull = 0.05; // prescribed z displacement of one top node
constexpr double load = 0.25;

/// A term without force that counts the commits and the reverts of the model, and keeps the
/// largest entry of the field of its last commit.
struct Witness {
    int* commits{nullptr};
    int* reverts{nullptr};
    double* committed_at{nullptr};

    void add_K(Mat /*K*/) const {}
    void add_internal_force(petsc::DofField /*u*/, petsc::DofField /*f*/) const {}
    void add_K_T(petsc::DofField /*u*/, Mat /*K*/) const {}
    void commit(petsc::DofField u) const
    {
        ++*commits;
        PetscReal largest = 0.0;
        REQUIRE(VecNorm(u, NORM_INFINITY, &largest) == PETSC_SUCCESS);
        *committed_at = static_cast<double>(largest);
    }
    void revert() const { ++*reverts; }
};
static_assert(fall_n::elem::ResidualTerm<Witness>);

/// An elastic unit cube clamped at z = 0, with the z displacement of one top node prescribed
/// and a load along x at another.
struct Cube {
    std::pair<fall_n::Domain<3>, fall_n::mesh::BoxGrid> mesh; ///< domain and grid of the cube
    SolidModel model;
    int commits{0};
    int reverts{0};
    double committed_at{0.0};

    Cube()
        : mesh{fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                            .height = 1.0,
                                                            .length = 1.0,
                                                            .num_cells_x = 1,
                                                            .num_cells_y = 1,
                                                            .num_cells_z = 1})},
          model{mesh.first, fall_n::mat::LinearElastic3D{200.0, 0.3}}
    {
        model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        model.prescribe(node(0, 0, 1), 2, pull);
        model.setup();
        model.add_load(node(1, 1, 1), load, 0.0, 0.0);
        model.add_term(Witness{&commits, &reverts, &committed_at});
    }

    [[nodiscard]] std::size_t node(int i, int j, int k) const
    {
        return static_cast<std::size_t>(mesh.second.node_id(i, j, k));
    }

    /// A vector of unknowns with the same value in every entry.
    [[nodiscard]] petsc::OwnedUnknowns unknowns(double value)
    {
        auto u = petsc::make_unknowns(model.dm());
        REQUIRE(VecSet(u, value) == PETSC_SUCCESS);
        return u;
    }
};

double largest(Vec v)
{
    PetscReal norm = 0.0;
    REQUIRE(VecNorm(v, NORM_INFINITY, &norm) == PETSC_SUCCESS);
    return static_cast<double>(norm);
}

/// Largest difference between two fields of the same layout.
double apart(petsc::DofField a, petsc::DofField b)
{
    const auto gap = petsc::duplicate(a);
    REQUIRE(VecWAXPY(gap, -1.0, a, b) == PETSC_SUCCESS);
    return largest(gap);
}

} // namespace

TEST_CASE("an evaluation writes the trial displacement and never the accepted one")
{
    Cube cube;
    auto& model = cube.model;
    CHECK(largest(model.displacement()) == 0.0);
    // Without a trial state the trial displacement is the accepted one.
    CHECK(model.trial_displacement().get() == model.displacement().get());

    const auto u = cube.unknowns(2.0e-3);
    const auto force = petsc::make_unknowns(model.dm());
    model.add_internal_force(u, force);

    // The trial field holds the unknowns and the prescribed value, and the accepted one is
    // still the virgin state.
    CHECK(model.trial_displacement().get() != model.displacement().get());
    CHECK(largest(model.trial_displacement()) == pull);
    CHECK(largest(model.displacement()) == 0.0);
    CHECK(largest(force) > 0.0);
    CHECK(cube.commits == 0);

    // A revert discards the trial displacement with the trial history.
    model.revert();
    CHECK(cube.reverts == 1);
    CHECK(model.trial_displacement().get() == model.displacement().get());
    CHECK(largest(model.displacement()) == 0.0);
}

TEST_CASE("set_trial leaves a field that only a commit accepts")
{
    Cube cube;
    auto& model = cube.model;
    // The handle of the accepted displacement stays the same vector across commits.
    const petsc::DofField accepted = model.displacement();

    const auto u = cube.unknowns(3.0e-3);
    model.set_trial(u);
    CHECK(largest(model.trial_displacement()) == pull);
    CHECK(largest(model.displacement()) == 0.0);
    CHECK(cube.commits == 0);

    // The commit accepts the displacement and the history of the terms together.
    const auto proposed = petsc::duplicate(model.trial_displacement());
    REQUIRE(VecCopy(model.trial_displacement(), proposed) == PETSC_SUCCESS);
    model.commit(u);
    CHECK(cube.commits == 1);
    CHECK(cube.committed_at == pull);
    CHECK(model.displacement().get() == accepted.get());
    CHECK(apart(model.displacement(), proposed) == 0.0);
    CHECK(model.trial_displacement().get() == model.displacement().get());

    // A revert does not undo a commit.
    model.revert();
    CHECK(apart(model.displacement(), proposed) == 0.0);
}

TEST_CASE("a commit accepts the unknowns it is given, whatever was evaluated last")
{
    Cube cube;
    auto& model = cube.model;
    const auto probed = cube.unknowns(9.0e-3);
    const auto converged = cube.unknowns(1.0e-3);
    const auto force = petsc::make_unknowns(model.dm());

    // The last evaluation is at another point, as after a line search.
    model.add_internal_force(converged, force);
    model.add_internal_force(probed, force);
    model.commit(converged);

    Cube twin;
    twin.model.commit(twin.unknowns(1.0e-3));
    CHECK(apart(model.displacement(), twin.model.displacement()) == 0.0);

    // The commit of a field, the form of a residual term, accepts that field as it is.
    const auto field = petsc::duplicate(model.displacement());
    REQUIRE(VecSet(field, 4.0e-3) == PETSC_SUCCESS);
    model.commit(petsc::DofField{field});
    CHECK(cube.commits == 2);
    CHECK(apart(model.displacement(), field) == 0.0);
}

TEST_CASE("a checkpoint brings back the accepted state across several commits")
{
    Cube cube;
    auto& model = cube.model;
    model.commit(cube.unknowns(1.0e-3));
    const auto kept = model.checkpoint();
    const auto before = petsc::duplicate(model.displacement());
    REQUIRE(VecCopy(model.displacement(), before) == PETSC_SUCCESS);

    model.commit(cube.unknowns(2.0e-3));
    model.commit(cube.unknowns(3.0e-3));
    model.set_trial(cube.unknowns(7.0e-3));
    CHECK(apart(model.displacement(), before) > 0.0);

    model.restore(kept);
    CHECK(apart(model.displacement(), before) == 0.0);
    // The trial state that was pending is gone too.
    CHECK(model.trial_displacement().get() == model.displacement().get());
}

TEST_CASE("an analysis with the manual commit rule leaves its solution as the trial state")
{
    // The nonlinear analysis.
    Cube manual;
    fall_n::NonlinearAnalysis newton{manual.model};
    newton.set_commit_rule(fall_n::solve::CommitRule::manual);
    REQUIRE(newton.solve());
    CHECK(manual.commits == 0);
    CHECK(largest(manual.model.displacement()) == 0.0);
    CHECK(largest(manual.model.trial_displacement()) >= pull);

    const auto solution = petsc::duplicate(manual.model.trial_displacement());
    REQUIRE(VecCopy(manual.model.trial_displacement(), solution) == PETSC_SUCCESS);
    newton.commit();
    CHECK(manual.commits == 1);
    CHECK(apart(manual.model.displacement(), solution) == 0.0);

    // With the automatic rule the same solution is accepted at once.
    Cube automatic;
    fall_n::NonlinearAnalysis direct{automatic.model};
    REQUIRE(direct.solve());
    CHECK(automatic.commits == 1);
    CHECK(apart(automatic.model.displacement(), solution) == 0.0);
}

TEST_CASE("the linear analysis commits its solution, or leaves it as the trial state")
{
    // By default the solution is the accepted displacement of the model.
    Cube committed;
    fall_n::LinearAnalysis direct{committed.model};
    CHECK(direct.commit_rule() == fall_n::solve::CommitRule::automatic);
    REQUIRE(direct.solve());
    CHECK(committed.commits == 1);
    CHECK(largest(committed.model.displacement()) >= pull);

    // With the manual rule it stays as the trial displacement until the program commits it.
    Cube pending;
    fall_n::LinearAnalysis deferred{pending.model};
    deferred.set_commit_rule(fall_n::solve::CommitRule::manual);
    REQUIRE(deferred.solve());
    CHECK(pending.commits == 0);
    CHECK(largest(pending.model.displacement()) == 0.0);
    CHECK(apart(pending.model.trial_displacement(), committed.model.displacement()) == 0.0);

    deferred.commit();
    CHECK(pending.commits == 1);
    CHECK(apart(pending.model.displacement(), committed.model.displacement()) == 0.0);
}
