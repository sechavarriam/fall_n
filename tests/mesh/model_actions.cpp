// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the actions that a model hosts besides its loads: the time of its actions, in the two
// slots of its state, the pattern of loads in time and the callables that replace its parts,
// the physical damping in the form that takes the matrices of the caller and in the form that
// assembles its own, and the influence vectors of the base excitations.

#include <cstddef>
#include <utility>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/io/query.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Damping.hh>
#include <fall_n/solve/capabilities.hh>

namespace {

namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;
namespace bc = fall_n::bc;

using Solid = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

static_assert(solve::TimeDependent<SolidModel>);
static_assert(solve::DampingAssembling<SolidModel>);
static_assert(solve::OperatorDamped<SolidModel>);
static_assert(solve::MassExcited<SolidModel>);

constexpr double density = 2.5;
constexpr double rate = 0.01;

/// An elastic bar of four cells along z, clamped at z = 0, with density. The x displacement of
/// one top node is prescribed.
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
        model.prescribe(pushed(), 0, 0.0);
        model.setup();
        model.set_density(density);
    }

    /// The top node whose x displacement is prescribed.
    [[nodiscard]] std::size_t pushed() const
    {
        return static_cast<std::size_t>(mesh.second.node_id(0, 0, 4));
    }

    /// A free top node.
    [[nodiscard]] std::size_t loaded() const
    {
        return static_cast<std::size_t>(mesh.second.node_id(1, 1, 4));
    }

    /// Prescribed x value that the model holds at the pushed node.
    [[nodiscard]] double imposed() const
    {
        return fall_n::io::nodal_dof_value(model, model.prescribed(), pushed(), 0);
    }
};

double largest(Vec v)
{
    PetscReal norm = 0.0;
    REQUIRE(VecNorm(v, NORM_INFINITY, &norm) == PETSC_SUCCESS);
    return static_cast<double>(norm);
}

double frobenius(Mat A)
{
    PetscReal norm = 0.0;
    REQUIRE(MatNorm(A, NORM_FROBENIUS, &norm) == PETSC_SUCCESS);
    return static_cast<double>(norm);
}

/// Frobenius norm of A − B, two matrices of the same model.
double apart(Mat A, Mat B)
{
    petsc::OwnedMat gap;
    REQUIRE(MatDuplicate(A, MAT_COPY_VALUES, gap.ptr()) == PETSC_SUCCESS);
    REQUIRE(MatAXPY(gap, -1.0, B, DIFFERENT_NONZERO_PATTERN) == PETSC_SUCCESS);
    return frobenius(gap);
}

} // namespace

TEST_CASE("the time of the actions of a model is a trial value until a commit accepts it")
{
    Bar bar;
    auto& model = bar.model;
    const petsc::OwnedUnknowns u = model.make_vector();

    CHECK(model.time() == 0.0);
    CHECK(model.trial_time() == 0.0);

    model.set_time(0.3);
    CHECK(model.trial_time() == 0.3);
    CHECK(model.time() == 0.0);

    model.revert();
    CHECK(model.trial_time() == 0.0);

    model.set_time(0.5);
    model.commit(u);
    CHECK(model.time() == 0.5);
    CHECK(model.trial_time() == 0.5);

    const auto kept = model.checkpoint();
    model.set_time(0.9);
    model.commit(u);
    CHECK(model.time() == 0.9);
    model.restore(kept);
    CHECK(model.time() == 0.5);
    CHECK(model.trial_time() == 0.5);
}

TEST_CASE("set_time evaluates the prescribed values and a revert returns them to the accepted time")
{
    Bar bar;
    auto& model = bar.model;
    const petsc::OwnedUnknowns u = model.make_vector();
    model.set_prescribed_function(
        [&bar](double t) { bar.model.set_prescribed(bar.pushed(), 0, rate * t); });

    model.set_time(2.0);
    CHECK(bar.imposed() == doctest::Approx(2.0 * rate));

    // The commit accepts the displacement with the prescribed value of the trial time.
    model.commit(u);
    CHECK(fall_n::io::nodal_dof_value(model, model.displacement(), bar.pushed(), 0) ==
          doctest::Approx(2.0 * rate));

    // A later trial time moves the prescribed value, and a revert brings back that of the
    // accepted time.
    model.set_time(3.0);
    CHECK(bar.imposed() == doctest::Approx(3.0 * rate));
    model.revert();
    CHECK(model.trial_time() == 2.0);
    CHECK(bar.imposed() == doctest::Approx(2.0 * rate));
}

TEST_CASE("the residual subtracts the forces of the pattern, or of the callable set after it")
{
    Bar bar;
    auto& model = bar.model;
    const petsc::OwnedUnknowns u = model.make_vector();
    const petsc::OwnedUnknowns r = model.make_vector();

    bc::Pattern<3> pattern;
    pattern.add_load(
        {.node_id = bar.loaded(),
         .components = {bc::TimeFunction{}, bc::TimeFunction{}, [](double t) { return 2.0 * t; }}});
    model.set_pattern(pattern);

    // At u = 0 the internal force is zero, so the residual is minus the force of the pattern.
    model.set_time(1.5);
    model.assemble_residual(u, r);
    CHECK(largest(r) == doctest::Approx(3.0));
    model.set_time(0.25);
    model.assemble_residual(u, r);
    CHECK(largest(r) == doctest::Approx(0.5));

    // A callable set after the pattern replaces its loads.
    model.set_force_function(
        [](double t, petsc::Unknowns f) { REQUIRE(VecSet(f, 7.0 * t) == PETSC_SUCCESS); });
    model.set_time(1.0);
    model.assemble_residual(u, r);
    CHECK(largest(r) == doctest::Approx(7.0));

    // And a pattern with loads set after the callable replaces it.
    model.set_pattern(pattern);
    model.assemble_residual(u, r);
    CHECK(largest(r) == doctest::Approx(2.0));
    model.revert();
}

TEST_CASE("the damping of a model in the form that takes M and K_0 and in the one that builds them")
{
    Bar bar;
    auto& model = bar.model;

    const petsc::OwnedMat M = model.make_matrix();
    model.assemble_M(M);
    const petsc::OwnedMat K_0 = model.make_matrix();
    model.assemble_K(K_0);
    const petsc::OwnedMat C = model.make_matrix();

    // Without a damping the model offers no C.
    CHECK_FALSE(model.has_damping());
    CHECK_THROWS_AS(model.assemble_C(M, K_0, C), fall_n::Error);

    const double a_0 = 0.4;
    const double a_1 = 1.0e-3;
    model.set_damping(solve::Rayleigh{.alpha_M = a_0, .beta_K = a_1});
    CHECK(model.has_damping());

    // C = a_0 M + a_1 K_0, by the form that takes the matrices of the caller.
    model.assemble_C(M, K_0, C);
    petsc::OwnedMat expected;
    REQUIRE(MatDuplicate(K_0, MAT_COPY_VALUES, expected.ptr()) == PETSC_SUCCESS);
    REQUIRE(MatScale(expected, a_1) == PETSC_SUCCESS);
    REQUIRE(MatAXPY(expected, a_0, M, SAME_NONZERO_PATTERN) == PETSC_SUCCESS);
    CHECK(frobenius(C) > 0.0);
    CHECK(apart(C, expected) <= 1.0e-12 * frobenius(expected));

    // The form that assembles its own M and K_0 gives the same matrix, and a second call does
    // not add to the first.
    const petsc::OwnedMat own = model.make_matrix();
    model.assemble_C(own);
    CHECK(apart(own, C) == 0.0);
    model.assemble_C(M, K_0, C);
    CHECK(apart(own, C) == 0.0);

    // The function of solve takes the form that reads the matrices of its caller.
    const petsc::OwnedMat chosen = model.make_matrix();
    solve::assemble_damping(model, M, K_0, chosen);
    CHECK(apart(chosen, C) == 0.0);
}

TEST_CASE("prepare_excitation builds M g and the residual adds the base excitation")
{
    Bar bar;
    auto& model = bar.model;
    const petsc::OwnedUnknowns u = model.make_vector();
    const petsc::OwnedUnknowns r = model.make_vector();

    bc::Pattern<3> pattern;
    pattern.add_excitation({.axis = 2, .acceleration = [](double t) { return 3.0 * t; }});
    model.set_pattern(pattern);
    model.set_time(1.0);

    // The influence vectors need the mass, which an analysis lends.
    CHECK_THROWS_AS(model.assemble_residual(u, r), fall_n::Error);

    const petsc::OwnedMat M = model.make_matrix();
    model.assemble_M(M);
    solve::prepare_excitation(model, M);
    model.assemble_residual(u, r);

    // At u = 0 the residual is a_g(t) (M g + M_fc g_c). Its entries add up to a_g times the mass
    // that the unknowns carry, ρ (3 + 1/2): the cell at the clamp gives a third of its mass
    // through its free nodes and a sixth through their coupling with the clamped ones.
    PetscScalar total = 0.0;
    REQUIRE(VecSum(r, &total) == PETSC_SUCCESS);
    CHECK(static_cast<double>(total) == doctest::Approx(3.0 * density * (3.0 + 1.0 / 2.0)));
    model.revert();
}
