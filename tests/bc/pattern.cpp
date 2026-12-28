// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the time functions of bc and their combinators, and bc::Pattern: nodal loads and the
// forces they evaluate, prescribed displacements, initial conditions and uniform excitations.

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/bc/Pattern.hh>

// =============================================================================
//  TimeFunction factories
// =============================================================================

TEST_CASE("time function factories")
{
    auto f_const = fall_n::bc::constant(3.14);
    CHECK(std::abs(f_const(0.0) - 3.14) < 1e-12);
    CHECK(std::abs(f_const(99.0) - 3.14) < 1e-12);

    auto f_ramp = fall_n::bc::linear_ramp(1.0, 3.0, 0.0, 10.0);
    CHECK(std::abs(f_ramp(0.5) - 0.0) < 1e-12);
    CHECK(std::abs(f_ramp(2.0) - 5.0) < 1e-12);
    CHECK(std::abs(f_ramp(5.0) - 10.0) < 1e-12);

    double omega = 2.0 * std::numbers::pi;
    auto f_harm = fall_n::bc::harmonic(1.0, omega);
    CHECK(std::abs(f_harm(0.0)) < 1e-12);
    CHECK(std::abs(f_harm(0.25) - 1.0) < 1e-10);

    auto f_cos = fall_n::bc::cosine(2.0, omega);
    CHECK(std::abs(f_cos(0.0) - 2.0) < 1e-12);

    auto f_step = fall_n::bc::step(1.0, 0.0, 5.0);
    CHECK(std::abs(f_step(0.5) - 0.0) < 1e-12);
    CHECK(std::abs(f_step(1.5) - 5.0) < 1e-12);

    auto f_pulse = fall_n::bc::pulse(1.0, 2.0, 7.0);
    CHECK(std::abs(f_pulse(0.5)) < 1e-12);
    CHECK(std::abs(f_pulse(1.5) - 7.0) < 1e-12);
    CHECK(std::abs(f_pulse(3.0)) < 1e-12);

    auto f_exp = fall_n::bc::exponential_decay(10.0, 1.0);
    CHECK(std::abs(f_exp(0.0) - 10.0) < 1e-10);
    CHECK(std::abs(f_exp(1.0) - 10.0 * std::exp(-1.0)) < 1e-10);
}

// =============================================================================
//  TimeFunction combinators
// =============================================================================

TEST_CASE("time function combinators")
{
    auto f = fall_n::bc::constant(3.0);
    auto g = fall_n::bc::constant(4.0);

    fall_n::bc::TimeFunction fg = [f, g](double t) { return f(t) * g(t); };
    CHECK(std::abs(fg(0.0) - 12.0) < 1e-12);

    fall_n::bc::TimeFunction fpg = [f, g](double t) { return f(t) + g(t); };
    CHECK(std::abs(fpg(0.0) - 7.0) < 1e-12);
}

// =============================================================================
//  Piecewise-linear TimeFunction
// =============================================================================

TEST_CASE("piecewise-linear time function")
{
    std::vector<std::pair<double, double>> data = {
        {0.0, 0.0}, {1.0, 10.0}, {2.0, 5.0}, {3.0, 15.0}};
    auto f = fall_n::bc::piecewise_linear(data);

    CHECK(std::abs(f(-1.0) - 0.0) < 1e-12);
    CHECK(std::abs(f(0.5) - 5.0) < 1e-12);
    CHECK(std::abs(f(1.5) - 7.5) < 1e-12);
    CHECK(std::abs(f(2.5) - 10.0) < 1e-12);
    CHECK(std::abs(f(5.0) - 15.0) < 1e-12);
}

// =============================================================================
//  bc::Pattern force evaluation
// =============================================================================

TEST_CASE("boundary condition force evaluation")
{
    // Checks the bc::Pattern data structure only; PETSc assembly is
    // exercised by the vibration tests.

    fall_n::bc::Pattern<3> bcs;

    fall_n::bc::NodalLoad<3> bc1;
    bc1.node_id = 5;
    bc1.components[0] = fall_n::bc::constant(100.0);
    bc1.components[1] = fall_n::bc::harmonic(50.0, 2.0 * std::numbers::pi);
    bcs.add_load(std::move(bc1));

    REQUIRE(bcs.loads().size() == 1);
    auto f = bcs.loads()[0].evaluate(0.0);
    CHECK(std::abs(f[0] - 100.0) < 1e-12);
    CHECK(std::abs(f[1]) < 1e-10);
    CHECK(std::abs(f[2]) < 1e-12);

    auto f_quarter = bcs.loads()[0].evaluate(0.25);
    CHECK(std::abs(f_quarter[1] - 50.0) < 1e-8);
}

namespace {

// A node with six degrees of freedom, three translations and three rotations, as a frame or
// shell node in 3D, with local dof indices 0..5.
struct SixDofNode {
    std::array<PetscInt, 6> ids{0, 1, 2, 3, 4, 5};
    std::size_t num_dofs() const { return 6; }
    std::span<const PetscInt> dofs() const { return ids; }
};
struct SixDofDomain {
    SixDofNode n;
    const SixDofNode& node(std::size_t) const { return n; }
};
struct SixDofModel {
    SixDofDomain d;
    SixDofDomain& domain() { return d; }
};

} // namespace

TEST_CASE("a nodal load on a node with rotations sets only the translations")
{
    Vec f;
    REQUIRE(VecCreateSeq(PETSC_COMM_SELF, 6, &f) == 0);
    ISLocalToGlobalMapping map;
    const PetscInt identity[6] = {0, 1, 2, 3, 4, 5};
    REQUIRE(ISLocalToGlobalMappingCreate(PETSC_COMM_SELF, 1, 6, identity, PETSC_COPY_VALUES,
                                         &map) == 0);
    REQUIRE(VecSetLocalToGlobalMapping(f, map) == 0);

    fall_n::bc::Pattern<3> bcs;
    fall_n::bc::NodalLoad<3> load;
    load.node_id = 0;
    load.components = {fall_n::bc::constant(1.0), fall_n::bc::constant(2.0),
                       fall_n::bc::constant(3.0)};
    bcs.add_load(std::move(load));
    bcs.add_initial_condition({0, {0.1, 0.2, 0.3}, {0.0, 0.0, 0.0}});

    SixDofModel model;
    bcs.evaluate_forces(0.0, fall_n::petsc::DofField{f}, model);
    const PetscScalar* a;
    REQUIRE(VecGetArrayRead(f, &a) == 0);
    for (int k = 0; k < 3; ++k)
        CHECK(a[k] == doctest::Approx(k + 1.0));
    for (int k = 3; k < 6; ++k)
        CHECK(a[k] == 0.0);
    REQUIRE(VecRestoreArrayRead(f, &a) == 0);

    REQUIRE(VecSet(f, 7.0) == 0);
    Vec v;
    REQUIRE(VecDuplicate(f, &v) == 0);
    REQUIRE(VecSet(v, 7.0) == 0);
    bcs.fill_initial(fall_n::petsc::DofField{f}, fall_n::petsc::DofField{v}, model);
    REQUIRE(VecGetArrayRead(f, &a) == 0);
    for (int k = 0; k < 3; ++k)
        CHECK(a[k] == doctest::Approx(0.1 * (k + 1)));
    for (int k = 3; k < 6; ++k)
        CHECK(a[k] == 7.0); // rotations keep their values
    REQUIRE(VecRestoreArrayRead(f, &a) == 0);
    REQUIRE(VecGetArrayRead(v, &a) == 0);
    for (int k = 0; k < 3; ++k)
        CHECK(a[k] == 0.0);
    for (int k = 3; k < 6; ++k)
        CHECK(a[k] == 7.0);
    REQUIRE(VecRestoreArrayRead(v, &a) == 0);

    ISLocalToGlobalMappingDestroy(&map);
    VecDestroy(&v);
    VecDestroy(&f);
}

TEST_CASE("piecewise_linear keeps the input order of points that share a time")
{
    // a drop at t = 1: (1, 5) then (1, 2)
    auto g = fall_n::bc::piecewise_linear({{0.0, 0.0}, {1.0, 5.0}, {1.0, 2.0}, {2.0, 2.0}});
    CHECK(g(0.5) == doctest::Approx(2.5));
    CHECK(g(1.5) == doctest::Approx(2.0));
    // points given out of time order are sorted by time
    auto h = fall_n::bc::piecewise_linear({{2.0, 4.0}, {0.0, 0.0}});
    CHECK(h(1.0) == doctest::Approx(2.0));
}

// =============================================================================
//  Prescribed BC evaluation
// =============================================================================

TEST_CASE("prescribed displacement boundary condition")
{
    fall_n::bc::Pattern<3> bcs;

    fall_n::bc::Prescribed pbc;
    pbc.node_id = 3;
    pbc.dof = 0;
    pbc.value = fall_n::bc::linear_ramp(0.0, 1.0, 0.0, 0.01);

    bcs.prescribe(std::move(pbc));
    REQUIRE(bcs.has_prescribed());
    CHECK(std::abs(bcs.prescribed()[0].value(0.5) - 0.005) < 1e-12);
}

// =============================================================================
//  Initial conditions
// =============================================================================

TEST_CASE("initial conditions")
{
    fall_n::bc::Pattern<3> bcs;
    bcs.add_initial_condition({1, {0.01, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    bcs.add_initial_condition({3, {0.01, 0.0, 0.0}, {0.0, 0.0, 0.0}});

    REQUIRE(bcs.initial_conditions().size() == 2);
    CHECK(std::abs(bcs.initial_conditions()[0].displacement[0] - 0.01) < 1e-15);
}

// =============================================================================
//  Ground motion BC evaluation
// =============================================================================

TEST_CASE("ground motion boundary condition")
{
    fall_n::bc::Pattern<3> bcs;
    fall_n::bc::UniformExcitation gm;
    gm.axis = 0;                                                          // x-direction
    gm.acceleration = fall_n::bc::harmonic(9.81, 2.0 * std::numbers::pi); // 1 Hz shaking

    bcs.add_excitation(std::move(gm));
    CHECK(bcs.has_excitation());
    REQUIRE(bcs.excitations().size() == 1);

    double ag = bcs.excitations()[0].acceleration(0.25);
    CHECK(std::abs(ag - 9.81) < 1e-8);
}
