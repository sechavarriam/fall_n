// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that a step of DynamicAnalysis is accepted with the prescribed values of the time that
// the analysis reports. A generalized-alpha integrator evaluates its residual at a stage time,
// t_n + alpha_f dt, which is the middle of the step for the default integrator, so the values
// that the last evaluation left are not those of the end of the step.
//
// The face x = 1 of a unit cube follows u_D(t) = rate t. After each step the accepted
// displacement of a prescribed degree of freedom must be rate times time().

#include <array>
#include <cstddef>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/solve/Steppable.hh>

namespace {

using Space = fall_n::mat::Solid3D;
using SolidModel = fall_n::Model<fall_n::elem::Continuum<Space>>;

constexpr double rate = 0.01; // [L/T]
constexpr double dt = 0.1;    // [T]
constexpr std::array<std::size_t, 4> face{1, 3, 5, 7};

void create_unit_cube(fall_n::Domain<3>& D)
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

/// A unit cube clamped at x = 0 whose face x = 1 is prescribed along x.
struct Cube {
    fall_n::Domain<3> domain;
    fall_n::mat::LinearElastic3D law{1000.0, 0.0};
    fall_n::Material<Space> material{law};
    SolidModel model;

    Cube() : model{(create_unit_cube(domain), domain), material}
    {
        model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        for (const std::size_t id : face)
            model.prescribe(id, 0, 0.0);
        model.setup();
        model.set_density(1.0);
    }

    /// Writes u_D(t) = rate t on the prescribed face.
    void impose(double t)
    {
        for (const std::size_t id : face)
            model.set_prescribed(id, 0, rate * t);
    }

    /// Accepted displacement along x of one node of the prescribed face.
    [[nodiscard]] double accepted() const
    {
        return fall_n::io::nodal_dof_value(model, model.displacement(), face[0], 0);
    }
};

} // namespace

TEST_CASE("a dynamic step is accepted with the prescribed values of its end time")
{
    Cube cube;
    fall_n::DynamicAnalysis dyn{cube.model};
    cube.model.set_prescribed_function([&cube](double t) { cube.impose(t); });
    dyn.set_time_step(dt);

    // The default integrator evaluates its residual at the middle of the step.
    for (int n = 1; n <= 3; ++n) {
        REQUIRE(dyn.step());
        CHECK(dyn.time() == doctest::Approx(n * dt));
        CHECK(cube.accepted() == doctest::Approx(rate * dyn.time()).epsilon(1.0e-12));
    }
}

TEST_CASE("the end time is also that of an integrator whose stage is the end of the step")
{
    Cube cube;
    fall_n::DynamicAnalysis dyn{cube.model};
    cube.model.set_prescribed_function([&cube](double t) { cube.impose(t); });
    dyn.set_time_step(dt);
    REQUIRE(TSAlpha2SetRadius(dyn.ts(), 0.0) == PETSC_SUCCESS);

    for (int n = 1; n <= 3; ++n) {
        REQUIRE(dyn.step());
        CHECK(cube.accepted() == doctest::Approx(rate * dyn.time()).epsilon(1.0e-12));
    }
}

TEST_CASE("a manual commit accepts the prescribed values of the time of the integrator")
{
    Cube cube;
    fall_n::DynamicAnalysis dyn{cube.model};
    cube.model.set_prescribed_function([&cube](double t) { cube.impose(t); });
    dyn.set_time_step(dt);
    dyn.set_commit_rule(fall_n::solve::CommitRule::manual);

    REQUIRE(dyn.step());
    // Nothing is accepted yet.
    CHECK(cube.accepted() == 0.0);
    dyn.commit();
    CHECK(cube.accepted() == doctest::Approx(rate * dyn.time()).epsilon(1.0e-12));
}
