// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that a residual term registered in a model (Model::add_term) is part of the problem that
// every analysis solves. A set of springs to the ground on the loaded face of an elastic cube
// stiffens it: the linear and the nonlinear analysis reach the equilibrium of the elements plus
// the springs, and the dynamic analysis feels them in its residual and in its Jacobian. Springs
// to a ground that moved have a force at rest, and the linear analysis carries it.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <memory>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/StepDirector.hh>

namespace {

namespace elem = fall_n::elem;
namespace mat = fall_n::mat;

using Solid = elem::Continuum<mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

constexpr std::array<std::size_t, 4> loaded{1, 3, 5, 7}; // nodes of the face x = 1
constexpr double nodal_load = 0.25;

/// Springs of stiffness k from the ground to some entries of the local vector. It counts the
/// calls of the model.
struct Ground {
    std::array<PetscInt, 4> rows{};
    double k{0.0};
    double shift{0.0}; ///< displacement of the ground [L]
    int* forces{nullptr};
    int* tangents{nullptr};

    void add_K(Mat K) const
    {
        for (const PetscInt row : rows) {
            REQUIRE(MatSetValuesLocal(K, 1, &row, 1, &row, &k, ADD_VALUES) == PETSC_SUCCESS);
        }
    }
    void add_internal_force(fall_n::petsc::DofField u, fall_n::petsc::DofField f) const
    {
        std::array<PetscScalar, 4> values{};
        REQUIRE(VecGetValues(u, 4, rows.data(), values.data()) == PETSC_SUCCESS);
        for (auto& value : values) {
            value = k * (value - shift);
        }
        REQUIRE(VecSetValues(f, 4, rows.data(), values.data(), ADD_VALUES) == PETSC_SUCCESS);
        if (forces != nullptr) {
            ++*forces;
        }
    }
    void add_K_T(fall_n::petsc::DofField /*u*/, Mat K) const
    {
        add_K(K);
        if (tangents != nullptr) {
            ++*tangents;
        }
    }
    void commit(fall_n::petsc::DofField /*u*/) const {}
    void revert() const {}
};
static_assert(elem::ResidualTerm<Ground>);

/// An elastic unit cube clamped at x = 0 and pulled along x at the four nodes of x = 1.
struct Cube {
    fall_n::Domain<3> domain;
    std::unique_ptr<SolidModel> model;

    Cube()
    {
        domain.reserve_nodes(8);
        PetscInt id = 0;
        for (int k = 0; k < 2; ++k) {
            for (int j = 0; j < 2; ++j) {
                for (int i = 0; i < 2; ++i) {
                    domain.add_node(id++, static_cast<double>(i), static_cast<double>(j),
                                    static_cast<double>(k));
                }
            }
        }
        std::array<PetscInt, 8> nodes{0, 1, 2, 3, 4, 5, 6, 7};
        domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                            nodes.data());
        domain.build();
        model = std::make_unique<SolidModel>(
            domain, fall_n::Material<mat::Solid3D>{mat::LinearElastic3D{200.0, 0.3}});
        model->fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        model->setup();
        for (const std::size_t node : loaded) {
            model->add_load(node, nodal_load, 0.0, 0.0);
        }
    }

    /// The springs on the x displacement of the loaded nodes.
    [[nodiscard]] Ground springs(double k, int* forces = nullptr, int* tangents = nullptr) const
    {
        Ground ground{.k = k, .forces = forces, .tangents = tangents};
        for (std::size_t i = 0; i < loaded.size(); ++i) {
            ground.rows[i] = model->node(loaded[i]).dof(0);
        }
        return ground;
    }

    /// The x displacement of node 7 in the displacement of the model.
    [[nodiscard]] double tip() const
    {
        const PetscInt row = model->node(7).dof(0);
        PetscScalar value = 0.0;
        REQUIRE(VecGetValues(model->displacement(), 1, &row, &value) == PETSC_SUCCESS);
        return value;
    }

    /// The largest unbalanced force at the loaded entries: the internal force of the model,
    /// elements and terms, at its displacement, against the nodal load.
    [[nodiscard]] double unbalance()
    {
        fall_n::petsc::DMLocalVector force{model->dm()};
        REQUIRE(VecSet(force, 0.0) == PETSC_SUCCESS);
        model->add_internal_force(model->displacement(), force);
        double largest = 0.0;
        for (const std::size_t node : loaded) {
            const PetscInt row = model->node(node).dof(0);
            PetscScalar value = 0.0;
            REQUIRE(VecGetValues(force, 1, &row, &value) == PETSC_SUCCESS);
            largest = std::max(largest, std::abs(value - nodal_load));
        }
        return largest;
    }
};

} // namespace

TEST_CASE("the linear and the nonlinear analysis solve the model with its terms")
{
    // Without the springs.
    Cube bare;
    fall_n::LinearAnalysis bare_linear{*bare.model};
    REQUIRE(bare_linear.solve());
    const double free_tip = bare.tip();
    CHECK(free_tip > 0.0);
    CHECK(bare.unbalance() < 1.0e-10);

    // With the springs the cube moves less, and the equilibrium is the one of the elements and
    // the springs together.
    Cube linear;
    linear.model->add_term(linear.springs(40.0));
    fall_n::LinearAnalysis direct{*linear.model};
    REQUIRE(direct.solve());
    CHECK(linear.tip() > 0.0);
    CHECK(linear.tip() < 0.9 * free_tip);
    CHECK(linear.unbalance() < 1.0e-10);

    // The nonlinear analysis reaches the same state of the same model.
    Cube nonlinear;
    int forces = 0;
    int tangents = 0;
    nonlinear.model->add_term(nonlinear.springs(40.0, &forces, &tangents));
    fall_n::NonlinearAnalysis newton{*nonlinear.model};
    REQUIRE(newton.solve());
    CHECK(forces > 0);
    CHECK(tangents > 0);
    CHECK(nonlinear.unbalance() < 1.0e-10);
    CHECK(nonlinear.tip() == doctest::Approx(linear.tip()).epsilon(1.0e-10));
}

TEST_CASE("the force that a term has at rest is an action of the linear analysis")
{
    constexpr double shift = 0.01;
    const auto moved_ground = [](Cube& cube) {
        Ground ground = cube.springs(40.0);
        ground.shift = shift;
        cube.model->add_term(ground);
        CHECK_FALSE(cube.model->load_driven());
    };
    Cube still;
    still.model->add_term(still.springs(40.0));
    REQUIRE(fall_n::LinearAnalysis{*still.model}.solve());

    Cube linear;
    moved_ground(linear);
    REQUIRE(fall_n::LinearAnalysis{*linear.model}.solve());
    CHECK(linear.tip() > still.tip());
    CHECK(linear.unbalance() < 1.0e-10);

    Cube nonlinear;
    moved_ground(nonlinear);
    REQUIRE(fall_n::NonlinearAnalysis{*nonlinear.model}.solve());
    CHECK(linear.tip() == doctest::Approx(nonlinear.tip()).epsilon(1.0e-10));
}

TEST_CASE("the dynamic analysis feels the terms of the model in its residual and its Jacobian")
{
    const auto run = [](double stiffness, int* forces, int* tangents) {
        Cube cube;
        if (stiffness > 0.0) {
            cube.model->add_term(cube.springs(stiffness, forces, tangents));
        }
        cube.model->set_density(1.0);
        fall_n::bc::Pattern<3> actions;
        for (const std::size_t node : loaded) {
            actions.add_load(
                {.node_id = node, .components = {fall_n::bc::constant(nodal_load), {}, {}}});
        }
        fall_n::DynamicAnalysis dynamics{*cube.model};
        dynamics.model().set_pattern(actions);
        dynamics.set_time_step(0.01);
        REQUIRE(dynamics.step_n(8) == fall_n::solve::StepVerdict::proceed);
        return cube.tip();
    };

    int forces = 0;
    int tangents = 0;
    const double free_tip = run(0.0, nullptr, nullptr);
    const double held_tip = run(400.0, &forces, &tangents);
    CHECK(forces > 0);
    CHECK(tangents > 0);
    CHECK(free_tip > 0.0);
    CHECK(held_tip > 0.0);
    CHECK(held_tip < 0.9 * free_tip);
}
