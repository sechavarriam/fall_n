// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the displacement at p = 0 of an incremental run of NonlinearAnalysis, solve::Start: a
// run that holds the load of the run before it starts at that equilibrium with
// Start::converged, also in another analysis of the same model, and from zero by default.

#include <array>
#include <cmath>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/solve/Steps.hh>

namespace {

using CubeModel =
    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>>;

// Unit cube of one Hex8 cell.
void build_cube(fall_n::Domain<3>& domain)
{
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    domain.add_node(2, 0.0, 1.0, 0.0);
    domain.add_node(3, 1.0, 1.0, 0.0);
    domain.add_node(4, 0.0, 0.0, 1.0);
    domain.add_node(5, 1.0, 0.0, 1.0);
    domain.add_node(6, 0.0, 1.0, 1.0);
    domain.add_node(7, 1.0, 1.0, 1.0);
    std::array<PetscInt, 8> corners{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                        corners.data());
    domain.build();
}

// Largest entry of |a − b| over two vectors of one layout.
double largest_gap(Vec a, Vec b)
{
    Vec gap;
    VecDuplicate(a, &gap);
    VecWAXPY(gap, -1.0, b, a);
    PetscReal largest = 0.0;
    VecNorm(gap, NORM_INFINITY, &largest);
    VecDestroy(&gap);
    return largest;
}

// Control law that holds the reference load of the run at every p.
auto hold_load()
{
    return fall_n::solve::make_control(
        [](double, fall_n::petsc::Unknowns f_full, fall_n::petsc::Unknowns f_ext, CubeModel*) {
            FALL_N_PETSC_CHECK(VecCopy(f_full, f_ext));
        });
}

} // namespace

TEST_CASE("a run from the converged displacement starts at the equilibrium of the run before")
{
    fall_n::Domain<3> domain;
    build_cube(domain);
    const fall_n::Material<fall_n::mat::Solid3D> material{fall_n::mat::LinearElastic3D{200.0, 0.3}};
    CubeModel model{domain, material};
    model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();
    for (const std::size_t node : {1u, 3u, 5u, 7u})
        model.add_load(node, 0.25, 0.0, 0.0);

    fall_n::NonlinearAnalysis analysis{model};
    analysis.set_log(fall_n::solve::Trace::off);
    REQUIRE(analysis.solve_incremental({.count = 2}));
    const auto accepted = analysis.copy_solution();
    PetscReal size = 0.0;
    VecNorm(accepted.get(), NORM_INFINITY, &size);
    REQUIRE(size > 1.0e-3);

    SUBCASE("the same analysis continues with no iteration")
    {
        analysis.begin_incremental({.count = 1}, hold_load(), fall_n::solve::Start::converged);
        CHECK(largest_gap(analysis.solution(), accepted.get()) == 0.0);
        REQUIRE(analysis.step());
        CHECK(analysis.report().num_iter == 0);
        CHECK(largest_gap(analysis.solution(), accepted.get()) <= 1.0e-12 * size);
    }
    SUBCASE("by default a run starts from zero and iterates back")
    {
        analysis.begin_incremental({.count = 1}, hold_load());
        PetscReal start = 1.0;
        VecNorm(analysis.solution(), NORM_INFINITY, &start);
        CHECK(start == 0.0);
        REQUIRE(analysis.step());
        CHECK(analysis.report().num_iter >= 1);
        CHECK(largest_gap(analysis.solution(), accepted.get()) <= 1.0e-10 * size);
    }
    SUBCASE("another analysis of the model starts from the displacement of the model")
    {
        fall_n::NonlinearAnalysis other{model};
        other.set_log(fall_n::solve::Trace::off);
        REQUIRE(
            other.solve_incremental({.count = 1}, hold_load(), fall_n::solve::Start::converged));
        CHECK(other.report().num_iter == 0);
        CHECK(largest_gap(other.solution(), accepted.get()) <= 1.0e-12 * size);
    }
}
