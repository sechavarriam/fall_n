// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The lumped mass of an element and of a model.
//
// elem::detail::lump gives the diagonal mass of an element from its consistent mass matrix: the
// row sums where every one is positive, and the diagonal scaled to keep the mass of each
// direction otherwise. An element that lumps its mass models elem::MassLumping, and
// Model::lumped_mass sums the elements into a vector of unknowns without forming a matrix.

#include <array>
#include <cstddef>
#include <utility>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/capabilities.hh>

namespace {

namespace elem = fall_n::elem;
namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;

using Solid = elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

// The continuum, the bar and the Timoshenko beam lump their mass, and a model of them offers
// the lumped mass of an explicit analysis. The type-erased handles forward it. The two-node
// elem::Beam does not lump its mass.
static_assert(elem::MassLumping<Solid>);
static_assert(elem::MassLumping<elem::Truss<3>>);
static_assert(elem::MassLumping<elem::TimoshenkoBeam<2>>);
static_assert(elem::MassLumping<fall_n::Element>);
static_assert(elem::MassLumping<elem::StructuralElement>);
static_assert(!elem::MassLumping<elem::Beam<fall_n::mat::Timoshenko3D, 3>>);
static_assert(solve::MassLumping<SolidModel>);
static_assert(solve::MassLumping<fall_n::Model<elem::Truss<3>>>);
static_assert(solve::MassLumping<fall_n::FrameModel>);
static_assert(!solve::MassLumping<fall_n::Model<elem::Beam<fall_n::mat::Timoshenko3D, 3>>>);

constexpr double rho = 2.5; // mass density of the box [M/L³]

} // namespace

TEST_CASE("the row sums are the lumped mass where every one is positive")
{
    // A two-node bar of mass 6 in two directions: the block (2 1; 1 2) in each direction.
    Eigen::MatrixXd consistent = Eigen::MatrixXd::Zero(4, 4);
    for (const Eigen::Index d : {0, 1}) {
        consistent(d, d) = 2.0;
        consistent(d, 2 + d) = 1.0;
        consistent(2 + d, d) = 1.0;
        consistent(2 + d, 2 + d) = 2.0;
    }
    const Eigen::VectorXd mass = elem::detail::lump(consistent, 2);
    REQUIRE(mass.size() == 4);
    for (Eigen::Index i = 0; i < 4; ++i) {
        CHECK(mass[i] == 3.0);
    }
}

TEST_CASE("a model of elements with one mass form refuses a lumped one")
{
    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    std::array<PetscInt, 2> conn{0, 1};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, 0, conn.data());
    domain.build();
    const fall_n::Material<fall_n::mat::Timoshenko3D> section{fall_n::mat::ElasticSection3D{
        {.E = 1.0, .G = 1.0, .A = 1.0, .Iy = 1.0, .Iz = 1.0, .J = 1.0, .ky = 1.0, .kz = 1.0}}};
    fall_n::Model<elem::Beam<fall_n::mat::Timoshenko3D, 3>> model{domain, section};
    CHECK_THROWS_AS(model.set_lumping(elem::Lumping::row_sum), fall_n::Error);
    CHECK_NOTHROW(model.set_lumping(elem::Lumping::consistent));
}

TEST_CASE("the scaled diagonal replaces row sums that are not positive")
{
    // Three nodes in one direction, with the negative row sum of a corner node of a
    // serendipity cell: the row sums are -1, 6 and 5, and the mass of the element is 10.
    Eigen::MatrixXd consistent(3, 3);
    consistent << 4.0, -3.0, -2.0, -3.0, 8.0, 1.0, -2.0, 1.0, 6.0;
    const Eigen::VectorXd row_sums = consistent.rowwise().sum();
    REQUIRE(row_sums[0] < 0.0);

    const Eigen::VectorXd mass = elem::detail::lump(consistent, 1);
    REQUIRE(mass.size() == 3);
    CHECK(mass[0] == doctest::Approx(10.0 * 4.0 / 18.0).epsilon(1.0e-14));
    CHECK(mass[1] == doctest::Approx(10.0 * 8.0 / 18.0).epsilon(1.0e-14));
    CHECK(mass[2] == doctest::Approx(10.0 * 6.0 / 18.0).epsilon(1.0e-14));
    CHECK((mass.array() > 0.0).all());
    CHECK(mass.sum() == doctest::Approx(row_sums.sum()).epsilon(1.0e-14));

    // Two directions keep their masses apart: the second one has twice the mass.
    Eigen::MatrixXd both = Eigen::MatrixXd::Zero(6, 6);
    for (Eigen::Index a = 0; a < 3; ++a) {
        for (Eigen::Index b = 0; b < 3; ++b) {
            both(2 * a, 2 * b) = consistent(a, b);
            both(2 * a + 1, 2 * b + 1) = 2.0 * consistent(a, b);
        }
    }
    const Eigen::VectorXd split = elem::detail::lump(both, 2);
    for (Eigen::Index a = 0; a < 3; ++a) {
        CHECK(split[2 * a] == doctest::Approx(mass[a]).epsilon(1.0e-14));
        CHECK(split[2 * a + 1] == doctest::Approx(2.0 * mass[a]).epsilon(1.0e-14));
    }

    // A zero matrix has no mass.
    CHECK(elem::detail::lump(Eigen::MatrixXd::Zero(3, 3), 1).isZero(0.0));
}

TEST_CASE("a model lumps the mass of its elements without a matrix")
{
    // A free box of 2 x 1 x 1 trilinear cells, of volume 2.
    auto mesh = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                             .height = 1.0,
                                                             .length = 2.0,
                                                             .num_cells_x = 1,
                                                             .num_cells_y = 1,
                                                             .num_cells_z = 2});
    SolidModel model{mesh.first, fall_n::mat::LinearElastic3D{200.0, 0.3}};
    model.setup();
    model.set_density(rho);

    const petsc::OwnedUnknowns m = model.make_vector();
    model.lumped_mass(m);

    // Every unknown has a positive mass, and each direction carries the mass of the box.
    PetscReal least = 0.0;
    REQUIRE(VecMin(m, nullptr, &least) == PETSC_SUCCESS);
    CHECK(least > 0.0);
    PetscScalar total = 0.0;
    REQUIRE(VecSum(m, &total) == PETSC_SUCCESS);
    CHECK(total == doctest::Approx(3.0 * rho * 2.0).epsilon(1.0e-12));

    // On trilinear cells it is the row sum of the consistent mass matrix of the model.
    const petsc::OwnedMat M = model.make_matrix();
    model.assemble_M(M);
    const petsc::OwnedUnknowns row_sums = model.make_vector();
    REQUIRE(MatGetRowSum(M, row_sums) == PETSC_SUCCESS);
    REQUIRE(VecAXPY(row_sums, -1.0, m) == PETSC_SUCCESS);
    PetscReal gap = 0.0;
    REQUIRE(VecNorm(row_sums, NORM_INFINITY, &gap) == PETSC_SUCCESS);
    CHECK(gap <= 1.0e-13 * rho);

    // The matrix takes the same diagonal when the model is asked for a lumped form.
    model.set_lumping(elem::Lumping::row_sum);
    model.assemble_M(M);
    const petsc::OwnedUnknowns diagonal = model.make_vector();
    REQUIRE(MatGetDiagonal(M, diagonal) == PETSC_SUCCESS);
    REQUIRE(VecAXPY(diagonal, -1.0, m) == PETSC_SUCCESS);
    REQUIRE(VecNorm(diagonal, NORM_INFINITY, &gap) == PETSC_SUCCESS);
    CHECK(gap == 0.0);
    PetscReal frobenius = 0.0;
    PetscReal norm = 0.0;
    REQUIRE(MatNorm(M, NORM_FROBENIUS, &frobenius) == PETSC_SUCCESS);
    REQUIRE(VecNorm(m, NORM_2, &norm) == PETSC_SUCCESS);
    CHECK(frobenius == doctest::Approx(norm).epsilon(1.0e-14)); // nothing off the diagonal
    model.set_lumping(elem::Lumping::consistent);

    // Without a density there is no mass.
    model.set_density(0.0);
    model.lumped_mass(m);
    PetscReal largest = 0.0;
    REQUIRE(VecNorm(m, NORM_INFINITY, &largest) == PETSC_SUCCESS);
    CHECK(largest == 0.0);
}
