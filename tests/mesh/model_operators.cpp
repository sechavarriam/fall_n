// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the operations with which a model delivers finished objects to an analysis: make_vector
// and make_matrix give a vector and a matrix in its layouts, and assemble_K, assemble_K_T and
// assemble_M write a finished operator whatever the matrix held. They stand on the forms that
// add into an object of the caller (add_K, add_K_T), which is how the test checks them.

#include <cstddef>
#include <utility>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/capabilities.hh>

namespace {

namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;

using Solid = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

// A model offers the operators that need no action of it: the linear stiffness, the mass, and
// the commit and the checkpoint of its state.
static_assert(solve::StiffnessAssembling<SolidModel>);
static_assert(solve::MassAssembling<SolidModel>);
static_assert(solve::HistoryCommitting<SolidModel>);
static_assert(solve::StateCheckpointing<SolidModel>);

constexpr double density = 2.5;
constexpr double spring = 7.0;

/// A term with one stiffness entry between two unknowns that no element couples.
struct FarSpring {
    PetscInt row{0};
    PetscInt col{0};

    void add_K(Mat K) const
    {
        REQUIRE(MatSetValue(K, row, col, spring, ADD_VALUES) == PETSC_SUCCESS);
    }
    void add_internal_force(petsc::DofField /*u*/, petsc::DofField /*f*/) const {}
    void add_K_T(petsc::DofField /*u*/, Mat K) const
    {
        REQUIRE(MatSetValue(K, row, col, spring, ADD_VALUES) == PETSC_SUCCESS);
    }
    void commit(petsc::DofField /*u*/) const {}
    void revert() const {}
};
static_assert(fall_n::elem::ResidualTerm<FarSpring>);

/// An elastic bar of four cells along z, clamped at z = 0, with density.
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
        model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        model.setup();
        model.set_density(density);
    }
};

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

PetscInt size_of(Vec v)
{
    PetscInt n = 0;
    REQUIRE(VecGetSize(v, &n) == PETSC_SUCCESS);
    return n;
}

} // namespace

TEST_CASE("make_vector gives a zero vector of unknowns and make_matrix a matrix of its size")
{
    Bar bar;
    const auto& model = bar.model;

    const petsc::OwnedUnknowns u = model.make_vector();
    // Five layers of four nodes with three displacements each, less the clamped layer.
    CHECK(size_of(u) == 4 * 4 * 3);
    PetscReal largest = 1.0;
    REQUIRE(VecNorm(u, NORM_INFINITY, &largest) == PETSC_SUCCESS);
    CHECK(largest == 0.0);

    const petsc::OwnedMat K = model.make_matrix();
    PetscInt rows = 0;
    PetscInt cols = 0;
    REQUIRE(MatGetSize(K, &rows, &cols) == PETSC_SUCCESS);
    CHECK(rows == size_of(u));
    CHECK(cols == size_of(u));

    // Two vectors of the model are two objects.
    const petsc::OwnedUnknowns r = model.make_vector();
    CHECK(r.get() != u.get());
}

TEST_CASE("assemble_K writes the finished stiffness whatever the matrix held")
{
    Bar bar;
    auto& model = bar.model;

    // The reference: add_K into a zero matrix of the caller.
    const petsc::OwnedMat added = model.make_matrix();
    REQUIRE(MatZeroEntries(added) == PETSC_SUCCESS);
    model.add_K(added);
    const double norm = frobenius(added);
    CHECK(norm > 0.0);

    const petsc::OwnedMat K = model.make_matrix();
    model.assemble_K(K);
    CHECK(apart(K, added) == 0.0);

    // A second call does not add to the first.
    model.assemble_K(K);
    CHECK(apart(K, added) == 0.0);
    CHECK(frobenius(K) == norm);
}

TEST_CASE("assemble_K_T writes the finished tangent and leaves u as the trial displacement")
{
    Bar bar;
    auto& model = bar.model;

    const petsc::OwnedUnknowns u = model.make_vector();
    REQUIRE(VecSet(u, 1.0e-3) == PETSC_SUCCESS);

    // The reference: add_K_T into a zero matrix of the caller, assembled by the caller.
    const petsc::OwnedMat added = model.make_matrix();
    REQUIRE(MatZeroEntries(added) == PETSC_SUCCESS);
    model.add_K_T(u, added);
    REQUIRE(MatAssemblyBegin(added, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
    REQUIRE(MatAssemblyEnd(added, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
    model.revert();
    CHECK(model.trial_displacement().get() == model.displacement().get());

    const petsc::OwnedMat K_T = model.make_matrix();
    model.assemble_K_T(u, K_T);
    CHECK(apart(K_T, added) == 0.0);
    // The evaluation wrote the trial displacement and not the accepted one.
    CHECK(model.trial_displacement().get() != model.displacement().get());

    model.assemble_K_T(u, K_T);
    CHECK(apart(K_T, added) == 0.0);

    // For a linear elastic law the tangent at any u is the linear stiffness.
    const petsc::OwnedMat K = model.make_matrix();
    model.assemble_K(K);
    CHECK(apart(K_T, K) <= 1.0e-12 * frobenius(K));
}

TEST_CASE("assemble_M writes the finished mass, with the total mass of the body per direction")
{
    Bar bar;
    auto& model = bar.model;

    const petsc::OwnedMat M = model.make_matrix();
    model.assemble_M(M);
    const double norm = frobenius(M);
    CHECK(norm > 0.0);
    model.assemble_M(M);
    CHECK(frobenius(M) == norm);

    // 1ᵀ M 1 on the unknowns is ∫ ρ φ² dV per direction, with φ the sum of the shape functions
    // of the free nodes: 1 in the three upper cells and z in the cell at the clamp, where the
    // clamped layer drops out with its unknowns. Per direction that is ρ (3 + 1/3).
    const petsc::OwnedUnknowns ones = model.make_vector();
    const petsc::OwnedUnknowns carried = model.make_vector();
    REQUIRE(VecSet(ones, 1.0) == PETSC_SUCCESS);
    REQUIRE(MatMult(M, ones, carried) == PETSC_SUCCESS);
    PetscScalar total = 0.0;
    REQUIRE(VecSum(carried, &total) == PETSC_SUCCESS);
    const double expected = 3.0 * density * (3.0 + 1.0 / 3.0);
    CHECK(static_cast<double>(total) == doctest::Approx(expected).epsilon(1.0e-12));
}

TEST_CASE("a matrix of the model takes the entry of a term outside the sparsity of the elements")
{
    Bar bar;
    auto& model = bar.model;

    const petsc::OwnedUnknowns u = model.make_vector();
    const PetscInt last = size_of(u) - 1;
    // The first and the last unknown belong to nodes four cells apart.
    model.add_term(FarSpring{.row = 0, .col = last});

    const petsc::OwnedMat K = model.make_matrix();
    model.assemble_K(K);
    PetscScalar entry = 0.0;
    const PetscInt row = 0;
    REQUIRE(MatGetValues(K, 1, &row, 1, &last, &entry) == PETSC_SUCCESS);
    CHECK(static_cast<double>(entry) == spring);

    const petsc::OwnedMat K_T = model.make_matrix();
    model.assemble_K_T(u, K_T);
    entry = 0.0;
    REQUIRE(MatGetValues(K_T, 1, &row, 1, &last, &entry) == PETSC_SUCCESS);
    CHECK(static_cast<double>(entry) == spring);
}
