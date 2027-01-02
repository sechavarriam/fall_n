// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests Model as the sum of its terms: add_internal_force and add_K_T give, bit for bit, the sum
// of the elements one after the other; a term registered with add_term adds its share after the
// elements, follows commit and revert, and returns with a checkpoint.

#include <array>
#include <cstddef>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>

namespace {

namespace elem = fall_n::elem;
namespace mat = fall_n::mat;
namespace petsc = fall_n::petsc;

using Solid = elem::Continuum<mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

// The model is itself a residual term, and its type-erased elements make it one too.
static_assert(elem::ResidualTerm<SolidModel>);
static_assert(elem::ResidualTerm<fall_n::FrameModel<3>>);

/// Two unit cubes in a row along x: 12 nodes numbered along x, then y, then z, and two hex8 cells.
void build_bar(fall_n::Domain<3>& domain)
{
    domain.reserve_nodes(12);
    PetscInt id = 0;
    for (int k = 0; k < 2; ++k) {
        for (int j = 0; j < 2; ++j) {
            for (int i = 0; i < 3; ++i) {
                domain.add_node(id++, static_cast<double>(i), static_cast<double>(j),
                                static_cast<double>(k));
            }
        }
    }
    std::array<PetscInt, 8> first{0, 1, 3, 4, 6, 7, 9, 10};
    std::array<PetscInt, 8> second{1, 2, 4, 5, 7, 8, 10, 11};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                        first.data());
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 1,
                                                        second.data());
    domain.build();
}

/// A plastic bar clamped at x = 0.
struct Bar {
    fall_n::Domain<3> domain;
    fall_n::Material<mat::Solid3D> material{
        mat::J2Plasticity<mat::Solid3D>{{.E = 200.0, .nu = 0.3, .sigma_y = 0.25, .H = 10.0}}};
    SolidModel model;

    Bar() : model{(build_bar(domain), domain), material}
    {
        model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        model.setup();
    }

    /// A local displacement that stretches the bar along x past yield and shears it a little.
    void fill(Vec u_local, double scale)
    {
        REQUIRE(VecSet(u_local, 0.0) == PETSC_SUCCESS);
        for (const auto& node : model.nodes()) {
            const std::array<PetscInt, 3> rows{node.dof(0), node.dof(1), node.dof(2)};
            const std::array<PetscScalar, 3> value{scale * 2.0e-3 * node.coord(0),
                                                   scale * 3.0e-4 * node.coord(0) * node.coord(2),
                                                   scale * -1.0e-4 * node.coord(1)};
            REQUIRE(VecSetValues(u_local, 3, rows.data(), value.data(), INSERT_VALUES) ==
                    PETSC_SUCCESS);
        }
    }

    [[nodiscard]] petsc::OwnedMat matrix()
    {
        petsc::OwnedMat A;
        REQUIRE(DMCreateMatrix(model.dm(), A.ptr()) == PETSC_SUCCESS);
        REQUIRE(MatSetOption(A.get(), MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE) ==
                PETSC_SUCCESS);
        REQUIRE(MatZeroEntries(A.get()) == PETSC_SUCCESS);
        return A;
    }
};

void assemble(Mat A)
{
    REQUIRE(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
    REQUIRE(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
}

bool same(Vec a, Vec b)
{
    PetscBool equal = PETSC_FALSE;
    REQUIRE(VecEqual(a, b, &equal) == PETSC_SUCCESS);
    return equal == PETSC_TRUE;
}

bool same(Mat a, Mat b)
{
    PetscBool equal = PETSC_FALSE;
    REQUIRE(MatEqual(a, b, &equal) == PETSC_SUCCESS);
    return equal == PETSC_TRUE;
}

double norm(Vec v)
{
    PetscReal value = 0.0;
    REQUIRE(VecNorm(v, NORM_2, &value) == PETSC_SUCCESS);
    return value;
}

/// A penalty spring between the x displacements of two nodes, given by their local indices,
/// which relaxes at every commit: its force is k times the gap beyond the committed one.
struct Link {
    PetscInt a{0};
    PetscInt b{0};
    double k{1.0};
    double committed{0.0};

    [[nodiscard]] double gap(Vec u) const
    {
        const std::array<PetscInt, 2> rows{a, b};
        std::array<PetscScalar, 2> values{};
        REQUIRE(VecGetValues(u, 2, rows.data(), values.data()) == PETSC_SUCCESS);
        return values[1] - values[0];
    }
    void add_K(Mat K) const
    {
        const std::array<PetscInt, 2> rows{a, b};
        const std::array<PetscScalar, 4> block{k, -k, -k, k};
        REQUIRE(MatSetValuesLocal(K, 2, rows.data(), 2, rows.data(), block.data(), ADD_VALUES) ==
                PETSC_SUCCESS);
    }
    void add_internal_force(fall_n::petsc::DofField u, fall_n::petsc::DofField f) const
    {
        const double n = k * (gap(u) - committed);
        const std::array<PetscInt, 2> rows{a, b};
        const std::array<PetscScalar, 2> force{-n, n};
        REQUIRE(VecSetValues(f, 2, rows.data(), force.data(), ADD_VALUES) == PETSC_SUCCESS);
    }
    void add_K_T(fall_n::petsc::DofField /*u*/, Mat K) const { add_K(K); }
    void commit(fall_n::petsc::DofField u) { committed = gap(u); }
    void revert() {}
};
static_assert(elem::ResidualTerm<Link>);

} // namespace

TEST_CASE("the model adds the internal force and the tangent of its elements bit for bit")
{
    Bar bar;
    SolidModel& model = bar.model;
    petsc::DMLocalVector u{model.dm()};
    bar.fill(u, 1.0);

    // The internal force: the model against one element after the other.
    petsc::DMLocalVector by_model{model.dm()};
    petsc::DMLocalVector by_element{model.dm()};
    REQUIRE(VecSet(by_model, 0.0) == PETSC_SUCCESS);
    REQUIRE(VecSet(by_element, 0.0) == PETSC_SUCCESS);
    model.add_internal_force(u, by_model);
    for (auto& element : model.elements()) {
        element.add_internal_force(u, by_element);
    }
    CHECK(norm(by_model) > 0.0);
    CHECK(same(by_model, by_element));

    // It adds and does not zero: a second call is a second pass of the elements, in order.
    model.add_internal_force(u, by_model);
    for (auto& element : model.elements()) {
        element.add_internal_force(u, by_element);
    }
    CHECK(same(by_model, by_element));

    // The tangent stiffness, the same way.
    petsc::OwnedMat K_model = bar.matrix();
    petsc::OwnedMat K_element = bar.matrix();
    model.add_K_T(u, K_model.get());
    for (auto& element : model.elements()) {
        element.add_K_T(u, K_element.get());
    }
    assemble(K_model.get());
    assemble(K_element.get());
    CHECK(same(K_model.get(), K_element.get()));
    CHECK(model.num_terms() == 0);
}

TEST_CASE("a term registered in the model adds its share and follows commit, revert and restore")
{
    Bar bar;
    SolidModel& model = bar.model;
    petsc::DMLocalVector u{model.dm()};
    bar.fill(u, 1.0);

    // The x displacements of the nodes 1 and 11, on the planes x = 1 and x = 2: the displacement
    // of fill() opens a gap between them.
    const PetscInt a = model.node(1).dof(0);
    const PetscInt b = model.node(11).dof(0);
    const Link link{.a = a, .b = b, .k = 7.0};

    petsc::DMLocalVector bare{model.dm()};
    REQUIRE(VecSet(bare, 0.0) == PETSC_SUCCESS);
    model.add_internal_force(u, bare);
    petsc::OwnedMat K_bare = bar.matrix();
    model.add_K_T(u, K_bare.get());
    assemble(K_bare.get());
    petsc::OwnedMat K_0_bare = bar.matrix();
    model.assemble_K(K_0_bare.get());

    model.add_term(link);
    REQUIRE(model.num_terms() == 1);
    REQUIRE(model.terms().size() == 1);

    // The force: what the elements gave, plus the force of the link added after them.
    petsc::DMLocalVector expected{model.dm()};
    REQUIRE(VecCopy(bare, expected) == PETSC_SUCCESS);
    link.add_internal_force(u, expected);
    petsc::DMLocalVector with_term{model.dm()};
    REQUIRE(VecSet(with_term, 0.0) == PETSC_SUCCESS);
    model.add_internal_force(u, with_term);
    CHECK(same(with_term, expected));
    CHECK(!same(with_term, bare));

    // The tangent and the linear stiffness gain the block of the link.
    petsc::OwnedMat K_expected = bar.matrix();
    model.elements()[0].add_K_T(u, K_expected.get());
    model.elements()[1].add_K_T(u, K_expected.get());
    link.add_K_T(u, K_expected.get());
    assemble(K_expected.get());
    petsc::OwnedMat K_linked = bar.matrix();
    model.add_K_T(u, K_linked.get());
    assemble(K_linked.get());
    CHECK(same(K_linked.get(), K_expected.get()));
    CHECK(!same(K_linked.get(), K_bare.get()));

    petsc::OwnedMat K_0_linked = bar.matrix();
    model.assemble_K(K_0_linked.get());
    CHECK(!same(K_0_linked.get(), K_0_bare.get()));

    // commit reaches the term: its force at the committed displacement is then zero.
    const auto kept = model.checkpoint();
    model.commit(u);
    petsc::DMLocalVector after_commit{model.dm()};
    REQUIRE(VecSet(after_commit, 0.0) == PETSC_SUCCESS);
    model.add_internal_force(u, after_commit);
    petsc::DMLocalVector elements_only{model.dm()};
    REQUIRE(VecSet(elements_only, 0.0) == PETSC_SUCCESS);
    for (auto& element : model.elements()) {
        element.add_internal_force(u, elements_only);
    }
    CHECK(same(after_commit, elements_only));

    // restore brings back the elements and the term as the checkpoint kept them.
    model.restore(kept);
    petsc::DMLocalVector restored{model.dm()};
    REQUIRE(VecSet(restored, 0.0) == PETSC_SUCCESS);
    model.add_internal_force(u, restored);
    CHECK(same(restored, with_term));

    // revert leaves the committed state of the term alone.
    model.revert();
    petsc::DMLocalVector reverted{model.dm()};
    REQUIRE(VecSet(reverted, 0.0) == PETSC_SUCCESS);
    model.add_internal_force(u, reverted);
    CHECK(same(reverted, with_term));
}
