// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests of the nonzero pattern of the matrices of a model (Model::make_matrix), which comes from
// the degrees of freedom that the elements and the terms list. A solid gets the rows that the
// DM derives from its cells, entry by entry. A frame with a bar leaves out the rotations that
// the bar does not use. A tie between two bodies that lists its couplings, in the library or
// in a program, fills its entries without an allocation, and one without lists still works.
// The entries of the assembled matrices do not depend on any of it.

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/DofMap.hh>
#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/Sparsity.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/rc/BondSlip.hh>

namespace {

namespace elem = fall_n::elem;
namespace mat = fall_n::mat;
namespace mesh = fall_n::mesh;
namespace petsc = fall_n::petsc;
using Solid = elem::Continuum<mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

constexpr std::size_t num_cells = 3;

// The columns of each row of a sequential matrix.
std::vector<std::vector<PetscInt>> rows_of(Mat A)
{
    PetscInt num_rows = 0;
    FALL_N_PETSC_CHECK(MatGetSize(A, &num_rows, nullptr));
    std::vector<std::vector<PetscInt>> rows;
    for (PetscInt i = 0; i < num_rows; ++i) {
        PetscInt count = 0;
        const PetscInt* columns = nullptr;
        FALL_N_PETSC_CHECK(MatGetRow(A, i, &count, &columns, nullptr));
        rows.emplace_back(columns, columns + count);
        FALL_N_PETSC_CHECK(MatRestoreRow(A, i, &count, &columns, nullptr));
    }
    return rows;
}

// Matrix with the pattern that the DM derives from the cells of the mesh.
petsc::OwnedMat cell_matrix(DM dm)
{
    petsc::OwnedMat out;
    FALL_N_PETSC_CHECK(DMCreateMatrix(dm, out.ptr()));
    return out;
}

double entry(Mat A, PetscInt i, PetscInt j)
{
    PetscScalar value = 0.0;
    FALL_N_PETSC_CHECK(MatGetValues(A, 1, &i, 1, &j, &value));
    return static_cast<double>(value);
}

// Allocations that the insertion of values has cost a matrix.
double num_mallocs(Mat A)
{
    MatInfo info;
    FALL_N_PETSC_CHECK(MatGetInfo(A, MAT_LOCAL, &info));
    return info.mallocs;
}

// Row of a free component of a node in the matrices of the model.
template <class ModelType>
PetscInt row_of(const ModelType& model, std::size_t node, std::size_t component)
{
    ISLocalToGlobalMapping ltog = nullptr;
    FALL_N_PETSC_CHECK(DMGetLocalToGlobalMapping(model.dm(), &ltog));
    const PetscInt dof = model.node(node).dof(component);
    PetscInt row = -1;
    FALL_N_PETSC_CHECK(ISLocalToGlobalMappingApply(ltog, 1, &dof, &row));
    REQUIRE(row >= 0);
    return row;
}

// A column of cubes along z, four nodes per level, clamped at z = 0.
void build_column(fall_n::Domain<3>& domain)
{
    PetscInt id = 0;
    for (std::size_t k = 0; k <= num_cells; ++k) {
        for (int j = 0; j < 2; ++j) {
            for (int i = 0; i < 2; ++i) {
                domain.add_node(id++, static_cast<double>(i), static_cast<double>(j),
                                static_cast<double>(k));
            }
        }
    }
    for (std::size_t c = 0; c < num_cells; ++c) {
        std::array<PetscInt, 8> nodes{};
        for (std::size_t a = 0; a < 8; ++a) {
            nodes[a] = static_cast<PetscInt>(4 * c + a);
        }
        domain.add_cell<mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, c,
                                                    nodes.data());
    }
    domain.build();
}

struct Column {
    fall_n::Domain<3> domain;
    SolidModel model;

    Column()
        : model{(build_column(domain), domain),
                fall_n::Material<mat::Solid3D>{mat::LinearElastic3D{200.0, 0.3}}}
    {
        model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        model.setup();
    }
};

constexpr double spring = 7.0;
constexpr std::size_t low = 4;   // a node of the first cell
constexpr std::size_t high = 15; // a node of the last cell

// A spring between the x displacements of two nodes of no common cell.
struct Spring {
    std::array<PetscInt, 2> ends{-1, -1};

    void index_dofs(const fall_n::DofMap& map)
    {
        ends = {map.dofs<elem::Displacement<3>>(low).front(),
                map.dofs<elem::Displacement<3>>(high).front()};
    }
    void add_K(Mat K) const
    {
        const std::array<PetscScalar, 4> block{spring, -spring, -spring, spring};
        FALL_N_PETSC_CHECK(
            MatSetValuesLocal(K, 2, ends.data(), 2, ends.data(), block.data(), ADD_VALUES));
    }
    void add_internal_force(petsc::DofField, petsc::DofField) const {}
    void add_K_T(petsc::DofField, Mat K) const { add_K(K); }
    void commit(petsc::DofField) const {}
    void revert() const {}
};

// The same spring, with its coupling listed.
struct ListedSpring : Spring {
    [[nodiscard]] std::size_t num_couplings() const { return 1; }
    [[nodiscard]] std::vector<PetscInt> dofs(std::size_t) const { return {ends[0], ends[1]}; }
};

static_assert(elem::ResidualTerm<Spring> && !elem::DofCoupling<Spring>);
static_assert(elem::ResidualTerm<ListedSpring> && elem::DofCoupling<ListedSpring>);
static_assert(elem::DofCoupling<elem::Term> && elem::DofCoupling<fall_n::rc::RebarTie> &&
              elem::DofCoupling<fall_n::rc::DofTie>);

} // namespace

TEST_CASE("the pattern of a solid is the one of its cells")
{
    Column column;
    const petsc::OwnedMat K = column.model.make_matrix();
    const auto rows = rows_of(K);
    CHECK(rows == rows_of(cell_matrix(column.model.dm())));
    // A node of the first level shares a cell with the free nodes of two levels.
    CHECK(rows[static_cast<std::size_t>(row_of(column.model, low, 0))].size() == 24);

    column.model.assemble_K(K);
    CHECK(num_mallocs(K) == 0.0);
    CHECK(rows_of(K) == rows);
}

TEST_CASE("the pattern of a frame leaves out the rotations that a bar does not use")
{
    // A cantilever from node 0 to node 1, and a bar from its tip to node 2 of a second one.
    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    domain.add_node(2, 1.0, 0.0, 1.0);
    domain.add_node(3, 0.0, 0.0, 1.0);
    std::array<std::array<PetscInt, 2>, 3> ends{{{0, 1}, {1, 2}, {3, 2}}};
    for (std::size_t c = 0; c < ends.size(); ++c) {
        domain.add_cell<mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, c, ends[c].data());
    }
    domain.build();

    const fall_n::Material<mat::Timoshenko3D> section{mat::ElasticSection3D{{.E = 200.0e3,
                                                                             .G = 80.0e3,
                                                                             .A = 0.01,
                                                                             .Iy = 8.0e-6,
                                                                             .Iz = 8.0e-6,
                                                                             .J = 1.4e-5,
                                                                             .ky = 5.0 / 6.0,
                                                                             .kz = 5.0 / 6.0}}};
    const fall_n::Material<mat::Uniaxial> steel{mat::LinearElastic1D{200.0e3}};
    std::vector<elem::StructuralElement> elements;
    elements.emplace_back(elem::Beam<mat::Timoshenko3D, 3>{&domain.cell(0), section});
    elements.emplace_back(elem::Truss<3>{&domain.cell(1), steel, 1.0e-4});
    elements.emplace_back(elem::Beam<mat::Timoshenko3D, 3>{&domain.cell(2), section});
    fall_n::FrameModel model{domain, std::move(elements)};
    model.fix(0);
    model.fix(3);
    model.setup();

    const petsc::OwnedMat K = model.make_matrix();
    const auto rows = rows_of(K);
    const auto cells = rows_of(cell_matrix(model.dm()));
    REQUIRE(rows.size() == cells.size());
    std::size_t num_dropped = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        CHECK(std::ranges::includes(cells[i], rows[i]));
        num_dropped += cells[i].size() - rows[i].size();
    }
    // The two tips are coupled by 3 × 3 displacements instead of 6 × 6 unknowns, twice.
    CHECK(num_dropped == 2 * (36 - 9));

    model.assemble_K(K);
    CHECK(num_mallocs(K) == 0.0);
    CHECK(rows_of(K) == rows);
    const petsc::OwnedMat reference = cell_matrix(model.dm());
    model.assemble_K(reference);
    const auto size = static_cast<PetscInt>(rows.size());
    for (PetscInt i = 0; i < size; ++i) {
        for (PetscInt j = 0; j < size; ++j) {
            CHECK(entry(K, i, j) == entry(reference, i, j));
        }
    }
}

TEST_CASE("a term that lists its couplings fills its entries without an allocation")
{
    Column listed;
    listed.model.add_term(ListedSpring{});
    Column silent;
    silent.model.add_term(Spring{});

    const petsc::OwnedMat K = listed.model.make_matrix();
    const petsc::OwnedMat other = silent.model.make_matrix();
    const PetscInt i = row_of(listed.model, low, 0);
    const PetscInt j = row_of(listed.model, high, 0);
    const auto holds = [](Mat A, PetscInt row, PetscInt column) {
        return std::ranges::binary_search(rows_of(A)[static_cast<std::size_t>(row)], column);
    };
    CHECK(holds(K, i, j));
    CHECK(holds(K, j, i));
    CHECK_FALSE(holds(other, i, j));

    listed.model.assemble_K(K);
    silent.model.assemble_K(other);
    CHECK(num_mallocs(K) == 0.0);
    CHECK(num_mallocs(other) > 0.0);
    CHECK(entry(K, i, j) == -spring);
    PetscBool equal = PETSC_FALSE;
    FALL_N_PETSC_CHECK(MatEqual(K, other, &equal));
    CHECK(equal == PETSC_TRUE);

    // The mass shares the pattern, with zeros at the tie.
    const petsc::OwnedMat M = listed.model.make_matrix();
    CHECK(rows_of(M) == rows_of(K));
}

TEST_CASE("the ties of the library list their couplings")
{
    Column column;
    fall_n::rc::DofTie tie;
    const std::array<std::size_t, 3> slaves{13, 14, 15};
    tie.setup(column.domain, slaves, low, 0, spring);
    column.model.add_term(tie);

    const auto& term = column.model.terms().front();
    REQUIRE(term.num_couplings() == slaves.size());
    const PetscInt anchor = column.model.node(low).dof(0);
    for (std::size_t n = 0; n < slaves.size(); ++n) {
        CHECK(term.dofs(n) == std::vector<PetscInt>{column.model.node(slaves[n]).dof(0), anchor});
    }
    const petsc::OwnedMat K = column.model.make_matrix();
    column.model.assemble_K(K);
    CHECK(num_mallocs(K) == 0.0);
    CHECK(entry(K, row_of(column.model, low, 0), row_of(column.model, high, 0)) == -spring);

    // Before the model numbers the unknowns, a tie has no list to give.
    CHECK_THROWS_AS((void)tie.dofs(0), fall_n::Error);
}

TEST_CASE("a pattern is the union of its blocks and of the diagonal")
{
    Column column;
    petsc::Sparsity pattern{column.model.dm()};
    const PetscInt fixed = column.model.node(0).dof(0);
    const PetscInt a = column.model.node(low).dof(0);
    const PetscInt b = column.model.node(high).dof(2);
    // Repeated blocks, a repeated index, a constrained one, and an absent one.
    pattern.couple(std::array{b, a, fixed});
    pattern.couple(std::array{a, b, a, PetscInt{-1}});
    pattern.couple({});

    const petsc::OwnedMat A = pattern.make_matrix();
    const PetscInt row = row_of(column.model, low, 0);
    const PetscInt column_b = row_of(column.model, high, 2);
    const auto rows = rows_of(A);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto n = static_cast<PetscInt>(i);
        if (n == row || n == column_b) {
            CHECK(rows[i] ==
                  std::vector<PetscInt>{std::min(row, column_b), std::max(row, column_b)});
        } else {
            CHECK(rows[i] == std::vector<PetscInt>{n});
        }
    }
}
