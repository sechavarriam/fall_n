// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The faces of a plane inside a mesh and the sides of a face.
//
// Domain::add_plane_faces adds a face that two cells share once, so a traction on an interior
// plane acts once, and none for a bar that ends on the plane. Domain::face_sides gives the cells of
// a face with the number that the face has in each one, for a face of any origin.

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/Model.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/FaceSide.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/vec.hh>

namespace {

using fall_n::mesh::FaceSide;

/// A box of 2 x 1 x 3 cells of side 1, built.
auto make_mesh()
{
    return fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 2.0,
                                                        .height = 1.0,
                                                        .length = 3.0,
                                                        .num_cells_x = 2,
                                                        .num_cells_y = 1,
                                                        .num_cells_z = 3});
}

/// Node ids in increasing order.
template <typename Ids>
std::vector<PetscInt> sorted(const Ids& ids)
{
    std::vector<PetscInt> out(ids.begin(), ids.end());
    std::ranges::sort(out);
    return out;
}

/// Checks that each side of every face of a group has the nodes of the face.
void check_nodes(fall_n::Domain<3>& domain, const char* group)
{
    const auto faces = domain.faces(group);
    for (std::size_t i = 0; i < faces.size(); ++i) {
        std::vector<PetscInt> ids;
        for (std::size_t k = 0; k < faces[i].num_nodes(); ++k) {
            ids.push_back(faces[i].node_id(k));
        }
        for (const FaceSide& side : domain.face_sides(group, i)) {
            const auto& cell = domain.cell(side.cell);
            std::vector<PetscInt> seen;
            for (const std::size_t k : cell.face_nodes(side.face)) {
                seen.push_back(cell.node_id(k));
            }
            CHECK(sorted(seen) == sorted(ids));
        }
    }
}

} // namespace

TEST_CASE("a face of an interior plane enters its group once and has two sides")
{
    auto mesh = make_mesh();
    auto& domain = mesh.first;
    domain.add_plane_faces("floor", 2, 1.0);
    REQUIRE(domain.faces("floor").size() == 2);
    for (std::size_t i = 0; i < 2; ++i) {
        const auto sides = domain.face_sides("floor", i);
        REQUIRE(sides.size() == 2);
        CHECK(sides[0].cell < sides[1].cell);
        CHECK(sides[0].face != sides[1].face); // the top of one cell is the bottom of the other
    }
    check_nodes(domain, "floor");

    // The same call again finds every face in the group.
    domain.add_plane_faces("floor", 2, 1.0);
    CHECK(domain.faces("floor").size() == 2);

    // A face on the boundary has one side.
    domain.add_plane_faces("top", 2, 3.0);
    REQUIRE(domain.faces("top").size() == 2);
    CHECK(domain.face_sides("top", 0).size() == 1);
    CHECK(domain.face_sides("top", 1).size() == 1);
    check_nodes(domain, "top");

    // A second plane in the group makes its sides be found again.
    domain.add_plane_faces("floor", 2, 2.0);
    REQUIRE(domain.faces("floor").size() == 4);
    CHECK(domain.face_sides("floor", 3).size() == 2);
    check_nodes(domain, "floor");

    CHECK_THROWS_AS((void)domain.face_sides("floor", 4), fall_n::Error);
    CHECK_THROWS_AS((void)domain.face_sides("roof", 0), fall_n::Error);
}

TEST_CASE("a bar that ends on the plane adds no face")
{
    // A column of two cubes with a bar along each of two edges, as in reinforced concrete.
    fall_n::Domain<3> domain;
    std::size_t id = 0;
    for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < 2; ++j) {
            for (int i = 0; i < 2; ++i) {
                domain.add_node(id++, 1.0 * i, 1.0 * j, 1.0 * k);
            }
        }
    }
    std::size_t tag = 0;
    for (PetscInt first : {0, 4}) {
        std::array<PetscInt, 8> nodes{};
        for (PetscInt a = 0; a < 8; ++a) {
            nodes[static_cast<std::size_t>(a)] = first + a;
        }
        domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{},
                                                            tag++, nodes.data());
        for (PetscInt corner : {0, 3}) {
            std::array<PetscInt, 2> ends{first + corner, first + corner + 4};
            domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, tag++,
                                                          ends.data());
        }
    }
    domain.add_plane_faces("top", 2, 2.0);
    domain.add_plane_faces("middle", 2, 1.0);
    domain.build();
    REQUIRE(domain.faces("top").size() == 1);
    CHECK(domain.faces("top")[0].num_nodes() == 4);
    REQUIRE(domain.faces("middle").size() == 1);
    CHECK(domain.face_sides("middle", 0).size() == 2);
}

TEST_CASE("a traction on an interior plane acts once")
{
    auto mesh = make_mesh();
    mesh.first.add_plane_faces("floor", 2, 1.0);
    using Solid = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
    fall_n::Model<Solid> model{mesh.first, fall_n::mat::LinearElastic3D{200.0, 0.3}};
    model.setup();
    model.apply_surface_traction("floor", 0.0, 0.0, -3.0);
    PetscScalar total = 0.0;
    REQUIRE(VecSum(model.loads(), &total) == PETSC_SUCCESS);
    CHECK(total == doctest::Approx(-3.0 * 2.0).epsilon(1.0e-12)); // the plane has area 2
}

TEST_CASE("an edge where shells meet has a side in each one, and a loose face has none")
{
    // Three quadrilaterals on the edge 0-1: one along x, one along -x and one along y.
    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 0.0, 0.0, 1.0);
    domain.add_node(2, 1.0, 0.0, 0.0);
    domain.add_node(3, 1.0, 0.0, 1.0);
    domain.add_node(4, -1.0, 0.0, 0.0);
    domain.add_node(5, -1.0, 0.0, 1.0);
    domain.add_node(6, 0.0, 1.0, 0.0);
    domain.add_node(7, 0.0, 1.0, 1.0);
    std::array<std::array<PetscInt, 4>, 3> cells{{{0, 2, 1, 3}, {4, 0, 5, 1}, {0, 6, 1, 7}}};
    for (std::size_t e = 0; e < cells.size(); ++e) {
        domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2>>(fall_n::gauss::Legendre<2, 2>{}, e,
                                                         cells[e].data());
    }
    std::array<PetscInt, 2> joint{1, 0};
    std::array<PetscInt, 2> loose{2, 7};
    domain.add_face<fall_n::mesh::Lagrange<3, 2>>("edges", fall_n::gauss::Legendre<2>{}, 0,
                                                  joint.data());
    domain.add_face<fall_n::mesh::Lagrange<3, 2>>("edges", fall_n::gauss::Legendre<2>{}, 1,
                                                  loose.data());

    const auto sides = domain.face_sides("edges", 0);
    REQUIRE(sides.size() == 3);
    for (std::size_t e = 0; e < 3; ++e) {
        CHECK(sides[e].cell == e);
    }
    CHECK(domain.face_sides("edges", 1).empty());
    check_nodes(domain, "edges");

    // One more cell on the edge drops the sides that were found.
    domain.add_node(8, 0.0, -1.0, 0.0);
    domain.add_node(9, 0.0, -1.0, 1.0);
    std::array<PetscInt, 4> fourth{0, 8, 1, 9};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2>>(fall_n::gauss::Legendre<2, 2>{}, 3,
                                                     fourth.data());
    CHECK(domain.face_sides("edges", 0).size() == 4);
}
