// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

/// \file
/// Tests of fall_n::Node, the view of a vertex with its unknowns in one model: Model::node(id)
/// and Model::nodes(), on a beam with a bar and on two models of one domain.

#include <algorithm>
#include <array>
#include <cstddef>
#include <ranges>
#include <type_traits>
#include <vector>

#include "check.hh"
#include "doctest.h"

#include <petsc.h>

#include <fall_n/Domain.hh>
#include <fall_n/Model.hh>
#include <fall_n/Node.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/Lagrange.hh>

namespace {

namespace elem = fall_n::elem;
namespace mat = fall_n::mat;

using SolidModel = fall_n::Model<elem::Continuum<mat::Solid3D>>;

// A unit cube of one cell whose node ids are 10, 11, …, 17, added from the last to the first.
void cube(fall_n::Domain<3>& domain)
{
    for (std::size_t k = 8; k-- > 0;) {
        domain.add_node(10 + k, static_cast<double>(k & 1U), static_cast<double>((k >> 1U) & 1U),
                        static_cast<double>((k >> 2U) & 1U));
    }
    std::array<PetscInt, 8> ids{10, 11, 12, 13, 14, 15, 16, 17};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                        ids.data());
    domain.build();
}

static_assert(std::is_trivially_copyable_v<fall_n::Node<3>>);

} // namespace

TEST_CASE("a node gives the position of its vertex and its unknowns in the model")
{
    fall_n::Domain<3> domain;
    cube(domain);
    SolidModel model{domain, mat::LinearElastic3D{200.0, 0.3}};

    // Before setup() a node has its position and the count of its unknowns, and no index.
    const auto node = model.node(13);
    CHECK(node.id() == 13);
    CHECK(node.coord(0) == 1.0);
    CHECK(node.coord(1) == 1.0);
    CHECK(node.coord(2) == 0.0);
    CHECK(node.num_dofs() == 3);
    CHECK_THROWS_KIND(node.dofs(), fall_n::ErrorKind::usage);

    model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    model.setup();

    // The view reads the map, so the node taken before setup() has its indices now.
    CHECK(node.dofs().size() == 3);
    CHECK(node.dof(1) == model.dof_map().dofs(13)[1]);
    CHECK(node.plex_id() == domain.vertex_plex_id(13));
    CHECK(node.has<elem::Displacement<3>>());
    CHECK_FALSE(node.has<elem::Rotation<3>>());
    CHECK(node.dofs<elem::Displacement<3>>().front() == node.dof(0));
    CHECK(node.dofs<elem::Rotation<3>>().empty());
    CHECK(&node.vertex() == &domain.vertex(13));

    CHECK_THROWS_KIND(model.node(3), fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(model.node(18), fall_n::ErrorKind::usage);
}

TEST_CASE("the nodes of a model follow the vertices of the domain")
{
    fall_n::Domain<3> domain;
    cube(domain);
    SolidModel model{domain, mat::LinearElastic3D{200.0, 0.3}};
    model.setup();

    const auto nodes = model.nodes();
    static_assert(std::ranges::random_access_range<decltype(nodes)>);
    REQUIRE(nodes.size() == 8);
    CHECK(nodes[0].id() == 17);
    CHECK(nodes[7].id() == 10);

    // Every unknown of the model is the unknown of one node.
    std::vector<PetscInt> all;
    for (const auto& node : nodes) {
        std::ranges::copy(node.dofs(), std::back_inserter(all));
    }
    std::ranges::sort(all);
    REQUIRE(all.size() == 24);
    for (std::size_t i = 0; i < all.size(); ++i) {
        CHECK(all[i] == static_cast<PetscInt>(i));
    }
}

TEST_CASE("a vertex is a node of each model of its domain")
{
    fall_n::Domain<3> domain;
    cube(domain);
    SolidModel solid{domain, mat::LinearElastic3D{200.0, 0.3}};
    solid.setup();

    // A second problem on the same mesh, which adds a rotation to one node.
    SolidModel richer{domain, mat::LinearElastic3D{100.0, 0.2}};
    richer.dof_map().declare<elem::Rotation<3>>(17);
    richer.setup();

    CHECK(solid.node(17).num_dofs() == 3);
    CHECK(richer.node(17).num_dofs() == 6);
    CHECK(richer.node(17).dofs<elem::Rotation<3>>().front() == richer.node(17).dof(3));
    CHECK(solid.node(10).dof(0) != richer.node(10).dof(0));
    CHECK(&solid.node(17).vertex() == &richer.node(17).vertex());
}
