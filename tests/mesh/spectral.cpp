// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The spectral cell, a tensor-product cell with its nodes at the points of its own Gauss–Lobatto
// rule.
//
// The basis is 0 or 1 at every point, so the consistent mass is diagonal without lumping. A
// harmonic field that solves the elastic problem without body forces measures the convergence with
// the degree in one cell, and a standing wave in a free bar measures the explicit analysis against
// its closed form. The last case adds a family of cells from outside the library, a triangle with
// a bubble, through its reference cell alone.

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/ExplicitAnalysis.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Lobatto.hh>
#include <fall_n/gauss/SimplexRule.hh>
#include <fall_n/geom/LagrangeCell.hh>
#include <fall_n/geom/Point.hh>
#include <fall_n/geom/SpectralCell.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/BoundCell.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Spectral.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/OwnedHandle.hh>

namespace {

namespace gauss = fall_n::gauss;
namespace geom = fall_n::geom;
namespace mesh = fall_n::mesh;

using SolidModel = fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>>;

/// Integral of x^a y^b over [−1, 1]² by the rule.
template <class Rule>
double monomial(int a, int b)
{
    return Rule{}([&](std::span<const double> x) { return std::pow(x[0], a) * std::pow(x[1], b); });
}

/// Exact integral of x^a over [−1, 1].
double exact(int a)
{
    return a % 2 == 0 ? 2.0 / (a + 1) : 0.0;
}

/// Displacement ∇φ of the harmonic potential φ = exp(√2 x) cos y cos z. Its divergence and its
/// curl are zero, so it solves the equations of an isotropic elastic body without body forces.
std::array<double, 3> harmonic(const std::array<double, 3>& x)
{
    const double a = std::numbers::sqrt2;
    const double e = std::exp(a * x[0]);
    return {a * e * std::cos(x[1]) * std::cos(x[2]), -e * std::sin(x[1]) * std::cos(x[2]),
            -e * std::cos(x[1]) * std::sin(x[2])};
}

/// Largest error of the displacement over a grid of points of one spectral cell with n nodes per
/// axis on the unit box, with the exact values on its boundary.
template <std::size_t n>
double field_error()
{
    using Cell = mesh::Spectral<3, n, n, n>;
    auto [domain, grid] = mesh::make_box<Cell>({.width = 1.0,
                                                .height = 1.0,
                                                .length = 1.0,
                                                .num_cells_x = 1,
                                                .num_cells_y = 1,
                                                .num_cells_z = 1});
    SolidModel model{domain, fall_n::mat::LinearElastic3D{200.0, 0.3}};
    const int last = grid.num_nodes_x() - 1;
    for (int iz = 0; iz <= last; ++iz)
        for (int iy = 0; iy <= last; ++iy)
            for (int ix = 0; ix <= last; ++ix)
                if (ix % last == 0 || iy % last == 0 || iz % last == 0)
                    model.prescribe(static_cast<std::size_t>(grid.node_id(ix, iy, iz)),
                                    harmonic({grid.x(ix), grid.y(iy), grid.z(iz)}));
    model.setup();
    fall_n::LinearAnalysis analysis{model};
    REQUIRE(analysis.solve());

    const auto& cell = domain.cell(0);
    double error = 0.0;
    for (const double r : {-0.7, 0.1, 0.8})
        for (const double s : {-0.6, 0.2, 0.9})
            for (const double t : {-0.9, 0.3, 0.7}) {
                const std::array<double, 3> xi{r, s, t};
                const auto u = harmonic(cell.position(xi));
                for (std::size_t i = 0; i < 3; ++i) {
                    double u_h = 0.0;
                    for (std::size_t a = 0; a < cell.num_nodes(); ++a)
                        u_h +=
                            cell.shape(a, xi) * fall_n::io::nodal_dof_value(
                                                    model, model.displacement(),
                                                    static_cast<std::size_t>(cell.node_id(a)), i);
                    error = std::max(error, std::abs(u_h - u[i]));
                }
            }
    return error;
}

/// Triangle with a node at its centroid: the linear functions λ_a and the cubic bubble, in the
/// form that is 1 at one node and 0 at the others. A reference cell of the program.
struct BubbleTriangle {
    static constexpr std::size_t dim = 2;
    static constexpr std::size_t num_nodes = 4;
    static constexpr std::size_t num_faces = 3;
    using rule_type = gauss::SimplexRule<2, 2>;
    using Natural = std::array<double, 2>;

    static constexpr std::array<geom::Point<2>, 4> reference_nodes{
        geom::Point<2>{Natural{0.0, 0.0}}, geom::Point<2>{Natural{1.0, 0.0}},
        geom::Point<2>{Natural{0.0, 1.0}}, geom::Point<2>{Natural{1.0 / 3.0, 1.0 / 3.0}}};

    struct Basis {
        static constexpr double lambda(std::size_t a, const Natural& xi)
        {
            return a == 0 ? 1.0 - xi[0] - xi[1] : xi[a - 1];
        }
        static constexpr double slope(std::size_t a, std::size_t j)
        {
            return a == 0 ? -1.0 : (a - 1 == j ? 1.0 : 0.0);
        }
        static constexpr double shape_function(std::size_t a, const Natural& xi)
        {
            const double bubble = 27.0 * lambda(0, xi) * lambda(1, xi) * lambda(2, xi);
            return a == 3 ? bubble : lambda(a, xi) - bubble / 3.0;
        }
        static constexpr double shape_derivative(std::size_t a, std::size_t j, const Natural& xi)
        {
            const double bubble = 27.0 * (slope(0, j) * lambda(1, xi) * lambda(2, xi) +
                                          lambda(0, xi) * slope(1, j) * lambda(2, xi) +
                                          lambda(0, xi) * lambda(1, xi) * slope(2, j));
            return a == 3 ? bubble : slope(a, j) - bubble / 3.0;
        }
    };
    static constexpr Basis basis{};

    struct FaceNodes {
        std::array<std::size_t, 2> indices{};
        std::size_t size = 2;
    };
    static constexpr FaceNodes face_nodes(std::size_t f)
    {
        return {.indices = {(f + 1) % 3, (f + 2) % 3}};
    }
    template <std::size_t f>
    using face_type = geom::LagrangeCell<2>;
};
static_assert(geom::ReferenceCell<BubbleTriangle>);
static_assert(mesh::FaceTyped<mesh::BoundCell<2, BubbleTriangle>>);

} // namespace

TEST_CASE("the tensor Gauss-Lobatto rule is exact to degree 2n - 3 on each axis")
{
    using Rule = gauss::Lobatto<3, 4>; // exact to degree 3 in x and 5 in y
    static_assert(Rule::num_points == 12);
    static_assert(gauss::Rule<Rule>);
    for (int a = 0; a <= 3; ++a)
        for (int b = 0; b <= 5; ++b)
            CHECK(monomial<Rule>(a, b) == doctest::Approx(exact(a) * exact(b)).epsilon(1.0e-14));
    CHECK(std::abs(monomial<Rule>(4, 0) - exact(4) * exact(0)) > 1.0e-2);
    CHECK(std::abs(monomial<Rule>(0, 6) - exact(0) * exact(6)) > 1.0e-3);

    // The first axis runs fastest, and the corners are points.
    CHECK(Rule::xi(0)[0] == -1.0);
    CHECK(Rule::xi(1)[0] == 0.0);
    CHECK(Rule::xi(1)[1] == -1.0);
    CHECK(Rule::xi(11)[0] == 1.0);
    CHECK(Rule::xi(11)[1] == 1.0);
}

TEST_CASE("the nodes of a spectral cell are the points of its rule")
{
    using Cell = geom::SpectralCell<4, 3, 5>;
    for (std::size_t g = 0; g < Cell::rule_type::num_points; ++g) {
        const auto point = Cell::rule_type::xi(g);
        const std::array<double, 3> xi{point[0], point[1], point[2]};
        for (std::size_t a = 0; a < Cell::num_nodes; ++a)
            CHECK(Cell::basis.shape_function(a, xi) == (a == g ? 1.0 : 0.0));
    }

    // With two or three nodes per axis the Gauss–Lobatto points are equispaced.
    using Quadratic = geom::SpectralCell<3, 2, 3>;
    using Equispaced = geom::LagrangeCell<3, 2, 3>;
    for (std::size_t a = 0; a < Quadratic::num_nodes; ++a)
        CHECK(Quadratic::reference_nodes[a].coord() == Equispaced::reference_nodes[a].coord());
}

TEST_CASE("a face of a spectral cell is a spectral cell with its own rule")
{
    using Cell = mesh::Spectral<3, 3, 4, 5>;
    std::vector<geom::Vertex<3>> nodes;
    for (std::size_t a = 0; a < Cell::num_nodes; ++a) {
        const auto& xi = Cell::cell_type::reference_nodes[a];
        nodes.emplace_back(a, std::array{1.0 * xi.coord(0), 1.5 * xi.coord(1), 2.0 * xi.coord(2)});
    }
    std::vector<PetscInt> ids(Cell::num_nodes);
    for (std::size_t a = 0; a < ids.size(); ++a)
        ids[a] = static_cast<PetscInt>(a);
    const mesh::Cell<3> cell{Cell{0, ids}, Cell::rule_type{}};

    REQUIRE(cell.lattice().size() == 3);
    CHECK(cell.lattice()[1] == 4);
    REQUIRE(cell.num_faces() == 6);
    const std::array<double, 6> areas{12.0, 12.0, 8.0, 8.0, 6.0, 6.0}; // sides 2, 3 and 4
    for (std::size_t f = 0; f < 6; ++f) {
        CAPTURE(f);
        std::vector<PetscInt> face_ids;
        for (const std::size_t a : cell.face_nodes(f))
            face_ids.push_back(cell.node_id(a));
        mesh::Cell<3> face = cell.make_face(f, 10 + f, face_ids);
        REQUIRE(face.num_nodes() == face_ids.size());
        REQUIRE(face.num_points() == face.num_nodes());
        for (std::size_t a = 0; a < face.num_nodes(); ++a)
            face.bind_point(a, &nodes[static_cast<std::size_t>(face_ids[a])]);
        for (std::size_t g = 0; g < face.num_points(); ++g)
            CHECK(face.position(face.xi(g)) == face.node_point(g).coord());
        CHECK(face.integrate([](auto) { return 1.0; }) == doctest::Approx(areas[f]));
    }
}

TEST_CASE("make_box places the cells of a given type")
{
    using Cell = mesh::Spectral<3, 4, 4, 4>;
    auto [domain, grid] = mesh::make_box<Cell>({.width = 2.0,
                                                .height = 1.0,
                                                .length = 3.0,
                                                .num_cells_x = 2,
                                                .num_cells_y = 1,
                                                .num_cells_z = 3,
                                                .origin = {0.5, 0.0, 1.0},
                                                .group = "rock"});
    CHECK(grid.step == 3);
    CHECK_FALSE(grid.hex.has_value());
    CHECK(grid.num_nodes_x() == 7);
    REQUIRE(domain.num_nodes() == 7 * 4 * 10);
    REQUIRE(domain.num_cells() == 6);

    // The interior nodes of a cell of side 1 sit at (1 ± 1/√5)/2.
    CHECK(grid.x(3) == 0.0);
    CHECK(grid.x(4) == doctest::Approx(0.5 * (1.0 - 1.0 / std::sqrt(5.0))).epsilon(1.0e-15));

    double volume = 0.0;
    for (const auto& cell : domain.cells()) {
        volume += cell.integrate([](auto) { return 1.0; });
        CHECK(cell.group() == "rock");
    }
    CHECK(volume == doctest::Approx(6.0).epsilon(1.0e-14));

    domain.add_plane_faces("top", 2, 4.0);
    REQUIRE(domain.faces("top").size() == 2);
    CHECK(domain.faces("top")[0].num_nodes() == 16);
    CHECK(mesh::surface_area(domain.faces("top")) == doctest::Approx(2.0).epsilon(1.0e-14));

    // The kinds of mesh::Hex are recognized, and a spec that names another kind is an error.
    const mesh::BoxSpec cube{.width = 1.0,
                             .height = 1.0,
                             .length = 1.0,
                             .num_cells_x = 1,
                             .num_cells_y = 1,
                             .num_cells_z = 1};
    CHECK(mesh::make_box<mesh::Lagrange<3, 3, 3, 3>>(cube).second.hex == mesh::Hex::hex27);
    mesh::BoxSpec quadratic = cube;
    quadratic.hex = mesh::Hex::hex20;
    CHECK_THROWS_AS(mesh::make_box<Cell>(quadratic), fall_n::Error);
}

TEST_CASE("the consistent mass of a spectral cell is diagonal")
{
    using Cell = mesh::Spectral<3, 4, 4, 4>;
    auto mesh = mesh::make_box<Cell>({.width = 1.0,
                                      .height = 2.0,
                                      .length = 3.0,
                                      .num_cells_x = 1,
                                      .num_cells_y = 1,
                                      .num_cells_z = 2});
    constexpr double rho = 2.5;
    SolidModel model{mesh.first, fall_n::mat::LinearElastic3D{200.0, 0.3}};
    model.setup();
    model.set_density(rho);
    const fall_n::petsc::OwnedMat M = model.make_matrix();
    model.assemble_M(M);

    PetscInt n = 0;
    REQUIRE(MatGetSize(M, &n, nullptr) == PETSC_SUCCESS);
    double total = 0.0;
    double coupling = 0.0;
    for (PetscInt i = 0; i < n; ++i) {
        PetscInt count = 0;
        const PetscInt* columns = nullptr;
        const PetscScalar* values = nullptr;
        REQUIRE(MatGetRow(M, i, &count, &columns, &values) == PETSC_SUCCESS);
        for (PetscInt k = 0; k < count; ++k) {
            if (columns[k] == i) {
                CHECK(values[k] > 0.0);
                total += values[k];
            } else {
                coupling = std::max(coupling, std::abs(values[k]));
            }
        }
        REQUIRE(MatRestoreRow(M, i, &count, &columns, &values) == PETSC_SUCCESS);
    }
    CHECK(coupling == 0.0);
    CHECK(total == doctest::Approx(3.0 * rho * 6.0).epsilon(1.0e-13));
}

TEST_CASE("the error falls exponentially with the degree")
{
    const std::array<double, 5> errors{field_error<3>(), field_error<4>(), field_error<5>(),
                                       field_error<6>(), field_error<7>()};
    for (std::size_t k = 0; k < errors.size(); ++k)
        MESSAGE("degree " << k + 2 << ": largest error " << errors[k]);
    for (std::size_t k = 1; k < errors.size(); ++k)
        CHECK(errors[k] < 0.25 * errors[k - 1]);
    CHECK(errors.back() < 1.0e-5);
}

TEST_CASE("a standing wave in a free bar keeps its phase")
{
    // u_z = A cos(π z / L) cos(ω t) with ω = π c / L, exact for ν = 0 and free ends.
    constexpr double L = 10.0;
    constexpr double E = 4.0;
    constexpr double rho = 1.0;
    constexpr double amplitude = 1.0e-3;
    using Cell = mesh::Spectral<3, 5, 5, 5>;
    auto [domain, grid] = mesh::make_box<Cell>({.width = 1.0,
                                                .height = 1.0,
                                                .length = L,
                                                .num_cells_x = 1,
                                                .num_cells_y = 1,
                                                .num_cells_z = 4});
    SolidModel model{domain, fall_n::mat::LinearElastic3D{E, 0.0}};
    model.setup();
    model.set_density(rho);

    fall_n::bc::Pattern<3> start;
    for (const auto& vertex : domain.vertices())
        start.add_initial_condition(
            {.node_id = static_cast<std::size_t>(vertex.id()),
             .displacement = {0.0, 0.0,
                              amplitude * std::cos(std::numbers::pi * vertex.coord(2) / L)}});
    model.set_pattern(start);

    fall_n::ExplicitAnalysis analysis{model};
    const double omega = std::numbers::pi * std::sqrt(E / rho) / L;
    const double dt = 0.5 * analysis.critical_time_step();
    const int steps = static_cast<int>(std::ceil(2.25 * std::numbers::pi / (omega * dt)));
    REQUIRE(steps < 20000);
    REQUIRE(analysis.solve({.end = steps * dt, .dt = dt}));

    // Central differences follow a mode with cos(ω̃ Δt) = 1 − ω² Δt² / 2, so what remains is the
    // error in space.
    const double discrete = std::acos(1.0 - 0.5 * omega * omega * dt * dt);
    double error = 0.0;
    for (const auto& vertex : domain.vertices()) {
        const double exact_u = amplitude * std::cos(std::numbers::pi * vertex.coord(2) / L) *
                               std::cos(discrete * steps);
        const double u = fall_n::io::nodal_dof_value(model, model.displacement(),
                                                     static_cast<std::size_t>(vertex.id()), 2);
        error = std::max(error, std::abs(u - exact_u));
    }
    MESSAGE(steps << " steps, largest error over the amplitude " << error / amplitude);
    CHECK(error < 1.0e-6 * amplitude);
}

TEST_CASE("a program adds a family of cells through its reference cell")
{
    using Cell = mesh::BoundCell<2, BubbleTriangle>;
    fall_n::Domain<2> domain;
    domain.add_node(0, 0.0, 0.0);
    domain.add_node(1, 3.0, 0.0);
    domain.add_node(2, 0.0, 2.0);
    domain.add_node(3, 1.0, 2.0 / 3.0);
    std::array<PetscInt, 4> conn{0, 1, 2, 3};
    domain.add_cell<Cell>(Cell::rule_type{}, 0, conn.data());
    domain.build();
    const auto& cell = domain.cell(0);
    CHECK(cell.integrate([](auto) { return 1.0; }) == doctest::Approx(3.0).epsilon(1.0e-14));
    CHECK(cell.lattice().empty());

    // The gradients of a linear field are exact, with the table of the natural derivatives.
    typename mesh::Cell<2>::gradient_type dN_dX;
    for (std::size_t g = 0; g < cell.num_points(); ++g) {
        cell.gradients(g, dN_dX);
        Eigen::Matrix2d F = Eigen::Matrix2d::Zero();
        for (std::size_t a = 0; a < 4; ++a)
            for (int i = 0; i < 2; ++i)
                F.row(i) += cell.node_point(a).coord(static_cast<std::size_t>(i)) *
                            dN_dX.row(static_cast<Eigen::Index>(a));
        CHECK((F - Eigen::Matrix2d::Identity()).cwiseAbs().maxCoeff() < 1.0e-14);
    }

    // Its faces are line cells, which the domain makes for a group.
    domain.add_plane_faces("base", 1, 0.0);
    REQUIRE(domain.faces("base").size() == 1);
    CHECK(mesh::surface_area(domain.faces("base")) == doctest::Approx(3.0).epsilon(1.0e-14));
}
