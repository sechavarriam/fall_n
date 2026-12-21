// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests mesh::Cell: embedded topology, integration and quadrature order, copies, and MITC4 shell stiffness.

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Material.hh>
#include <fall_n/Node.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>

namespace {

constexpr bool approx(double a, double b, double tol = 1e-12)
{
    return std::abs(a - b) <= tol;
}

} // namespace

TEST_CASE("type erasure accepts an embedded topological dimension")
{
    static constexpr std::size_t dim = 3;

    fall_n::Node<dim> n1{0, 0.0, 0.0, 0.0};
    fall_n::Node<dim> n2{1, 1.0, 0.0, 0.0};

    // Line element (topological_dim = 1) embedded in 3D.
    std::array<fall_n::Node<dim>*, 2> nodes{&n1, &n2};
    fall_n::mesh::Lagrange<3, 2> element(nodes);
    fall_n::gauss::Legendre<2> integrator;

    fall_n::mesh::Cell<dim> geom(element, integrator);

    // The wrapper must accept topo_dim != dim.
    CHECK(geom.tdim() == 1);
    CHECK(geom.num_nodes() == 2);

    // jacobian returns a 3×1 matrix for embedded beams (non-square).
    auto J = geom.jacobian(geom.xi(0));
    CHECK(J.rows() == 3);
    CHECK(J.cols() == 1);

    // measure_density for 1D-in-3D = ‖J‖ = L/2 = 0.5
    double dm = geom.measure_density(geom.xi(0));
    CHECK(approx(dm, 0.5, 1e-10));
}

TEST_CASE("integrating a constant over the unit square")
{
    static constexpr std::size_t dim = 2;

    fall_n::Node<dim> n1{0, 0.0, 0.0};
    fall_n::Node<dim> n2{1, 1.0, 0.0};
    fall_n::Node<dim> n3{2, 1.0, 1.0};
    fall_n::Node<dim> n4{3, 0.0, 1.0};

    // Q4 element in 2D (topological_dim = dim = 2)
    // Node ordering must follow tensor-product convention of geom::LagrangeCell<2,2>:
    //   Node 0 = (-1,-1), Node 1 = (+1,-1), Node 2 = (-1,+1), Node 3 = (+1,+1)
    // i.e. bottom-left, bottom-right, top-left, top-right  (ξ varies fastest)
    std::array<fall_n::Node<dim>*, 4> nodes{&n1, &n2, &n4, &n3};
    fall_n::mesh::Lagrange<2, 2, 2> element(nodes);
    fall_n::gauss::Legendre<2, 2> integrator;

    fall_n::mesh::Cell<dim> geom(element, integrator);

    CHECK(geom.tdim() == 2);
    CHECK(geom.num_points() == 4);

    // ∫ I dΩ  over the unit square should yield I (area = 1).
    // Uses the non-virtual template integrate(F&&): no std::function, no heap.
    const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(2, 2);
    const Eigen::MatrixXd M = geom.integrate([&](std::span<const double> /*X*/) { return I; });

    CHECK(M.rows() == 2);
    CHECK(M.cols() == 2);
    CHECK(approx(M(0, 0), 1.0, 1e-10));
    CHECK(approx(M(1, 1), 1.0, 1e-10));
    CHECK(approx(M(0, 1), 0.0, 1e-10));
    CHECK(approx(M(1, 0), 0.0, 1e-10));

    // Also test scalar integrate: area of unit square = 1
    double area = geom.integrate([](std::span<const double> /*X*/) { return 1.0; });
    CHECK(approx(area, 1.0, 1e-10));
}

TEST_CASE("reference integration point span refers to stable storage")
{
    static constexpr std::size_t dim = 2;

    fall_n::Node<dim> n1{0, 0.0, 0.0};
    fall_n::Node<dim> n2{1, 1.0, 0.0};
    fall_n::Node<dim> n3{2, 1.0, 1.0};
    fall_n::Node<dim> n4{3, 0.0, 1.0};

    // Tensor-product ordering: BL, BR, TL, TR → {n1, n2, n4, n3}
    std::array<fall_n::Node<dim>*, 4> nodes{&n1, &n2, &n4, &n3};
    fall_n::mesh::Lagrange<2, 2, 2> element(nodes);
    fall_n::gauss::Legendre<2, 2> integrator;
    fall_n::mesh::Cell<dim> geom(element, integrator);

    const auto p0 = geom.xi(0);
    CHECK(p0.size() == 2);
    CHECK(p0.data() != nullptr);
    CHECK(p0[0] >= -1.0);
    CHECK(p0[0] <= 1.0);
    CHECK(p0[1] >= -1.0);
    CHECK(p0[1] <= 1.0);

    const auto p0_again = geom.xi(0);
    CHECK(p0_again.size() == 2);
    // Should refer to stable storage (span view).
    CHECK(p0_again.data() == p0.data());
}

TEST_CASE("copy and assignment preserve geometry metadata")
{
    static constexpr std::size_t dim = 2;

    fall_n::Node<dim> n1{0, 0.0, 0.0};
    fall_n::Node<dim> n2{1, 1.0, 0.0};
    fall_n::Node<dim> n3{2, 1.0, 1.0};
    fall_n::Node<dim> n4{3, 0.0, 1.0};

    std::array<fall_n::Node<dim>*, 4> nodes{&n1, &n2, &n4, &n3};
    fall_n::mesh::Lagrange<2, 2, 2> element(nodes);
    fall_n::gauss::Legendre<2, 2> integrator;
    fall_n::mesh::Cell<dim> geom(element, integrator);

    geom.set_plex_id(17);
    geom.set_group("solid");
    const auto next_offset = geom.setup_integration_points(5);

    fall_n::mesh::Cell<dim> copied = geom;
    fall_n::mesh::Cell<dim> assigned(element, integrator);
    assigned = geom;

    CHECK(next_offset == 9);
    CHECK(copied.has_plex_id());
    CHECK(assigned.has_plex_id());
    CHECK(copied.plex_id() == 17);
    CHECK(assigned.plex_id() == 17);
    CHECK(copied.group() == "solid");
    CHECK(assigned.group() == "solid");
    REQUIRE(copied.integration_points().size() == geom.integration_points().size());
    REQUIRE(assigned.integration_points().size() == geom.integration_points().size());

    for (std::size_t i = 0; i < geom.integration_points().size(); ++i) {
        const auto& original_gp = geom.integration_points()[i];
        const auto& copied_gp = copied.integration_points()[i];
        const auto& assigned_gp = assigned.integration_points()[i];

        CHECK(copied_gp.id() == original_gp.id());
        CHECK(assigned_gp.id() == original_gp.id());
        CHECK(approx(copied_gp.coord(0), original_gp.coord(0), 1e-12));
        CHECK(approx(copied_gp.coord(1), original_gp.coord(1), 1e-12));
        CHECK(approx(assigned_gp.coord(0), original_gp.coord(0), 1e-12));
        CHECK(approx(assigned_gp.coord(1), original_gp.coord(1), 1e-12));
        CHECK(approx(copied_gp.reference_weight(), geom.weight(i), 1e-12));
        CHECK(approx(assigned_gp.reference_weight(), geom.weight(i), 1e-12));
    }

    copied.integration_points()[0].set_id(99);
    CHECK(geom.integration_points()[0].id() == 5);
    CHECK(copied.integration_points()[0].id() == 99);
}

TEST_CASE("length of a line embedded in 3D")
{
    // A line element of length 1.0 embedded in 3D.
    // ∫ 1 ds = L = 1.0 (using measure_density = ‖J‖ = L/2).
    static constexpr std::size_t dim = 3;

    fall_n::Node<dim> n1{0, 0.0, 0.0, 0.0};
    fall_n::Node<dim> n2{1, 1.0, 0.0, 0.0};

    std::array<fall_n::Node<dim>*, 2> nodes{&n1, &n2};
    fall_n::mesh::Lagrange<3, 2> element(nodes);
    fall_n::gauss::Legendre<2> integrator;
    fall_n::mesh::Cell<dim> geom(element, integrator);

    double length = geom.integrate([](std::span<const double>) { return 1.0; });
    CHECK(approx(length, 1.0, 1e-10));

    // Diagonal line: length = sqrt(3)
    fall_n::Node<dim> n3{2, 1.0, 1.0, 1.0};
    std::array<fall_n::Node<dim>*, 2> diag{&n1, &n3};
    fall_n::mesh::Lagrange<3, 2> elem_diag(diag);
    fall_n::mesh::Cell<dim> geom_diag(elem_diag, integrator);

    double diag_len = geom_diag.integrate([](std::span<const double>) { return 1.0; });
    CHECK(approx(diag_len, std::sqrt(3.0), 1e-10));
}

// =====================================================================================
// Inclined surfaces, scaled elements, quadrature order variations
// =====================================================================================

// -- Inclined plane in 3D (surface element: 2D topology in 3D space) -----------
TEST_CASE("area of an inclined plane in 3D")
{
    // A Q4 surface element forming a tilted plane in 3D.
    // The plane is the unit square in XY rotated 45° about the X-axis.
    //
    //   n1 = (0, 0,       0)
    //   n2 = (1, 0,       0)
    //   n3 = (1, cos45°, sin45°)
    //   n4 = (0, cos45°, sin45°)
    //
    // The side length along Y maps to √(cos²45 + sin²45) = 1.0 in 3D.
    // So the area should remain 1.0.
    //
    // Actually, more interestingly: tilt the plane so area ≠ 1.
    // Let the plane be z = y, i.e. the tilted square:
    //
    //   n1 = (0, 0, 0), n2 = (1, 0, 0), n3 = (1, 1, 1), n4 = (0, 1, 1)
    //
    // J = [∂x/∂ξ | ∂x/∂η] = 3×2 matrix. For this affine element:
    //   ∂x/∂ξ = (n2-n1)/2 = (0.5, 0, 0)
    //   ∂x/∂η = (n4-n1)/2 = (0, 0.5, 0.5)  (tensor-product: n4 is top-left)
    //
    //   J₁ × J₂ = (0.5,0,0)×(0,0.5,0.5) = (0·0.5 - 0·0.5, 0·0 - 0.5·0.5, 0.5·0.5 - 0·0)
    //            = (0, -0.25, 0.25)
    //   ‖J₁ × J₂‖ = sqrt(0 + 0.0625 + 0.0625) = sqrt(0.125) = √2 / 4
    //
    //   Area = ∫∫ ‖J₁ × J₂‖ dξ dη (over [-1,1]²) = (√2/4) * 4 = √2
    //
    static constexpr std::size_t dim = 3;

    fall_n::Node<dim> n1{0, 0.0, 0.0, 0.0};
    fall_n::Node<dim> n2{1, 1.0, 0.0, 0.0};
    fall_n::Node<dim> n3{2, 1.0, 1.0, 1.0};
    fall_n::Node<dim> n4{3, 0.0, 1.0, 1.0};

    // Tensor-product: BL=n1, BR=n2, TL=n4, TR=n3
    std::array<fall_n::Node<dim>*, 4> nodes{&n1, &n2, &n4, &n3};
    fall_n::mesh::Lagrange<3, 2, 2> element(nodes); // 2D surface in 3D
    fall_n::gauss::Legendre<2, 2> integrator;
    fall_n::mesh::Cell<dim> geom(element, integrator);

    // Check topology
    CHECK(geom.tdim() == 2);
    CHECK(geom.num_nodes() == 4);
    CHECK(geom.num_points() == 4);

    // Check Jacobian shape: 3×2
    auto J = geom.jacobian(geom.xi(0));
    CHECK(J.rows() == 3);
    CHECK(J.cols() == 2);

    // measure_density at any GP (constant for affine element) = √2/4
    double dm = geom.measure_density(geom.xi(0));
    CHECK(approx(dm, std::sqrt(2.0) / 4.0, 1e-10));

    // Integrate area: should be √2
    double area = geom.integrate([](std::span<const double>) { return 1.0; });
    CHECK(approx(area, std::sqrt(2.0), 1e-10));
}

// -- Scaled rectangle (non-unit square) ----------------------------------------
TEST_CASE("scaled rectangle in 2D")
{
    // A 2×3 rectangle: origin at (0,0), corners at (2,0), (2,3), (0,3).
    // Area = 6.
    static constexpr std::size_t dim = 2;

    fall_n::Node<dim> n1{0, 0.0, 0.0};
    fall_n::Node<dim> n2{1, 2.0, 0.0};
    fall_n::Node<dim> n3{2, 2.0, 3.0};
    fall_n::Node<dim> n4{3, 0.0, 3.0};

    // Tensor-product: BL=n1, BR=n2, TL=n4, TR=n3
    std::array<fall_n::Node<dim>*, 4> nodes{&n1, &n2, &n4, &n3};
    fall_n::mesh::Lagrange<2, 2, 2> element(nodes);
    fall_n::gauss::Legendre<2, 2> integrator;
    fall_n::mesh::Cell<dim> geom(element, integrator);

    // measure_density = |detJ| = (2/2)*(3/2) = 1.5 (constant for affine)
    double dm = geom.measure_density(geom.xi(0));
    CHECK(approx(dm, 1.5, 1e-10));

    // Area = ∫ 1 dΩ = 6
    double area = geom.integrate([](std::span<const double>) { return 1.0; });
    CHECK(approx(area, 6.0, 1e-10));

    // Integrate x²: ∫₀² ∫₀³ x² dy dx = 3 · [x³/3]₀² = 3 · 8/3 = 8
    // Need to map ξ → x: x(ξ,η) = 1 + ξ (for this element).
    // Use geom.map_local_point to get physical coords.
    double int_x2 = geom.integrate([&](std::span<const double> xi) {
        auto X = geom.position(xi);
        return X[0] * X[0];
    });
    CHECK(approx(int_x2, 8.0, 1e-10));
}

// -- Quadrature order convergence: 1×1, 2×2, 3×3 for a quadratic field --------
TEST_CASE("quadrature order on a quadratic field in 2D")
{
    // Q4 unit square. Integrand: f(x,y) = x².
    // Exact: ∫₀¹ ∫₀¹ x² dy dx = 1/3.
    //
    // In reference coords: x = (1+ξ)/2 → x² = (1+2ξ+ξ²)/4 (degree 2 in ξ).
    // GL 1×1: exact for degree ≤ 1 per variable → NOT exact for ξ².
    // GL 2×2: exact for degree ≤ 3 per variable → EXACT for ξ².
    // GL 3×3: also exact.
    static constexpr std::size_t dim = 2;

    fall_n::Node<dim> n1{0, 0.0, 0.0};
    fall_n::Node<dim> n2{1, 1.0, 0.0};
    fall_n::Node<dim> n3{2, 1.0, 1.0};
    fall_n::Node<dim> n4{3, 0.0, 1.0};

    std::array<fall_n::Node<dim>*, 4> nodes{&n1, &n2, &n4, &n3};
    fall_n::mesh::Lagrange<2, 2, 2> element(nodes);

    auto integrand = [](fall_n::mesh::Cell<dim>& g, std::span<const double> xi) {
        auto X = g.position(xi);
        return X[0] * X[0]; // x²
    };

    const double exact = 1.0 / 3.0;
    // 1×1 Gauss: 1 point — cannot integrate x² exactly
    {
        fall_n::gauss::Legendre<1, 1> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        double val = geom.integrate([&](auto xi) { return integrand(geom, xi); });
        CHECK(!approx(val, exact, 1e-6)); // Must NOT be exact
    }

    // 2×2 Gauss: exact for quadratics
    {
        fall_n::gauss::Legendre<2, 2> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        double val = geom.integrate([&](auto xi) { return integrand(geom, xi); });
        CHECK(approx(val, exact, 1e-10));
    }

    // 3×3 Gauss: also exact
    {
        fall_n::gauss::Legendre<3, 3> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        double val = geom.integrate([&](auto xi) { return integrand(geom, xi); });
        CHECK(approx(val, exact, 1e-10));
    }
}

// -- Quadrature order convergence for polynomial: ∫₀¹ x⁴ dx ─────────────
TEST_CASE("quadrature order on a quartic along a line")
{
    // ∫₀¹ x⁴ dx = 1/5 = 0.2
    // GL n-point rule is exact for polynomials up to degree 2n-1.
    //   n=2: exact up to degree 3 → NOT exact for x⁴
    //   n=3: exact up to degree 5 → EXACT for x⁴
    //   n=4: also exact
    static constexpr std::size_t dim = 2;

    // A 1D element embedded in 2D, from (0,0) to (1,0).
    fall_n::Node<dim> a{0, 0.0, 0.0};
    fall_n::Node<dim> b{1, 1.0, 0.0};

    std::array<fall_n::Node<dim>*, 2> nodes{&a, &b};
    fall_n::mesh::Lagrange<2, 2> element(nodes);

    // n=2: not exact
    {
        fall_n::gauss::Legendre<2> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        double val = geom.integrate([&](auto xi) {
            auto X = geom.position(xi);
            return X[0] * X[0] * X[0] * X[0]; // x⁴
        });
        CHECK(!approx(val, 0.2, 1e-6));
    }

    // n=3: exact
    {
        fall_n::gauss::Legendre<3> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        double val = geom.integrate([&](auto xi) {
            auto X = geom.position(xi);
            return X[0] * X[0] * X[0] * X[0]; // x⁴
        });
        CHECK(approx(val, 0.2, 1e-10));
    }

    // n=5: exact
    {
        fall_n::gauss::Legendre<5> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        double val = geom.integrate([&](auto xi) {
            auto X = geom.position(xi);
            return X[0] * X[0] * X[0] * X[0]; // x⁴
        });
        CHECK(approx(val, 0.2, 1e-10));
    }
}

// -- Inclined plane: surface integral with scalar field
TEST_CASE("surface integral of a scalar field on an inclined plane")
{
    // Tilted plane z = y (same as test_inclined_plane_surface_area):
    //   n1=(0,0,0), n2=(1,0,0), n4=(0,1,1), n3=(1,1,1)
    //
    // Integrate f(x,y,z) = x over the surface.
    // In parametric coords: x = (1+ξ)/2, with surface measure √2/4 dξ dη.
    //
    // ∫∫ x dS = ∫₋₁¹ ∫₋₁¹ (1+ξ)/2 · (√2/4) dξ dη
    //         = (√2/4) · [∫₋₁¹ (1+ξ)/2 dξ] · [∫₋₁¹ dη]
    //         = (√2/4) · 1 · 2 = √2/2
    static constexpr std::size_t dim = 3;

    fall_n::Node<dim> n1{0, 0.0, 0.0, 0.0};
    fall_n::Node<dim> n2{1, 1.0, 0.0, 0.0};
    fall_n::Node<dim> n3{2, 1.0, 1.0, 1.0};
    fall_n::Node<dim> n4{3, 0.0, 1.0, 1.0};

    std::array<fall_n::Node<dim>*, 4> nodes{&n1, &n2, &n4, &n3};
    fall_n::mesh::Lagrange<3, 2, 2> element(nodes);
    fall_n::gauss::Legendre<2, 2> integrator;
    fall_n::mesh::Cell<dim> geom(element, integrator);

    double result = geom.integrate([&](std::span<const double> xi) {
        auto X = geom.position(xi);
        return X[0]; // f(x,y,z) = x
    });

    CHECK(approx(result, std::sqrt(2.0) / 2.0, 1e-10));
}

// -- 3D full hex: volume of a cube ────────────────────────────────────────
TEST_CASE("volume and first moment of a hexahedron")
{
    // A 2×2×2 cube, nodes from (0,0,0) to (2,2,2). Volume = 8.
    static constexpr std::size_t dim = 3;

    // 8 nodes of the cube, tensor-product ordering:
    // (ξ fastest, then η, then ζ)
    //   0: (-1,-1,-1)→(0,0,0), 1: (+1,-1,-1)→(2,0,0)
    //   2: (-1,+1,-1)→(0,2,0), 3: (+1,+1,-1)→(2,2,0)
    //   4: (-1,-1,+1)→(0,0,2), 5: (+1,-1,+1)→(2,0,2)
    //   6: (-1,+1,+1)→(0,2,2), 7: (+1,+1,+1)→(2,2,2)
    fall_n::Node<dim> n0{0, 0., 0., 0.};
    fall_n::Node<dim> n1{1, 2., 0., 0.};
    fall_n::Node<dim> n2{2, 0., 2., 0.};
    fall_n::Node<dim> n3{3, 2., 2., 0.};
    fall_n::Node<dim> n4{4, 0., 0., 2.};
    fall_n::Node<dim> n5{5, 2., 0., 2.};
    fall_n::Node<dim> n6{6, 0., 2., 2.};
    fall_n::Node<dim> n7{7, 2., 2., 2.};

    std::array<fall_n::Node<dim>*, 8> nodes{&n0, &n1, &n2, &n3, &n4, &n5, &n6, &n7};
    fall_n::mesh::Lagrange<3, 2, 2, 2> element(nodes);
    fall_n::gauss::Legendre<2, 2, 2> integrator;
    fall_n::mesh::Cell<dim> geom(element, integrator);

    CHECK(geom.tdim() == 3);
    CHECK(geom.num_points() == 8);

    // Volume = 8
    double vol = geom.integrate([](std::span<const double>) { return 1.0; });
    CHECK(approx(vol, 8.0, 1e-10));

    // ∫ x dV over [0,2]³ = 2 · 2 · [x²/2]₀² = 4 · 2 = 8
    double int_x = geom.integrate([&](auto xi) {
        auto X = geom.position(xi);
        return X[0];
    });
    CHECK(approx(int_x, 8.0, 1e-10));
}

// -- Higher-order quadrature on 3D hex for quadratic field ────────────────
TEST_CASE("hexahedron quadrature on a product of quadratics")
{
    // Unit cube [0,1]³. Integrate f(x,y,z) = x²·y²·z².
    // Exact: ∫₀¹ x² dx · ∫₀¹ y² dy · ∫₀¹ z² dz = (1/3)³ = 1/27
    //
    // 2×2×2 Gauss: exact for total degree ≤ 3 per variable → x²y²z² needs 2 per var → exact.
    // 1×1×1 Gauss: NOT exact.
    static constexpr std::size_t dim = 3;

    fall_n::Node<dim> n0{0, 0., 0., 0.};
    fall_n::Node<dim> n1{1, 1., 0., 0.};
    fall_n::Node<dim> n2{2, 0., 1., 0.};
    fall_n::Node<dim> n3{3, 1., 1., 0.};
    fall_n::Node<dim> n4{4, 0., 0., 1.};
    fall_n::Node<dim> n5{5, 1., 0., 1.};
    fall_n::Node<dim> n6{6, 0., 1., 1.};
    fall_n::Node<dim> n7{7, 1., 1., 1.};

    std::array<fall_n::Node<dim>*, 8> nodes{&n0, &n1, &n2, &n3, &n4, &n5, &n6, &n7};
    fall_n::mesh::Lagrange<3, 2, 2, 2> element(nodes);

    const double exact = 1.0 / 27.0;
    auto field = [](fall_n::mesh::Cell<dim>& g, std::span<const double> xi) {
        auto X = g.position(xi);
        return X[0] * X[0] * X[1] * X[1] * X[2] * X[2];
    };

    // 1×1×1: not exact
    {
        fall_n::gauss::Legendre<1, 1, 1> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        double val = geom.integrate([&](auto xi) { return field(geom, xi); });
        CHECK(!approx(val, exact, 1e-6));
    }

    // 2×2×2: exact (each variable degree 2 → needs ≥ 2 points)
    {
        fall_n::gauss::Legendre<2, 2, 2> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        double val = geom.integrate([&](auto xi) { return field(geom, xi); });
        CHECK(approx(val, exact, 1e-10));
    }

    // 3×3×3: also exact with extra precision
    {
        fall_n::gauss::Legendre<3, 3, 3> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        double val = geom.integrate([&](auto xi) { return field(geom, xi); });
        CHECK(approx(val, exact, 1e-12));
    }
}

// -- 1D line with different quadrature orders ──────────────────────────────
TEST_CASE("line length under increasing quadrature order")
{
    // Line from (1,2,3) to (4,6,3): length = √(9+16+0) = 5.
    // Integrate f(s)=1 → length=5 for any order ≥ 1 (since linear element, dm is constant).
    static constexpr std::size_t dim = 3;

    fall_n::Node<dim> a{0, 1.0, 2.0, 3.0};
    fall_n::Node<dim> b{1, 4.0, 6.0, 3.0};

    std::array<fall_n::Node<dim>*, 2> nodes{&a, &b};
    fall_n::mesh::Lagrange<3, 2> element(nodes);

    // n=1
    {
        fall_n::gauss::Legendre<1> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        CHECK(approx(geom.integrate([](auto) { return 1.0; }), 5.0, 1e-10));
    }
    // n=2
    {
        fall_n::gauss::Legendre<2> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        CHECK(approx(geom.integrate([](auto) { return 1.0; }), 5.0, 1e-10));
    }
    // n=5
    {
        fall_n::gauss::Legendre<5> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        CHECK(approx(geom.integrate([](auto) { return 1.0; }), 5.0, 1e-10));
    }
    // n=10
    {
        fall_n::gauss::Legendre<10> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        CHECK(approx(geom.integrate([](auto) { return 1.0; }), 5.0, 1e-10));
    }
}

// -- Matrix integration with measure_density on surface ──────────────
TEST_CASE("matrix integration over an inclined plane")
{
    // Integrate the 3×3 identity over the tilted plane z=y (area = √2).
    // Result should be √2 · I₃.
    static constexpr std::size_t dim = 3;

    fall_n::Node<dim> n1{0, 0.0, 0.0, 0.0};
    fall_n::Node<dim> n2{1, 1.0, 0.0, 0.0};
    fall_n::Node<dim> n3{2, 1.0, 1.0, 1.0};
    fall_n::Node<dim> n4{3, 0.0, 1.0, 1.0};

    std::array<fall_n::Node<dim>*, 4> nodes{&n1, &n2, &n4, &n3};
    fall_n::mesh::Lagrange<3, 2, 2> element(nodes);
    fall_n::gauss::Legendre<2, 2> integrator;
    fall_n::mesh::Cell<dim> geom(element, integrator);

    const Eigen::MatrixXd I3 = Eigen::MatrixXd::Identity(3, 3);
    const Eigen::MatrixXd M = geom.integrate([&](std::span<const double>) { return I3; });

    double expected = std::sqrt(2.0);
    CHECK(M.rows() == 3);
    CHECK(M.cols() == 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            CHECK(approx(M(i, j), (i == j) ? expected : 0.0, 1e-10));
}

// -- Embedded 1D in 2D: arc length ────────────────────────────────────────
TEST_CASE("line embedded in 2D")
{
    // Line from (0,0) to (3,4) in 2D. Length = 5.
    static constexpr std::size_t dim = 2;

    fall_n::Node<dim> a{0, 0.0, 0.0};
    fall_n::Node<dim> b{1, 3.0, 4.0};

    std::array<fall_n::Node<dim>*, 2> nodes{&a, &b};
    fall_n::mesh::Lagrange<2, 2> element(nodes);
    fall_n::gauss::Legendre<2> integrator;
    fall_n::mesh::Cell<dim> geom(element, integrator);

    CHECK(geom.tdim() == 1);
    CHECK(approx(geom.measure_density(geom.xi(0)), 2.5, 1e-10));
    CHECK(approx(geom.integrate([](auto) { return 1.0; }), 5.0, 1e-10));

    // Integrate x along the line: x(ξ) = 1.5(1+ξ), ∫₀⁵ (3t/5) dt where t=arc parameter
    // = ∫₋₁¹ 1.5(1+ξ) · 2.5 dξ = 2.5 · 1.5 · [ξ + ξ²/2]₋₁¹ = 2.5 · 1.5 · 2 = 7.5
    double int_x = geom.integrate([&](auto xi) {
        auto X = geom.position(xi);
        return X[0];
    });
    CHECK(approx(int_x, 7.5, 1e-10));
}

// -- Anisotropic quadrature: different orders per direction ────────────────
TEST_CASE("anisotropic quadrature orders")
{
    // Unit square. Integrate f(x,y) = x³ (degree 3 in x, degree 0 in y).
    // Exact: ∫₀¹∫₀¹ x³ dy dx = 1/4.
    //
    // Need ≥ 2 points in x-direction (exact for degree 2n-1=3).
    // Can use 1 point in y-direction (constant in y).
    static constexpr std::size_t dim = 2;

    fall_n::Node<dim> n1{0, 0.0, 0.0};
    fall_n::Node<dim> n2{1, 1.0, 0.0};
    fall_n::Node<dim> n3{2, 1.0, 1.0};
    fall_n::Node<dim> n4{3, 0.0, 1.0};

    std::array<fall_n::Node<dim>*, 4> nodes{&n1, &n2, &n4, &n3};
    fall_n::mesh::Lagrange<2, 2, 2> element(nodes);

    auto f = [](fall_n::mesh::Cell<dim>& g, std::span<const double> xi) {
        auto X = g.position(xi);
        return X[0] * X[0] * X[0]; // x³
    };

    // 2×1 Gauss (2 in ξ, 1 in η): exact
    {
        fall_n::gauss::Legendre<2, 1> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        CHECK(geom.num_points() == 2);
        double val = geom.integrate([&](auto xi) { return f(geom, xi); });
        CHECK(approx(val, 0.25, 1e-10));
    }

    // 1×1 Gauss: NOT exact for x³
    {
        fall_n::gauss::Legendre<1, 1> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        double val = geom.integrate([&](auto xi) { return f(geom, xi); });
        CHECK(!approx(val, 0.25, 1e-6));
    }

    // 3×1 Gauss: also exact
    {
        fall_n::gauss::Legendre<3, 1> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        CHECK(geom.num_points() == 3);
        double val = geom.integrate([&](auto xi) { return f(geom, xi); });
        CHECK(approx(val, 0.25, 1e-10));
    }
}

// -- Tilted surface with higher-order quadrature ──────────────────────────
TEST_CASE("inclined plane area under increasing quadrature order")
{
    // Same tilted plane z=y, area = √2.
    // Integrate with 1×1, 2×2, 3×3 — should all be exact (constant integrand on affine element).
    static constexpr std::size_t dim = 3;

    fall_n::Node<dim> n1{0, 0.0, 0.0, 0.0};
    fall_n::Node<dim> n2{1, 1.0, 0.0, 0.0};
    fall_n::Node<dim> n3{2, 1.0, 1.0, 1.0};
    fall_n::Node<dim> n4{3, 0.0, 1.0, 1.0};

    std::array<fall_n::Node<dim>*, 4> nodes{&n1, &n2, &n4, &n3};
    fall_n::mesh::Lagrange<3, 2, 2> element(nodes);
    const double exact_area = std::sqrt(2.0);

    // 1×1
    {
        fall_n::gauss::Legendre<1, 1> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        CHECK(approx(geom.integrate([](auto) { return 1.0; }), exact_area, 1e-10));
    }
    // 2×2
    {
        fall_n::gauss::Legendre<2, 2> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        CHECK(approx(geom.integrate([](auto) { return 1.0; }), exact_area, 1e-10));
    }
    // 3×3
    {
        fall_n::gauss::Legendre<3, 3> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        CHECK(approx(geom.integrate([](auto) { return 1.0; }), exact_area, 1e-10));
    }
    // 5×5
    {
        fall_n::gauss::Legendre<5, 5> integ;
        fall_n::mesh::Cell<dim> geom(element, integ);
        CHECK(approx(geom.integrate([](auto) { return 1.0; }), exact_area, 1e-12));
    }
}

// ==========================================================================
//  MITC4 Shell Element Tests
// ==========================================================================

// Helpers: build a flat Q4 shell in the XY plane (z = 0) for shell tests.
//
//  Node ordering follows tensor-product convention (ξ varies fastest):
//    0 → (0, 0, 0)   = (-1, -1)
//    1 → (Lx, 0, 0)  = (+1, -1)
//    2 → (0, Ly, 0)  = (-1, +1)
//    3 → (Lx, Ly, 0) = (+1, +1)

namespace {

struct ShellFixture {
    static constexpr std::size_t dim = 3;

    fall_n::Node<dim> n0, n1, n2, n3;
    fall_n::mesh::Lagrange<3, 2, 2> element;
    fall_n::gauss::Legendre<2, 2> integrator;
    fall_n::mesh::Cell<dim> geom;

    // Material: E=200, ν=0.3, t=0.1
    fall_n::mat::MindlinShellMaterial mat_inst{{.E = 200.0, .nu = 0.3, .t = 0.1}};
    fall_n::Material<fall_n::mat::Shell3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    ShellFixture(double Lx = 1.0, double Ly = 1.0)
        : n0{0, 0.0, 0.0, 0.0},
          n1{1, Lx, 0.0, 0.0},
          n2{2, 0.0, Ly, 0.0},
          n3{3, Lx, Ly, 0.0},
          element{std::array<fall_n::Node<dim>*, 4>{&n0, &n1, &n2, &n3}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_shell() { return fall_n::elem::MITC4<>{&geom, mat}; }
};

} // namespace

// ──────────────────────────────────────────────────────────────────────────────
//  Test 1: Verify the constitutive matrix D = blkdiag(A, D_b, S)
// ──────────────────────────────────────────────────────────────────────────────

TEST_CASE("MITC4 shell constitutive matrix is block diagonal")
{
    const double E = 200.0, nu = 0.3, t = 0.1;
    fall_n::mat::ElasticShellSection sec{{.E = E, .nu = nu, .t = t}};

    auto D = sec.stiffness_matrix();

    const double Dm = E * t / (1.0 - nu * nu);
    const double Db = E * t * t * t / (12.0 * (1.0 - nu * nu));
    const double G = E / (2.0 * (1.0 + nu));
    const double Ds = (5.0 / 6.0) * G * t;

    // Membrane block A (rows/cols 0..2)
    CHECK(approx(D(0, 0), Dm, 1e-8));
    CHECK(approx(D(0, 1), Dm * nu, 1e-8));
    CHECK(approx(D(1, 0), Dm * nu, 1e-8));
    CHECK(approx(D(1, 1), Dm, 1e-8));
    CHECK(approx(D(2, 2), Dm * (1 - nu) / 2, 1e-8));

    // Bending block D_b (rows/cols 3..5)
    CHECK(approx(D(3, 3), Db, 1e-10));
    CHECK(approx(D(3, 4), Db * nu, 1e-10));
    CHECK(approx(D(4, 3), Db * nu, 1e-10));
    CHECK(approx(D(4, 4), Db, 1e-10));
    CHECK(approx(D(5, 5), Db * (1 - nu) / 2, 1e-10));

    // Transverse shear block S (rows/cols 6..7)
    CHECK(approx(D(6, 6), Ds, 1e-8));
    CHECK(approx(D(7, 7), Ds, 1e-8));

    // Off-diagonal blocks must be zero
    for (int i = 0; i < 3; ++i)
        for (int j = 3; j < 8; ++j)
            CHECK(approx(D(i, j), 0.0, 1e-15));
    for (int i = 3; i < 6; ++i) {
        for (int j = 0; j < 3; ++j)
            CHECK(approx(D(i, j), 0.0, 1e-15));
        for (int j = 6; j < 8; ++j)
            CHECK(approx(D(i, j), 0.0, 1e-15));
    }
    for (int i = 6; i < 8; ++i)
        for (int j = 0; j < 6; ++j)
            CHECK(approx(D(i, j), 0.0, 1e-15));
}

// ──────────────────────────────────────────────────────────────────────────────
//  Test 2: K is 24×24, symmetric, and has rank 18 (6 rigid-body zero modes)
// ──────────────────────────────────────────────────────────────────────────────

TEST_CASE("MITC4 shell stiffness is symmetric with six rigid-body modes")
{
    ShellFixture f(2.0, 2.0);
    auto shell = f.make_shell();
    auto K_e = shell.K();

    // Size
    CHECK(K_e.rows() == 24);
    CHECK(K_e.cols() == 24);

    // Symmetry: K = Kᵀ
    double asym = (K_e - K_e.transpose()).norm();
    CHECK(asym < 1e-10 * K_e.norm());

    // Eigenvalue analysis: expect 6 zero eigenvalues (rigid body modes)
    // and 18 positive eigenvalues (+ 4 tiny from drilling penalty).
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(K_e);
    auto evals = eig.eigenvalues();

    // Sort eigenvalues (they are already sorted ascending by Eigen)
    // Count zeros (relative to the largest eigenvalue)
    double max_eval = evals(evals.size() - 1);
    int n_zero = 0;
    for (int i = 0; i < evals.size(); ++i) {
        if (std::abs(evals(i)) < 1e-8 * max_eval)
            ++n_zero;
    }

    // A flat shell has 6 rigid-body modes:
    //   3 translations + 3 rotations
    // The drilling DOF penalty adds small stiffness to θ₃ DOFs,
    // so we expect exactly 6 zero eigenvalues.
    CHECK(n_zero == 6);

    // All non-zero eigenvalues must be positive
    bool all_positive = true;
    for (int i = n_zero; i < evals.size(); ++i) {
        if (evals(i) < -1e-12 * max_eval)
            all_positive = false;
    }
    CHECK(all_positive);
}

// ──────────────────────────────────────────────────────────────────────────────
//  Test 3: Membrane patch test — uniform in-plane stretch ε₁₁ = 1
// ──────────────────────────────────────────────────────────────────────────────
//
//  For a unit square flat shell in the XY plane:
//  - Apply u₁ = x₁ (i.e. ε₁₁ = 1) to all nodes, all other DOFs = 0.
//  - Expected: N₁₁ = E·t/(1−ν²)·(ε₁₁ + ν·ε₂₂) = E·t/(1−ν²), N₂₂ = ν·N₁₁
//  - The internal force should be consistent with K·u.
//
//  Since the element is in the XY plane and the local frame coincides with
//  the global frame, we can directly check K·u.

TEST_CASE("MITC4 shell membrane patch test")
{
    const double Lx = 1.0, Ly = 1.0;
    ShellFixture f(Lx, Ly);
    auto shell = f.make_shell();
    auto K_e = shell.K();

    // Displacement vector: u₁ = x (uniform ε₁₁ = 1), all other DOFs zero.
    // DOF ordering per node: (u, v, w, θx, θy, θz)
    // Node x-coords: n0=0, n1=Lx, n2=0, n3=Lx
    Eigen::VectorXd u = Eigen::VectorXd::Zero(24);
    u(0 * 6 + 0) = 0.0; // n0: u = x = 0
    u(1 * 6 + 0) = Lx;  // n1: u = x = Lx
    u(2 * 6 + 0) = 0.0; // n2: u = x = 0
    u(3 * 6 + 0) = Lx;  // n3: u = x = Lx

    Eigen::VectorXd f_int = K_e * u;

    // For a flat shell with local = global frame, T = I.
    // The strain at each GP due to u₁ = x should be:
    //   ε₁₁ = ∂u₁/∂x₁ = 1, all others = 0
    //
    // Section forces: N₁₁ = D(0,0)·ε₁₁ = Dm, N₂₂ = D(1,0)·ε₁₁ = Dm·ν
    //
    // Integrated resultant: f_int should be consistent.
    // For a unit square, the total force in x at the right edge (nodes 1, 3)
    // should equal N₁₁ · Ly = Dm · 1.0
    // and the total force in y should relate to N₂₂.
    //
    // Check equilibrium: sum of all x-forces = 0 (Newton's third law)

    double sum_fx = 0.0, sum_fy = 0.0, sum_fz = 0.0;
    for (int nd = 0; nd < 4; ++nd) {
        sum_fx += f_int(nd * 6 + 0);
        sum_fy += f_int(nd * 6 + 1);
        sum_fz += f_int(nd * 6 + 2);
    }

    // Global force equilibrium
    CHECK(approx(sum_fx, 0.0, 1e-8));
    CHECK(approx(sum_fy, 0.0, 1e-8));
    CHECK(approx(sum_fz, 0.0, 1e-8));

    // Check right-edge x-force = N₁₁·Ly (nodes 1 and 3 each carry half the load)
    const double E = 200.0, nu = 0.3, t = 0.1;
    const double Dm = E * t / (1.0 - nu * nu);
    double fx_right = f_int(1 * 6 + 0) + f_int(3 * 6 + 0);
    CHECK(approx(fx_right, Dm * Ly, 1e-6));

    // Left-edge x-force should be -N₁₁·Ly
    double fx_left = f_int(0 * 6 + 0) + f_int(2 * 6 + 0);
    CHECK(approx(fx_left, -Dm * Ly, 1e-6));

    // No out-of-plane forces (fz) or moments (Mx, My) for pure membrane mode
    for (int nd = 0; nd < 4; ++nd) {
        CHECK(approx(f_int(nd * 6 + 2), 0.0, 1e-10)); // w force
    }
}

// ──────────────────────────────────────────────────────────────────────────────
//  Test 4: Bending patch test — pure curvature κ₁₁ = 1
// ──────────────────────────────────────────────────────────────────────────────
//
//  For θ₂ = x₁ applied to all nodes (and w = 0):
//    β₁ = θ₂ = x₁  →  κ₁₁ = ∂β₁/∂x₁ = 1
//    All other generalized strains = 0 EXCEPT the MITC4 transverse shear:
//    γ₁₃ = Lx/2 ≠ 0  (because w = 0 and β₁ = x₁ → Kirchhoff not satisfied)
//
//  The shear contribution is symmetric (same for left/right edges), so:
//    My_right - My_left = 2 · D_b · Ly  (pure bending difference)
//
//  Also:
//    - No membrane forces (u₁ = u₂ = 0)
//    - Sum of fz = 0 (translational equilibrium)

TEST_CASE("MITC4 shell bending patch test")
{
    const double Lx = 1.0, Ly = 1.0;
    ShellFixture f(Lx, Ly);
    auto shell = f.make_shell();
    auto K_e = shell.K();

    // θ₂ = x₁ at each node
    Eigen::VectorXd u = Eigen::VectorXd::Zero(24);
    u(0 * 6 + 4) = 0.0; // n0: x=0
    u(1 * 6 + 4) = Lx;  // n1: x=Lx
    u(2 * 6 + 4) = 0.0; // n2: x=0
    u(3 * 6 + 4) = Lx;  // n3: x=Lx

    Eigen::VectorXd f_int = K_e * u;

    // No membrane forces (u₁, u₂ = 0 → ε_membrane = 0)
    for (int nd = 0; nd < 4; ++nd) {
        CHECK(approx(f_int(nd * 6 + 0), 0.0, 1e-10)); // fx
        CHECK(approx(f_int(nd * 6 + 1), 0.0, 1e-10)); // fy
    }

    // Translational equilibrium in z (sum of w-forces = 0)
    double sum_fz = 0.0;
    for (int nd = 0; nd < 4; ++nd)
        sum_fz += f_int(nd * 6 + 2);
    CHECK(approx(sum_fz, 0.0, 1e-8));

    // My_right - My_left = 2·Db·Ly
    // (shear contributions are identical on left and right edges, so cancel)
    const double E = 200.0, nu = 0.3, t_ = 0.1;
    const double Db = E * t_ * t_ * t_ / (12.0 * (1.0 - nu * nu));

    double My_right = f_int(1 * 6 + 4) + f_int(3 * 6 + 4);
    double My_left = f_int(0 * 6 + 4) + f_int(2 * 6 + 4);

    CHECK(approx(My_right - My_left, 2.0 * Db * Ly, 1e-8));

    // Sanity: My_right > 0 (positive bending towards right edge)
    CHECK(My_right > 0.0);
}
