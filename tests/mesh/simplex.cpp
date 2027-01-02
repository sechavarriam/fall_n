// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Unit tests for the simplex element family: cells, bases, quadrature, mapping, integration, VTK dispatch and faces.

#include <cmath>
#include <cstddef>
#include <array>
#include <span>
#include <numeric>
#include <algorithm>
#include <memory>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <vtkNew.h>
#include <vtkTriQuadraticHexahedron.h>

#include "doctest.h"

#include <fall_n/geom/Vertex.hh>
#include <fall_n/gauss/ConicalProduct.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/SimplexRule.hh>
#include <fall_n/gauss/detail/simplex.hh>
#include <fall_n/geom/LagrangeCell.hh>
#include <fall_n/geom/SimplexCell.hh>
#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/io/vtk/cells.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Simplex.hh>

namespace {

constexpr bool approx(double a, double b, double tol = 1e-12)
{
    return std::abs(a - b) <= tol;
}

} // namespace

// =========================================================================
//  1. SimplexCell reference node layout
// =========================================================================

TEST_CASE("simplex node counts")
{
    using namespace fall_n::geom;
    using namespace fall_n::geom::detail;

    // Linear: num_nodes = D+1
    CHECK(num_simplex_nodes(1, 1) == 2);
    CHECK(num_simplex_nodes(2, 1) == 3);
    CHECK(num_simplex_nodes(3, 1) == 4);

    // Quadratic: num_nodes = (D+1)(D+2)/2
    CHECK(num_simplex_nodes(1, 2) == 3);
    CHECK(num_simplex_nodes(2, 2) == 6);
    CHECK(num_simplex_nodes(3, 2) == 10);
}

TEST_CASE("tet4 reference nodes")
{
    using Cell = fall_n::geom::SimplexCell<3, 1>;

    // 4 vertices of the standard tetrahedron
    constexpr auto nodes = Cell::reference_nodes;
    CHECK(nodes.size() == 4);

    // Vertex 0: origin
    CHECK(approx(nodes[0].coord(0), 0.0));
    CHECK(approx(nodes[0].coord(1), 0.0));
    CHECK(approx(nodes[0].coord(2), 0.0));

    // Vertex 1: (1,0,0)
    CHECK(approx(nodes[1].coord(0), 1.0));
    CHECK(approx(nodes[1].coord(1), 0.0));
    CHECK(approx(nodes[1].coord(2), 0.0));

    // Vertex 2: (0,1,0)
    CHECK(approx(nodes[2].coord(0), 0.0));
    CHECK(approx(nodes[2].coord(1), 1.0));
    CHECK(approx(nodes[2].coord(2), 0.0));

    // Vertex 3: (0,0,1)
    CHECK(approx(nodes[3].coord(0), 0.0));
    CHECK(approx(nodes[3].coord(1), 0.0));
    CHECK(approx(nodes[3].coord(2), 1.0));
}

TEST_CASE("tet10 reference nodes")
{
    using Cell = fall_n::geom::SimplexCell<3, 2>;

    constexpr auto nodes = Cell::reference_nodes;
    CHECK(nodes.size() == 10);

    // First 4 are vertices (same as tet4)
    CHECK(approx(nodes[0].coord(0), 0.0));
    CHECK(approx(nodes[1].coord(0), 1.0));
    CHECK(approx(nodes[2].coord(1), 1.0));
    CHECK(approx(nodes[3].coord(2), 1.0));

    // Midpoint (0,1) at index 4 = midpoint of (0,0,0) and (1,0,0)
    CHECK(approx(nodes[4].coord(0), 0.5));
    CHECK(approx(nodes[4].coord(1), 0.0));
    CHECK(approx(nodes[4].coord(2), 0.0));

    // Midpoint (0,2) at index 5 = midpoint of (0,0,0) and (0,1,0)
    CHECK(approx(nodes[5].coord(0), 0.0));
    CHECK(approx(nodes[5].coord(1), 0.5));
    CHECK(approx(nodes[5].coord(2), 0.0));

    // Midpoint (0,3) at index 6 = midpoint of (0,0,0) and (0,0,1)
    CHECK(approx(nodes[6].coord(0), 0.0));
    CHECK(approx(nodes[6].coord(1), 0.0));
    CHECK(approx(nodes[6].coord(2), 0.5));

    // Midpoint (1,2) at index 7 = midpoint of (1,0,0) and (0,1,0)
    CHECK(approx(nodes[7].coord(0), 0.5));
    CHECK(approx(nodes[7].coord(1), 0.5));
    CHECK(approx(nodes[7].coord(2), 0.0));

    // Midpoint (1,3) at index 8 = midpoint of (1,0,0) and (0,0,1)
    CHECK(approx(nodes[8].coord(0), 0.5));
    CHECK(approx(nodes[8].coord(1), 0.0));
    CHECK(approx(nodes[8].coord(2), 0.5));

    // Midpoint (2,3) at index 9 = midpoint of (0,1,0) and (0,0,1)
    CHECK(approx(nodes[9].coord(0), 0.0));
    CHECK(approx(nodes[9].coord(1), 0.5));
    CHECK(approx(nodes[9].coord(2), 0.5));
}

TEST_CASE("tet4 face topology")
{
    using Cell = fall_n::geom::SimplexCell<3, 1>;

    // A tetrahedron has 4 faces, each a triangle with 3 nodes
    CHECK(Cell::num_faces == 4);

    // Face f is opposite vertex f — check each face at compile time
    auto check_face = [&]<std::size_t f>() {
        constexpr auto fni = Cell::face_nodes(f);
        CHECK(fni.size == 3);
        // Vertex f should NOT appear in the face
        for (std::size_t i = 0; i < fni.size; ++i) {
            CHECK(fni.indices[i] != f);
        }
    };
    check_face.template operator()<0>();
    check_face.template operator()<1>();
    check_face.template operator()<2>();
    check_face.template operator()<3>();
}

TEST_CASE("tet10 face topology")
{
    using Cell = fall_n::geom::SimplexCell<3, 2>;

    CHECK(Cell::num_faces == 4);

    // Each face of a quadratic tet has 6 nodes (a quadratic triangle)
    auto check_face = [&]<std::size_t f>() {
        constexpr auto fni = Cell::face_nodes(f);
        CHECK(fni.size == 6);
    };
    check_face.template operator()<0>();
    check_face.template operator()<1>();
    check_face.template operator()<2>();
    check_face.template operator()<3>();
}

// =========================================================================
//  2. SimplexBasis — Partition of Unity & Kronecker Delta
// =========================================================================

TEST_CASE("tet4 basis is a partition of unity")
{
    using Basis = fall_n::geom::SimplexBasis<3, 1>;
    Basis basis{};

    // Test at several random-ish points inside the tet
    std::array<std::array<double, 3>, 5> test_points = {{
        {0.25, 0.25, 0.25}, // centroid
        {0.1, 0.1, 0.1},
        {0.5, 0.2, 0.1},
        {0.0, 0.0, 0.0}, // vertex 0
        {1.0, 0.0, 0.0}  // vertex 1
    }};

    for (const auto& pt : test_points) {
        double sum = 0.0;
        for (std::size_t i = 0; i < 4; ++i) {
            sum += basis.shape_function(i, pt);
        }
        CHECK(approx(sum, 1.0, 1e-12));
    }
}

TEST_CASE("tet10 basis is a partition of unity")
{
    using Basis = fall_n::geom::SimplexBasis<3, 2>;
    Basis basis{};

    std::array<std::array<double, 3>, 4> test_points = {
        {{0.25, 0.25, 0.25}, {0.1, 0.2, 0.3}, {0.5, 0.0, 0.0}, {0.0, 0.5, 0.0}}};

    for (const auto& pt : test_points) {
        double sum = 0.0;
        for (std::size_t i = 0; i < 10; ++i) {
            sum += basis.shape_function(i, pt);
        }
        CHECK(approx(sum, 1.0, 1e-12));
    }
}

TEST_CASE("tet4 basis has the Kronecker delta property")
{
    using Cell = fall_n::geom::SimplexCell<3, 1>;
    using Basis = fall_n::geom::SimplexBasis<3, 1>;
    Basis basis{};

    constexpr auto nodes = Cell::reference_nodes;

    // N_i(x_j) = δ_ij  at reference node positions
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            double val = basis.shape_function(i, nodes[j].coord());
            double expected = (i == j) ? 1.0 : 0.0;
            CHECK(approx(val, expected, 1e-12));
        }
    }
}

TEST_CASE("tet10 basis has the Kronecker delta property")
{
    using Cell = fall_n::geom::SimplexCell<3, 2>;
    using Basis = fall_n::geom::SimplexBasis<3, 2>;
    Basis basis{};

    constexpr auto nodes = Cell::reference_nodes;

    for (std::size_t i = 0; i < 10; ++i) {
        for (std::size_t j = 0; j < 10; ++j) {
            double val = basis.shape_function(i, nodes[j].coord());
            double expected = (i == j) ? 1.0 : 0.0;
            CHECK(approx(val, expected, 1e-10));
        }
    }
}

TEST_CASE("tet4 basis derivatives sum to zero")
{
    // Sum of all shape function derivatives w.r.t. any direction = 0
    // (because ∂/∂ξ_j [∑ N_i] = 0)
    using Basis = fall_n::geom::SimplexBasis<3, 1>;
    Basis basis{};

    std::array<double, 3> pt = {0.2, 0.3, 0.1};
    for (std::size_t j = 0; j < 3; ++j) {
        double sum = 0.0;
        for (std::size_t i = 0; i < 4; ++i) {
            sum += basis.shape_derivative(i, j, pt);
        }
        CHECK(approx(sum, 0.0, 1e-12));
    }
}

TEST_CASE("tet10 basis derivatives sum to zero")
{
    using Basis = fall_n::geom::SimplexBasis<3, 2>;
    Basis basis{};

    std::array<double, 3> pt = {0.15, 0.25, 0.35};
    for (std::size_t j = 0; j < 3; ++j) {
        double sum = 0.0;
        for (std::size_t i = 0; i < 10; ++i) {
            sum += basis.shape_derivative(i, j, pt);
        }
        CHECK(approx(sum, 0.0, 1e-10));
    }
}

// =========================================================================
//  2b. Triangle basis (2D simplex)
// =========================================================================

TEST_CASE("tri3 basis is a partition of unity")
{
    using Basis = fall_n::geom::SimplexBasis<2, 1>;
    Basis basis{};

    std::array<std::array<double, 2>, 4> test_points = {
        {{1.0 / 3.0, 1.0 / 3.0}, {0.0, 0.0}, {0.5, 0.0}, {0.5, 0.5}}};

    for (const auto& pt : test_points) {
        double sum = 0.0;
        for (std::size_t i = 0; i < 3; ++i)
            sum += basis.shape_function(i, pt);
        CHECK(approx(sum, 1.0, 1e-12));
    }
}

TEST_CASE("tri6 basis has the Kronecker delta property")
{
    using Cell = fall_n::geom::SimplexCell<2, 2>;
    using Basis = fall_n::geom::SimplexBasis<2, 2>;
    Basis basis{};

    constexpr auto nodes = Cell::reference_nodes;

    for (std::size_t i = 0; i < 6; ++i) {
        for (std::size_t j = 0; j < 6; ++j) {
            double val = basis.shape_function(i, nodes[j].coord());
            double expected = (i == j) ? 1.0 : 0.0;
            CHECK(approx(val, expected, 1e-10));
        }
    }
}

// =========================================================================
//  3. SimplexQuadrature — accuracy tests
// =========================================================================

TEST_CASE("triangle quadrature integrates a constant")
{
    // ∫ 1 dA = 1/2  over reference triangle
    static constexpr auto rule = fall_n::gauss::detail::make_triangle_3();

    double integral = 0.0;
    for (std::size_t i = 0; i < rule.num_points; ++i) {
        integral += rule.weight(i) * 1.0;
    }
    CHECK(approx(integral, 0.5, 1e-14));
}

TEST_CASE("tetrahedron quadrature integrates a constant")
{
    // ∫ 1 dV = 1/6  over reference tetrahedron
    static constexpr auto rule = fall_n::gauss::detail::make_tetrahedron_4();

    double integral = 0.0;
    for (std::size_t i = 0; i < rule.num_points; ++i) {
        integral += rule.weight(i) * 1.0;
    }
    CHECK(approx(integral, 1.0 / 6.0, 1e-14));
}

TEST_CASE("triangle quadrature integrates a linear field")
{
    // ∫ (ξ₁ + ξ₂) dA  over ref triangle = ∫₀¹ ∫₀^{1-x} (x+y) dy dx
    // = ∫₀¹ [x(1-x) + (1-x)²/2] dx = ∫₀¹ [x - x² + (1-2x+x²)/2] dx
    // = ∫₀¹ [x - x² + 1/2 - x + x²/2] dx = ∫₀¹ [1/2 - x²/2] dx
    // = 1/2 - 1/6 = 1/3
    static constexpr auto rule = fall_n::gauss::detail::make_triangle_3();

    double integral = 0.0;
    for (std::size_t i = 0; i < rule.num_points; ++i) {
        const auto& pt = rule.xi(i);
        integral += rule.weight(i) * (pt[0] + pt[1]);
    }
    CHECK(approx(integral, 1.0 / 3.0, 1e-14));
}

TEST_CASE("tetrahedron quadrature integrates a linear field")
{
    // ∫ (ξ₁ + ξ₂ + ξ₃) dV over ref tet
    // By symmetry, each ∫ ξ_i dV = 1/24, so total = 3/24 = 1/8
    static constexpr auto rule = fall_n::gauss::detail::make_tetrahedron_4();

    double integral = 0.0;
    for (std::size_t i = 0; i < rule.num_points; ++i) {
        const auto& pt = rule.xi(i);
        integral += rule.weight(i) * (pt[0] + pt[1] + pt[2]);
    }
    CHECK(approx(integral, 1.0 / 8.0, 1e-14));
}

TEST_CASE("tetrahedron quadrature integrates a quadratic field")
{
    // ∫ ξ₁² dV  over ref tet = 1/60
    // (This tests degree ≥ 2 accuracy)
    static constexpr auto rule = fall_n::gauss::detail::make_tetrahedron_4();

    double integral = 0.0;
    for (std::size_t i = 0; i < rule.num_points; ++i) {
        const auto& pt = rule.xi(i);
        integral += rule.weight(i) * pt[0] * pt[0];
    }
    CHECK(approx(integral, 1.0 / 60.0, 1e-14));
}

TEST_CASE("two-point line quadrature integrates a quadratic")
{
    // ∫₀¹ x² dx = 1/3  (1-point rule should NOT be exact, 2-point should)
    static constexpr auto rule2 = fall_n::gauss::detail::make_segment_2();

    double integral = 0.0;
    for (std::size_t i = 0; i < rule2.num_points; ++i) {
        const auto& pt = rule2.xi(i);
        integral += rule2.weight(i) * pt[0] * pt[0];
    }
    CHECK(approx(integral, 1.0 / 3.0, 1e-14));
}

TEST_CASE("seven-point triangle quadrature integrates a quartic")
{
    // ∫ ξ₁² ξ₂² dA  over ref triangle = 1/180
    // (requires degree ≥ 4 accuracy)
    static constexpr auto rule = fall_n::gauss::detail::make_triangle_7();

    double integral = 0.0;
    for (std::size_t i = 0; i < rule.num_points; ++i) {
        const auto& pt = rule.xi(i);
        integral += rule.weight(i) * pt[0] * pt[0] * pt[1] * pt[1];
    }
    CHECK(approx(integral, 1.0 / 180.0, 1e-12));
}

// ─── 3b. Stroud conical product quadrature ──────────────────────────────

TEST_CASE("conical product weights sum to the segment length")
{
    // Weights must sum to 1/1! = 1  (volume of [0,1] simplex)
    for (int n = 1; n <= 6; ++n) {
        auto rule = fall_n::gauss::make_conical<1>(n);
        double sum = 0.0;
        for (std::size_t i = 0; i < rule.num_points; ++i)
            sum += rule.weights[i];
        CHECK(approx(sum, 1.0, 1e-13));
    }
}

TEST_CASE("conical product weights sum to the triangle area")
{
    // Weights must sum to 1/2! = 0.5  (area of reference triangle)
    for (int n = 1; n <= 6; ++n) {
        auto rule = fall_n::gauss::make_conical<2>(n);
        double sum = 0.0;
        for (std::size_t i = 0; i < rule.num_points; ++i)
            sum += rule.weights[i];
        CHECK(approx(sum, 0.5, 1e-13));
    }
}

TEST_CASE("conical product weights sum to the tetrahedron volume")
{
    // Weights must sum to 1/3! = 1/6  (volume of reference tetrahedron)
    for (int n = 1; n <= 6; ++n) {
        auto rule = fall_n::gauss::make_conical<3>(n);
        double sum = 0.0;
        for (std::size_t i = 0; i < rule.num_points; ++i)
            sum += rule.weights[i];
        CHECK(approx(sum, 1.0 / 6.0, 1e-13));
    }
}

TEST_CASE("conical product weights are positive")
{
    // ALL weights must be strictly positive for every n and every dimension
    for (int n = 1; n <= 6; ++n) {
        {
            auto r = fall_n::gauss::make_conical<1>(n);
            for (auto w : r.weights)
                CHECK(w > 0.0);
        }
        {
            auto r = fall_n::gauss::make_conical<2>(n);
            for (auto w : r.weights)
                CHECK(w > 0.0);
        }
        {
            auto r = fall_n::gauss::make_conical<3>(n);
            for (auto w : r.weights)
                CHECK(w > 0.0);
        }
    }
}

TEST_CASE("conical product points lie inside the simplex")
{
    // All points must lie inside the reference simplex: ξ_i ≥ 0, Σξ_i ≤ 1
    for (int n = 1; n <= 5; ++n) {
        auto rule = fall_n::gauss::make_conical<3>(n);
        for (std::size_t i = 0; i < rule.num_points; ++i) {
            double s = 0.0;
            for (std::size_t d = 0; d < 3; ++d) {
                CHECK(rule.points[i][d] >= -1e-15);
                s += rule.points[i][d];
            }
            CHECK(s <= 1.0 + 1e-14);
        }
    }
}

TEST_CASE("conical product with two points is exact for cubics on the tetrahedron")
{
    // n=2 → degree 3 exactness.  Test all cubic monomials over tet:
    //   ∫ ξ₁³ dV = 1/120,  ∫ ξ₁²ξ₂ dV = 1/360,  ∫ ξ₁ξ₂ξ₃ dV = 1/720
    auto rule = fall_n::gauss::make_conical<3>(2);

    // ∫ ξ₁³ dV on ref tet = B(4,1,1,1)·3! = 3!·0!·0!·0!/6! = 6/720 = 1/120
    double I1 = 0.0;
    for (std::size_t i = 0; i < rule.num_points; ++i) {
        double x = rule.points[i][0];
        I1 += rule.weights[i] * x * x * x;
    }
    CHECK(approx(I1, 1.0 / 120.0, 1e-13));

    // ∫ ξ₁²ξ₂ dV = 2!·1!·0!·0!/6! = 2/720 = 1/360
    double I2 = 0.0;
    for (std::size_t i = 0; i < rule.num_points; ++i) {
        double x = rule.points[i][0], y = rule.points[i][1];
        I2 += rule.weights[i] * x * x * y;
    }
    CHECK(approx(I2, 1.0 / 360.0, 1e-13));

    // ∫ ξ₁ξ₂ξ₃ dV = 1!·1!·1!·0!/6! = 1/720
    double I3 = 0.0;
    for (std::size_t i = 0; i < rule.num_points; ++i) {
        auto& p = rule.points[i];
        I3 += rule.weights[i] * p[0] * p[1] * p[2];
    }
    CHECK(approx(I3, 1.0 / 720.0, 1e-13));
}

TEST_CASE("conical product with three points is exact for a quintic on the tetrahedron")
{
    // n=3 → degree 5 exactness.  Test quintic monomial:
    //   ∫ ξ₁²ξ₂²ξ₃ dV = 2!·2!·1!·0!/8! = 4/40320 = 1/10080
    auto rule = fall_n::gauss::make_conical<3>(3);

    double I = 0.0;
    for (std::size_t i = 0; i < rule.num_points; ++i) {
        auto& p = rule.points[i];
        I += rule.weights[i] * p[0] * p[0] * p[1] * p[1] * p[2];
    }
    CHECK(approx(I, 1.0 / 10080.0, 1e-12));
}

TEST_CASE("conical product with four points is exact for a degree-7 monomial on the tetrahedron")
{
    // n=4 → degree 7.  Test ∫ ξ₁³ξ₂²ξ₃² dV = 3!·2!·2!·0!/10! = 24/3628800 = 1/151200
    auto rule = fall_n::gauss::make_conical<3>(4);

    double I = 0.0;
    for (std::size_t i = 0; i < rule.num_points; ++i) {
        auto& p = rule.points[i];
        I += rule.weights[i] * p[0] * p[0] * p[0] * p[1] * p[1] * p[2] * p[2];
    }
    CHECK(approx(I, 1.0 / 151200.0, 1e-11));
}

TEST_CASE("conical product with three points is exact for a quartic on the triangle")
{
    // n=3, D=2 → degree 5. Test ∫ ξ₁²ξ₂² dA = 2!·2!·0!/6! = 4/720 = 1/180
    auto rule = fall_n::gauss::make_conical<2>(3);

    double I = 0.0;
    for (std::size_t i = 0; i < rule.num_points; ++i) {
        I += rule.weights[i] * rule.points[i][0] * rule.points[i][0] * rule.points[i][1] *
             rule.points[i][1];
    }
    CHECK(approx(I, 1.0 / 180.0, 1e-13));
}

TEST_CASE("conical product integrator on the tetrahedron")
{
    // Test the gauss::ConicalProduct template class.
    // NPerDir=2, TopDim=3 → 8 points, degree 3
    fall_n::gauss::ConicalProduct<3, 2> integrator;

    // Check num_integration_points
    CHECK(integrator.num_points == 8);

    // Weight sum = 1/6
    double wsum = 0.0;
    for (std::size_t i = 0; i < integrator.num_points; ++i) {
        wsum += integrator.weight(i);
    }
    CHECK(approx(wsum, 1.0 / 6.0, 1e-14));

    // Use operator() to integrate a constant function: ∑ w_i · 1 = 1/6
    double result = integrator([](std::span<const double>) { return 1.0; });
    CHECK(approx(result, 1.0 / 6.0, 1e-14));

    // Integrate ξ₁² via operator(): should give 1/60
    double result2 = integrator([](std::span<const double> pt) { return pt[0] * pt[0]; });
    CHECK(approx(result2, 1.0 / 60.0, 1e-14));
}

TEST_CASE("conical product integrator on the triangle")
{
    // NPerDir=3, TopDim=2 → 9 points, degree 5
    fall_n::gauss::ConicalProduct<2, 3> integrator;

    CHECK(integrator.num_points == 9);

    // ∫ ξ₁²ξ₂² dA = 1/180
    double result =
        integrator([](std::span<const double> pt) { return pt[0] * pt[0] * pt[1] * pt[1]; });
    CHECK(approx(result, 1.0 / 180.0, 1e-13));
}

// =========================================================================
//  4. mesh::Simplex — isoparametric mapping & Jacobian
// =========================================================================

TEST_CASE("reference tet4 has an identity Jacobian")
{
    // Physical tetrahedron = reference tetrahedron
    // J should be the 3x3 identity, |J| = 1
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n2{2, 0.0, 1.0, 0.0};
    fall_n::geom::Vertex<3> n3{3, 0.0, 0.0, 1.0};

    std::array<const fall_n::geom::Vertex<3>*, 4> nodes{&n0, &n1, &n2, &n3};

    fall_n::mesh::Simplex<3, 3, 1> elem(nodes);

    std::array<double, 3> center = {0.25, 0.25, 0.25};
    auto J = elem.jacobian(center);

    // J should be identity for the reference tet
    CHECK(approx(J(0, 0), 1.0));
    CHECK(approx(J(1, 1), 1.0));
    CHECK(approx(J(2, 2), 1.0));
    CHECK(approx(J(0, 1), 0.0));
    CHECK(approx(J(0, 2), 0.0));
    CHECK(approx(J(1, 0), 0.0));
    CHECK(approx(J(1, 2), 0.0));
    CHECK(approx(J(2, 0), 0.0));
    CHECK(approx(J(2, 1), 0.0));

    // det(J) = 1
    CHECK(approx(J.determinant(), 1.0, 1e-12));
}

TEST_CASE("scaled tet4 Jacobian")
{
    // Scale the reference tet by factor 2 in each direction
    // Vertices: (0,0,0), (2,0,0), (0,2,0), (0,0,2)
    // J = 2I, det(J) = 8
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 2.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n2{2, 0.0, 2.0, 0.0};
    fall_n::geom::Vertex<3> n3{3, 0.0, 0.0, 2.0};

    std::array<const fall_n::geom::Vertex<3>*, 4> nodes{&n0, &n1, &n2, &n3};

    fall_n::mesh::Simplex<3, 3, 1> elem(nodes);

    std::array<double, 3> center = {0.25, 0.25, 0.25};
    auto J = elem.jacobian(center);

    CHECK(approx(J(0, 0), 2.0));
    CHECK(approx(J(1, 1), 2.0));
    CHECK(approx(J(2, 2), 2.0));
    CHECK(approx(J.determinant(), 8.0, 1e-12));
}

TEST_CASE("tet4 maps local points")
{
    // Translated tet: (1,1,1), (2,1,1), (1,2,1), (1,1,2)
    fall_n::geom::Vertex<3> n0{0, 1.0, 1.0, 1.0};
    fall_n::geom::Vertex<3> n1{1, 2.0, 1.0, 1.0};
    fall_n::geom::Vertex<3> n2{2, 1.0, 2.0, 1.0};
    fall_n::geom::Vertex<3> n3{3, 1.0, 1.0, 2.0};

    std::array<const fall_n::geom::Vertex<3>*, 4> nodes{&n0, &n1, &n2, &n3};

    fall_n::mesh::Simplex<3, 3, 1> elem(nodes);

    // Origin ξ=(0,0,0) → vertex 0 = (1,1,1)
    auto x0 = elem.position({0.0, 0.0, 0.0});
    CHECK(approx(x0[0], 1.0));
    CHECK(approx(x0[1], 1.0));
    CHECK(approx(x0[2], 1.0));

    // ξ=(1,0,0) → vertex 1 = (2,1,1)
    auto x1 = elem.position({1.0, 0.0, 0.0});
    CHECK(approx(x1[0], 2.0));
    CHECK(approx(x1[1], 1.0));
    CHECK(approx(x1[2], 1.0));

    // Centroid ξ=(1/4,1/4,1/4) → (1.25, 1.25, 1.25)
    auto xc = elem.position({0.25, 0.25, 0.25});
    CHECK(approx(xc[0], 1.25));
    CHECK(approx(xc[1], 1.25));
    CHECK(approx(xc[2], 1.25));
}

// =========================================================================
//  5. mesh::Cell with mesh::Simplex — type erasure & integration
// =========================================================================

TEST_CASE("tet4 geometry volume")
{
    // Reference tet has volume 1/6
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n2{2, 0.0, 1.0, 0.0};
    fall_n::geom::Vertex<3> n3{3, 0.0, 0.0, 1.0};

    std::array<const fall_n::geom::Vertex<3>*, 4> nodes{&n0, &n1, &n2, &n3};

    fall_n::mesh::Simplex<3, 3, 1> elem(nodes);
    fall_n::gauss::SimplexRule<3, 1> integrator;

    fall_n::mesh::Cell<3> geom(elem, integrator);

    CHECK(geom.tdim() == 3);
    CHECK(geom.num_nodes() == 4);
    CHECK(geom.num_points() == 4); // 4-point rule

    // Integrate constant 1 → volume = 1/6
    double vol = geom.integrate([](std::span<const double>) { return 1.0; });
    CHECK(approx(vol, 1.0 / 6.0, 1e-12));
}

TEST_CASE("scaled tet4 geometry volume")
{
    // Tet with edge length 2, vol = 8/6 = 4/3
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 2.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n2{2, 0.0, 2.0, 0.0};
    fall_n::geom::Vertex<3> n3{3, 0.0, 0.0, 2.0};

    std::array<const fall_n::geom::Vertex<3>*, 4> nodes{&n0, &n1, &n2, &n3};

    fall_n::mesh::Simplex<3, 3, 1> elem(nodes);
    fall_n::gauss::SimplexRule<3, 1> integrator;

    fall_n::mesh::Cell<3> geom(elem, integrator);

    double vol = geom.integrate([](std::span<const double>) { return 1.0; });
    CHECK(approx(vol, 4.0 / 3.0, 1e-12));
}

TEST_CASE("tri3 geometry area")
{
    // Triangle in 2D: (0,0), (1,0), (0,1) → area = 0.5
    fall_n::geom::Vertex<2> n0{0, 0.0, 0.0};
    fall_n::geom::Vertex<2> n1{1, 1.0, 0.0};
    fall_n::geom::Vertex<2> n2{2, 0.0, 1.0};

    std::array<const fall_n::geom::Vertex<2>*, 3> nodes{&n0, &n1, &n2};

    fall_n::mesh::Simplex<2, 2, 1> elem(nodes);
    fall_n::gauss::SimplexRule<2, 1> integrator;

    fall_n::mesh::Cell<2> geom(elem, integrator);

    CHECK(geom.tdim() == 2);
    CHECK(geom.num_nodes() == 3);

    double area = geom.integrate([](std::span<const double>) { return 1.0; });
    CHECK(approx(area, 0.5, 1e-12));
}

TEST_CASE("tri3 embedded in 3D area")
{
    // Triangle embedded in 3D: (0,0,0), (1,0,0), (0,1,0) → area = 0.5
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n2{2, 0.0, 1.0, 0.0};

    std::array<const fall_n::geom::Vertex<3>*, 3> nodes{&n0, &n1, &n2};

    fall_n::mesh::Simplex<3, 2, 1> elem(nodes);
    fall_n::gauss::SimplexRule<2, 1> integrator;

    fall_n::mesh::Cell<3> geom(elem, integrator);

    CHECK(geom.tdim() == 2);

    double area = geom.integrate([](std::span<const double>) { return 1.0; });
    CHECK(approx(area, 0.5, 1e-12));
}

TEST_CASE("inclined triangle area")
{
    // Equilateral-ish triangle in 3D: area = ‖(v₁ − v₀) × (v₂ − v₀)‖/2
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n2{2, 0.0, 1.0, 1.0};

    std::array<const fall_n::geom::Vertex<3>*, 3> nodes{&n0, &n1, &n2};

    fall_n::mesh::Simplex<3, 2, 1> elem(nodes);
    fall_n::gauss::SimplexRule<2, 1> integrator;

    fall_n::mesh::Cell<3> geom(elem, integrator);

    // (1,0,0)×(0,1,1) = (-0, -1, 1)  → ‖…‖ = √2  → area = √2/2
    double expected = std::sqrt(2.0) / 2.0;
    double area = geom.integrate([](std::span<const double>) { return 1.0; });
    CHECK(approx(area, expected, 1e-12));
}

TEST_CASE("straight-edged tet10 volume")
{
    // Quadratic tet with straight edges = same as linear tet
    // Volume of reference tet = 1/6
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n2{2, 0.0, 1.0, 0.0};
    fall_n::geom::Vertex<3> n3{3, 0.0, 0.0, 1.0};
    // Edge midpoints
    fall_n::geom::Vertex<3> n4{4, 0.5, 0.0, 0.0}; // (0,1)
    fall_n::geom::Vertex<3> n5{5, 0.0, 0.5, 0.0}; // (0,2)
    fall_n::geom::Vertex<3> n6{6, 0.0, 0.0, 0.5}; // (0,3)
    fall_n::geom::Vertex<3> n7{7, 0.5, 0.5, 0.0}; // (1,2)
    fall_n::geom::Vertex<3> n8{8, 0.5, 0.0, 0.5}; // (1,3)
    fall_n::geom::Vertex<3> n9{9, 0.0, 0.5, 0.5}; // (2,3)

    std::array<const fall_n::geom::Vertex<3>*, 10> nodes{&n0, &n1, &n2, &n3, &n4,
                                                         &n5, &n6, &n7, &n8, &n9};

    fall_n::mesh::Simplex<3, 3, 2> elem(nodes);
    fall_n::gauss::SimplexRule<3, 2> integrator;

    fall_n::mesh::Cell<3> geom(elem, integrator);

    CHECK(geom.tdim() == 3);
    CHECK(geom.num_nodes() == 10);

    double vol = geom.integrate([](std::span<const double>) { return 1.0; });
    CHECK(approx(vol, 1.0 / 6.0, 1e-10));
}

TEST_CASE("tet4 integrates a linear field")
{
    // ∫ (x + y + z) dV over reference tet = 1/8
    // (since the tet is identity-mapped, x = ξ₁, y = ξ₂, z = ξ₃)
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n2{2, 0.0, 1.0, 0.0};
    fall_n::geom::Vertex<3> n3{3, 0.0, 0.0, 1.0};

    std::array<const fall_n::geom::Vertex<3>*, 4> nodes{&n0, &n1, &n2, &n3};

    fall_n::mesh::Simplex<3, 3, 1> elem(nodes);
    fall_n::gauss::SimplexRule<3, 1> integrator;

    auto geom_ptr = std::make_unique<fall_n::mesh::Cell<3>>(elem, integrator);
    auto& geom = *geom_ptr;

    double integral = geom.integrate([&geom](std::span<const double> xi) {
        auto X = geom.position(xi);
        return X[0] + X[1] + X[2];
    });

    CHECK(approx(integral, 1.0 / 8.0, 1e-12));
}

TEST_CASE("tet4 integrates a matrix-valued function")
{
    // Integrate identity matrix over the reference tet → I · (vol = 1/6)
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n2{2, 0.0, 1.0, 0.0};
    fall_n::geom::Vertex<3> n3{3, 0.0, 0.0, 1.0};

    std::array<const fall_n::geom::Vertex<3>*, 4> nodes{&n0, &n1, &n2, &n3};

    fall_n::mesh::Simplex<3, 3, 1> elem(nodes);
    fall_n::gauss::SimplexRule<3, 1> integrator;

    fall_n::mesh::Cell<3> geom(elem, integrator);

    const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d M =
        geom.integrate([&](std::span<const double>) -> Eigen::Matrix3d { return I; });

    CHECK(approx(M(0, 0), 1.0 / 6.0, 1e-12));
    CHECK(approx(M(1, 1), 1.0 / 6.0, 1e-12));
    CHECK(approx(M(2, 2), 1.0 / 6.0, 1e-12));
    CHECK(approx(M(0, 1), 0.0, 1e-12));
}

// =========================================================================
//  6. VTK cell type dispatch
// =========================================================================

TEST_CASE("VTK cell type dispatch")
{
    using namespace fall_n::io::vtk;
    using namespace fall_n::io::vtk::detail;

    CHECK(cell_type(2, 3) == VTK_TRIANGLE);
    CHECK(cell_type(2, 6) == VTK_QUADRATIC_TRIANGLE);
    CHECK(cell_type(3, 4) == VTK_TETRA);
    CHECK(cell_type(3, 10) == VTK_QUADRATIC_TETRA);

    // Hexahedral types
    CHECK(cell_type(3, 8) == VTK_HEXAHEDRON);
    CHECK(cell_type(3, 27) == VTK_TRIQUADRATIC_HEXAHEDRON);
}

TEST_CASE("hex27 node ordering matches the VTK triquadratic hexahedron")
{
    using namespace fall_n::io::vtk;
    using namespace fall_n::io::vtk::detail;

    vtkIdType perm[27];
    node_ordering_into(3, 27, perm);

    vtkNew<vtkTriQuadraticHexahedron> vtk_hex27;
    const double* vtk_coords = vtk_hex27->GetParametricCoords();

    constexpr auto ref_nodes = fall_n::geom::LagrangeCell<3, 3, 3>::reference_nodes;

    for (std::size_t vtk_id = 0; vtk_id < 27; ++vtk_id) {
        const auto& local = ref_nodes[perm[vtk_id]];
        const double x = 0.5 * (local.coord(0) + 1.0);
        const double y = 0.5 * (local.coord(1) + 1.0);
        const double z = 0.5 * (local.coord(2) + 1.0);

        CHECK(approx(x, vtk_coords[3 * vtk_id + 0], 1e-12));
        CHECK(approx(y, vtk_coords[3 * vtk_id + 1], 1e-12));
        CHECK(approx(z, vtk_coords[3 * vtk_id + 2], 1e-12));
    }
}

TEST_CASE("tet10 lumped weights are signed even with positive quadrature weights")
{
    using Tet10 = fall_n::mesh::Simplex<3, 3, 2>;
    using HMS4 = fall_n::gauss::SimplexRule<3, 2>;
    using Stroud27 = fall_n::gauss::ConicalProduct<3, 3>;
    using namespace fall_n::io::vtk;
    using namespace fall_n::io::vtk::detail;

    constexpr auto ref_nodes = fall_n::geom::SimplexCell<3, 2>::reference_nodes;

    std::vector<fall_n::geom::Vertex<3>> nodes;
    nodes.reserve(10);
    std::array<const fall_n::geom::Vertex<3>*, 10> node_ptrs{};
    for (std::size_t i = 0; i < node_ptrs.size(); ++i) {
        nodes.emplace_back(static_cast<PetscInt>(i), ref_nodes[i].coord(0), ref_nodes[i].coord(1),
                           ref_nodes[i].coord(2));
        node_ptrs[i] = &nodes.back();
    }

    Tet10 elem(node_ptrs);

    {
        HMS4 integrator;
        fall_n::mesh::Cell<3> geom(elem, integrator);

        for (std::size_t g = 0; g < geom.num_points(); ++g) {
            CHECK(geom.weight(g) > 0.0);
        }

        std::array<double, 64> lump{};
        lumped_weights(geom, lump.data());

        for (std::size_t i = 0; i < 4; ++i) {
            CHECK(approx(lump[i], -1.0 / 120.0, 1e-12));
        }
        for (std::size_t i = 4; i < 10; ++i) {
            CHECK(approx(lump[i], 1.0 / 30.0, 1e-12));
        }
        CHECK(!has_positive_lumping(geom));
    }

    {
        Stroud27 integrator;
        fall_n::mesh::Cell<3> geom(elem, integrator);

        for (std::size_t g = 0; g < geom.num_points(); ++g) {
            CHECK(geom.weight(g) > 0.0);
        }

        std::array<double, 64> lump{};
        lumped_weights(geom, lump.data());

        for (std::size_t i = 0; i < 4; ++i) {
            CHECK(lump[i] < 0.0);
        }
        for (std::size_t i = 4; i < 10; ++i) {
            CHECK(lump[i] > 0.0);
        }
        CHECK(!has_positive_lumping(geom));
    }
}

TEST_CASE("hex27 lumped projection weights are positive")
{
    using Hex27 = fall_n::mesh::Lagrange<3, 3, 3, 3>;
    using Integrator = fall_n::gauss::Legendre<3, 3, 3>;
    using namespace fall_n::io::vtk;
    using namespace fall_n::io::vtk::detail;

    constexpr auto ref_nodes = fall_n::geom::LagrangeCell<3, 3, 3>::reference_nodes;

    std::vector<fall_n::geom::Vertex<3>> nodes;
    nodes.reserve(27);
    std::array<const fall_n::geom::Vertex<3>*, 27> node_ptrs{};
    for (std::size_t i = 0; i < node_ptrs.size(); ++i) {
        nodes.emplace_back(static_cast<PetscInt>(i), ref_nodes[i].coord(0), ref_nodes[i].coord(1),
                           ref_nodes[i].coord(2));
        node_ptrs[i] = &nodes.back();
    }

    Hex27 elem(node_ptrs);
    Integrator integrator;
    fall_n::mesh::Cell<3> geom(elem, integrator);

    std::array<double, 64> lump{};
    lumped_weights(geom, lump.data());

    CHECK(has_positive_lumping(geom));
    for (std::size_t i = 0; i < geom.num_nodes(); ++i) {
        CHECK(lump[i] > 0.0);
    }
}

TEST_CASE("tet10 patch recovery reproduces a linear field on one element")
{
    using Tet10 = fall_n::mesh::Simplex<3, 3, 2>;
    using Integrator = fall_n::gauss::SimplexRule<3, 2>;
    using Observation = fall_n::io::vtk::detail::PatchSample<3>;
    using namespace fall_n::io::vtk;
    using namespace fall_n::io::vtk::detail;

    constexpr auto ref_nodes = fall_n::geom::SimplexCell<3, 2>::reference_nodes;

    const std::array<std::array<double, 3>, 4> vertices{{
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    }};

    std::vector<fall_n::geom::Vertex<3>> nodes;
    nodes.reserve(10);
    std::array<const fall_n::geom::Vertex<3>*, 10> node_ptrs{};
    for (std::size_t i = 0; i < ref_nodes.size(); ++i) {
        const auto& xi = ref_nodes[i].coord();
        const double l0 = 1.0 - xi[0] - xi[1] - xi[2];
        const double l1 = xi[0];
        const double l2 = xi[1];
        const double l3 = xi[2];

        std::array<double, 3> x{};
        for (std::size_t d = 0; d < 3; ++d) {
            x[d] = l0 * vertices[0][d] + l1 * vertices[1][d] + l2 * vertices[2][d] +
                   l3 * vertices[3][d];
        }

        nodes.emplace_back(static_cast<PetscInt>(i), x[0], x[1], x[2]);
        node_ptrs[i] = &nodes.back();
    }

    fall_n::mesh::Cell<3> geom(Tet10(node_ptrs), Integrator{});

    std::vector<Observation> observations;
    std::vector<double> values;
    observations.reserve(geom.num_points());
    values.reserve(geom.num_points());

    auto linear_field = [](const std::array<double, 3>& x) {
        return 1.25 + 2.0 * x[0] - 3.0 * x[1] + 4.0 * x[2];
    };

    for (std::size_t g = 0; g < geom.num_points(); ++g) {
        const auto xi = geom.xi(g);
        const auto x = geom.position(xi);
        observations.push_back(Observation{
            .coord = x,
            .weight = std::abs(geom.weight(g) * geom.measure_density(xi)),
            .index = values.size(),
        });
        values.push_back(linear_field(x));
    }

    std::array<double, 1> recovered{};
    const std::array<double, 3> eval_coord{0.0, 0.0, 0.0};
    const bool ok = patch_recover<3>(
        std::span<const Observation>(observations.data(), observations.size()),
        std::span<const double>(values.data(), values.size()), 1, eval_coord, recovered.data());

    REQUIRE(ok);
    CHECK(approx(recovered[0], linear_field(eval_coord), 1e-12));
}

TEST_CASE("tet10 patch recovery reproduces a quadratic field on a patch")
{
    using Tet10 = fall_n::mesh::Simplex<3, 3, 2>;
    using Integrator = fall_n::gauss::SimplexRule<3, 2>;
    using Observation = fall_n::io::vtk::detail::PatchSample<3>;
    using namespace fall_n::io::vtk;
    using namespace fall_n::io::vtk::detail;

    constexpr auto ref_nodes = fall_n::geom::SimplexCell<3, 2>::reference_nodes;

    const std::array<std::array<std::array<double, 3>, 4>, 4> patch_tets{{
        {{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}},
        {{{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}}},
        {{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, -1.0, 0.0}}},
        {{{0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, -1.0}}},
    }};

    std::vector<std::vector<fall_n::geom::Vertex<3>>> storage;
    storage.reserve(patch_tets.size());
    std::vector<fall_n::mesh::Cell<3>> geometries;
    geometries.reserve(patch_tets.size());

    std::vector<Observation> observations;
    std::vector<double> values;
    observations.reserve(patch_tets.size() * 4);
    values.reserve(patch_tets.size() * 4);

    auto quadratic_field = [](const std::array<double, 3>& x) {
        return 1.25 + 0.75 * x[0] - 0.50 * x[1] + 0.25 * x[2] + 0.40 * x[0] * x[1] -
               0.60 * x[0] * x[2] + 0.30 * x[1] * x[2] + 0.20 * x[0] * x[0] - 0.10 * x[1] * x[1] +
               0.35 * x[2] * x[2];
    };

    std::size_t next_node_id = 0;
    for (const auto& tet_vertices : patch_tets) {
        storage.emplace_back();
        auto& nodes = storage.back();
        nodes.reserve(10);

        for (const auto& ref_node : ref_nodes) {
            const auto& xi = ref_node.coord();
            const double l0 = 1.0 - xi[0] - xi[1] - xi[2];
            const double l1 = xi[0];
            const double l2 = xi[1];
            const double l3 = xi[2];

            std::array<double, 3> x{};
            for (std::size_t d = 0; d < 3; ++d) {
                x[d] = l0 * tet_vertices[0][d] + l1 * tet_vertices[1][d] + l2 * tet_vertices[2][d] +
                       l3 * tet_vertices[3][d];
            }

            nodes.emplace_back(static_cast<PetscInt>(next_node_id++), x[0], x[1], x[2]);
        }

        std::array<const fall_n::geom::Vertex<3>*, 10> node_ptrs{};
        for (std::size_t i = 0; i < node_ptrs.size(); ++i) {
            node_ptrs[i] = &nodes[i];
        }

        geometries.emplace_back(Tet10(node_ptrs), Integrator{});
        auto& geom = geometries.back();

        for (std::size_t g = 0; g < geom.num_points(); ++g) {
            const auto xi = geom.xi(g);
            const auto x = geom.position(xi);
            observations.push_back(Observation{
                .coord = x,
                .weight = std::abs(geom.weight(g) * geom.measure_density(xi)),
                .index = values.size(),
            });
            values.push_back(quadratic_field(x));
        }
    }

    std::array<double, 1> recovered{};
    const std::array<double, 3> eval_coord{0.0, 0.0, 0.0};
    const bool ok = patch_recover<3>(
        std::span<const Observation>(observations.data(), observations.size()),
        std::span<const double>(values.data(), values.size()), 1, eval_coord, recovered.data());

    REQUIRE(ok);
    CHECK(approx(recovered[0], quadratic_field(eval_coord), 1e-11));
}

// =========================================================================
//  7. Face geometry creation (sub-entity topology)
// =========================================================================

TEST_CASE("tet4 face topology through the geometry")
{
    // Create a tet4 element and verify that faces are created correctly
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n2{2, 0.0, 1.0, 0.0};
    fall_n::geom::Vertex<3> n3{3, 0.0, 0.0, 1.0};

    std::array<const fall_n::geom::Vertex<3>*, 4> nodes{&n0, &n1, &n2, &n3};

    fall_n::mesh::Simplex<3, 3, 1> elem(nodes);
    fall_n::gauss::SimplexRule<3, 1> integrator;

    fall_n::mesh::Cell<3> geom(elem, integrator);

    // A tet has 4 faces
    CHECK(geom.num_faces() == 4);

    // Each face has 3 nodes
    for (std::size_t f = 0; f < 4; ++f) {
        CHECK(geom.num_face_nodes(f) == 3);
    }

    // Face 0 (opposite vertex 0) should contain nodes 1, 2, 3
    auto face0_nodes = geom.face_nodes(0);
    CHECK(face0_nodes.size() == 3);
    CHECK(std::find(face0_nodes.begin(), face0_nodes.end(), 1) != face0_nodes.end());
    CHECK(std::find(face0_nodes.begin(), face0_nodes.end(), 2) != face0_nodes.end());
    CHECK(std::find(face0_nodes.begin(), face0_nodes.end(), 3) != face0_nodes.end());
}

TEST_CASE("tet4 face geometry integrates the face area")
{
    // Actually create a face geometry and integrate over it
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n2{2, 0.0, 1.0, 0.0};
    fall_n::geom::Vertex<3> n3{3, 0.0, 0.0, 1.0};

    // Build global node ID array as PetscInt
    std::array<PetscInt, 4> plex_ids = {0, 1, 2, 3};

    fall_n::mesh::Simplex<3, 3, 1> elem(std::size_t(0), std::span<PetscInt>(plex_ids));
    fall_n::gauss::SimplexRule<3, 1> integrator;

    fall_n::mesh::Cell<3> geom(elem, integrator);

    // Get face 0 (opposite vertex 0): nodes 1, 2, 3
    auto face_indices = geom.face_nodes(0);
    std::vector<PetscInt> face_ids;
    for (auto idx : face_indices) {
        face_ids.push_back(static_cast<PetscInt>(idx));
    }

    // Create face geometry
    auto face_geom = geom.make_face(0, 100, std::span<PetscInt>(face_ids));

    CHECK(face_geom.tdim() == 2);
    CHECK(face_geom.num_nodes() == 3);

    // Bind physical nodes to the face
    face_geom.bind_point(0, &n1);
    face_geom.bind_point(1, &n2);
    face_geom.bind_point(2, &n3);

    // Face (1,0,0)-(0,1,0)-(0,0,1) has area = √3/2
    double expected_area = std::sqrt(3.0) / 2.0;
    double area = face_geom.integrate([](std::span<const double>) { return 1.0; });
    CHECK(approx(area, expected_area, 1e-10));
}

// =========================================================================
//  8. General tet volume for arbitrary tetrahedra
// =========================================================================

TEST_CASE("general tetrahedron volume")
{
    // Arbitrary tetrahedron: v₀ = (1,0,0), v₁ = (0,2,0), v₂ = (0,0,3), v₃ = (0,0,0)
    // Volume = |det([v₁ − v₀, v₂ − v₀, v₃ − v₀])| / 6
    //        = |det([-1,2,0], [-1,0,3], [-1,0,0])| / 6
    //        = |(-1)(0·0 - 3·0) - 2((-1)·0 - 3·(-1)) + 0| / 6
    //        = |0 - 2(3) + 0| / 6 = 6/6 = 1
    fall_n::geom::Vertex<3> n0{0, 1.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 0.0, 2.0, 0.0};
    fall_n::geom::Vertex<3> n2{2, 0.0, 0.0, 3.0};
    fall_n::geom::Vertex<3> n3{3, 0.0, 0.0, 0.0};

    std::array<const fall_n::geom::Vertex<3>*, 4> nodes{&n0, &n1, &n2, &n3};

    fall_n::mesh::Simplex<3, 3, 1> elem(nodes);
    fall_n::gauss::SimplexRule<3, 1> integrator;

    fall_n::mesh::Cell<3> geom(elem, integrator);

    double vol = geom.integrate([](std::span<const double>) { return 1.0; });
    CHECK(approx(vol, 1.0, 1e-12));
}

// =========================================================================
//  9. gauss::SimplexRule operator() (raw quadrature, no |J|)
// =========================================================================

TEST_CASE("tetrahedron integrator sums raw weights")
{
    // ∑ w_i · f(ξ_i) for f = constant 1 should give vol(ref tet) = 1/6
    fall_n::gauss::SimplexRule<3, 1> integ;

    double result = integ([](std::span<const double>) { return 1.0; });
    CHECK(approx(result, 1.0 / 6.0, 1e-12));
}

TEST_CASE("triangle integrator sums raw weights")
{
    // ∑ w_i · f(ξ_i) for f = 1 should give area(ref tri) = 1/2
    fall_n::gauss::SimplexRule<2, 1> integ;
    double result = integ([](std::span<const double>) { return 1.0; });
    CHECK(approx(result, 0.5, 1e-12));
}

// =========================================================================
//  10. Concept tests
// =========================================================================

TEST_CASE("simplex element concept detection")
{

    CHECK(fall_n::mesh::detail::SimplexFamily<fall_n::mesh::Simplex<3, 3, 1>>);
    CHECK(fall_n::mesh::detail::SimplexFamily<fall_n::mesh::Simplex<3, 3, 2>>);
    CHECK(fall_n::mesh::detail::SimplexFamily<fall_n::mesh::Simplex<3, 2, 1>>);
    CHECK(fall_n::mesh::detail::SimplexFamily<fall_n::mesh::Simplex<2, 2, 1>>);

    // mesh::Lagrange should NOT satisfy mesh::detail::SimplexFamily
    CHECK(!fall_n::mesh::detail::SimplexFamily<fall_n::mesh::Lagrange<3, 2, 2, 2>>);

    // mesh::Simplex should NOT satisfy mesh::detail::LagrangeFamily
    CHECK(!fall_n::mesh::detail::LagrangeFamily<fall_n::mesh::Simplex<3, 3, 1>>);
}
