// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Unit tests for the N-node Timoshenko beam element elem::TimoshenkoBeam.

#include <cmath>
#include <numbers>

#include <Eigen/Dense>

#include "check.hh"
#include "doctest.h"

// Headers of the beam elements, their cells, sections and quadrature rules.
#include <fall_n/elem/Beam.hh>
#include <fall_n/Node.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/gauss/Family.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/Lobatto.hh>
#include <fall_n/gauss/Radau.hh>

// Passes when |a - b| <= tol.
#define CHECK_WITHIN(a, b, tol)                                                                    \
    do {                                                                                           \
        const double within_a_ = (a);                                                              \
        const double within_b_ = (b);                                                              \
        INFO(#a " = " << within_a_ << ", " #b " = " << within_b_ << ", tol = " << (tol));          \
        CHECK(std::abs(within_a_ - within_b_) <= (tol));                                           \
    } while (false)

// ──────────────────────────────────────────────────────────────────────────────
//  Fixtures
// ──────────────────────────────────────────────────────────────────────────────

// Section properties:
//   E=200, G=80, A=0.01, Iy=8.33e-6, Iz=8.33e-6, J=1.41e-5, ky=5/6, kz=5/6
//   → EA=2, EIy=EIz≈1.666e-3, kyGA=80·0.01·5/6≈0.6667, GJ≈1.128e-3

namespace {

// 2-node fixture
struct BeamN2Fixture {
    fall_n::Node<3> n0, n1;
    fall_n::mesh::Lagrange<3, 2> element;
    fall_n::gauss::Legendre<1> integrator; // N-1 = 1 GP
    fall_n::mesh::Cell<3> geom;

    fall_n::mat::TimoshenkoMaterial3D mat_instance{{.E = 200.0,
                                                    .G = 80.0,
                                                    .A = 0.01,
                                                    .Iy = 8.33e-6,
                                                    .Iz = 8.33e-6,
                                                    .J = 1.41e-5,
                                                    .ky = 5.0 / 6.0,
                                                    .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    BeamN2Fixture(double x0, double y0, double z0, double x1, double y1, double z1)
        : n0{0, x0, y0, z0},
          n1{1, x1, y1, z1},
          element{std::array<fall_n::Node<3>*, 2>{&n0, &n1}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_beam() { return fall_n::elem::TimoshenkoBeam<2>{&geom, mat}; }
};

// Reference 2-node elem::Beam with 1 GP, matching TimoshenkoBeam<2>.
struct RefBeamFixture {
    fall_n::Node<3> n0, n1;
    fall_n::mesh::Lagrange<3, 2> element;
    fall_n::gauss::Legendre<1> integrator; // 1 GP (same as TimoshenkoBeam<2>)
    fall_n::mesh::Cell<3> geom;

    fall_n::mat::TimoshenkoMaterial3D mat_instance{{.E = 200.0,
                                                    .G = 80.0,
                                                    .A = 0.01,
                                                    .Iy = 8.33e-6,
                                                    .Iz = 8.33e-6,
                                                    .J = 1.41e-5,
                                                    .ky = 5.0 / 6.0,
                                                    .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    RefBeamFixture(double x0, double y0, double z0, double x1, double y1, double z1)
        : n0{0, x0, y0, z0},
          n1{1, x1, y1, z1},
          element{std::array<fall_n::Node<3>*, 2>{&n0, &n1}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_beam() { return fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>{&geom, mat}; }
};

// 3-node fixture (quadratic beam)
struct BeamN3Fixture {
    fall_n::Node<3> n0, n1, n2;
    fall_n::mesh::Lagrange<3, 3> element;
    fall_n::gauss::Legendre<2> integrator; // N-1 = 2 GPs
    fall_n::mesh::Cell<3> geom;

    fall_n::mat::TimoshenkoMaterial3D mat_instance{{.E = 200.0,
                                                    .G = 80.0,
                                                    .A = 0.01,
                                                    .Iy = 8.33e-6,
                                                    .Iz = 8.33e-6,
                                                    .J = 1.41e-5,
                                                    .ky = 5.0 / 6.0,
                                                    .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    // Straight 3-node beam along x: nodes at 0, L/2, L
    BeamN3Fixture(double L)
        : n0{0, 0.0, 0.0, 0.0},
          n1{1, L / 2.0, 0.0, 0.0},
          n2{2, L, 0.0, 0.0},
          element{std::array<fall_n::Node<3>*, 3>{&n0, &n1, &n2}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    // Arbitrary 3-node beam
    BeamN3Fixture(double x0,
                  double y0,
                  double z0,
                  double x1,
                  double y1,
                  double z1,
                  double x2,
                  double y2,
                  double z2)
        : n0{0, x0, y0, z0},
          n1{1, x1, y1, z1},
          n2{2, x2, y2, z2},
          element{std::array<fall_n::Node<3>*, 3>{&n0, &n1, &n2}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_beam() { return fall_n::elem::TimoshenkoBeam<3>{&geom, mat}; }
};

// 4-node fixture (cubic beam)
struct BeamN4Fixture {
    fall_n::Node<3> n0, n1, n2, n3;
    fall_n::mesh::Lagrange<3, 4> element;
    fall_n::gauss::Legendre<3> integrator; // N-1 = 3 GPs
    fall_n::mesh::Cell<3> geom;

    fall_n::mat::TimoshenkoMaterial3D mat_instance{{.E = 200.0,
                                                    .G = 80.0,
                                                    .A = 0.01,
                                                    .Iy = 8.33e-6,
                                                    .Iz = 8.33e-6,
                                                    .J = 1.41e-5,
                                                    .ky = 5.0 / 6.0,
                                                    .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    // Straight 4-node beam along x: nodes at 0, L/3, 2L/3, L
    BeamN4Fixture(double L)
        : n0{0, 0.0, 0.0, 0.0},
          n1{1, L / 3.0, 0.0, 0.0},
          n2{2, 2.0 * L / 3.0, 0.0, 0.0},
          n3{3, L, 0.0, 0.0},
          element{std::array<fall_n::Node<3>*, 4>{&n0, &n1, &n2, &n3}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_beam() { return fall_n::elem::TimoshenkoBeam<4>{&geom, mat}; }
};

// Number of eigenvalues with |λ| < 1e-8.
int count_zero_eigenvalues(const Eigen::VectorXd& evals)
{
    int n_zero = 0;
    for (int i = 0; i < evals.size(); ++i)
        if (std::abs(evals[i]) < 1e-8)
            ++n_zero;
    return n_zero;
}

// Number of eigenvalues with |λ| > 1e-8.
int count_nonzero(const Eigen::VectorXd& evals)
{
    int n_nonzero = 0;
    for (int i = 0; i < evals.size(); ++i)
        if (std::abs(evals[i]) > 1e-8)
            ++n_nonzero;
    return n_nonzero;
}

} // namespace

// ============================================================================
//  N=2 stiffness equivalence with elem::Beam
// ============================================================================

// For a straight 2-node beam along x (L = 5) with a uniform section, both
// elements give the same 12×12 stiffness: TimoshenkoBeam<2> integrates with
// N-1 = 1 GP and the reference elem::Beam is built with 1 GP too.
//   - Axial, bending and torsion: linear shape functions give constant
//     integrands, so 1 GP is exact. With ξ=0, w=2, dm=L/2:
//       ∫ (dN/ds)^T EA (dN/ds) ds = 2 · (L/2) · EA · (-1/L)^2 = EA/L
//   - Shear: the reduced basis of order 0 (constant) on 1 GP is 1-point integration.
TEST_CASE("N=2 stiffness matches elem::Beam")
{
    BeamN2Fixture fn(0.0, 0.0, 0.0, 5.0, 0.0, 0.0);
    auto beam_n = fn.make_beam();
    auto K_N = beam_n.K();

    RefBeamFixture fr(0.0, 0.0, 0.0, 5.0, 0.0, 0.0);
    auto beam_ref = fr.make_beam();
    auto K_ref = beam_ref.K();

    REQUIRE((K_N.rows() == 12 && K_N.cols() == 12));
    REQUIRE((K_ref.rows() == 12 && K_ref.cols() == 12));

    for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 12; ++j)
            CHECK_WITHIN(K_N(i, j), K_ref(i, j), 1e-8);
}

// ============================================================================
//  K symmetry (N=2, 3, 4)
// ============================================================================

TEST_CASE("N=2 stiffness is symmetric")
{
    BeamN2Fixture f(0.0, 0.0, 0.0, 5.0, 0.0, 0.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    REQUIRE((K.rows() == 12 && K.cols() == 12));
    for (int i = 0; i < 12; ++i)
        for (int j = i + 1; j < 12; ++j)
            CHECK_WITHIN(K(i, j), K(j, i), 1e-8);
}

TEST_CASE("N=3 stiffness is symmetric")
{
    BeamN3Fixture f(5.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    REQUIRE((K.rows() == 18 && K.cols() == 18));
    for (int i = 0; i < 18; ++i)
        for (int j = i + 1; j < 18; ++j)
            CHECK_WITHIN(K(i, j), K(j, i), 1e-8);
}

TEST_CASE("N=4 stiffness is symmetric")
{
    BeamN4Fixture f(5.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    REQUIRE((K.rows() == 24 && K.cols() == 24));
    for (int i = 0; i < 24; ++i)
        for (int j = i + 1; j < 24; ++j)
            CHECK_WITHIN(K(i, j), K(j, i), 1e-8);
}

// ============================================================================
//  Rigid body modes: 6 zero eigenvalues for a free 3D beam
// ============================================================================

TEST_CASE("N=2 stiffness has six rigid body modes")
{
    BeamN2Fixture f(0.0, 0.0, 0.0, 5.0, 0.0, 0.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(K);
    auto evals = solver.eigenvalues();

    CHECK(count_zero_eigenvalues(evals) == 6);

    for (int i = 0; i < evals.size(); ++i)
        CHECK(evals[i] >= -1e-10);
}

TEST_CASE("N=3 stiffness has six rigid body modes")
{
    BeamN3Fixture f(5.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(K);
    auto evals = solver.eigenvalues();

    // 18 DOFs, 6 rigid body modes
    CHECK(count_zero_eigenvalues(evals) == 6);

    // All eigenvalues >= 0
    for (int i = 0; i < evals.size(); ++i)
        CHECK(evals[i] >= -1e-10);
}

TEST_CASE("N=4 stiffness has six rigid body modes")
{
    BeamN4Fixture f(5.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(K);
    auto evals = solver.eigenvalues();

    // 24 DOFs, 6 rigid body modes
    CHECK(count_zero_eigenvalues(evals) == 6);

    for (int i = 0; i < evals.size(); ++i)
        CHECK(evals[i] >= -1e-10);
}

// ============================================================================
//  Axial stiffness: constant strain patch test
// ============================================================================

TEST_CASE("N=2 axial stiffness")
{
    // Along x, L=5, EA=200·0.01=2:
    // K(0,0) = K(6,6) = EA/L = 0.4, K(0,6) = -EA/L
    BeamN2Fixture f(0.0, 0.0, 0.0, 5.0, 0.0, 0.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    const double EA = 200.0 * 0.01;
    const double L = 5.0;
    const double EAL = EA / L;

    CHECK_WITHIN(K(0, 0), EAL, 1e-10);
    CHECK_WITHIN(K(6, 6), EAL, 1e-10);
    CHECK_WITHIN(K(0, 6), -EAL, 1e-10);
}

TEST_CASE("N=3 axial stiffness")
{
    // Straight 3-node beam, L=6, EA=2, equally spaced nodes along x.
    // With 2 GP (exact for cubics) the axial block is
    //    k_axial = EA/L · [7/3  -8/3   1/3]
    //                     [-8/3  16/3 -8/3]
    //                     [1/3  -8/3   7/3]
    BeamN3Fixture f(6.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    const double EA = 200.0 * 0.01; // 2.0
    const double L = 6.0;
    const double EAL = EA / L;

    // Axial DOFs are at indices: node0→0, node1→6, node2→12
    CHECK_WITHIN(K(0, 0), EAL * 7.0 / 3.0, 1e-8);
    CHECK_WITHIN(K(0, 6), EAL * (-8.0 / 3.0), 1e-8);
    CHECK_WITHIN(K(0, 12), EAL * 1.0 / 3.0, 1e-8);
    CHECK_WITHIN(K(6, 6), EAL * 16.0 / 3.0, 1e-8);
    CHECK_WITHIN(K(12, 12), EAL * 7.0 / 3.0, 1e-8);
}

// ============================================================================
//  Rotation invariance of K (trace and Frobenius norm)
// ============================================================================

TEST_CASE("N=3 stiffness trace and norm are rotation invariant")
{
    // Same beam along x and along y
    BeamN3Fixture fx(0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 5.0, 0.0, 0.0);
    BeamN3Fixture fy(0.0, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 5.0, 0.0);

    auto beam_x = fx.make_beam();
    auto beam_y = fy.make_beam();

    auto K_x = beam_x.K();
    auto K_y = beam_y.K();

    CHECK_WITHIN(K_x.trace(), K_y.trace(), 1e-6);
    CHECK_WITHIN(K_x.norm(), K_y.norm(), 1e-6);
}

// ============================================================================
//  Section access
// ============================================================================

TEST_CASE("N=3 section access")
{
    BeamN3Fixture f(5.0);
    auto beam = f.make_beam();

    // N-1 = 2 Gauss points → 2 sections
    REQUIRE(beam.sections().size() == 2);

    // Each section provides a 6×6 constitutive matrix
    auto C = beam.sections()[0].tangent();
    REQUIRE(C.rows() == 6);
    REQUIRE(C.cols() == 6);

    // C = diag(EA, EIy, EIz, kyGA, kzGA, GJ)
    const double EA = 200.0 * 0.01;
    const double EIy = 200.0 * 8.33e-6;
    const double EIz = 200.0 * 8.33e-6;
    const double kyGA = (5.0 / 6.0) * 80.0 * 0.01;
    const double kzGA = (5.0 / 6.0) * 80.0 * 0.01;
    const double GJ = 80.0 * 1.41e-5;

    CHECK_WITHIN(C(0, 0), EA, 1e-10);
    CHECK_WITHIN(C(1, 1), EIy, 1e-10);
    CHECK_WITHIN(C(2, 2), EIz, 1e-10);
    CHECK_WITHIN(C(3, 3), kyGA, 1e-10);
    CHECK_WITHIN(C(4, 4), kzGA, 1e-10);
    CHECK_WITHIN(C(5, 5), GJ, 1e-10);

    // Off-diagonal term is zero.
    CHECK_WITHIN(C(0, 1), 0.0, 1e-10);
}

// ============================================================================
//  Shear basis construction
// ============================================================================

TEST_CASE("N=3 shear basis")
{
    BeamN3Fixture f(5.0);
    auto beam = f.make_beam();
    const auto& basis = beam.shear_basis();

    // N-1 = 2 Gauss points → 2-point (linear) shear basis
    REQUIRE(basis.num_nodes() == 2);

    // Gauss-Legendre 2-point nodes: ±1/√3
    const double gp = 1.0 / std::sqrt(3.0);
    CHECK_WITHIN(basis.node(0), -gp, 1e-14);
    CHECK_WITHIN(basis.node(1), gp, 1e-14);

    // Partition of unity: the basis functions sum to 1 at any point.
    for (double xi : {-1.0, -0.5, 0.0, 0.5, 1.0}) {
        double sum = 0.0;
        for (std::size_t i = 0; i < basis.num_nodes(); ++i)
            sum += basis[i](xi);
        CHECK_WITHIN(sum, 1.0, 1e-14);
    }
}

// ============================================================================
//  Element topology queries
// ============================================================================

TEST_CASE("N=3 topology queries")
{
    BeamN3Fixture f(5.0);
    auto beam = f.make_beam();

    CHECK(beam.num_nodes() == 3);
    CHECK(beam.num_points() == 2);
    CHECK(beam.plex_id() == 0);
}

TEST_CASE("N=4 topology queries")
{
    BeamN4Fixture f(5.0);
    auto beam = f.make_beam();

    CHECK(beam.num_nodes() == 4);
    CHECK(beam.num_points() == 3);
}

TEST_CASE("N=2 topology queries")
{
    BeamN2Fixture f(0.0, 0.0, 0.0, 5.0, 0.0, 0.0);
    auto beam = f.make_beam();

    CHECK(beam.num_nodes() == 2);
    CHECK(beam.num_points() == 1);
    CHECK(beam.plex_id() == 0);
}

TEST_CASE("N=2 element rejects a quadrature with the wrong point count")
{
    fall_n::Node<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::Node<3> n1{1, 5.0, 0.0, 0.0};
    fall_n::mesh::Lagrange<3, 2> element{std::array<fall_n::Node<3>*, 2>{&n0, &n1}};
    fall_n::gauss::Legendre<2> integrator;
    fall_n::mesh::Cell<3> geom{element, integrator};

    fall_n::mat::TimoshenkoMaterial3D mat_instance{{.E = 200.0,
                                                    .G = 80.0,
                                                    .A = 0.01,
                                                    .Iy = 8.33e-6,
                                                    .Iz = 8.33e-6,
                                                    .J = 1.41e-5,
                                                    .ky = 5.0 / 6.0,
                                                    .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    CHECK_THROWS_KIND(static_cast<void>(fall_n::elem::TimoshenkoBeam<2>{&geom, mat}),
                      fall_n::ErrorKind::usage);
}

// ============================================================================
//  Rank: K has rank 6N - 6
// ============================================================================

// The rules have the N − 1 points that the element asks for, so only the cell is wrong.
TEST_CASE("the element rejects a cell that is not a line with N nodes")
{
    BeamN2Fixture line{0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    fall_n::mesh::Cell<3> two_nodes{line.element, fall_n::gauss::Legendre<2>{}};
    CHECK_THROWS_KIND(static_cast<void>(fall_n::elem::TimoshenkoBeam<3>{&two_nodes, line.mat}),
                      fall_n::ErrorKind::usage);

    fall_n::Node<3> n2{2, 0.0, 1.0, 0.0};
    fall_n::Node<3> n3{3, 1.0, 1.0, 0.0};
    fall_n::mesh::Cell<3> surface{fall_n::mesh::Lagrange<3, 2, 2>{std::array<fall_n::Node<3>*, 4>{
                                      &line.n0, &line.n1, &n2, &n3}},
                                  fall_n::gauss::Legendre<3, 1>{}};
    CHECK_THROWS_KIND(static_cast<void>(fall_n::elem::TimoshenkoBeam<4>{&surface, line.mat}),
                      fall_n::ErrorKind::usage);
}

TEST_CASE("N=3 stiffness rank")
{
    BeamN3Fixture f(5.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(K);
    auto evals = solver.eigenvalues();

    // 18 DOFs - 6 rigid body modes = 12 non-zero eigenvalues
    CHECK(count_nonzero(evals) == 12);
}

TEST_CASE("N=4 stiffness rank")
{
    BeamN4Fixture f(5.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(K);
    auto evals = solver.eigenvalues();

    // 24 DOFs - 6 rigid body modes = 18 non-zero eigenvalues
    CHECK(count_nonzero(evals) == 18);
}

// ============================================================================
//  Curved beam: quarter-circle arc (N=3)
// ============================================================================

TEST_CASE("curved N=3 stiffness is symmetric")
{
    // Quarter-circle arc in the XY plane, radius R=10, nodes at 0°, 45°, 90°
    const double R = 10.0;
    const double pi_4 = std::numbers::pi / 4.0;

    BeamN3Fixture f(R, 0.0, 0.0,                                 // node 0: (R, 0, 0)
                    R * std::cos(pi_4), R * std::sin(pi_4), 0.0, // node 1: (R/√2, R/√2, 0)
                    0.0, R, 0.0                                  // node 2: (0, R, 0)
    );
    auto beam = f.make_beam();
    auto K = beam.K();

    REQUIRE((K.rows() == 18 && K.cols() == 18));

    for (int i = 0; i < 18; ++i)
        for (int j = i + 1; j < 18; ++j)
            CHECK_WITHIN(K(i, j), K(j, i), 1e-8);
}

TEST_CASE("curved N=3 stiffness has six rigid body modes")
{
    const double R = 10.0;
    const double pi_4 = std::numbers::pi / 4.0;

    BeamN3Fixture f(R, 0.0, 0.0, R * std::cos(pi_4), R * std::sin(pi_4), 0.0, 0.0, R, 0.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(K);
    auto evals = solver.eigenvalues();

    CHECK(count_zero_eigenvalues(evals) == 6);

    for (int i = 0; i < evals.size(); ++i)
        CHECK(evals[i] >= -1e-10);
}

TEST_CASE("half-circle N=3 stiffness is positive semidefinite")
{
    const double R = 5.0;

    BeamN3Fixture f(R, 0.0, 0.0, 0.0, R, 0.0, -R, 0.0, 0.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(K);
    auto evals = solver.eigenvalues();

    for (int i = 0; i < evals.size(); ++i)
        CHECK(evals[i] >= -1e-10);
}

// ============================================================================
//  Rotation matrix for a curved beam
// ============================================================================

TEST_CASE("curved N=3 rotation matrix is orthogonal")
{
    // Quarter-circle arc in the XY plane
    const double R = 10.0;
    const double pi_4 = std::numbers::pi / 4.0;

    BeamN3Fixture f(R, 0.0, 0.0, R * std::cos(pi_4), R * std::sin(pi_4), 0.0, 0.0, R, 0.0);
    auto beam = f.make_beam();
    auto R_mat = beam.rotation();

    Eigen::Matrix3d product = R_mat * R_mat.transpose();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            CHECK_WITHIN(product(i, j), (i == j) ? 1.0 : 0.0, 1e-12);
}

// ============================================================================
//  Homogenized section overrides
// ============================================================================

TEST_CASE("the section overrides reject a station outside the element")
{
    // The two-node Timoshenko beam has one station and the reference beam one integration
    // point, so index 1 is past the end of both. Every override member throws a usage error,
    // clear_overrides and has_override included, instead of std::out_of_range or terminate.
    BeamN2Fixture fn(0.0, 0.0, 0.0, 1.0, 0.0, 0.0);
    RefBeamFixture fr(0.0, 0.0, 0.0, 1.0, 0.0, 0.0);
    auto beam_n = fn.make_beam();
    auto beam_ref = fr.make_beam();
    const Eigen::Matrix<double, 6, 6> D = Eigen::Matrix<double, 6, 6>::Identity();
    const Eigen::Vector<double, 6> s = Eigen::Vector<double, 6>::Zero();

    CHECK_THROWS_KIND(beam_n.override_tangent(1, D), fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(beam_n.override_forces(1, s, s), fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(beam_n.clear_overrides(1), fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(beam_n.has_override(1), fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(beam_ref.override_tangent(1, D), fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(beam_ref.override_forces(1, s, s), fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(beam_ref.clear_overrides(1), fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(beam_ref.has_override(1), fall_n::ErrorKind::usage);

    beam_n.override_tangent(0, D);
    beam_ref.override_tangent(0, D);
    CHECK(beam_n.has_override(0));
    CHECK(beam_ref.has_override(0));
    beam_n.clear_overrides(0);
    beam_ref.clear_overrides(0);
    CHECK_FALSE(beam_n.has_override(0));
    CHECK_FALSE(beam_ref.has_override(0));
}
