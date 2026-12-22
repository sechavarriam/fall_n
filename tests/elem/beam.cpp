// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for elem::Beam<Space, Dim>: element length, rotation matrices,
// stiffness symmetry, analytical 2D Timoshenko entries, rotation invariance, rigid body
// modes, section access, the cells the element rejects and the density per physical group of a
// model, in 2D and 3D.

#include <array>
#include <cmath>
#include <map>
#include <numbers>
#include <string>

#include <Eigen/Dense>

#include "check.hh"
#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Model.hh>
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

// ── Helpers ─────────────────────────────────────────────────────────────────

// Build a 2-node line mesh::Cell<2> from two Node<2>* with given coords.
// Caller owns the returned mesh::Cell.
struct Beam2DFixture {
    fall_n::Node<2> n0, n1;
    fall_n::mesh::Lagrange<2, 2> element; // 2-node line in 2D
    fall_n::gauss::Legendre<2> integrator;
    fall_n::mesh::Cell<2> geom;

    // Section properties:  C = diag(EA, EI, kGA)
    //   E=10, G=5, A=10, I=1, k=1.0
    //   → EA=100, EI=10, kGA=50
    fall_n::mat::TimoshenkoMaterial2D mat_instance{
        {.E = 10.0, .G = 5.0, .A = 10.0, .I = 1.0, .k = 1.0}};
    fall_n::Material<fall_n::mat::Timoshenko2D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    Beam2DFixture(double x0, double y0, double x1, double y1)
        : n0{0, x0, y0},
          n1{1, x1, y1},
          element{std::array<fall_n::Node<2>*, 2>{&n0, &n1}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_beam() { return fall_n::elem::Beam<fall_n::mat::Timoshenko2D, 2>{&geom, mat}; }
};

// Build a 2-node line mesh::Cell<3> for 3D beams.
struct Beam3DFixture {
    fall_n::Node<3> n0, n1;
    fall_n::mesh::Lagrange<3, 2> element; // 2-node line in 3D
    fall_n::gauss::Legendre<2> integrator;
    fall_n::mesh::Cell<3> geom;

    // Section properties for 3D Timoshenko
    //   E=200, G=80, A=0.01, Iy=8.33e-6, Iz=8.33e-6, J=1.41e-5, ky=5/6, kz=5/6
    fall_n::mat::TimoshenkoMaterial3D mat_instance{{.E = 200.0,
                                                    .G = 80.0,
                                                    .A = 0.01,
                                                    .Iy = 8.33e-6,
                                                    .Iz = 8.33e-6,
                                                    .J = 1.41e-5,
                                                    .ky = 5.0 / 6.0,
                                                    .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    Beam3DFixture(double x0, double y0, double z0, double x1, double y1, double z1)
        : n0{0, x0, y0, z0},
          n1{1, x1, y1, z1},
          element{std::array<fall_n::Node<3>*, 2>{&n0, &n1}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_beam() { return fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>{&geom, mat}; }
};

// Build a 2-node line mesh::Cell<2> from geometric vertices only.
// This verifies that elem::Beam frame construction depends on geometry,
// not on analysis-node materialisation.
struct VertexFixture {
    fall_n::geom::Vertex<2> v0, v1;
    fall_n::mesh::Lagrange<2, 2> element;
    fall_n::gauss::Legendre<2> integrator;
    fall_n::mesh::Cell<2> geom;

    fall_n::mat::TimoshenkoMaterial2D mat_instance{
        {.E = 10.0, .G = 5.0, .A = 10.0, .I = 1.0, .k = 1.0}};
    fall_n::Material<fall_n::mat::Timoshenko2D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    VertexFixture(double x0, double y0, double x1, double y1)
        : v0{0, x0, y0},
          v1{1, x1, y1},
          element{0, std::array<PetscInt, 2>{0, 1}},
          geom{element, integrator}
    {
        geom.bind_point(0, &v0);
        geom.bind_point(1, &v1);
        geom.set_plex_id(0);
    }

    auto make_beam() { return fall_n::elem::Beam<fall_n::mat::Timoshenko2D, 2>{&geom, mat}; }
};

// ============================================================================
//  2D Beam Tests
// ============================================================================

TEST_CASE("element length of an aligned beam")
{
    Beam2DFixture f(0.0, 0.0, 2.0, 0.0);
    auto beam = f.make_beam();
    CHECK_WITHIN(beam.length(), 2.0, 1e-12);
}

TEST_CASE("element length of an angled beam")
{
    Beam2DFixture f(0.0, 0.0, 3.0, 4.0);
    auto beam = f.make_beam();
    CHECK_WITHIN(beam.length(), 5.0, 1e-12);
}

TEST_CASE("rotation matrix of a horizontal beam")
{
    // Beam along +x → R = I
    Beam2DFixture f(0.0, 0.0, 2.0, 0.0);
    auto beam = f.make_beam();
    auto R = beam.rotation();

    CHECK_WITHIN(R(0, 0), 1.0, 1e-12);
    CHECK_WITHIN(R(0, 1), 0.0, 1e-12);
    CHECK_WITHIN(R(1, 0), 0.0, 1e-12);
    CHECK_WITHIN(R(1, 1), 1.0, 1e-12);
}

TEST_CASE("rotation matrix of a vertical beam")
{
    // Beam along +y → R = [0  1; -1  0]
    // e1 (tangent) = (0, 1)
    // R row(0) = e1 = (0, 1)
    // R row(1) = (-e1[1], e1[0]) = (-1, 0)
    Beam2DFixture f(0.0, 0.0, 0.0, 3.0);
    auto beam = f.make_beam();
    auto R = beam.rotation();

    CHECK_WITHIN(R(0, 0), 0.0, 1e-12);
    CHECK_WITHIN(R(0, 1), 1.0, 1e-12);
    CHECK_WITHIN(R(1, 0), -1.0, 1e-12);
    CHECK_WITHIN(R(1, 1), 0.0, 1e-12);
}

TEST_CASE("rotation matrix of a beam at 45 degrees")
{
    double s = std::numbers::sqrt2 / 2.0;
    Beam2DFixture f(0.0, 0.0, 1.0, 1.0);
    auto beam = f.make_beam();
    auto R = beam.rotation();

    // e1 = (1/√2, 1/√2)
    CHECK_WITHIN(R(0, 0), s, 1e-12);
    CHECK_WITHIN(R(0, 1), s, 1e-12);
    // local y = (-e1[1], e1[0]) = (-1/√2, 1/√2)
    CHECK_WITHIN(R(1, 0), -s, 1e-12);
    CHECK_WITHIN(R(1, 1), s, 1e-12);

    // R is orthogonal: R · Rᵀ = I
    Eigen::Matrix2d product = R * R.transpose();
    CHECK_WITHIN(product(0, 0), 1.0, 1e-12);
    CHECK_WITHIN(product(1, 1), 1.0, 1e-12);
    CHECK_WITHIN(product(0, 1), 0.0, 1e-12);
}

TEST_CASE("number of nodes")
{
    Beam2DFixture f(0.0, 0.0, 1.0, 0.0);
    auto beam = f.make_beam();
    CHECK(beam.num_nodes() == 2);
}

TEST_CASE("number of integration points")
{
    Beam2DFixture f(0.0, 0.0, 1.0, 0.0);
    auto beam = f.make_beam();
    CHECK(beam.num_points() == 2);
}

TEST_CASE("plex id")
{
    Beam2DFixture f(0.0, 0.0, 1.0, 0.0);
    auto beam = f.make_beam();
    CHECK(beam.plex_id() == 0);
}

TEST_CASE("beam frame uses geometry points only")
{
    VertexFixture f(0.0, 0.0, 3.0, 4.0);
    auto beam = f.make_beam();
    auto R = beam.rotation();

    CHECK_WITHIN(beam.length(), 5.0, 1e-12);
    CHECK_WITHIN(R(0, 0), 3.0 / 5.0, 1e-12);
    CHECK_WITHIN(R(0, 1), 4.0 / 5.0, 1e-12);
}

TEST_CASE("2D stiffness is symmetric")
{
    Beam2DFixture f(0.0, 0.0, 2.0, 0.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    // K should be 6×6
    REQUIRE(K.rows() == 6);
    REQUIRE(K.cols() == 6);

    // Symmetry
    for (int i = 0; i < 6; ++i)
        for (int j = i + 1; j < 6; ++j)
            CHECK_WITHIN(K(i, j), K(j, i), 1e-10);
}

TEST_CASE("2D stiffness matches the analytical aligned beam")
{
    // Horizontal beam: T = I, so K_global = K_local.
    // C = diag(EA=100, EI=10, kGA=50), L=2.
    //
    // Analytical K from exact 2-point Gauss integration of B^T·C·B:
    //
    //   EA/L = 50,  EI/L = 5,  kGA/L = 25,  kGA/2 = 25
    //   kGA·L/3 = 100/3,  kGA·L/6 = 50/3
    //
    //         u₁      v₁          θ₁           u₂       v₂          θ₂
    //  u₁: [ EA/L      0           0          -EA/L       0           0         ]
    //  v₁: [  0      kGA/L       kGA/2          0      -kGA/L       kGA/2       ]
    //  θ₁: [  0      kGA/2    EI/L+kGAL/3       0      -kGA/2   -EI/L+kGAL/6    ]
    //  u₂: [-EA/L      0           0           EA/L       0           0         ]
    //  v₂: [  0     -kGA/L      -kGA/2          0       kGA/L      -kGA/2       ]
    //  θ₂: [  0      kGA/2   -EI/L+kGAL/6       0      -kGA/2    EI/L+kGAL/3    ]

    Beam2DFixture f(0.0, 0.0, 2.0, 0.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    const double EA = 100.0, EI = 10.0, kGA = 50.0, L = 2.0;
    const double EAL = EA / L;        // 50
    const double EIL = EI / L;        // 5
    const double kGAL = kGA / L;      // 25
    const double kGA2 = kGA / 2.0;    // 25
    const double kGAL3 = kGA * L / 3; // 100/3
    const double kGAL6 = kGA * L / 6; // 50/3

    const double tol = 1e-10;

    // Axial entries
    CHECK_WITHIN(K(0, 0), EAL, tol);
    CHECK_WITHIN(K(0, 3), -EAL, tol);
    CHECK_WITHIN(K(3, 3), EAL, tol);

    // Shear diagonal: (1,1) and (4,4)
    CHECK_WITHIN(K(1, 1), kGAL, tol);
    CHECK_WITHIN(K(4, 4), kGAL, tol);

    // Bending + shear coupling on diagonal: (2,2) and (5,5)
    CHECK_WITHIN(K(2, 2), EIL + kGAL3, tol);
    CHECK_WITHIN(K(5, 5), EIL + kGAL3, tol);

    // Off-diagonal shear: (1,2), (1,4), (1,5)
    CHECK_WITHIN(K(1, 2), kGA2, tol);
    CHECK_WITHIN(K(1, 4), -kGAL, tol);
    CHECK_WITHIN(K(1, 5), kGA2, tol);

    // Off-diagonal bending + shear: (2,4), (2,5)
    CHECK_WITHIN(K(2, 4), -kGA2, tol);
    CHECK_WITHIN(K(2, 5), -EIL + kGAL6, tol);

    // Off-diagonal: (4,5)
    CHECK_WITHIN(K(4, 5), -kGA2, tol);

    // Zero coupling between axial and bending for aligned beam
    CHECK_WITHIN(K(0, 1), 0.0, tol);
    CHECK_WITHIN(K(0, 2), 0.0, tol);
    CHECK_WITHIN(K(0, 4), 0.0, tol);
    CHECK_WITHIN(K(0, 5), 0.0, tol);
    CHECK_WITHIN(K(3, 1), 0.0, tol);
    CHECK_WITHIN(K(3, 2), 0.0, tol);
    CHECK_WITHIN(K(3, 4), 0.0, tol);
    CHECK_WITHIN(K(3, 5), 0.0, tol);
}

namespace {

// Central finite difference of a beam's internal force vector at u.
template <class Beam>
Eigen::MatrixXd force_difference(Beam& beam, const Eigen::VectorXd& u, double h)
{
    const auto n = u.size();
    Eigen::MatrixXd K_fd(n, n);
    for (Eigen::Index j = 0; j < n; ++j) {
        Eigen::VectorXd up = u, um = u;
        up[j] += h;
        um[j] -= h;
        K_fd.col(j) = (beam.internal_force(up) - beam.internal_force(um)) / (2.0 * h);
    }
    return K_fd;
}

} // namespace

TEST_CASE("corotational P-delta term of a stretched 3D beam matches a finite difference")
{
    // A beam along x stretched by 0.01 carries N = EA d / L0 and no moment, so
    // the axial-force term is the whole geometric stiffness of the transverse
    // translations. Those entries must match the derivative of the internal
    // force. With the term L times too large they missed it by about 1.5 %.
    Beam3DFixture f(0.0, 0.0, 0.0, 2.0, 0.0, 0.0);
    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::Corotational> cr{&f.geom,
                                                                                         f.mat};

    Eigen::VectorXd u = Eigen::VectorXd::Zero(12);
    u[6] = 0.01;
    const Eigen::MatrixXd K = cr.K_T(u);
    const Eigen::MatrixXd K_fd = force_difference(cr, u, 1.0e-7);

    // uy and uz of both nodes: 1, 2, 7, 8.
    for (int r : {1, 2, 7, 8}) {
        for (int c : {1, 2, 7, 8}) {
            INFO("entry (" << r << ", " << c << ")");
            CHECK(std::abs(K(r, c) - K_fd(r, c)) <= 1.0e-3 * std::abs(K_fd(1, 1)));
        }
    }
}

TEST_CASE("2D corotational tangent at rest matches a finite difference")
{
    // At rest the corotational element must linearize to the small-rotation
    // one: its internal force has to resist a transverse displacement, not
    // amplify it.
    Beam2DFixture f(0.0, 0.0, 2.0, 0.0);
    fall_n::elem::Beam<fall_n::mat::Timoshenko2D, 2, fall_n::kin::beam::Corotational> cr{&f.geom,
                                                                                         f.mat};

    const Eigen::VectorXd u = Eigen::VectorXd::Zero(6);
    const Eigen::MatrixXd K = cr.K_T(u);
    const Eigen::MatrixXd K_fd = force_difference(cr, u, 1.0e-7);
    INFO("K\n" << K << "\nK_fd\n" << K_fd);
    CHECK((K - K_fd).norm() <= 1.0e-6 * K_fd.norm());
}

TEST_CASE("2D stiffness trace and norm are rotation invariant")
{
    // For a rotated beam, K_global = T^T K_local T.
    // The trace (sum of eigenvalues) should be the same
    // regardless of orientation.
    Beam2DFixture f_h(0.0, 0.0, 2.0, 0.0);                                  // horizontal
    Beam2DFixture f_45(0.0, 0.0, std::numbers::sqrt2, std::numbers::sqrt2); // 45°, same length

    auto beam_h = f_h.make_beam();
    auto beam_45 = f_45.make_beam();

    auto K_h = beam_h.K();
    auto K_45 = beam_45.K();

    // Trace invariance
    CHECK_WITHIN(K_h.trace(), K_45.trace(), 1e-8);

    // Eigenvalue sum invariance (Frobenius norm also works)
    CHECK_WITHIN(K_h.norm(), K_45.norm(), 1e-8);
}

TEST_CASE("2D stiffness has three rigid body modes")
{
    // A free beam has 3 rigid body modes (2D): 2 translations + 1 rotation.
    // K should have exactly 3 zero eigenvalues.
    Beam2DFixture f(0.0, 0.0, 2.0, 0.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(K);
    auto evals = solver.eigenvalues();

    int n_zero = 0;
    for (int i = 0; i < evals.size(); ++i)
        if (std::abs(evals[i]) < 1e-8)
            ++n_zero;

    CHECK(n_zero == 3);

    // All non-zero eigenvalues should be positive (positive semi-definite)
    for (int i = 0; i < evals.size(); ++i)
        CHECK(evals[i] >= -1e-10);
}

// ============================================================================
//  3D Beam Tests
// ============================================================================

TEST_CASE("3D element length")
{
    Beam3DFixture f(0.0, 0.0, 0.0, 3.0, 4.0, 0.0);
    auto beam = f.make_beam();
    CHECK_WITHIN(beam.length(), 5.0, 1e-12);
}

TEST_CASE("3D rotation matrix of a beam along x")
{
    // Beam along +x → e1=(1,0,0), ref_vec = Z = (0,0,1)
    // e2 = ref_vec × e1 = (0,0,1) × (1,0,0) = (0,1,0) ← local y
    // e3 = e1 × e2 = (1,0,0) × (0,1,0) = (0,0,1) ← local z
    // R rows: e1, e2, e3 → Identity
    Beam3DFixture f(0.0, 0.0, 0.0, 5.0, 0.0, 0.0);
    auto beam = f.make_beam();
    auto R = beam.rotation();

    Eigen::Matrix3d expected = Eigen::Matrix3d::Identity();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            CHECK_WITHIN(R(i, j), expected(i, j), 1e-12);
}

TEST_CASE("3D rotation matrix of a beam along z")
{
    // Beam along +z → e1=(0,0,1)
    // |e1 · Z| = 1 > 0.99, so ref_vec = X = (1,0,0)
    // e2 = X × e1 = (1,0,0) × (0,0,1) = (0·1-0·0, 0·0-1·1, 1·0-0·0) = (0,-1,0)
    // e3 = e1 × e2 = (0,0,1) × (0,-1,0) = (0·0-1·(-1), 1·0-0·0, 0·(-1)-0·0) = (1,0,0)
    Beam3DFixture f(0.0, 0.0, 0.0, 0.0, 0.0, 5.0);
    auto beam = f.make_beam();
    auto R = beam.rotation();

    // R rows: e1=(0,0,1), e2=(0,-1,0), e3=(1,0,0)
    CHECK_WITHIN(R(0, 2), 1.0, 1e-12);  // e1.z = 1
    CHECK_WITHIN(R(1, 1), -1.0, 1e-12); // e2.y = -1
    CHECK_WITHIN(R(2, 0), 1.0, 1e-12);  // e3.x = 1

    // R should be orthogonal
    Eigen::Matrix3d product = R * R.transpose();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            CHECK_WITHIN(product(i, j), (i == j) ? 1.0 : 0.0, 1e-12);
}

TEST_CASE("3D stiffness is symmetric")
{
    Beam3DFixture f(0.0, 0.0, 0.0, 5.0, 0.0, 0.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    // 12×12
    REQUIRE(K.rows() == 12);
    REQUIRE(K.cols() == 12);

    for (int i = 0; i < 12; ++i)
        for (int j = i + 1; j < 12; ++j)
            CHECK_WITHIN(K(i, j), K(j, i), 1e-8);
}

TEST_CASE("3D axial stiffness")
{
    // Along x-axis → R = I, so K_local = K_global.
    // EA = E·A = 200·0.01 = 2.0
    // L = 5
    // K(0,0) = K(6,6) = EA/L = 0.4
    // K(0,6) = K(6,0) = -EA/L
    Beam3DFixture f(0.0, 0.0, 0.0, 5.0, 0.0, 0.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    const double EA = 200.0 * 0.01; // 2.0
    const double L = 5.0;
    const double EAL = EA / L; // 0.4

    CHECK_WITHIN(K(0, 0), EAL, 1e-10);
    CHECK_WITHIN(K(6, 6), EAL, 1e-10);
    CHECK_WITHIN(K(0, 6), -EAL, 1e-10);
}

TEST_CASE("3D stiffness has six rigid body modes")
{
    // A free 3D beam has 6 rigid body modes.
    // K should have exactly 6 zero eigenvalues.
    Beam3DFixture f(0.0, 0.0, 0.0, 5.0, 0.0, 0.0);
    auto beam = f.make_beam();
    auto K = beam.K();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(K);
    auto evals = solver.eigenvalues();

    int n_zero = 0;
    for (int i = 0; i < evals.size(); ++i)
        if (std::abs(evals[i]) < 1e-8)
            ++n_zero;

    CHECK(n_zero == 6);

    // All non-zero eigenvalues should be positive
    for (int i = 0; i < evals.size(); ++i)
        CHECK(evals[i] >= -1e-10);
}

TEST_CASE("3D stiffness trace and norm are rotation invariant")
{
    // Same beam, different orientation: trace should match.
    Beam3DFixture f_x(0.0, 0.0, 0.0, 5.0, 0.0, 0.0); // along x
    Beam3DFixture f_y(0.0, 0.0, 0.0, 0.0, 5.0, 0.0); // along y

    auto beam_x = f_x.make_beam();
    auto beam_y = f_y.make_beam();

    auto K_x = beam_x.K();
    auto K_y = beam_y.K();

    CHECK_WITHIN(K_x.trace(), K_y.trace(), 1e-8);
    CHECK_WITHIN(K_x.norm(), K_y.norm(), 1e-8);
}

TEST_CASE("section access")
{
    Beam2DFixture f(0.0, 0.0, 2.0, 0.0);
    auto beam = f.make_beam();

    // 2 Gauss points → 2 MaterialSections
    REQUIRE(beam.sections().size() == 2);

    // Each section should provide a 3×3 constitutive matrix (2D)
    auto C = beam.sections()[0].tangent();
    REQUIRE(C.rows() == 3);
    REQUIRE(C.cols() == 3);

    // C should be diag(EA, EI, kGA) = diag(100, 10, 50)
    CHECK_WITHIN(C(0, 0), 100.0, 1e-10);
    CHECK_WITHIN(C(1, 1), 10.0, 1e-10);
    CHECK_WITHIN(C(2, 2), 50.0, 1e-10);
    CHECK_WITHIN(C(0, 1), 0.0, 1e-10);
}

TEST_CASE("a beam rejects a cell that is not a line with two nodes")
{
    fall_n::mat::TimoshenkoMaterial2D law{{.E = 10.0, .G = 5.0, .A = 10.0, .I = 1.0, .k = 1.0}};
    fall_n::Material<fall_n::mat::Timoshenko2D> material{law, fall_n::mat::ElasticUpdate{}};
    using Beam2 = fall_n::elem::Beam<fall_n::mat::Timoshenko2D, 2>;

    fall_n::Node<2> n0{0, 0.0, 0.0};
    fall_n::Node<2> n1{1, 1.0, 0.0};
    fall_n::Node<2> n2{2, 0.0, 1.0};
    fall_n::Node<2> n3{3, 1.0, 1.0};
    fall_n::mesh::Cell<2> quadratic_line{
        fall_n::mesh::Lagrange<2, 3>{std::array<fall_n::Node<2>*, 3>{&n0, &n1, &n3}},
        fall_n::gauss::Legendre<2>{}};
    fall_n::mesh::Cell<2> surface{
        fall_n::mesh::Lagrange<2, 2, 2>{std::array<fall_n::Node<2>*, 4>{&n0, &n1, &n2, &n3}},
        fall_n::gauss::Legendre<2, 2>{}};

    CHECK_THROWS_KIND(static_cast<void>(Beam2{&quadratic_line, material}),
                      fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(static_cast<void>(Beam2{&surface, material}), fall_n::ErrorKind::usage);
}

TEST_CASE("the consistent mass of a beam on a one-point rule has full rank")
{
    // A straight 3D beam of length 2 whose cell carries one integration point; the stiffness
    // is underintegrated on purpose, the mass must not be.
    constexpr double length = 2.0;
    constexpr double area = 0.01;
    constexpr double density = 7.85;
    fall_n::Node<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::Node<3> n1{1, length, 0.0, 0.0};
    fall_n::mesh::Lagrange<3, 2> element{std::array<fall_n::Node<3>*, 2>{&n0, &n1}};
    fall_n::gauss::Legendre<1> integrator;
    fall_n::mesh::Cell<3> geom{element, integrator};
    geom.set_plex_id(0);
    fall_n::mat::TimoshenkoMaterial3D law{{.E = 200.0,
                                           .G = 80.0,
                                           .A = area,
                                           .Iy = 8.33e-6,
                                           .Iz = 8.33e-6,
                                           .J = 1.41e-5,
                                           .ky = 5.0 / 6.0,
                                           .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> material{law, fall_n::mat::ElasticUpdate{}};
    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3> beam{&geom, material};
    REQUIRE(beam.num_points() == 1);
    beam.set_density(density);

    // Translations of the two nodes: ρ A L / 6 [2 1; 1 2] in each direction, nothing across.
    const auto M = beam.consistent_mass();
    const double m = density * area * length / 6.0;
    for (int c = 0; c < 3; ++c) {
        CHECK_WITHIN(M(c, c), 2.0 * m, 1e-14);
        CHECK_WITHIN(M(6 + c, 6 + c), 2.0 * m, 1e-14);
        CHECK_WITHIN(M(c, 6 + c), m, 1e-14);
        CHECK_WITHIN(M(c, (c + 1) % 3), 0.0, 1e-14);
    }
    const std::array<int, 6> translations{0, 1, 2, 6, 7, 8};
    Eigen::Matrix<double, 6, 6> block;
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            block(i, j) = M(translations[i], translations[j]);
        }
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eigen{block};
    CHECK(eigen.eigenvalues().minCoeff() > 0.1 * m);
}

// Two beams along x on the cells of the groups "column" and "girder".
fall_n::Domain<3> two_grouped_beams()
{
    fall_n::Domain<3> domain;
    for (std::size_t i = 0; i < 3; ++i)
        domain.add_node(i, static_cast<double>(i), 0.0, 0.0);
    PetscInt first[2] = {0, 1};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, 0, first)
        .set_group("column");
    PetscInt second[2] = {1, 2};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, 1, second)
        .set_group("girder");
    domain.build();
    return domain;
}

fall_n::Material<fall_n::mat::Timoshenko3D> elastic_section()
{
    const fall_n::mat::TimoshenkoMaterial3D law{{.E = 200.0e9,
                                                 .G = 80.0e9,
                                                 .A = 0.01,
                                                 .Iy = 8.33e-6,
                                                 .Iz = 8.33e-6,
                                                 .J = 1.41e-5,
                                                 .ky = 5.0 / 6.0,
                                                 .kz = 5.0 / 6.0}};
    return fall_n::Material<fall_n::mat::Timoshenko3D>{law, fall_n::mat::ElasticUpdate{}};
}

TEST_CASE("a model of beams takes the density of each element from the group of its cell")
{
    auto domain = two_grouped_beams();
    fall_n::Model<fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>> model{domain,
                                                                          elastic_section()};
    REQUIRE(model.num_elements() == 2);
    static_assert(fall_n::elem::Grouped<fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>>);
    CHECK(model.elements()[0].group() == "column");
    CHECK(model.elements()[1].has_group());

    model.set_density(std::map<std::string, double>{{"column", 2.0}, {"girder", 3.0}}, 1.0);
    CHECK(model.elements()[0].density() == 2.0);
    CHECK(model.elements()[1].density() == 3.0);
}

TEST_CASE("a density map is a usage error for elements that do not name their group")
{
    auto domain = two_grouped_beams();
    using Element = fall_n::elem::TimoshenkoBeam<2>;
    static_assert(!fall_n::elem::Grouped<Element>);
    fall_n::Model<Element> model{domain, elastic_section()};

    CHECK_THROWS_KIND(model.set_density(std::map<std::string, double>{{"column", 2.0}}, 1.0),
                      fall_n::ErrorKind::usage);
    // Without groups to name, the map form sets the default everywhere.
    model.set_density(std::map<std::string, double>{}, 1.5);
    CHECK(model.elements()[0].density() == 1.5);
    CHECK(model.elements()[1].density() == 1.5);
}
