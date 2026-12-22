// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for the MITC4, MITC9 and MITC16 shells and their corotational variants: stiffness,
// forces and mass; the cells a shell rejects; the block-diagonal section law of the MITC4 shell
// and its membrane and bending patch tests.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include "check.hh"
#include "doctest.h"

#include <fall_n/Material.hh>
#include <fall_n/Node.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/SimplexRule.hh>
#include <fall_n/kin/shell/Corotational.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Simplex.hh>

namespace {

// ── Material constants ──────────────────────────────────────────────────

static constexpr double E = 200000.0; // MPa
static constexpr double nu = 0.3;
static constexpr double t = 0.1; // shell thickness [m]

// ── Helpers ─────────────────────────────────────────────────────────────

template <typename ShellType>
bool is_symmetric(const ShellType& elem, double tol = 1e-8)
{
    auto K = const_cast<ShellType&>(elem).K();
    return K.isApprox(K.transpose(), tol);
}

template <typename ShellType>
int count_zero_eigenvalues(ShellType& elem, double tol = 1e-6)
{
    auto K = elem.K();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(K);
    int count = 0;
    for (int i = 0; i < solver.eigenvalues().size(); ++i) {
        if (std::abs(solver.eigenvalues()[i]) < tol)
            ++count;
    }
    return count;
}

// =========================================================================
//  Fixture for MITC4 (4-node bilinear), the reference
// =========================================================================

struct MITC4Fixture {
    fall_n::Node<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::Node<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::Node<3> n2{2, 0.0, 1.0, 0.0};
    fall_n::Node<3> n3{3, 1.0, 1.0, 0.0};

    fall_n::mesh::Lagrange<3, 2, 2> element;
    fall_n::gauss::Legendre<2, 2> integrator;
    fall_n::mesh::Cell<3> geom;
    fall_n::mat::MindlinShellMaterial relation{{.E = E, .nu = nu, .t = t}};
    fall_n::Material<fall_n::mat::Shell3D> material{relation, fall_n::mat::ElasticUpdate{}};

    MITC4Fixture()
        : element{std::array<fall_n::Node<3>*, 4>{&n0, &n1, &n2, &n3}}, geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_mitc4() { return fall_n::elem::MITC4<>{&geom, material}; }
    auto make_corot_mitc4()
    {
        return fall_n::elem::MITC4<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational>{
            &geom, material};
    }
};

// =========================================================================
//  Fixture for MITC9 (9-node biquadratic)
// =========================================================================

struct MITC9Fixture {
    // 9 nodes for a 1×1 unit square on the z=0 plane
    // geom::LagrangeCell<3, 3> node order: tensor product (-1, 0, +1) × (-1, 0, +1).
    // Mapped to physical: [0,1]×[0,1]
    fall_n::Node<3> n0{0, 0.0, 0.0, 0.0}; // (-1,-1) → (0,0)
    fall_n::Node<3> n1{1, 0.5, 0.0, 0.0}; // ( 0,-1) → (0.5,0)
    fall_n::Node<3> n2{2, 1.0, 0.0, 0.0}; // (+1,-1) → (1,0)
    fall_n::Node<3> n3{3, 0.0, 0.5, 0.0}; // (-1, 0) → (0,0.5)
    fall_n::Node<3> n4{4, 0.5, 0.5, 0.0}; // ( 0, 0) → (0.5,0.5) center
    fall_n::Node<3> n5{5, 1.0, 0.5, 0.0}; // (+1, 0) → (1,0.5)
    fall_n::Node<3> n6{6, 0.0, 1.0, 0.0}; // (-1,+1) → (0,1)
    fall_n::Node<3> n7{7, 0.5, 1.0, 0.0}; // ( 0,+1) → (0.5,1)
    fall_n::Node<3> n8{8, 1.0, 1.0, 0.0}; // (+1,+1) → (1,1)

    fall_n::mesh::Lagrange<3, 3, 3> element;
    fall_n::gauss::Legendre<3, 3> integrator; // 3×3 = 9 Gauss points
    fall_n::mesh::Cell<3> geom;
    fall_n::mat::MindlinShellMaterial relation{{.E = E, .nu = nu, .t = t}};
    fall_n::Material<fall_n::mat::Shell3D> material{relation, fall_n::mat::ElasticUpdate{}};

    MITC9Fixture()
        : element{std::array<fall_n::Node<3>*, 9>{&n0, &n1, &n2, &n3, &n4, &n5, &n6, &n7, &n8}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_element() { return fall_n::elem::MITC9<>{&geom, material}; }
    auto make_corot()
    {
        return fall_n::elem::MITC9<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational>{
            &geom, material};
    }
};

// =========================================================================
//  Fixture for MITC16 (16-node bicubic)
// =========================================================================

struct MITC16Fixture {
    // 16 nodes for a 1×1 unit square on the z=0 plane
    // geom::LagrangeCell<4,4> ordering: tensor product on {-1,-1/3,+1/3,+1}²
    // Mapped: xi ∈ {-1,-1/3,1/3,1} → x ∈ {0, 1/3, 2/3, 1}
    std::array<fall_n::Node<3>, 16> nodes{fall_n::Node<3>{0, 0.0, 0.0, 0.0},
                                          fall_n::Node<3>{1, 1.0 / 3.0, 0.0, 0.0},
                                          fall_n::Node<3>{2, 2.0 / 3.0, 0.0, 0.0},
                                          fall_n::Node<3>{3, 1.0, 0.0, 0.0},
                                          fall_n::Node<3>{4, 0.0, 1.0 / 3.0, 0.0},
                                          fall_n::Node<3>{5, 1.0 / 3.0, 1.0 / 3.0, 0.0},
                                          fall_n::Node<3>{6, 2.0 / 3.0, 1.0 / 3.0, 0.0},
                                          fall_n::Node<3>{7, 1.0, 1.0 / 3.0, 0.0},
                                          fall_n::Node<3>{8, 0.0, 2.0 / 3.0, 0.0},
                                          fall_n::Node<3>{9, 1.0 / 3.0, 2.0 / 3.0, 0.0},
                                          fall_n::Node<3>{10, 2.0 / 3.0, 2.0 / 3.0, 0.0},
                                          fall_n::Node<3>{11, 1.0, 2.0 / 3.0, 0.0},
                                          fall_n::Node<3>{12, 0.0, 1.0, 0.0},
                                          fall_n::Node<3>{13, 1.0 / 3.0, 1.0, 0.0},
                                          fall_n::Node<3>{14, 2.0 / 3.0, 1.0, 0.0},
                                          fall_n::Node<3>{15, 1.0, 1.0, 0.0}};

    fall_n::mesh::Lagrange<3, 4, 4> element;
    fall_n::gauss::Legendre<4, 4> integrator; // 4×4 = 16 Gauss points
    fall_n::mesh::Cell<3> geom;
    fall_n::mat::MindlinShellMaterial relation{{.E = E, .nu = nu, .t = t}};
    fall_n::Material<fall_n::mat::Shell3D> material{relation, fall_n::mat::ElasticUpdate{}};

    MITC16Fixture()
        : element{std::array<fall_n::Node<3>*, 16>{&nodes[0], &nodes[1], &nodes[2], &nodes[3],
                                                   &nodes[4], &nodes[5], &nodes[6], &nodes[7],
                                                   &nodes[8], &nodes[9], &nodes[10], &nodes[11],
                                                   &nodes[12], &nodes[13], &nodes[14], &nodes[15]}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    auto make_element() { return fall_n::elem::MITC16<>{&geom, material}; }
    auto make_corot()
    {
        return fall_n::elem::MITC16<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational>{
            &geom, material};
    }
};

// A free shell has 6 zero eigenvalues (rigid body modes) and no negative ones.
template <typename ShellType>
void check_free_stiffness(ShellType& elem, int n_dofs)
{
    CHECK(is_symmetric(elem));

    auto K = elem.K();
    CHECK((K.rows() == n_dofs && K.cols() == n_dofs));

    int n_zero = count_zero_eigenvalues(elem);
    CHECK(n_zero == 6);

    // Positive semi-definite
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(K);
    for (int i = 0; i < solver.eigenvalues().size(); ++i) {
        INFO("eigenvalue " << i);
        CHECK(solver.eigenvalues()[i] >= -1e-6);
    }
}

} // anonymous namespace

namespace {

// A flat square MITC4 of side `side` and thickness `thickness` in the xy plane, in a consistent
// system of units with the modulus E (MPa is MN/m² and N/mm²).
struct SquareMITC4 {
    fall_n::Node<3> n0;
    fall_n::Node<3> n1;
    fall_n::Node<3> n2;
    fall_n::Node<3> n3;
    fall_n::mesh::Lagrange<3, 2, 2> element;
    fall_n::gauss::Legendre<2, 2> integrator;
    fall_n::mesh::Cell<3> geom;
    fall_n::mat::MindlinShellMaterial relation;
    fall_n::Material<fall_n::mat::Shell3D> material;

    SquareMITC4(double side, double thickness)
        : n0{0, 0.0, 0.0, 0.0},
          n1{1, side, 0.0, 0.0},
          n2{2, 0.0, side, 0.0},
          n3{3, side, side, 0.0},
          element{std::array<fall_n::Node<3>*, 4>{&n0, &n1, &n2, &n3}},
          geom{element, integrator},
          relation{{.E = E, .nu = nu, .t = thickness}},
          material{relation, fall_n::mat::ElasticUpdate{}}
    {
        geom.set_plex_id(0);
    }
    SquareMITC4(const SquareMITC4&) = delete;
    SquareMITC4& operator=(const SquareMITC4&) = delete;

    [[nodiscard]] Eigen::MatrixXd stiffness() { return fall_n::elem::MITC4<>{&geom, material}.K(); }
};

} // anonymous namespace

TEST_CASE("the drilling spring of a shell scales with the units like a rotational stiffness")
{
    // The same plate in m and MN, and in mm and N: a stiffness in F/L grows by 1e3 and one in F·L
    // by 1e9. In the xy plane the local θ₃ is the global θ_z, which only the spring loads.
    SquareMITC4 metres{1.0, t};
    SquareMITC4 millimetres{1000.0, 1000.0 * t};
    const Eigen::MatrixXd K_m = metres.stiffness();
    const Eigen::MatrixXd K_mm = millimetres.stiffness();

    const auto ratio = [&](Eigen::Index i) { return K_mm(i, i) / K_m(i, i); };
    CHECK(std::abs(ratio(0) / 1.0e3 - 1.0) <= 1.0e-12); // u_x [F/L]
    CHECK(std::abs(ratio(3) / 1.0e9 - 1.0) <= 1.0e-12); // θ_x [F·L]
    CHECK(std::abs(ratio(5) / 1.0e9 - 1.0) <= 1.0e-12); // θ_z, the drilling spring [F·L]
}

TEST_CASE("a shell rejects a cell that is not a surface with its number of nodes")
{
    MITC4Fixture four;
    MITC9Fixture nine;
    CHECK_THROWS_KIND(static_cast<void>(fall_n::elem::MITC9<>{&four.geom, four.material}),
                      fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(static_cast<void>(fall_n::elem::MITC4<>{&nine.geom, nine.material}),
                      fall_n::ErrorKind::usage);

    // Four nodes, but a solid.
    fall_n::Node<3> apex{4, 0.0, 0.0, 1.0};
    fall_n::mesh::Cell<3> tetrahedron{
        fall_n::mesh::Simplex<3, 3, 1>{
            std::array<fall_n::Node<3>*, 4>{&four.n0, &four.n1, &four.n2, &apex}},
        fall_n::gauss::SimplexRule<3, 1>{}};
    CHECK_THROWS_KIND(static_cast<void>(fall_n::elem::MITC4<>{&tetrahedron, four.material}),
                      fall_n::ErrorKind::usage);
}

TEST_CASE("MITC9 shell stiffness properties")
{
    MITC9Fixture fix;
    auto elem = fix.make_element();
    check_free_stiffness(elem, 54); // 9 nodes × 6 DOFs
}

TEST_CASE("MITC16 shell stiffness properties")
{
    MITC16Fixture fix;
    auto elem = fix.make_element();
    check_free_stiffness(elem, 96); // 16 nodes × 6 DOFs
}

TEST_CASE("corotational MITC4 gives zero force at zero displacement")
{
    MITC4Fixture fix;
    auto elem = fix.make_corot_mitc4();

    Eigen::VectorXd u_zero = Eigen::VectorXd::Zero(24);
    auto f = elem.internal_force(u_zero);

    double f_norm = f.norm();
    INFO("||f(u=0)|| = " << f_norm);
    CHECK(f_norm < 1e-12);

    // The tangent is symmetric at u = 0.
    auto K = elem.K_T(u_zero);
    CHECK(K.isApprox(K.transpose(), 1e-8));
}

TEST_CASE("corotational MITC9 tangent stiffness at zero displacement")
{
    MITC9Fixture fix;
    auto elem = fix.make_corot();

    Eigen::VectorXd u_zero = Eigen::VectorXd::Zero(54);
    auto K = elem.K_T(u_zero);

    CHECK(K.isApprox(K.transpose(), 1e-8));

    // At u=0 the corotational and small-rotation stiffnesses coincide
    // (geometric stiffness = 0 when f_int = 0)
    auto elem_sr = fix.make_element();
    auto K_sr = elem_sr.K();

    double diff = (K - K_sr).norm() / K_sr.norm();
    INFO("||K_CR - K_SR|| / ||K_SR|| = " << diff);
    CHECK(diff < 1e-8);
}

TEST_CASE("MITC9 stiffness trace exceeds MITC4")
{
    // On the same unit square the MITC9 element has more DOFs, so a larger
    // stiffness trace.
    MITC4Fixture fix4;
    MITC9Fixture fix9;

    auto elem4 = fix4.make_mitc4();
    auto elem9 = fix9.make_element();

    auto K4 = elem4.K();
    auto K9 = elem9.K();

    CHECK(K9.rows() == 54);
    CHECK(K4.rows() == 24);

    double trace4 = K4.trace();
    double trace9 = K9.trace();

    INFO("tr(K4) = " << trace4 << ", tr(K9) = " << trace9);
    CHECK(trace9 > trace4);
}

TEST_CASE("MITC9 internal force equals K u for a linear material")
{
    MITC9Fixture fix;
    auto elem = fix.make_element();

    // Small bending: node 4 (center) displaced in z
    Eigen::VectorXd u = Eigen::VectorXd::Zero(54);
    u[4 * 6 + 2] = 1e-4; // w at center node = 0.1mm

    auto K = elem.K();
    Eigen::VectorXd f_K = K * u;
    auto f_int = elem.internal_force(u);

    double diff = (f_K - f_int).norm();
    double rel = diff / f_K.norm();

    INFO("||K·u - f_int|| / ||K·u|| = " << rel);
    CHECK(rel < 1e-8);
}

TEST_CASE("MITC16 internal force equals K u for a linear material")
{
    MITC16Fixture fix;
    auto elem = fix.make_element();

    // Small displacement on an interior node
    Eigen::VectorXd u = Eigen::VectorXd::Zero(96);
    u[5 * 6 + 2] = 1e-4; // w at node 5 = 0.1mm

    auto K = elem.K();
    Eigen::VectorXd f_K = K * u;
    auto f_int = elem.internal_force(u);

    double diff = (f_K - f_int).norm();
    double rel = diff / f_K.norm();

    INFO("||K·u - f_int|| / ||K·u|| = " << rel);
    CHECK(rel < 1e-8);
}

TEST_CASE("MITC9 strains and mid-surface translation are finite")
{
    MITC9Fixture fix;
    auto elem = fix.make_element();

    Eigen::Vector<double, 54> u_loc = Eigen::Vector<double, 54>::Zero();
    u_loc[4 * 6 + 2] = 0.001; // small bending of center node

    // No NaN/Inf at any Gauss point
    for (std::size_t gp = 0; gp < elem.num_points(); ++gp) {
        auto strain = elem.point_strain(gp, u_loc);
        for (int i = 0; i < 8; ++i) {
            INFO("gp " << gp << ", component " << i);
            CHECK(std::isfinite(strain.components()[i]));
        }
    }

    // Sampling at an arbitrary point
    auto u_mid = elem.local_translation({0.0, 0.0}, u_loc);
    CHECK(std::isfinite(u_mid[2]));
}

TEST_CASE("MITC16 strains are finite")
{
    MITC16Fixture fix;
    auto elem = fix.make_element();

    Eigen::Vector<double, 96> u_loc = Eigen::Vector<double, 96>::Zero();
    u_loc[5 * 6 + 2] = 0.001; // small bending

    for (std::size_t gp = 0; gp < elem.num_points(); ++gp) {
        auto strain = elem.point_strain(gp, u_loc);
        for (int i = 0; i < 8; ++i) {
            INFO("gp " << gp << ", component " << i);
            CHECK(std::isfinite(strain.components()[i]));
        }
    }
}

TEST_CASE("MITC9 consistent mass matrix")
{
    MITC9Fixture fix;
    auto elem = fix.make_element();
    elem.set_density(2.4e-3);

    auto M = elem.consistent_mass();
    REQUIRE((M.rows() == 54 && M.cols() == 54));

    CHECK(M.isApprox(M.transpose(), 1e-10));

    // Total mass = ρ · t · A = 2.4e-3 · 0.1 · 1.0 = 2.4e-4
    // For consistent mass: Σ_{a,b} M(a*6+k, b*6+k) = ρ·t·A for each k=0,1,2
    //   because ∫ ρ·t·(ΣN_a)(ΣN_b) dA = ρ·t·A (partition of unity)
    const double expected_mass = 2.4e-3 * t * 1.0; // ρ·t·A

    for (int k = 0; k < 3; ++k) {
        double sum = 0.0;
        for (int a = 0; a < 9; ++a)
            for (int b = 0; b < 9; ++b)
                sum += M(a * 6 + k, b * 6 + k);

        INFO("total mass (k=" << k << "): " << sum << ", expected " << expected_mass);
        CHECK(std::abs(sum - expected_mass) / expected_mass < 0.01);
    }
}

TEST_CASE("corotational MITC4 gives near-zero force under a rigid rotation")
{
    MITC4Fixture fix;
    auto elem = fix.make_corot_mitc4();

    // Small rigid rotation about Z-axis (θ = 0.01 rad)
    const double theta = 0.01;
    const double ct = std::cos(theta);
    const double st = std::sin(theta);

    // Node positions: (0,0), (1,0), (0,1), (1,1)
    Eigen::VectorXd u_rigid = Eigen::VectorXd::Zero(24);

    std::array<Eigen::Vector3d, 4> X = {
        {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {1.0, 1.0, 0.0}}};

    for (int i = 0; i < 4; ++i) {
        // u = R·X - X for rigid rotation
        double ux = ct * X[i][0] - st * X[i][1] - X[i][0];
        double uy = st * X[i][0] + ct * X[i][1] - X[i][1];

        u_rigid[i * 6 + 0] = ux;
        u_rigid[i * 6 + 1] = uy;
        u_rigid[i * 6 + 5] = theta; // θz rotation
    }

    auto f = elem.internal_force(u_rigid);
    double f_norm = f.norm();

    INFO("||f(rigid rotation)|| = " << f_norm);
    CHECK(f_norm < 1e-3);
}

namespace {

// Corners of a non-parallelogram quadrilateral in its own plane, in tensor
// order (−1,−1), (+1,−1), (−1,+1), (+1,+1).
constexpr std::array<std::array<double, 2>, 4> distorted_corners{
    {{0.0, 0.0}, {1.1, -0.1}, {0.15, 0.9}, {1.2, 1.3}}};

// Rotation that tilts the element plane out of every coordinate plane.
Eigen::Matrix3d tilt_rotation()
{
    return Eigen::AngleAxisd(0.7, Eigen::Vector3d(1.0, 2.0, 3.0).normalized()).toRotationMatrix();
}

// Node k of a P×P tensor-product element (ξ fastest), placed by the bilinear
// map of the distorted corners and then tilted.  The 9- and 16-node elements
// are straight-sided with the same non-parallelogram shape.
template <std::size_t P>
std::array<double, 3> distorted_tilted_coords(std::size_t k)
{
    const double xi = -1.0 + 2.0 * static_cast<double>(k % P) / static_cast<double>(P - 1);
    const double eta = -1.0 + 2.0 * static_cast<double>(k / P) / static_cast<double>(P - 1);
    const std::array<double, 4> N = {
        0.25 * (1.0 - xi) * (1.0 - eta), 0.25 * (1.0 + xi) * (1.0 - eta),
        0.25 * (1.0 - xi) * (1.0 + eta), 0.25 * (1.0 + xi) * (1.0 + eta)};

    Eigen::Vector3d p = Eigen::Vector3d::Zero();
    for (std::size_t c = 0; c < 4; ++c) {
        p.x() += N[c] * distorted_corners[c][0];
        p.y() += N[c] * distorted_corners[c][1];
    }
    const Eigen::Vector3d x = tilt_rotation() * p;
    return {x.x(), x.y(), x.z()};
}

template <std::size_t P, std::size_t... K>
std::array<fall_n::Node<3>, P * P> make_distorted_nodes(std::index_sequence<K...>)
{
    return {{fall_n::Node<3>{K, distorted_tilted_coords<P>(K)}...}};
}

template <std::size_t P, typename ShellType>
struct DistortedFixture {
    static constexpr std::size_t order = P;
    static constexpr std::size_t n = P * P;

    std::array<fall_n::Node<3>, n> nodes = make_distorted_nodes<P>(std::make_index_sequence<n>{});

    fall_n::mesh::Lagrange<3, P, P> element;
    fall_n::gauss::Legendre<P, P> integrator;
    fall_n::mesh::Cell<3> geom;
    fall_n::mat::MindlinShellMaterial relation{{.E = E, .nu = nu, .t = t}};
    fall_n::Material<fall_n::mat::Shell3D> material{relation, fall_n::mat::ElasticUpdate{}};

    DistortedFixture() : element{node_pointers()}, geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    std::array<fall_n::Node<3>*, n> node_pointers()
    {
        std::array<fall_n::Node<3>*, n> ptrs{};
        for (std::size_t i = 0; i < n; ++i)
            ptrs[i] = &nodes[i];
        return ptrs;
    }

    ShellType make_element() { return ShellType{&geom, material}; }
};

// |K u| / (|K| |u|) for the rigid rotation u_I = ω × X_I, θ_I = ω.
template <typename Fixture>
double rigid_rotation_residual(Fixture& fix, const Eigen::Vector3d& omega)
{
    auto elem = fix.make_element();
    const Eigen::MatrixXd K = elem.K();

    Eigen::VectorXd u = Eigen::VectorXd::Zero(K.rows());
    for (std::size_t I = 0; I < Fixture::n; ++I) {
        const auto c = distorted_tilted_coords<Fixture::order>(I);
        const Eigen::Vector3d X(c[0], c[1], c[2]);
        const auto off = static_cast<Eigen::Index>(6 * I);
        u.segment<3>(off) = omega.cross(X);
        u.segment<3>(off + 3) = omega;
    }
    return (K * u).norm() / (K.norm() * u.norm());
}

// A rigid rotation about either in-plane axis of the tilted element must
// produce no force: the transverse shear and the curvatures vanish exactly.
template <typename Fixture>
void check_plane_rotations()
{
    Fixture fix;
    const Eigen::Matrix3d Q = tilt_rotation();
    for (int axis = 0; axis < 2; ++axis) {
        const Eigen::Vector3d omega = Q.col(axis);
        const double r = rigid_rotation_residual(fix, omega);
        INFO("in-plane axis " << axis << ": |K u| / (|K| |u|) = " << r);
        CHECK(r <= 1e-12);
    }
}

} // anonymous namespace

TEST_CASE("MITC4 rigid rotations about in-plane axes are force-free on a distorted tilted element")
{
    check_plane_rotations<DistortedFixture<2, fall_n::elem::MITC4<>>>();
}

TEST_CASE("MITC9 rigid rotations about in-plane axes are force-free on a distorted tilted element")
{
    check_plane_rotations<DistortedFixture<3, fall_n::elem::MITC9<>>>();
}

TEST_CASE("MITC16 rigid rotations about in-plane axes are force-free on a distorted tilted element")
{
    check_plane_rotations<DistortedFixture<4, fall_n::elem::MITC16<>>>();
}

namespace {

// Deterministic element state with every component non-zero: translations of
// order u_amp and rotations of order r_amp.
Eigen::VectorXd mixed_state(Eigen::Index n, double u_amp, double r_amp)
{
    Eigen::VectorXd u(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double amp = (i % 6 < 3) ? u_amp : r_amp;
        u[i] = amp * std::sin(1.7 * static_cast<double>(i) + 0.3);
    }
    return u;
}

// Rotation vectors along the element normal and no translation: a pure
// drilling state, which the membrane, bending and shear strains do not see.
template <typename ShellType>
Eigen::VectorXd drilling_state(const ShellType& elem, Eigen::Index n, double amp)
{
    const Eigen::Vector3d e3 = elem.rotation().row(2).transpose();
    Eigen::VectorXd u = Eigen::VectorXd::Zero(n);
    for (Eigen::Index I = 0; 6 * I < n; ++I)
        u.segment<3>(6 * I + 3) = amp * (1.0 + 0.25 * static_cast<double>(I)) * e3;
    return u;
}

// For a linear material the internal force of a small-rotation shell is K u,
// the drilling penalty included.
template <typename Fixture>
void check_linear_force()
{
    Fixture fix;
    auto elem = fix.make_element();
    const Eigen::MatrixXd K = elem.K();
    const Eigen::Index n = K.rows();

    auto check = [&](const char* label, const Eigen::VectorXd& u) {
        const Eigen::VectorXd f_K = K * u;
        const Eigen::VectorXd f_int = elem.internal_force(u);
        const double rel = (f_K - f_int).norm() / f_K.norm();
        INFO(label << ": ||K u - f_int|| / ||K u|| = " << rel);
        CHECK(rel < 1e-10);
    };
    check("mixed state", mixed_state(n, 1.0e-4, 1.0e-3));
    check("drilling state", drilling_state(elem, n, 1.0e-3));
}

// Corotational shells: central difference of the internal force along every
// rotational DOF at a small non-zero state.  The frame follows the
// translations only, so for a linear material the internal force is linear in
// the nodal rotations and the rotational columns of the tangent must equal the
// difference quotient.  The translational columns also carry the rotation of
// the frame, which the corotational tangent approximates; they are not checked.
template <typename Fixture>
void check_rotation_columns()
{
    Fixture fix;
    auto elem = fix.make_element();
    const auto n = static_cast<Eigen::Index>(6 * Fixture::n);
    const Eigen::VectorXd u0 = mixed_state(n, 1.0e-4, 1.0e-3);

    const Eigen::MatrixXd K_t = elem.K_T(u0);

    constexpr double h = 1.0e-6;
    double worst = 0.0;
    for (Eigen::Index j = 0; j < n; ++j) {
        if (j % 6 < 3)
            continue;
        Eigen::VectorXd u_plus = u0;
        Eigen::VectorXd u_minus = u0;
        u_plus[j] += h;
        u_minus[j] -= h;
        const Eigen::VectorXd f_plus = elem.internal_force(u_plus);
        const Eigen::VectorXd f_minus = elem.internal_force(u_minus);
        const Eigen::VectorXd fd = (f_plus - f_minus) / (2.0 * h);
        worst = std::max(worst, (K_t.col(j) - fd).norm() / K_t.col(j).norm());
    }
    INFO("max over rotational DOFs of |K_t e_j - FD_j| / |K_t e_j| = " << worst);
    CHECK(worst < 1e-6);
}

// A rigid rotation about the element normal deforms nothing: the drilling
// rotation of every node equals the in-plane rotation of the corotated frame.
template <typename Fixture>
void check_normal_rotation()
{
    Fixture fix;
    auto elem = fix.make_element();
    const Eigen::Vector3d normal = tilt_rotation().col(2);
    const double alpha = 0.05;
    const Eigen::Matrix3d Q = Eigen::AngleAxisd(alpha, normal).toRotationMatrix();

    const auto n = static_cast<Eigen::Index>(6 * Fixture::n);
    Eigen::VectorXd u = Eigen::VectorXd::Zero(n);
    for (std::size_t I = 0; I < Fixture::n; ++I) {
        const auto c = distorted_tilted_coords<Fixture::order>(I);
        const Eigen::Vector3d X(c[0], c[1], c[2]);
        const auto off = static_cast<Eigen::Index>(6 * I);
        u.segment<3>(off) = Q * X - X;
        u.segment<3>(off + 3) = alpha * normal;
    }

    const Eigen::VectorXd f = elem.internal_force(u);
    const Eigen::MatrixXd K = elem.K();
    const double r = f.norm() / (K.norm() * u.norm());
    INFO("|f| / (|K| |u|) under a rigid rotation about the normal = " << r);
    CHECK(r <= 1e-12);
}

} // anonymous namespace

TEST_CASE("MITC4 internal force equals K u with drilling rotations on a distorted tilted element")
{
    check_linear_force<DistortedFixture<2, fall_n::elem::MITC4<>>>();
}

TEST_CASE("MITC9 internal force equals K u with drilling rotations on a distorted tilted element")
{
    check_linear_force<DistortedFixture<3, fall_n::elem::MITC9<>>>();
}

TEST_CASE("MITC16 internal force equals K u with drilling rotations on a distorted tilted element")
{
    check_linear_force<DistortedFixture<4, fall_n::elem::MITC16<>>>();
}

TEST_CASE("corotational MITC4 tangent matches the internal force along the rotations")
{
    check_rotation_columns<DistortedFixture<
        2, fall_n::elem::MITC4<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational>>>();
}

TEST_CASE("corotational MITC9 tangent matches the internal force along the rotations")
{
    check_rotation_columns<DistortedFixture<
        3, fall_n::elem::MITC9<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational>>>();
}

TEST_CASE("corotational MITC16 tangent matches the internal force along the rotations")
{
    check_rotation_columns<DistortedFixture<
        4, fall_n::elem::MITC16<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational>>>();
}

TEST_CASE(
    "corotational MITC4 rigid rotation about the normal is force-free on a distorted tilted element")
{
    check_normal_rotation<DistortedFixture<
        2, fall_n::elem::MITC4<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational>>>();
}

TEST_CASE(
    "corotational MITC9 rigid rotation about the normal is force-free on a distorted tilted element")
{
    check_normal_rotation<DistortedFixture<
        3, fall_n::elem::MITC9<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational>>>();
}

TEST_CASE(
    "corotational MITC16 rigid rotation about the normal is force-free on a distorted tilted element")
{
    check_normal_rotation<DistortedFixture<
        4, fall_n::elem::MITC16<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational>>>();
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

constexpr bool approx(double a, double b, double tol = 1e-12)
{
    return std::abs(a - b) <= tol;
}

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
