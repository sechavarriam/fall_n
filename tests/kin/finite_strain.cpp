// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Homogeneous finite-strain states through the continuum element with the total and the
// updated Lagrangian kinematic policies and the two hyperelastic laws of mat
// (Saint Venant-Kirchhoff and the compressible neo-Hookean law).
//
// A homogeneous motion x = F X + c lies in the trilinear space of a Hex8 element even when
// the element is distorted, so every integration point sees the same F and every check
// below has a closed-form reference:
//   (a) uniaxial stress and simple shear: the second Piola-Kirchhoff stress returned at each
//       integration point under the total Lagrangian policy, and the Cauchy stress under the
//       updated Lagrangian policy, match the analytical state, also with a rigid rotation
//       superposed on the deformation (S is unchanged, sigma rotates).
//   (b) the two policies assemble the same element internal force vector and tangent for
//       the same motion, and on an axis-aligned box element the force equals the analytical
//       nodal reaction P a_I with P = F S and a_I the integral of grad N_I.
//   (c) rigid rotations of 30 and 90 degrees about a skew axis give zero stress and zero
//       internal force.
//   (d) on a 2 x 2 x 2 block with the boundary nodes prescribed, the nonlinear solver puts
//       the interior node on the homogeneous motion, and the model state reports the strain
//       measure of each policy (Green-Lagrange, Almansi) and the stress that pairs with
//       it (S for the total Lagrangian policy, sigma for the updated Lagrangian policy).
//
// References:
//   Bonet J, Wood RD (2008) Nonlinear Continuum Mechanics for Finite Element Analysis,
//     2nd ed., Cambridge University Press: sec. 5.5 for P = F S and sigma = J^-1 F S F^T;
//     sec. 6.4.3 for the compressible neo-Hookean law S = mu (I - C^-1) + lambda ln(J) C^-1,
//     sigma = (mu / J)(b - I) + (lambda / J) ln(J) I.
//   Holzapfel GA (2000) Nonlinear Solid Mechanics, Wiley: sec. 6.5 for the Saint
//     Venant-Kirchhoff law S = lambda tr(E) I + 2 mu E.
//
// tests/kin/total_lagrangian.cpp, tests/kin/updated_lagrangian.cpp and
// tests/mat/hyperelastic.cpp check the same formulas through the gradient-level API on
// unit tetrahedra; this file runs them through elem::Continuum, Material<> and the
// element geometry of a distorted hexahedron.

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/Measures.hh>
#include <fall_n/kin/TotalLagrangian.hh>
#include <fall_n/kin/UpdatedLagrangian.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/mat/Hyperelastic.hh>

#include "check.hh"
#include "doctest.h"

#include "record.hh"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

namespace {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Voigt = Eigen::Matrix<double, 6, 1>;

constexpr const char* test_name = "kin.finite_strain";

// E = 200, nu = 0.3, as in the other finite-strain tests.
constexpr double modulus = 200.0;
constexpr double poisson = 0.3;
constexpr double lambda = modulus * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
constexpr double mu = modulus / (2.0 * (1.0 + poisson));

// Stresses at the integration points and assembled forces of finite states: the references
// are closed forms of O(1) arithmetic, the element values carry the rounding of F (a sum of
// eight nodal terms), of a 3 x 3 inverse or logarithm and of the 2 x 2 x 2 quadrature, all
// near 1e-15 relative. The bound 1e-9 sits six decades above that rounding and far below
// the order-one error of any wrong term in a formula.
constexpr double state_tol = 1.0e-9;

// Rigid motions: F = R + O(1e-16), so E and every stress are rounding of order
// (3 lambda + 2 mu) * 1e-15, about 2e-14 E. The bound 1e-12 E leaves a factor 50.
// Forces are stresses times face areas of order one, so the same bound applies to
// f / (E * area) with the element's mean face area.
constexpr double rigid_tol = 1.0e-12;

const char* source_svk = "Holzapfel (2000) sec. 6.5; Bonet & Wood (2008) sec. 5.5";
const char* source_nh = "Bonet & Wood (2008) secs. 5.5 and 6.4.3";

enum class Law { svk, neo_hookean };

const char* law_name(Law law)
{
    return law == Law::svk ? "svk" : "neo-Hookean";
}
const char* law_source(Law law)
{
    return law == Law::svk ? source_svk : source_nh;
}

fall_n::Material<fall_n::mat::Solid3D> make_material(Law law)
{
    if (law == Law::svk) {
        fall_n::mat::Instance<fall_n::mat::SvkElastic<3>> site{
            fall_n::mat::SaintVenantKirchhoff<3>{lambda, mu}};
        return fall_n::Material<fall_n::mat::Solid3D>{site, fall_n::mat::ElasticUpdate{}};
    }
    fall_n::mat::Instance<fall_n::mat::NeoHookeanElastic<3>> site{
        fall_n::mat::NeoHookean<3>{lambda, mu}};
    return fall_n::Material<fall_n::mat::Solid3D>{site, fall_n::mat::ElasticUpdate{}};
}

// ── Closed-form states ──────────────────────────────────────────────────────────

// Second Piola-Kirchhoff stress of the law at the deformation gradient F.
Mat3 second_piola(Law law, const Mat3& F)
{
    const Mat3 I = Mat3::Identity();
    const Mat3 C = F.transpose() * F;
    if (law == Law::svk) {
        const Mat3 E = 0.5 * (C - I);
        return lambda * E.trace() * I + 2.0 * mu * E;
    }
    const Mat3 C_inv = C.inverse();
    return mu * (I - C_inv) + lambda * std::log(F.determinant()) * C_inv;
}

Mat3 cauchy(const Mat3& S, const Mat3& F)
{
    return F * S * F.transpose() / F.determinant();
}

// Tensor Voigt order {11, 22, 33, 23, 13, 12}, the order of Stress<6>.
Voigt to_voigt(const Mat3& A)
{
    Voigt v;
    v << A(0, 0), A(1, 1), A(2, 2), A(1, 2), A(0, 2), A(0, 1);
    return v;
}

// Engineering Voigt order, the order of Strain<6>.
Voigt to_engineering(const Mat3& A)
{
    Voigt v;
    v << A(0, 0), A(1, 1), A(2, 2), 2.0 * A(1, 2), 2.0 * A(0, 2), 2.0 * A(0, 1);
    return v;
}

struct State {
    const char* name;
    Mat3 F;
    Mat3 S; // closed-form second Piola-Kirchhoff stress
};

// Uniaxial stress along x with stretch 1.5. Saint Venant-Kirchhoff: S22 = 0 gives
// E22 = -nu E11 and S11 = E E11 (E the Young modulus).
State svk_uniaxial()
{
    const double stretch = 1.5;
    const double e11 = 0.5 * (stretch * stretch - 1.0);
    const double lateral = std::sqrt(1.0 - 2.0 * poisson * e11);
    State s{"uniaxial stress", Vec3(stretch, lateral, lateral).asDiagonal(), Mat3::Zero()};
    s.S(0, 0) = modulus * e11;
    return s;
}

// Neo-Hookean uniaxial stress along x with stretch 1.5. With t the squared lateral stretch,
// S22 = 0 reads mu (t - 1) + lambda ln(1.5 t) = 0, increasing in t; Newton from t = 1 meets
// it to rounding. S11 = mu (1 - 1/1.5^2) + lambda ln(J) / 1.5^2 with J = 1.5 t.
State nh_uniaxial()
{
    const double stretch = 1.5;
    double t = 1.0;
    for (int it = 0; it < 50; ++it) {
        const double r = mu * (t - 1.0) + lambda * std::log(stretch * t);
        t -= r / (mu + lambda / t);
    }
    const double lnJ = std::log(stretch * t);
    const double lateral = std::sqrt(t);
    State s{"uniaxial stress", Vec3(stretch, lateral, lateral).asDiagonal(), Mat3::Zero()};
    s.S(0, 0) = mu * (1.0 - 1.0 / (stretch * stretch)) + lambda * lnJ / (stretch * stretch);
    return s;
}

// Simple shear x += gamma y with gamma = 0.6; J = 1.
// Saint Venant-Kirchhoff: E = [0 g/2 0; g/2 g^2/2 0; 0 0 0], tr E = g^2/2.
// Neo-Hookean: S = mu (I - C^-1) with C^-1 = [1+g^2 -g 0; -g 1 0; 0 0 1].
State simple_shear(Law law)
{
    const double g = 0.6;
    State s{"simple shear", Mat3::Identity(), Mat3::Zero()};
    s.F(0, 1) = g;
    if (law == Law::svk) {
        const double volumetric = lambda * 0.5 * g * g;
        s.S(0, 0) = volumetric;
        s.S(1, 1) = volumetric + mu * g * g;
        s.S(2, 2) = volumetric;
        s.S(0, 1) = s.S(1, 0) = mu * g;
    } else {
        s.S(0, 0) = -mu * g * g;
        s.S(0, 1) = s.S(1, 0) = mu * g;
    }
    return s;
}

// Closed-form Cauchy stress of the simple shear: sigma = F S F^T (J = 1) gives
// s11 = S11 + 2 g S12 + g^2 S22, s12 = S12 + g S22, s22 = S22, s33 = S33; for the
// neo-Hookean law this is sigma = mu (b - I), so s11 = mu g^2, s12 = mu g.
Mat3 shear_cauchy(const State& s)
{
    const double g = s.F(0, 1);
    Mat3 sigma = Mat3::Zero();
    sigma(0, 0) = s.S(0, 0) + 2.0 * g * s.S(0, 1) + g * g * s.S(1, 1);
    sigma(0, 1) = sigma(1, 0) = s.S(0, 1) + g * s.S(1, 1);
    sigma(1, 1) = s.S(1, 1);
    sigma(2, 2) = s.S(2, 2);
    return sigma;
}

// Closed-form Cauchy stress of the uniaxial state: sigma11 = l1^2 S11 / J, the rest zero.
Mat3 uniaxial_cauchy(const State& s)
{
    Mat3 sigma = Mat3::Zero();
    sigma(0, 0) = s.F(0, 0) * s.F(0, 0) * s.S(0, 0) / s.F.determinant();
    return sigma;
}

// Rotation about the skew axis (1, 2, 3).
Mat3 skew_rotation(double degrees)
{
    return Eigen::AngleAxisd(degrees * std::numbers::pi / 180.0, Vec3(1.0, 2.0, 3.0).normalized())
        .toRotationMatrix();
}

// A general deformation gradient with principal stretches 1.455, 1.165 and 0.705 and
// det F = 1.1955.
Mat3 general_gradient()
{
    Mat3 F;
    // clang-format off: one matrix row per line
    F << 1.30, 0.40, -0.10,
         0.10, 0.90,  0.20,
        -0.20, 0.05,  1.10;
    // clang-format on
    return F;
}

const Vec3 translation(0.1, -0.2, 0.3);

// ── Elements ────────────────────────────────────────────────────────────────────

// Hex8 corners in tensor-product order (x fastest), the local order of
// mesh::Lagrange<3, 2, 2, 2>.
using Corners = std::array<Vec3, 8>;

Corners box_corners()
{
    Corners x;
    for (std::size_t a = 0; a < 8; ++a) {
        x[a] = Vec3((a & 1) ? 1.0 : 0.0, (a & 2) ? 0.8 : 0.0, (a & 4) ? 1.2 : 0.0);
    }
    return x;
}

// The box with every corner moved by up to 0.12; the element stays convex.
Corners distorted_corners()
{
    Corners x = box_corners();
    const std::array<Vec3, 8> shift{Vec3(0.05, -0.03, 0.02),  Vec3(-0.08, 0.04, -0.05),
                                    Vec3(0.06, 0.07, 0.03),   Vec3(-0.04, -0.06, 0.08),
                                    Vec3(0.07, 0.02, -0.06),  Vec3(-0.03, 0.05, 0.04),
                                    Vec3(0.04, -0.07, -0.03), Vec3(-0.06, 0.03, 0.12)};
    for (std::size_t a = 0; a < 8; ++a)
        x[a] += shift[a];
    return x;
}

void build_hex(fall_n::Domain<3>& D, const Corners& x)
{
    for (std::size_t a = 0; a < 8; ++a) {
        D.add_node(a, x[a][0], x[a][1], x[a][2]);
    }
    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    D.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                   conn.data());
    D.build();
}

template <typename KinematicPolicy>
using SolidElement = fall_n::elem::Continuum<fall_n::mat::Solid3D, KinematicPolicy>;

// Element DOF vector of the motion x = F X + c (node-major, three components per node).
Eigen::VectorXd nodal_motion(const fall_n::mesh::Cell<3>& g, const Mat3& F, const Vec3& c)
{
    Eigen::VectorXd u(static_cast<Eigen::Index>(3 * g.num_nodes()));
    for (std::size_t i = 0; i < g.num_nodes(); ++i) {
        const auto& node = g.node(i);
        const Vec3 X(node.coord(0), node.coord(1), node.coord(2));
        u.segment<3>(static_cast<Eigen::Index>(3 * i)) = (F - Mat3::Identity()) * X + c;
    }
    return u;
}

// Stress the material point returns for the kinematics the element evaluates at point gp:
// the same calls elem::Continuum::internal_force makes.
template <typename KinematicPolicy>
Voigt point_stress(SolidElement<KinematicPolicy>& elem, std::size_t gp, const Eigen::VectorXd& u)
{
    auto* g = elem.cell();
    const auto ref = g->xi(gp);
    const std::array<double, 3> xi{ref[0], ref[1], ref[2]};
    const auto kin = KinematicPolicy::template evaluate<3>(g, g->num_nodes(), 3, xi, u);
    const auto constitutive = fall_n::kin::make_measures<KinematicPolicy>(kin);
    const auto stress = elem.material_point(gp).stress(constitutive);
    return stress.components();
}

// Raises `worst` to `value`. A NaN sticks, so a NaN anywhere fails the check instead of
// vanishing in a comparison.
void keep_largest(double& worst, double value)
{
    if (std::isnan(worst))
        return;
    if (!(value <= worst))
        worst = value;
}

double largest_abs(const Eigen::MatrixXd& a)
{
    double worst = 0.0;
    for (Eigen::Index i = 0; i < a.size(); ++i)
        keep_largest(worst, std::abs(a.data()[i]));
    return worst;
}

// Largest difference to `expected` over all integration points, over max |expected|.
template <typename KinematicPolicy>
double worst_point_error(SolidElement<KinematicPolicy>& elem,
                         const Eigen::VectorXd& u,
                         const Voigt& expected)
{
    double worst = 0.0;
    for (std::size_t gp = 0; gp < elem.num_points(); ++gp) {
        keep_largest(worst, largest_abs(point_stress(elem, gp, u) - expected));
    }
    return worst / largest_abs(expected);
}

// Largest stress component over all integration points.
template <typename KinematicPolicy>
double largest_point_stress(SolidElement<KinematicPolicy>& elem, const Eigen::VectorXd& u)
{
    double largest = 0.0;
    for (std::size_t gp = 0; gp < elem.num_points(); ++gp) {
        keep_largest(largest, largest_abs(point_stress(elem, gp, u)));
    }
    return largest;
}

double relative_gap(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b)
{
    return largest_abs(a - b) / largest_abs(b);
}

void report(const std::string& quantity, double observed, double tol, const char* source)
{
    INFO(quantity << ": " << observed << ", tolerance " << tol);
    CHECK(observed <= tol);
    fall_n::test::record({test_name, quantity, observed, 0.0, tol, source});
}

// ── (a) Integration-point stresses ─────────────────────────────────────────────

void check_state(Law law, const State& state, const Mat3& sigma)
{
    const auto material = make_material(law);
    fall_n::Domain<3> D;
    build_hex(D, distorted_corners());
    SolidElement<fall_n::kin::TotalLagrangian> tl{&D.cell(0), material};
    SolidElement<fall_n::kin::UpdatedLagrangian> ul{&D.cell(0), material};

    // The plain state and the same state followed by a rigid rotation Q: F -> Q F leaves S
    // unchanged and turns sigma into Q sigma Q^T.
    const Mat3 Q = skew_rotation(30.0);
    double tl_worst = 0.0;
    double ul_worst = 0.0;
    for (const Mat3& R : {Mat3(Mat3::Identity()), Q}) {
        const Eigen::VectorXd u = nodal_motion(D.cell(0), R * state.F, translation);
        keep_largest(tl_worst, worst_point_error(tl, u, to_voigt(state.S)));
        keep_largest(ul_worst, worst_point_error(ul, u, to_voigt(R * sigma * R.transpose())));
    }
    const std::string prefix = std::string{law_name(law)} + " " + state.name;
    report(prefix + ", TL second Piola-Kirchhoff stress at the integration points, "
                    "largest error over max |S|",
           tl_worst, state_tol, law_source(law));
    report(prefix + ", UL Cauchy stress at the integration points, largest error over "
                    "max |sigma|",
           ul_worst, state_tol, law_source(law));
}

// ── (b) Internal forces ─────────────────────────────────────────────────────────

// Analytical nodal reaction of a homogeneous state on the axis-aligned box element:
// f_I = P a_I with a_I = integral of grad N_I = s_I (Ly Lz, Lx Lz, Lx Ly) / 4, where s_I
// holds the signs of the corner relative to the box centre.
Eigen::VectorXd box_reaction(const Mat3& P)
{
    const Corners x = box_corners();
    const Vec3 L(1.0, 0.8, 1.2);
    const Vec3 area(L[1] * L[2], L[0] * L[2], L[0] * L[1]);
    Eigen::VectorXd f(24);
    for (std::size_t a = 0; a < 8; ++a) {
        Vec3 s;
        for (Eigen::Index j = 0; j < 3; ++j)
            s[j] = x[a][j] > 0.5 * L[j] ? 1.0 : -1.0;
        f.segment<3>(static_cast<Eigen::Index>(3 * a)) = P * s.cwiseProduct(area) / 4.0;
    }
    return f;
}

void check_forces(Law law)
{
    const auto material = make_material(law);
    const Mat3 F = skew_rotation(30.0) * general_gradient();

    // Distorted element: the two policies against each other.
    fall_n::Domain<3> D;
    build_hex(D, distorted_corners());
    SolidElement<fall_n::kin::TotalLagrangian> tl{&D.cell(0), material};
    SolidElement<fall_n::kin::UpdatedLagrangian> ul{&D.cell(0), material};
    const Eigen::VectorXd u = nodal_motion(D.cell(0), F, translation);
    const Eigen::VectorXd f_tl = tl.internal_force(u);
    const Eigen::VectorXd f_ul = ul.internal_force(u);
    const Eigen::MatrixXd k_tl = tl.K_T(u);
    const Eigen::MatrixXd k_ul = ul.K_T(u);

    // Box element: both policies against the analytical reaction.
    fall_n::Domain<3> B;
    build_hex(B, box_corners());
    SolidElement<fall_n::kin::TotalLagrangian> tl_box{&B.cell(0), material};
    SolidElement<fall_n::kin::UpdatedLagrangian> ul_box{&B.cell(0), material};
    const Eigen::VectorXd u_box = nodal_motion(B.cell(0), F, translation);
    const Eigen::VectorXd reaction = box_reaction(F * second_piola(law, F));

    const std::string prefix = law_name(law);
    report(prefix + " general motion, distorted Hex8, TL against UL internal force, "
                    "largest difference over max |f|",
           relative_gap(f_ul, f_tl), state_tol, "exact: both pull back to f = int B^T S");
    report(prefix + " general motion, distorted Hex8, TL against UL tangent stiffness, "
                    "largest difference over max |K|",
           relative_gap(k_ul, k_tl), state_tol, "exact: both are the derivative of f");
    report(prefix + " general motion, box Hex8, TL internal force against P a_I, "
                    "largest difference over max |f|",
           relative_gap(tl_box.internal_force(u_box), reaction), state_tol, law_source(law));
    report(prefix + " general motion, box Hex8, UL internal force against P a_I, "
                    "largest difference over max |f|",
           relative_gap(ul_box.internal_force(u_box), reaction), state_tol, law_source(law));
}

// ── (c) Rigid rotations ─────────────────────────────────────────────────────────

struct RigidResult {
    double stress = 0.0; // largest |stress component| / E
    double force = 0.0;  // largest |f_I| / (E * mean face area)
};

template <typename KinematicPolicy>
RigidResult rigid_response(Law law, double degrees)
{
    const auto material = make_material(law);
    fall_n::Domain<3> D;
    build_hex(D, distorted_corners());
    SolidElement<KinematicPolicy> elem{&D.cell(0), material};
    const Eigen::VectorXd u = nodal_motion(D.cell(0), skew_rotation(degrees), translation);
    constexpr double area = (1.0 * 0.8 + 1.0 * 1.2 + 0.8 * 1.2) / 3.0;
    return {largest_point_stress(elem, u) / modulus,
            largest_abs(elem.internal_force(u)) / (modulus * area)};
}

template <typename KinematicPolicy>
void check_rigid(const char* policy, double degrees)
{
    RigidResult worst;
    for (const Law law : {Law::svk, Law::neo_hookean}) {
        const RigidResult r = rigid_response<KinematicPolicy>(law, degrees);
        keep_largest(worst.stress, r.stress);
        keep_largest(worst.force, r.force);
    }
    const std::string prefix = std::string{policy} + " rigid rotation of " +
                               std::to_string(static_cast<int>(degrees)) +
                               " degrees about (1, 2, 3), both laws";
    report(prefix + ", largest stress at the integration points over E", worst.stress, rigid_tol,
           "exact: E = 0 for F = R");
    report(prefix + ", largest internal force over E times the mean face area", worst.force,
           rigid_tol, "exact: E = 0 for F = R");
}

// ── (d) Solved block and model state ────────────────────────────────────────────

// 2 x 2 x 2 Hex8 block on [0, 1] x [0, 0.8] x [0, 1.2]; node (i, j, k) has id
// i + 3 j + 9 k and the centre node 13 is the only free node. The centre and the face
// centres sit off the regular grid.
void build_block(fall_n::Domain<3>& D)
{
    const Vec3 L(1.0, 0.8, 1.2);
    for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < 3; ++j) {
            for (int i = 0; i < 3; ++i) {
                Vec3 x(0.5 * i * L[0], 0.5 * j * L[1], 0.5 * k * L[2]);
                const int on_mid = (i == 1) + (j == 1) + (k == 1);
                if (on_mid >= 2) { // face centres and the centre
                    if (i == 1)
                        x[0] += 0.07;
                    if (j == 1)
                        x[1] -= 0.05;
                    if (k == 1)
                        x[2] += 0.09;
                }
                D.add_node(static_cast<std::size_t>(i + 3 * j + 9 * k), x[0], x[1], x[2]);
            }
        }
    }
    std::size_t tag = 0;
    for (int k = 0; k < 2; ++k) {
        for (int j = 0; j < 2; ++j) {
            for (int i = 0; i < 2; ++i) {
                std::array<PetscInt, 8> conn{};
                for (int a = 0; a < 8; ++a) {
                    conn[static_cast<std::size_t>(a)] = static_cast<PetscInt>(
                        (i + (a & 1)) + 3 * (j + ((a >> 1) & 1)) + 9 * (k + ((a >> 2) & 1)));
                }
                D.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{},
                                                               tag++, conn.data());
            }
        }
    }
    D.build();
}

struct BlockResult {
    double displacement = 0.0; // centre node error over |u_centre|
    double strain = 0.0;       // largest strain error over max |expected strain|
    double stress = 0.0;       // largest stress error over max |expected stress|
};

// Solves the block for the motion x = F X + c with the boundary prescribed and compares
// the model state against the strain and stress of the policy (Green-Lagrange and S for
// TL, Almansi and sigma for UL).
template <typename KinematicPolicy>
BlockResult solve_block(Law law, const Mat3& F)
{
    using ModelType = fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, KinematicPolicy>>;
    using Solver = fall_n::NonlinearAnalysis<ModelType>;
    constexpr bool total = std::same_as<KinematicPolicy, fall_n::kin::TotalLagrangian>;

    fall_n::Domain<3> D;
    build_block(D);
    ModelType model{D, make_material(law)};
    const auto motion = [&F](const Vec3& X) -> Vec3 {
        return (F - Mat3::Identity()) * X + translation;
    };
    constexpr std::size_t centre = 13;
    for (const auto& node : D.nodes()) {
        if (node.id() == centre)
            continue;
        const Vec3 u = motion(Vec3(node.coord(0), node.coord(1), node.coord(2)));
        model.prescribe(node.id(), {u[0], u[1], u[2]});
    }
    model.setup();
    Solver solver{model};
    // The default profile stops at a relative residual of 1e-8, which leaves the centre
    // node about 1e-10 off for this motion. Newton converges quadratically here, so a
    // tighter residual costs one more iteration and leaves only rounding; nodal forces are
    // of order E = 200, so 1e-12 is about 1e-14 relative.
    fall_n::solve::Profile profile;
    profile.rtol = 1.0e-12;
    profile.atol = 1.0e-12;
    solver.set_profiles({profile});
    REQUIRE(solver.solve());

    BlockResult r;
    const auto& node = D.node(centre);
    const Vec3 u = motion(Vec3(node.coord(0), node.coord(1), node.coord(2)));
    const auto dofs = node.dofs();
    REQUIRE(dofs.size() == 3);
    const PetscScalar* values = nullptr;
    VecGetArrayRead(model.displacement(), &values);
    const Vec3 uh(values[dofs[0]], values[dofs[1]], values[dofs[2]]);
    VecRestoreArrayRead(model.displacement(), &values);
    r.displacement = largest_abs(uh - u) / largest_abs(u);

    const Mat3 I = Mat3::Identity();
    const Mat3 S = second_piola(law, F);
    const Mat3 F_inv = F.inverse();
    const Voigt strain = total ? to_engineering(0.5 * (F.transpose() * F - I))
                               : to_engineering(0.5 * (I - F_inv.transpose() * F_inv));
    const Voigt stress = total ? to_voigt(S) : to_voigt(cauchy(S, F));

    const auto state = model.snapshot();
    REQUIRE(state.elements.size() == 8);
    for (const auto& element : state.elements) {
        REQUIRE(element.points.size() == 8);
        for (const auto& gp : element.points) {
            for (std::size_t c = 0; c < 6; ++c) {
                const auto ci = static_cast<Eigen::Index>(c);
                keep_largest(r.strain, std::abs(gp.strain[c] - strain[ci]));
                keep_largest(r.stress, std::abs(gp.stress[c] - stress[ci]));
            }
        }
    }
    r.strain /= largest_abs(strain);
    r.stress /= largest_abs(stress);
    return r;
}

// The block motion: stretch, shear and a 30 degree rotation about the skew axis.
Mat3 block_gradient()
{
    return skew_rotation(30.0) * general_gradient();
}

} // namespace

// =============================================================================
//  (a) Analytical stresses at the integration points
// =============================================================================

TEST_CASE("hyperelastic stresses at the integration points match uniaxial stress and "
          "simple shear")
{
    SUBCASE("Saint Venant-Kirchhoff, uniaxial stress")
    {
        const State s = svk_uniaxial();
        check_state(Law::svk, s, uniaxial_cauchy(s));
    }
    SUBCASE("Saint Venant-Kirchhoff, simple shear")
    {
        const State s = simple_shear(Law::svk);
        check_state(Law::svk, s, shear_cauchy(s));
    }
    SUBCASE("neo-Hookean, uniaxial stress")
    {
        const State s = nh_uniaxial();
        check_state(Law::neo_hookean, s, uniaxial_cauchy(s));
    }
    SUBCASE("neo-Hookean, simple shear")
    {
        const State s = simple_shear(Law::neo_hookean);
        check_state(Law::neo_hookean, s, shear_cauchy(s));
    }
}

// =============================================================================
//  (b) Total and updated Lagrangian internal forces
// =============================================================================

TEST_CASE("total and updated Lagrangian assemble the same force for a homogeneous motion")
{
    SUBCASE("Saint Venant-Kirchhoff")
    {
        check_forces(Law::svk);
    }
    SUBCASE("neo-Hookean")
    {
        check_forces(Law::neo_hookean);
    }
}

// =============================================================================
//  (c) Rigid rotations
// =============================================================================

TEST_CASE("rigid rotations about a skew axis give no stress and no internal force")
{
    for (const double degrees : {30.0, 90.0}) {
        check_rigid<fall_n::kin::TotalLagrangian>("TL", degrees);
        check_rigid<fall_n::kin::UpdatedLagrangian>("UL", degrees);
    }
}

// =============================================================================
//  (d) Solved block and model state
// =============================================================================

TEST_CASE("total Lagrangian block recovers the homogeneous state and reports E and S")
{
    for (const Law law : {Law::svk, Law::neo_hookean}) {
        const BlockResult r = solve_block<fall_n::kin::TotalLagrangian>(law, block_gradient());
        const std::string prefix = std::string{law_name(law)} + " TL block";
        report(prefix + ", centre node displacement error over |u|", r.displacement, state_tol,
               "exact: homogeneous motion");
        report(prefix + ", model-state strain against Green-Lagrange, largest error over max",
               r.strain, state_tol, "exact: E = (F^T F - I) / 2");
        report(prefix + ", model-state stress against S, largest error over max |S|", r.stress,
               state_tol, law_source(law));
    }
}

TEST_CASE("updated Lagrangian block recovers the homogeneous state and reports e")
{
    for (const Law law : {Law::svk, Law::neo_hookean}) {
        const BlockResult r = solve_block<fall_n::kin::UpdatedLagrangian>(law, block_gradient());
        const std::string prefix = std::string{law_name(law)} + " UL block";
        report(prefix + ", centre node displacement error over |u|", r.displacement, state_tol,
               "exact: homogeneous motion");
        report(prefix + ", model-state strain against Almansi, largest error over max", r.strain,
               state_tol, "exact: e = (I - F^-T F^-1) / 2");
    }
}

// The updated Lagrangian policy stores the Almansi strain, which the law does not take as
// its argument. Model::snapshot reports the stress the element assembles with, sigma,
// from the current configuration (elem::Continuum::reported_stress). Evaluating the law at
// the stored strain would report S(e), neither sigma nor S, and NaN for the neo-Hookean law,
// where 2 e + I is not positive definite for this motion.
TEST_CASE("updated Lagrangian model state reports the Cauchy stress")
{
    for (const Law law : {Law::svk, Law::neo_hookean}) {
        const BlockResult r = solve_block<fall_n::kin::UpdatedLagrangian>(law, block_gradient());
        report(std::string{law_name(law)} +
                   " UL block, model-state stress against sigma, largest error over max |sigma|",
               r.stress, state_tol, law_source(law));
    }
}

// Gauss-point snapshots may be requested without a displacement vector (the two-scale
// consistency test does so). Only the updated Lagrangian stress reads the displacements,
// and that policy refuses a null vector instead of reading through it.
TEST_CASE("stress queries without a displacement vector")
{
    const auto material = make_material(Law::svk);
    fall_n::Domain<3> D;
    build_hex(D, distorted_corners());

    SolidElement<fall_n::kin::TotalLagrangian> tl{&D.cell(0), material};
    CHECK(tl.reported_stress_input(nullptr).size() == 0);
    const fall_n::Element wrapped{tl};
    std::vector<fall_n::elem::PointSnapshot> snapshots;
    CHECK_NOTHROW(snapshots = wrapped.point_snapshots(nullptr));
    CHECK(snapshots.size() == tl.num_points());

    SolidElement<fall_n::kin::UpdatedLagrangian> ul{&D.cell(0), material};
    CHECK_THROWS_KIND(static_cast<void>(ul.reported_stress_input(nullptr)),
                      fall_n::ErrorKind::usage);
}
