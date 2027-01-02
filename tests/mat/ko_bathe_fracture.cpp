// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Fracture and cracking of the Ko–Bathe laws against the equations of their source
// [Ko-Bathe2026_NewConcreteMaterialModel]: the bulk response past σ_o = −2f'c, Eq. (10a); the
// crack envelope with its Lode angle and its tensile vertex, Eq. (16); one crack per direction,
// Eq. (17); and the descending tension band with the energy G_f/l_b, Eqs. (22) and (23). The plane
// cases run the 3D law condensed to plane stress.

#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/KoBathePlaneStress.hh>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "doctest.h"
#include "law_point.hh"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

namespace {

using fall_n::mat::KoBathe3D;
using fall_n::mat::KoBatheParameters;
using fall_n::mat::KoBathePlaneStress;
using fall_n::mat::Strain;
using fall_n::mat::Stress;

constexpr double fc = 30.0; // MPa

Strain<3> plane_strain(const Eigen::Vector3d& eps)
{
    Strain<3> strain;
    strain.set_components(eps);
    return strain;
}

// Voigt strain with engineering shears of a symmetric strain tensor.
Strain<6> solid_strain(const Eigen::Matrix3d& eps)
{
    Eigen::Matrix<double, 6, 1> voigt;
    voigt << eps(0, 0), eps(1, 1), eps(2, 2), 2.0 * eps(1, 2), 2.0 * eps(0, 2), 2.0 * eps(0, 1);
    Strain<6> strain;
    strain.set_components(voigt);
    return strain;
}

Eigen::Matrix3d solid_stress(const fall_n::test::LawPoint<KoBathe3D>& law,
                             const Eigen::Matrix3d& eps)
{
    const auto stress = law.stress(solid_strain(eps));
    Eigen::Matrix3d sigma;
    // clang-format off: one matrix row per line
    sigma << stress[0], stress[5], stress[4],
             stress[5], stress[1], stress[3],
             stress[4], stress[3], stress[2];
    // clang-format on
    return sigma;
}

// Tension band of the source: f_t, ε_TP = f_t/(K_e + 4G_e/3) and ε_TU = 2G_f/(f_t·l_b).
struct Band {
    double ft, eps_tp, eps_tu;
    explicit Band(const KoBatheParameters& p)
        : ft{p.tp * p.fc}, eps_tp{ft / (p.Ke + 4.0 / 3.0 * p.Ge)}, eps_tu{2.0 * p.Gf / (ft * p.lb)}
    {
    }
    [[nodiscard]] double stress(double e) const { return ft * (eps_tu - e) / (eps_tu - eps_tp); }
};

// Crack envelope g(σ_o, τ_o, θ) of Eq. (16), written here from the source.
double envelope(const KoBatheParameters& p, double sigma_o, double tau_o, double theta)
{
    const double ratio = p.tp - sigma_o / p.fc;
    const double e = 0.670551 * std::pow(ratio, 0.133);
    const double c = std::cos(theta);
    const double a = 4.0 * (1.0 - e * e) * c * c;
    const double w =
        (a + (2.0 * e - 1.0) * (2.0 * e - 1.0)) /
        (2.0 * (1.0 - e * e) * c + (2.0 * e - 1.0) * std::sqrt(a + 5.0 * e * e - 4.0 * e));
    return tau_o - 0.944 * p.fc / w * std::pow(ratio, 0.724);
}

// Stress s at which envelope() vanishes for the principal stresses (s, 0, 0) or (s, s, 0).
double onset_stress(const KoBatheParameters& p, int num_tensions)
{
    const double theta = num_tensions == 1 ? 0.0 : std::numbers::pi / 3.0;
    double lo = 0.1 * p.tp * p.fc;
    double hi = (num_tensions == 1 ? 2.9 : 1.49) * p.tp * p.fc;
    for (int i = 0; i < 200; ++i) {
        const double s = 0.5 * (lo + hi);
        const double g = envelope(p, num_tensions * s / 3.0, std::numbers::sqrt2 / 3.0 * s, theta);
        (g > 0.0 ? hi : lo) = s;
    }
    return 0.5 * (lo + hi);
}

} // namespace

TEST_CASE("the bulk moduli are continuous where sigma_o passes -2 f'c")
{
    // Both branches of K_s in Eq. (10a) give K_e/(1 + 2^(b−1)·A) at −σ_o/f'c = 2. Past it K_c is
    // the slope dσ_o/dε_v of the secant law ε_v = σ_o/K_s(σ_o).
    for (const double strength : {21.0, 30.0, 45.0}) {
        const KoBatheParameters p{{.fc_MPa = strength}};
        const double at_two = p.Ke / (1.0 + std::pow(2.0, p.b - 1.0) * p.A);
        const double below = p.fracture_moduli(-2.0 * (1.0 - 1.0e-9) * strength, 0.0).Ks;
        const double above = p.fracture_moduli(-2.0 * (1.0 + 1.0e-9) * strength, 0.0).Ks;
        INFO("f'c = " << strength << " MPa");
        CHECK(below == doctest::Approx(at_two).epsilon(1.0e-7));
        CHECK(above == doctest::Approx(at_two).epsilon(1.0e-7));
        for (const double ratio : {0.5, 1.5, 2.5, 4.0}) {
            const double h = 1.0e-5 * strength;
            const double sigma_o = -ratio * strength;
            const auto volumetric = [&p](double s) { return s / p.fracture_moduli(s, 0.0).Ks; };
            const double slope = 2.0 * h / (volumetric(sigma_o + h) - volumetric(sigma_o - h));
            CHECK(p.fracture_moduli(sigma_o, 0.0).Kc == doctest::Approx(slope).epsilon(1.0e-6));
        }
    }
}

TEST_CASE("the pressure of the 3D law grows without a kink past -2 f'c")
{
    // Equal triaxial compression in small committed steps. No step may change the slope of the
    // pressure by more than a small fraction of K_e.
    fall_n::test::LawPoint law{KoBathe3D{fc, fall_n::mat::KoBathe3DOptions::paper()}};
    const double Ke = law.law().parameters().Ke;
    constexpr double de = 5.0e-6;

    double pressure = 0.0;
    double slope = 0.0;
    double kink = 0.0;
    int step = 0;
    while (pressure < 3.0 * fc && step < 20000) {
        ++step;
        const Eigen::Matrix3d eps = -step * de * Eigen::Matrix3d::Identity();
        const double next = -solid_stress(law, eps).trace() / 3.0;
        const double next_slope = (next - pressure) / (3.0 * de * Ke);
        if (pressure > 1.5 * fc) {
            kink = std::max(kink, std::abs(next_slope - slope));
        }
        pressure = next;
        slope = next_slope;
        law.commit(solid_strain(eps));
    }
    INFO("steps " << step << ", pressure/f'c " << pressure / fc << ", largest change of the slope "
                  << kink << " K_e");
    CHECK(pressure >= 3.0 * fc);
    CHECK(kink < 0.01);
}

TEST_CASE("an open crack sheds its stress along the tension band")
{
    // Plane strain state (e, 0, 0) past the end of the band, in plane stress. The crack forms at
    // f_t and the stress follows the line from f_t at ε_TP to zero at ε_TU, moved by the strain at
    // which the crack forms: in plane stress it is f_t·(1 − ν²)/E and not ε_TP.
    fall_n::test::LawPoint law{KoBathePlaneStress{fc}};
    const Band band{law.law().parameters()};
    constexpr int num_steps = 2000;
    const double de = 1.5 * band.eps_tu / num_steps;

    double largest = 0.0;
    double energy = 0.0; // ∫σ de from zero to ε_TU
    double worst = 0.0;  // largest distance to the band, relative to f_t
    double previous = 0.0;
    double residual = 0.0; // largest stress past ε_TU
    for (int i = 1; i <= num_steps; ++i) {
        const double e = i * de;
        const Strain<3> strain = plane_strain({e, 0.0, 0.0});
        const double sigma = law.stress(strain)[0];
        law.commit(strain);
        largest = std::max(largest, sigma);
        if (e < band.eps_tu) {
            energy += 0.5 * (sigma + previous) * de;
            if (law.variables().solid.num_cracks > 0) {
                worst = std::max(worst, std::abs(sigma - band.stress(e)) / band.ft);
            }
        } else if (e > 1.05 * band.eps_tu) {
            residual = std::max(residual, sigma);
        }
        previous = sigma;
    }
    const double released = law.law().parameters().Gf / law.law().parameters().lb;
    INFO("largest stress/f_t " << largest / band.ft << ", worst distance/f_t " << worst
                               << ", residual/f_t " << residual / band.ft << ", energy/(G_f/l_b) "
                               << energy / released);
    CHECK(law.variables().solid.num_cracks == 1);
    CHECK(largest == doctest::Approx(band.ft).epsilon(0.01));
    CHECK(worst < 0.08);
    CHECK(residual < 1.0e-3 * band.ft);
    CHECK(energy == doctest::Approx(released).epsilon(0.05));
}

TEST_CASE("an open crack unloads along the secant to the origin")
{
    fall_n::test::LawPoint law{KoBathePlaneStress{fc}};
    const Band band{law.law().parameters()};
    const double e = 0.5 * (band.eps_tp + band.eps_tu);
    for (int i = 1; i <= 200; ++i) {
        law.commit(plane_strain({e * i / 200.0, 0.0, 0.0}));
    }
    REQUIRE(law.variables().solid.num_cracks == 1);
    const double sigma = law.stress(plane_strain({e, 0.0, 0.0}))[0];
    CHECK(sigma == doctest::Approx(band.stress(e)).epsilon(0.05));
    for (const double fraction : {0.75, 0.5, 0.1}) {
        const double unloaded = law.stress(plane_strain({fraction * e, 0.0, 0.0}))[0];
        CHECK(unloaded == doctest::Approx(fraction * sigma).epsilon(0.02));
    }
}

TEST_CASE("the crack envelope is the one of the source and ends at its vertex")
{
    const KoBatheParameters p{{.fc_MPa = fc}};
    const double ft = p.tp * p.fc;
    for (const double sigma_o : {-1.5 * fc, -0.3 * fc, 0.0, 0.3 * ft, 0.9 * ft}) {
        for (const double theta : {0.0, 0.4, std::numbers::pi / 3.0}) {
            const double tau_o = 0.2 * fc;
            CHECK(p.crack_function(sigma_o, tau_o, std::cos(3.0 * theta)) ==
                  doctest::Approx(envelope(p, sigma_o, tau_o, theta)).epsilon(1.0e-12));
        }
    }
    // One tension reaches it at 1.21·f_t and two equal tensions at 1.17·f_t.
    CHECK(onset_stress(p, 1) == doctest::Approx(1.21 * ft).epsilon(0.005));
    CHECK(onset_stress(p, 2) == doctest::Approx(1.17 * ft).epsilon(0.005));
    // Past σ_o = f_t every stress cracks, and g is continuous there.
    CHECK(p.crack_function(1.001 * ft, 0.0, 0.0) > 0.0);
    CHECK(p.crack_function((1.0 - 1.0e-12) * ft, 0.1, 1.0) ==
          doctest::Approx(p.crack_function((1.0 + 1.0e-12) * ft, 0.1, 1.0)).epsilon(1.0e-5));
}

TEST_CASE("equal triaxial tension past f_t opens a crack")
{
    fall_n::test::LawPoint law{KoBathe3D{fc}};
    const KoBatheParameters& p = law.law().parameters();
    const double e_vertex = p.tp * p.fc / (3.0 * p.Ke);
    law.commit(solid_strain(0.95 * e_vertex * Eigen::Matrix3d::Identity()));
    CHECK(law.variables().num_cracks == 0);
    law.commit(solid_strain(1.05 * e_vertex * Eigen::Matrix3d::Identity()));
    CHECK(law.variables().num_cracks > 0);
}

TEST_CASE("tension along one direction opens one crack")
{
    SUBCASE("plane law")
    {
        for (const double degrees : {0.0, 17.0, 45.0, 71.0}) {
            const double angle = degrees * std::numbers::pi / 180.0;
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            fall_n::test::LawPoint law{KoBathePlaneStress{fc}};
            const Band band{law.law().parameters()};
            for (int i = 1; i <= 200; ++i) {
                const double e = 1.2 * band.eps_tu * i / 200.0;
                law.commit(plane_strain({e * c * c, e * s * s, 2.0 * e * c * s}));
            }
            INFO("direction " << degrees << " deg");
            CHECK(law.variables().solid.num_cracks == 1);
        }
    }
    SUBCASE("3D law")
    {
        for (const auto& policy :
             {fall_n::mat::KoBathe3DOptions{}, fall_n::mat::KoBathe3DOptions::paper()}) {
            for (const Eigen::Vector3d& direction :
                 {Eigen::Vector3d{1.0, 0.0, 0.0}, Eigen::Vector3d{1.0, 2.0, 3.0},
                  Eigen::Vector3d{-2.0, 0.3, 1.0}}) {
                const Eigen::Vector3d n = direction.normalized();
                fall_n::test::LawPoint law{KoBathe3D{fc, policy}};
                const Band band{law.law().parameters()};
                for (int i = 1; i <= 200; ++i) {
                    const double e = 1.2 * band.eps_tu * i / 200.0;
                    law.commit(solid_strain(e * n * n.transpose()));
                }
                INFO("direction " << direction.transpose() << ", eta_N "
                                  << policy.stabilization.eta_N);
                CHECK(law.variables().num_cracks == 1);
                CHECK(std::abs(law.variables().crack_normals[0].dot(n)) > 1.0 - 1.0e-8);
            }
        }
    }
}

TEST_CASE("the cracked 3D response does not depend on the axes")
{
    // Tension along the first axis past the band, then tension along the second one, in the
    // reference axes and in axes rotated by R. An objective law gives σ(R·ε·Rᵀ) = R·σ(ε)·Rᵀ.
    const Eigen::Matrix3d R = (Eigen::AngleAxisd(0.7, Eigen::Vector3d::UnitZ()) *
                               Eigen::AngleAxisd(-0.4, Eigen::Vector3d::UnitX()) *
                               Eigen::AngleAxisd(1.1, Eigen::Vector3d::UnitY()))
                                  .toRotationMatrix();
    for (const auto& policy :
         {fall_n::mat::KoBathe3DOptions{}, fall_n::mat::KoBathe3DOptions::paper()}) {
        fall_n::test::LawPoint reference{KoBathe3D{fc, policy}};
        fall_n::test::LawPoint rotated{KoBathe3D{fc, policy}};
        const Band band{reference.law().parameters()};
        double worst = 0.0;
        for (int i = 1; i <= 400; ++i) {
            const double first = 1.2 * band.eps_tu * std::min(i, 200) / 200.0;
            const double second = 1.2 * band.eps_tu * std::max(i - 200, 0) / 200.0;
            const Eigen::Matrix3d eps = Eigen::Vector3d{first, second, 0.2 * second}.asDiagonal();
            const Eigen::Matrix3d eps_rotated = R * eps * R.transpose();
            const Eigen::Matrix3d sigma = solid_stress(reference, eps);
            const Eigen::Matrix3d sigma_rotated = solid_stress(rotated, eps_rotated);
            worst = std::max(worst, (sigma_rotated - R * sigma * R.transpose()).norm() / band.ft);
            reference.commit(solid_strain(eps));
            rotated.commit(solid_strain(eps_rotated));
        }
        INFO("eta_N " << policy.stabilization.eta_N << ", worst difference/f_t " << worst
                      << ", cracks " << reference.variables().num_cracks << " and "
                      << rotated.variables().num_cracks);
        CHECK(reference.variables().num_cracks == rotated.variables().num_cracks);
        CHECK(worst < 1.0e-6);
    }
}

TEST_CASE("a second crack of the 3D law opens across the largest tension left")
{
    // Crack 1 opens along x. Then ε_yy and ε_zz grow with ε_yy = 2ε_zz, so the largest stress
    // in the plane of crack 1 acts along y and crack 2 is normal to y.
    fall_n::test::LawPoint law{KoBathe3D{fc, fall_n::mat::KoBathe3DOptions::paper()}};
    const Band band{law.law().parameters()};
    Eigen::Vector3d eps = Eigen::Vector3d::Zero();
    for (int i = 1; i <= 100; ++i) {
        eps[0] = 1.2 * band.eps_tu * i / 100.0;
        law.commit(solid_strain(eps.asDiagonal()));
    }
    REQUIRE(law.variables().num_cracks == 1);
    double carried = 0.0; // largest σ_yy before crack 2
    for (int i = 1; i <= 400 && law.variables().num_cracks == 1; ++i) {
        eps[1] = band.eps_tu * i / 400.0;
        eps[2] = 0.5 * eps[1];
        const Eigen::Matrix3d sigma = solid_stress(law, eps.asDiagonal());
        law.commit(solid_strain(eps.asDiagonal()));
        if (law.variables().num_cracks == 1) {
            carried = std::max(carried, sigma(1, 1));
        }
    }
    REQUIRE(law.variables().num_cracks == 2);
    CHECK(std::abs(law.variables().crack_normals[1][1]) == doctest::Approx(1.0).epsilon(1.0e-10));
    CHECK(carried == doctest::Approx(band.ft).epsilon(0.02));
}

namespace {

// A point with two orthogonal cracks: the first one normal to x, opened a little, and the second
// one normal to z, opened far, with some shear across both.
struct TwoCracks {
    fall_n::test::LawPoint<KoBathe3D> law{KoBathe3D{fc}};
    Eigen::Matrix3d eps = Eigen::Matrix3d::Zero();

    TwoCracks()
    {
        const Band band{law.law().parameters()};
        for (int i = 1; i <= 100; ++i) {
            eps(0, 0) = band.eps_tu * i / 100.0;
            law.commit(solid_strain(eps));
        }
        for (int i = 1; i <= 100; ++i) {
            eps(2, 2) = 3.0 * band.eps_tu * i / 100.0;
            law.commit(solid_strain(eps));
        }
        for (int i = 1; i <= 20; ++i) {
            eps(0, 1) = eps(1, 0) = 2.0e-4 * i / 20.0;
            eps(0, 2) = eps(2, 0) = 1.5e-4 * i / 20.0;
            law.commit(solid_strain(eps));
        }
    }
};

} // namespace

TEST_CASE("the stress is continuous where one crack of a point with two closes")
{
    // The strain along x sweeps the first crack through its closure while the second one stays
    // wide open. The opening of the second crack compresses the plane of the first one through
    // the lateral contraction of the concrete, so the first crack closes while the concrete
    // without cracks would still pull on its plane. A law that opens each crack by that pull,
    // one crack after the other, jumps there.
    TwoCracks point;
    REQUIRE(point.law.variables().num_cracks == 2);
    const auto& par = point.law.law().parameters();
    const double stiffness = par.Ke + 4.0 / 3.0 * par.Ge;
    constexpr int n = 4000;
    const double from = point.eps(0, 0);
    const double to = -2.0e-4;
    double worst = 0.0;
    Eigen::Matrix3d eps = point.eps;
    Eigen::Matrix3d previous = solid_stress(point.law, eps);
    for (int k = 1; k <= n; ++k) {
        eps(0, 0) = from + (to - from) * k / n;
        const Eigen::Matrix3d sigma = solid_stress(point.law, eps);
        worst = std::max(worst, (sigma - previous).norm());
        previous = sigma;
    }
    const double elastic = stiffness * std::abs(to - from) / n;
    INFO("largest |dσ|/(E_0·|dε|) " << worst / elastic);
    CHECK(worst < 2.0 * elastic);
}

TEST_CASE("the cracks of a point do not depend on the order in which they formed")
{
    // The same two cracks with their places exchanged in the state give the same stress.
    TwoCracks point;
    auto state = point.law.variables();
    REQUIRE(state.num_cracks == 2);
    auto exchanged = state;
    std::swap(exchanged.crack_normals[0], exchanged.crack_normals[1]);
    std::swap(exchanged.crack_strain[0], exchanged.crack_strain[1]);
    std::swap(exchanged.crack_strain_max[0], exchanged.crack_strain_max[1]);
    std::swap(exchanged.crack_closed[0], exchanged.crack_closed[1]);
    std::swap(exchanged.anchor_stress[0], exchanged.anchor_stress[1]);
    std::swap(exchanged.anchor_strain[0], exchanged.anchor_strain[1]);
    const Band band{point.law.law().parameters()};
    double worst = 0.0;
    for (int k = 0; k <= 200; ++k) {
        Eigen::Matrix3d eps = point.eps;
        eps(0, 0) += (-2.0e-4 - point.eps(0, 0)) * k / 200.0;
        eps(2, 2) *= 1.0 - 0.004 * k;
        const auto strain = solid_strain(eps);
        const auto first = fall_n::test::respond(point.law.law(), strain, state).stress;
        const auto second = fall_n::test::respond(point.law.law(), strain, exchanged).stress;
        worst = std::max(worst, (first.components() - second.components()).norm());
    }
    INFO("largest difference/f_t " << worst / band.ft);
    CHECK(worst < 1.0e-9 * band.ft);
}

TEST_CASE("the shear across a crack follows its opening as it closes")
{
    // One crack normal to x, opened to twice ε_TU and then sheared. As the normal strain comes
    // back, the shear stress rises with the closure, over the whole way and not in a window
    // around it: over 1/4000 of the way the stress stays below a multiple of the initial
    // stiffness, and once closed the crack carries the shear that further compression leaves.
    fall_n::test::LawPoint law{KoBathe3D{fc}};
    const Band band{law.law().parameters()};
    const auto& par = law.law().parameters();
    const double stiffness = par.Ke + 4.0 / 3.0 * par.Ge;
    Eigen::Matrix3d eps = Eigen::Matrix3d::Zero();
    for (int i = 1; i <= 200; ++i) {
        eps(0, 0) = 2.0 * band.eps_tu * i / 200.0;
        law.commit(solid_strain(eps));
    }
    constexpr double gamma = 1.0e-3;
    for (int i = 1; i <= 50; ++i) {
        eps(0, 1) = eps(1, 0) = 0.5 * gamma * i / 50.0;
        law.commit(solid_strain(eps));
    }
    REQUIRE(law.variables().num_cracks == 1);
    const double open = solid_stress(law, eps)(0, 1);
    constexpr int n = 4000;
    const double from = eps(0, 0);
    const double to = -1.0e-4;
    double worst = 0.0;
    Eigen::Matrix3d previous = solid_stress(law, eps);
    for (int k = 1; k <= n; ++k) {
        eps(0, 0) = from + (to - from) * k / n;
        const Eigen::Matrix3d sigma = solid_stress(law, eps);
        worst = std::max(worst, (sigma - previous).norm());
        previous = sigma;
    }
    const double elastic = stiffness * std::abs(to - from) / n;
    const double closed = previous(0, 1);
    eps(0, 0) = 2.0 * to;
    const double compressed = solid_stress(law, eps)(0, 1);
    INFO("shear open " << open << " MPa, closed " << closed << " MPa, compressed " << compressed
                       << " MPa, largest |dσ|/(E_0·|dε|) " << worst / elastic);
    CHECK(open < 0.75 * closed);
    CHECK(closed == doctest::Approx(compressed).epsilon(0.02));
    CHECK(worst < 2.0 * elastic);
}

TEST_CASE("the return of a cracked point settles however slowly it contracts")
{
    // Three steps that the law accepts. At the last one the repeated return contracts by about
    // 0.7 per pass and needs more than 50 passes from the state that it leaves, so a short limit
    // refuses the accepted strain and every later query of that point.
    const std::vector<Eigen::Vector<double, 6>> path{
        {-0.0017151973254071744, -0.0015282430670564766, -0.0019562607385291493,
         0.00073718721417053606, 0.0024435531460098186, -0.0017070918682067534},
        {-0.00033058839918950322, -0.002752832795710221, -0.0017476555085303206,
         0.00254780244069965, 0.0047802366073487175, -0.00079217517075448},
        {0.0010876151905934376, -0.0030164423570521745, -0.0018609473443010115,
         0.0034905077435688548, 0.0063998109907870207, -0.00050382463677158006}};
    fall_n::test::LawPoint law{KoBathe3D{fc}};
    Strain<6> strain;
    for (const auto& eps : path) {
        strain.set_components(eps);
        CAPTURE(eps.transpose());
        CHECK_NOTHROW(static_cast<void>(law.stress(strain)));
        law.commit(strain);
        Stress<6> accepted;
        CHECK_NOTHROW(accepted = law.stress(strain));
        CHECK(accepted.components().allFinite());
    }
    CHECK(law.variables().num_cracks == 1);
}

TEST_CASE("a cracked point that flows keeps flowing as its step continues")
{
    // Compression with lateral expansion and shear. The second step opens a crack and the third
    // flows on the bulk surface with that crack open. The fourth continues the third by 5 % along
    // its direction. The multipliers of a step are those of one return from the state that starts
    // it, so the third step leaves the point on the surface and the continuation flows in
    // proportion. A return that adds up the multipliers of its passes keeps the flow of a pass
    // that a later one relieves: the point ends inside the surface and the continuation does not
    // flow.
    const std::vector<Eigen::Vector<double, 6>> path{{5.0e-4, 5.0e-4, -2.0e-3, 0.0, 1.0e-3, 0.0},
                                                     {7.1e-4, 5.3e-4, -2.24e-3, 0.0, 1.18e-3, 0.0},
                                                     {7.8e-4, 5.4e-4, -2.32e-3, 0.0, 1.24e-3, 0.0}};
    fall_n::test::LawPoint law{KoBathe3D{fc}};
    Strain<6> strain;
    strain.set_components(path[0]);
    law.commit(strain);
    strain.set_components(path[1]);
    law.commit(strain);
    REQUIRE(law.variables().num_cracks == 1);
    const double before = law.variables().ep1;
    strain.set_components(path[2]);
    law.commit(strain);
    const double after = law.variables().ep1;
    REQUIRE(after > before);

    constexpr double share = 0.05;
    const Eigen::Vector<double, 6> continued = path[2] + share * (path[2] - path[1]);
    strain.set_components(continued);
    law.commit(strain);
    const double grown = (law.variables().ep1 - after) / (after - before);
    INFO("growth of ep1 in the continuation over that of the step "
         << grown << ", share of the step " << share);
    CHECK(law.variables().num_cracks == 1);
    CHECK(grown > 0.6 * share);
    CHECK(grown < 1.4 * share);
}
