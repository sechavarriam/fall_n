// Fracture and cracking of the Ko–Bathe laws against the equations of their source
// [Ko-Bathe2026_NewConcreteMaterialModel]: the bulk response past σ_o = −2f'c, Eq. (10a); the
// crack envelope with its Lode angle and its tensile vertex, Eq. (16); one crack per direction,
// Eq. (17); and the descending tension band with the energy G_f/l_b, Eqs. (22) and (23).

#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/KoBathePlaneStress.hh>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "doctest.h"

#include <cmath>
#include <numbers>
#include <vector>

namespace {

using fall_n::mat::KoBathe3D;
using fall_n::mat::KoBathe3DCrackStabilization;
using fall_n::mat::KoBatheParameters;
using fall_n::mat::KoBathePlaneStress;
using fall_n::mat::Strain;

constexpr double fc = 30.0;  // MPa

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

Eigen::Matrix3d solid_stress(const KoBathe3D& law, const Eigen::Matrix3d& eps)
{
    const auto stress = law.stress(solid_strain(eps));
    Eigen::Matrix3d sigma;
    sigma << stress[0], stress[5], stress[4],
             stress[5], stress[1], stress[3],
             stress[4], stress[3], stress[2];
    return sigma;
}

// Tension band of the source: f_t, ε_TP = f_t/(K_e + 4G_e/3) and ε_TU = 2G_f/(f_t·l_b).
struct Band {
    double ft, eps_tp, eps_tu;
    explicit Band(const KoBatheParameters& p)
        : ft{p.tp * p.fc}
        , eps_tp{ft / (p.Ke + 4.0 / 3.0 * p.Ge)}
        , eps_tu{2.0 * p.Gf / (ft * p.lb)}
    {}
    [[nodiscard]] double stress(double e) const { return ft * (eps_tu - e) / (eps_tu - eps_tp); }
};

// Crack envelope g(σ_o, τ_o, θ) of Eq. (16), written here from the source.
double envelope(const KoBatheParameters& p, double sigma_o, double tau_o, double theta)
{
    const double ratio = p.tp - sigma_o / p.fc;
    const double e = 0.670551 * std::pow(ratio, 0.133);
    const double c = std::cos(theta);
    const double a = 4.0 * (1.0 - e * e) * c * c;
    const double w = (a + (2.0 * e - 1.0) * (2.0 * e - 1.0))
                   / (2.0 * (1.0 - e * e) * c
                      + (2.0 * e - 1.0) * std::sqrt(a + 5.0 * e * e - 4.0 * e));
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

}  // namespace

TEST_CASE("the bulk moduli are continuous where sigma_o passes -2 f'c") {
    // Both branches of K_s in Eq. (10a) give K_e/(1 + 2^(b−1)·A) at −σ_o/f'c = 2. Past it K_c is
    // the slope dσ_o/dε_v of the secant law ε_v = σ_o/K_s(σ_o).
    for (const double strength : {21.0, 30.0, 45.0}) {
        const KoBatheParameters p{strength};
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

TEST_CASE("the pressure of the 3D law grows without a kink past -2 f'c") {
    // Equal triaxial compression in small committed steps. No step may change the slope of the
    // pressure by more than a small fraction of K_e.
    KoBathe3D law{fc, KoBathe3DCrackStabilization::paper()};
    const double Ke = law.parameters().Ke;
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

TEST_CASE("the plane law cracks at the envelope of its Lode angle") {
    const KoBatheParameters p{fc};
    for (const int num_tensions : {1, 2}) {
        // One tension: ε = (e, −ν e, 0) keeps σ_yy ≈ 0. Two tensions: ε = (e, e, 0).
        KoBathePlaneStress law{fc};
        const double ratio = num_tensions == 1 ? -p.nu : 1.0;
        double reached = 0.0;  // largest stress before the crack
        for (int i = 1; i <= 4000 && law.state().num_cracks == 0; ++i) {
            const double e = i * 1.0e-7;
            const Strain<3> strain = plane_strain({e, ratio * e, 0.0});
            const double sigma = law.stress(strain)[0];
            law.commit(strain);
            if (law.state().num_cracks == 0) {
                reached = sigma;
            }
        }
        const double onset = onset_stress(p, num_tensions);
        INFO(num_tensions << " tensions, onset/f_t " << onset / (p.tp * p.fc) << ", reached/f_t "
             << reached / (p.tp * p.fc));
        CHECK(law.state().num_cracks > 0);
        CHECK(reached == doctest::Approx(onset).epsilon(0.02));
    }
}

TEST_CASE("equal triaxial tension past f_t opens a crack") {
    // τ_o = 0 on this path, so only the vertex of the envelope at σ_o = f_t can fire.
    KoBathe3D law{fc, KoBathe3DCrackStabilization::constant_slope()};
    const KoBatheParameters& p = law.parameters();
    const double e_vertex = p.tp * p.fc / (3.0 * p.Ke);
    law.commit(solid_strain(0.95 * e_vertex * Eigen::Matrix3d::Identity()));
    CHECK(law.state().num_cracks == 0);
    law.commit(solid_strain(1.05 * e_vertex * Eigen::Matrix3d::Identity()));
    CHECK(law.state().num_cracks > 0);
}
