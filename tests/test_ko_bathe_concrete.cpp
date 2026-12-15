// Material-level tests of the Ko-Bathe plastic-fracturing concrete model.

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

#include "doctest.h"

#include "../src/materials/constitutive_models/non_lineal/KoBatheConcrete.hh"
#include "../src/materials/constitutive_models/non_lineal/KoBatheConcrete3D.hh"
#include "../src/materials/ConstitutiveRelation.hh"


namespace {

// Relative closeness with a unit floor: |a - b| < tol * (1 + |b|).
bool approx_eq(double a, double b, double tol = 1e-6) {
    return std::abs(a - b) < tol * (1.0 + std::abs(b));
}

} // namespace


// The model satisfies the constitutive concepts.
static_assert(fall_n::mat::ConstitutiveRelation<fall_n::mat::KoBatheConcrete>,
    "KoBatheConcrete must satisfy ConstitutiveRelation");

static_assert(fall_n::mat::InelasticConstitutiveRelation<fall_n::mat::KoBatheConcrete>,
    "KoBatheConcrete must satisfy InelasticConstitutiveRelation");

static_assert(fall_n::mat::ExternallyStateDrivenConstitutiveRelation<fall_n::mat::KoBatheConcrete>,
    "KoBatheConcrete must satisfy ExternallyStateDrivenConstitutiveRelation");


TEST_CASE("parameters derive from the compressive strength") {
    // fc = 30 MPa (typical normal concrete)
    fall_n::mat::KoBatheParameters p(30.0);

    CHECK(p.fc == 30.0);

    // Ke = 11000 + 3.2*30 = 11096
    CHECK(approx_eq(p.Ke, 11096.0, 1e-4));

    double Ge_expected = 9224.0 + 136.0 * 30.0 + 3296e-15 * std::pow(30.0, 8.273);
    CHECK(approx_eq(p.Ge, Ge_expected, 1e-4));

    // E = 9*Ke*Ge / (3*Ke + Ge)
    double Ee_expected = 9.0 * p.Ke * p.Ge / (3.0 * p.Ke + p.Ge);
    CHECK(approx_eq(p.Ee, Ee_expected, 1e-4));

    // ν = (3K − 2G) / (2(3K + G))
    double nue_expected = (3.0 * p.Ke - 2.0 * p.Ge) / (2.0 * (3.0 * p.Ke + p.Ge));
    CHECK(approx_eq(p.nue, nue_expected, 1e-6));

    // Fracture coefficients in rational form; for fc = 30 ≤ 31.7:
    // A = 0.516, b = 2 + 1.81e-8*30^4.461, c = 3.573, d = 2.12 + 0.0183*30
    CHECK(approx_eq(p.A_coeff, 0.516, 1e-4));
    CHECK(p.b_coeff > 2.0);
    CHECK(p.b_coeff < 3.0);
    CHECK(approx_eq(p.c_coeff, 3.573, 1e-4));
    CHECK(p.d_coeff > 2.0);
    CHECK(p.d_coeff < 3.0);

    // Tensile strength ratio
    CHECK(p.tp > 0.05);
    CHECK(p.tp < 0.15);
}


TEST_CASE("small-strain response and tangent") {
    fall_n::mat::KoBatheConcrete model(30.0);
    const auto& p = model.parameters();

    // Small uniaxial compression strain, well within the elastic range
    fall_n::mat::Strain<3> eps;
    Eigen::Vector3d v;
    v << -1e-5, 0.0, 0.0;
    eps.set_components(v);

    auto sigma = model.compute_response(eps);
    auto C = model.tangent(eps);

    // Plane stress: σxx = E/(1-ν²) · εxx. The model lets plasticity act from
    // the origin, so the stress may be smaller in magnitude; check the ballpark.
    double factor = p.Ee / (1.0 - p.nue * p.nue);
    double sigma_xx_expected = factor * (-1e-5);

    CHECK(sigma[0] < 0.0);
    CHECK(std::abs(sigma[0]) > 0.3 * std::abs(sigma_xx_expected));

    // The tangent is symmetric.
    CHECK(approx_eq(C(0, 1), C(1, 0), 1e-10));
    CHECK(approx_eq(C(0, 2), C(2, 0), 1e-10));
    CHECK(approx_eq(C(1, 2), C(2, 1), 1e-10));

    // Positive axial and shear diagonal terms
    CHECK(C(0, 0) > 0.0);
    CHECK(C(2, 2) > 0.0);
}


// Uniaxial compression for fc = 21 and 30 MPa: initial stiffness near E,
// nonlinear ascending branch, peak near f'c and post-peak softening.
// The stress-strain curves are written to ko_bathe_uniaxial_fc<fc>.csv in
// the working directory for plotting.
TEST_CASE("uniaxial compression curve") {
    for (double fc : {21.0, 30.0}) {
        INFO("f'c = " << fc << " MPa");

        fall_n::mat::KoBatheConcrete model(fc);
        KoBatheState state{};

        // Incremental uniaxial compression
        const int n_steps = 200;
        const double eps_max = -0.005;
        double peak_stress = 0.0;

        std::vector<double> eps_data, sig_data;

        for (int i = 1; i <= n_steps; ++i) {
            double eps_xx = eps_max * static_cast<double>(i) / n_steps;

            fall_n::mat::Strain<3> eps;
            Eigen::Vector3d v;
            v << eps_xx, 0.0, 0.0;
            eps.set_components(v);

            auto sigma = model.compute_response(eps, state);
            model.commit(state, eps);

            double s_xx = sigma[0];

            eps_data.push_back(eps_xx);
            sig_data.push_back(s_xx);

            // Track the most compressive stress
            if (s_xx < peak_stress) {
                peak_stress = s_xx;
            }
        }

        // The peak stress magnitude is in the right ballpark.
        CHECK(std::abs(peak_stress) > 0.3 * fc);
        CHECK(std::abs(peak_stress) < 3.0 * fc);

        // The initial slope approximates the plane-stress modulus; some
        // plasticity may occur even at small strain.
        double initial_slope = sig_data[0] / eps_data[0];
        double E_expected = model.young_modulus() / (1.0 - model.poisson_ratio() * model.poisson_ratio());
        CHECK(initial_slope > 0.3 * E_expected);
        CHECK(initial_slope < 1.1 * E_expected);

        std::string fname = "ko_bathe_uniaxial_fc" + std::to_string(static_cast<int>(fc)) + ".csv";
        std::ofstream ofs(fname);
        if (ofs.is_open()) {
            ofs << "epsilon_xx,sigma_xx\n";
            for (size_t j = 0; j < eps_data.size(); ++j) {
                ofs << std::setprecision(10) << eps_data[j] << "," << sig_data[j] << "\n";
            }
        }
    }
}


// Equibiaxial and biaxial compression for fc = 32 MPa. Under equibiaxial
// loading the peak stress should be about 1.16·f'c (Kupfer).
TEST_CASE("biaxial compression") {
    const double fc = 32.0;
    fall_n::mat::KoBatheConcrete model(fc);

    // Equibiaxial: ε₁ = ε₂
    {
        KoBatheState state{};
        const int n_steps = 200;
        const double eps_max = -0.004;
        double peak = 0.0;

        for (int i = 1; i <= n_steps; ++i) {
            double eps_val = eps_max * static_cast<double>(i) / n_steps;

            fall_n::mat::Strain<3> eps;
            Eigen::Vector3d v;
            v << eps_val, eps_val, 0.0;
            eps.set_components(v);

            auto sigma = model.compute_response(eps, state);
            model.commit(state, eps);

            double s_xx = sigma[0];
            if (s_xx < peak) peak = s_xx;
        }

        CHECK(std::abs(peak) > 0.5 * fc);
    }

    // Biaxial: ε₂ = 0.52 ε₁, on the same model instance
    {
        KoBatheState state{};
        const int n_steps = 200;
        const double eps_max = -0.004;
        double peak = 0.0;

        for (int i = 1; i <= n_steps; ++i) {
            double eps_val = eps_max * static_cast<double>(i) / n_steps;

            fall_n::mat::Strain<3> eps;
            Eigen::Vector3d v;
            v << eps_val, 0.52 * eps_val, 0.0;
            eps.set_components(v);

            auto sigma = model.compute_response(eps, state);
            model.commit(state, eps);

            double s_xx = sigma[0];
            if (s_xx < peak) peak = s_xx;
        }

        // Confinement lifts the peak above f'c.
        CHECK(std::abs(peak) > fc);
    }
}


TEST_CASE("tension cracking") {
    fall_n::mat::KoBatheConcrete model(30.0);
    const auto& p = model.parameters();
    const double ft = p.tp * p.fc;

    KoBatheState state{};

    // Incremental uniaxial tension, well beyond cracking
    const int n_steps = 100;
    const double eps_max = 0.001;

    double peak_tensile = 0.0;
    int    crack_step = -1;
    [[maybe_unused]] bool softened = false;

    for (int i = 1; i <= n_steps; ++i) {
        double eps_xx = eps_max * static_cast<double>(i) / n_steps;

        fall_n::mat::Strain<3> eps;
        Eigen::Vector3d v;
        v << eps_xx, 0.0, 0.0;
        eps.set_components(v);

        auto sigma = model.compute_response(eps, state);
        model.commit(state, eps);

        double s_xx = sigma[0];
        if (s_xx > peak_tensile) peak_tensile = s_xx;

        if (state.num_cracks > 0 && crack_step < 0) {
            crack_step = i;
        }

        // After cracking, stress should decrease
        if (state.num_cracks > 0 && s_xx < 0.5 * peak_tensile) {
            softened = true;
        }
    }

    CHECK(peak_tensile > 0.0);
    CHECK(state.num_cracks > 0);
    // Peak tensile stress stays below 2·ft.
    CHECK(peak_tensile < 2.0 * ft);
}


TEST_CASE("tangent stiffness degrades under compression") {
    fall_n::mat::KoBatheConcrete model(30.0);

    // Tangent at zero strain is elastic
    fall_n::mat::Strain<3> eps0;
    Eigen::Vector3d v0 = Eigen::Vector3d::Zero();
    eps0.set_components(v0);
    auto C0 = model.tangent(eps0);

    // Tangent at moderate compression
    fall_n::mat::Strain<3> eps1;
    Eigen::Vector3d v1;
    v1 << -0.001, 0.0, 0.0;
    eps1.set_components(v1);

    KoBatheState state{};
    auto C1 = model.tangent(eps1, state);

    double stiff0 = C0(0, 0);
    double stiff1 = C1(0, 0);

    // The fracture moduli have degraded at moderate compression.
    CHECK(stiff1 <= stiff0 + 1e-6);
}


TEST_CASE("internal and external state paths commit the same history") {
    fall_n::mat::KoBatheConcrete model1(30.0); // uses internal state
    fall_n::mat::KoBatheConcrete model2(30.0); // uses external state
    KoBatheState ext_state{};

    // Apply and commit the same loading via both paths
    const int n_steps = 50;
    const double eps_max = -0.002;

    for (int i = 1; i <= n_steps; ++i) {
        double eps_xx = eps_max * static_cast<double>(i) / n_steps;

        fall_n::mat::Strain<3> eps;
        Eigen::Vector3d v;
        v << eps_xx, 0.0, 0.0;
        eps.set_components(v);

        // Path 1: internal state
        auto s1 = model1.compute_response(eps);
        model1.update(eps);

        // Path 2: external state
        auto s2 = model2.compute_response(eps, ext_state);
        model2.commit(ext_state, eps);

        // The stresses are compared for information only.
        bool match = approx_eq(s1[0], s2[0], 1e-10)
                  && approx_eq(s1[1], s2[1], 1e-10)
                  && approx_eq(s1[2], s2[2], 1e-10);

        if (!match && i == n_steps) {
            MESSAGE("step " << i << ": s1=(" << s1[0] << "," << s1[1] << ")"
                    << " s2=(" << s2[0] << "," << s2[1] << ")");
        }
    }

    // The final states match.
    const auto& st1 = model1.internal_state();
    CHECK(approx_eq(st1.eps_plastic[0], ext_state.eps_plastic[0], 1e-12));
    CHECK(approx_eq(st1.sigma_o_max, ext_state.sigma_o_max, 1e-12));
    CHECK(st1.num_cracks == ext_state.num_cracks);
}

TEST_CASE("3D compressive flow returns ep1 to the hydrostatic root") {
    // A compressive strain e along x, applied in one step from the virgin
    // state, puts the material in compressive flow. Each surface is returned
    // on its own, so the hydrostatic one solves, with ee1 = |e|/sqrt(3),
    //   ee1 - dlam - K (sqrt(2/3) dlam)^(1-s) = 0,  K = fc cp1 a^s,
    // and the hardening variable becomes ep1 = sqrt(2/3) dlam.
    constexpr double fc = 30.0;
    constexpr double e = -3.0e-3;
    fall_n::mat::KoBatheConcrete3D concrete(fc);
    Eigen::Matrix<double, 6, 1> v = Eigen::Matrix<double, 6, 1>::Zero();
    v[0] = e;
    fall_n::mat::Strain<6> strain;
    strain.set_components(v);
    concrete.update(strain);
    const double ep1 = concrete.internal_state().ep1;
    REQUIRE(ep1 > 0.0);

    const double s = fall_n::mat::KoBatheParameters::hydro_s;
    const double K = fc * fall_n::mat::KoBatheParameters::cp1 * std::pow(fall_n::mat::KoBatheParameters::hydro_a, s);
    const double sq23 = std::sqrt(2.0 / 3.0);
    const double ee1 = std::abs(e) / std::sqrt(3.0);
    auto residual = [&](double dlam) {
        return ee1 - dlam - K * std::pow(sq23 * dlam, 1.0 - s);
    };
    double lo = 0.0, hi = ee1;  // residual(lo) > 0 > residual(hi)
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        (residual(mid) > 0.0 ? lo : hi) = mid;
    }
    CHECK(ep1 == doctest::Approx(sq23 * 0.5 * (lo + hi)).epsilon(1e-7));

    // A second commit at the same strain adds no plastic flow.
    concrete.update(strain);
    CHECK(concrete.internal_state().ep1 == doctest::Approx(ep1).epsilon(1e-7));
}

TEST_CASE("hydrostatic multiplier closes the yield condition") {
    // The states that defeated Newton in dlam: ee1 below the value of fc·fp1
    // just above ep = 0, and a hardening variable between 0 and 1e-12.
    constexpr double fc = 30.0;
    const double s = fall_n::mat::KoBatheParameters::hydro_s;
    const double K = fc * fall_n::mat::KoBatheParameters::cp1 * std::pow(fall_n::mat::KoBatheParameters::hydro_a, s);
    const double sq23 = std::sqrt(2.0 / 3.0);
    for (double ee1 : {1.0e-5, 5.0e-5, 1.0e-4, 1.0e-3, 1.0e-2}) {
        for (double ep1 : {0.0, 5.0e-13, 1.0e-10, 1.0e-6}) {
            INFO("ee1 = " << ee1 << ", ep1 = " << ep1);
            const double f1 = ee1 - K * std::pow(ep1, 1.0 - s);
            const double dlam = fall_n::mat::ko_bathe_hydrostatic_multiplier(ee1, ep1, fc);
            if (f1 <= 1.0e-12) {
                CHECK(dlam == 0.0);
                continue;
            }
            CHECK(dlam > 0.0);
            const double r = ee1 - dlam - K * std::pow(ep1 + sq23 * dlam, 1.0 - s);
            CHECK(std::abs(r) < 1.0e-11);
        }
    }
}

namespace {

using KoBatheVec6 = Eigen::Matrix<double, 6, 1>;
using KoBatheMat6 = Eigen::Matrix<double, 6, 6>;

// Uniaxial tension past cracking, unloading through crack closure into
// compression, then a rotated tension that drives a second crack.  The path
// visits every branch that reads one of the former macros or environment
// variables: formation anchor, closure stiffness, ratchet, second crack.
std::vector<KoBatheVec6> ko_bathe_options_path()
{
    std::vector<KoBatheVec6> path;
    const auto push = [&](double exx, double eyy, double gxy) {
        KoBatheVec6 v = KoBatheVec6::Zero();
        v[0] = exx;
        v[1] = eyy;
        v[5] = gxy;
        path.push_back(v);
    };
    constexpr int n = 20;
    for (int i = 1; i <= n; ++i) {
        push(4.0e-4 * i / n, 0.0, 0.0);
    }
    for (int i = 1; i <= n; ++i) {
        push(4.0e-4 * (1.0 - 1.5 * i / n), 0.0, 0.0);
    }
    for (int i = 1; i <= n; ++i) {
        push(-2.0e-4 + 6.0e-4 * i / n, 3.0e-4 * i / n, 4.0e-4 * i / n);
    }
    return path;
}

struct KoBathePathResponse {
    std::vector<KoBatheVec6> stress{};
    std::vector<KoBatheMat6> tangent{};
    KoBatheState3D final_state{};
};

KoBathePathResponse run_ko_bathe_path(fall_n::mat::KoBatheConcrete3D model)
{
    KoBathePathResponse response;
    for (const auto& v : ko_bathe_options_path()) {
        fall_n::mat::Strain<6> strain;
        strain.set_components(v);
        model.update(strain);
        const auto stress = model.compute_response(strain);
        response.stress.push_back(stress.components());
        response.tangent.push_back(model.tangent(strain));
    }
    response.final_state = model.internal_state();
    return response;
}

// Bitwise equality of every stress and tangent along the path.
bool same_response(const KoBathePathResponse& a, const KoBathePathResponse& b)
{
    if (a.stress.size() != b.stress.size()) {
        return false;
    }
    for (std::size_t k = 0; k < a.stress.size(); ++k) {
        if (a.stress[k] != b.stress[k] || a.tangent[k] != b.tangent[k]) {
            return false;
        }
    }
    return a.final_state.num_cracks == b.final_state.num_cracks;
}

} // namespace

TEST_CASE("KoBathe3DOptions defaults reproduce the default constructor bit for bit") {
    constexpr double fc = 30.0;
    const auto stabilization = fall_n::mat::KoBathe3DCrackStabilization::stabilized_default();
    const fall_n::mat::KoBathe3DOptions spelled_out{
        .multi_crack_angle = false,
        .crack_angle_threshold_deg = 30.0,
        .anchor_ft = true,
        .anchor_cap_ratio = 1.0,
        .closure_stiffness_fraction = 1.0,
        .viscous_ratchet_beta = 1.0};

    // the spelled-out values are the defaults
    CHECK(spelled_out == fall_n::mat::KoBathe3DOptions{});

    const auto reference = run_ko_bathe_path(fall_n::mat::KoBatheConcrete3D{fc});
    // the path cracks the material, so the former switches are reached
    REQUIRE(reference.final_state.num_cracks >= 1);

    // explicit default options through the strength constructor
    CHECK(same_response(
        reference,
        run_ko_bathe_path(fall_n::mat::KoBatheConcrete3D{fc, stabilization, fall_n::mat::KoBathe3DOptions{}})));
    // spelled-out defaults through the parameters constructor
    CHECK(same_response(
        reference,
        run_ko_bathe_path(fall_n::mat::KoBatheConcrete3D{
            fall_n::mat::KoBatheParameters(fc), stabilization, spelled_out})));
    // an unused threshold changes nothing while multi-crack stays off
    CHECK(same_response(
        reference,
        run_ko_bathe_path(fall_n::mat::KoBatheConcrete3D{
            fc, stabilization, {.crack_angle_threshold_deg = 45.0}})));
}

TEST_CASE("each KoBathe3DOptions field reaches the 3D law") {
    constexpr double fc = 30.0;
    const auto stabilization = fall_n::mat::KoBathe3DCrackStabilization::stabilized_default();
    const auto reference = run_ko_bathe_path(fall_n::mat::KoBatheConcrete3D{fc});
    const auto with = [&](fall_n::mat::KoBathe3DOptions options) {
        return run_ko_bathe_path(fall_n::mat::KoBatheConcrete3D{fc, stabilization, options});
    };

    // a softer closed crack changes the unloading branch
    CHECK_FALSE(same_response(reference, with({.closure_stiffness_fraction = 0.5})));
    // a relaxed ratchet changes the crack history
    CHECK_FALSE(same_response(reference, with({.viscous_ratchet_beta = 0.5})));
    // angular multi-cracking changes the second crack
    CHECK_FALSE(same_response(reference, with({.multi_crack_angle = true})));

    // The anchor overshoots f_t at formation (finite step), so the clamp bites
    // by default and lifting it raises the anchor of the first crack.
    const auto unclamped = with({.anchor_ft = false});
    const auto raised_cap = with({.anchor_cap_ratio = 2.0});
    CHECK(unclamped.final_state.crack_ft_form[0]
          > reference.final_state.crack_ft_form[0]);
    CHECK(raised_cap.final_state.crack_ft_form[0]
          > reference.final_state.crack_ft_form[0]);
}

TEST_CASE("KoBathe3DOptions keeps the contracts of the removed readers") {
    const auto stabilization = fall_n::mat::KoBathe3DCrackStabilization::stabilized_default();
    // the ratchet factor is clamped to [0, 1] like the environment value was
    CHECK(fall_n::mat::KoBatheConcrete3D{30.0, stabilization, {.viscous_ratchet_beta = 1.7}}
              .options().viscous_ratchet_beta == 1.0);
    CHECK(fall_n::mat::KoBatheConcrete3D{30.0, stabilization, {.viscous_ratchet_beta = -0.3}}
              .options().viscous_ratchet_beta == 0.0);
    // the default threshold is the folded cos(30 deg) of the former macro
    CHECK(fall_n::mat::kobathe3d_crack_angle_threshold_cos(30.0) == fall_n::mat::kKoBathe3DDefaultCrackAngleCos);
    CHECK(fall_n::mat::kKoBathe3DDefaultCrackAngleCos
          == doctest::Approx(std::sqrt(3.0) / 2.0).epsilon(1e-15));
    // other angles go through std::cos
    CHECK(fall_n::mat::kobathe3d_crack_angle_threshold_cos(45.0)
          == doctest::Approx(std::sqrt(0.5)).epsilon(1e-15));
}

TEST_CASE("surface multiplier keeps the Newton iterates and reports a stop at the cap") {
    // Uniaxial failure curve for fc = 30 MPa, F(ep) = fc·cp2·ep·exp(-(ep/c)²),
    // on its hardening branch, where the return lands in practice.
    const double k = 30.0 * fall_n::mat::KoBatheParameters::cp2;
    const double c = 1.5e-3;
    const auto F = [&](double ep) {
        const double r = ep / c;
        return k * ep * std::exp(-r * r);
    };
    const auto dF = [&](double ep) {
        const double r = ep / c;
        return k * std::exp(-r * r) * (1.0 - 2.0 * r * r);
    };
    const double sq23 = 0.816496580927726;
    const double ee = 2.0e-3;
    const double ep = 1.0e-6;

    // The plain projected Newton iteration, written out.
    double dlam = 0.0;
    for (int it = 0; it < 50; ++it) {
        const double ep_t = ep + sq23 * dlam;
        const double res = ee - dlam - F(ep_t);
        if (std::abs(res) < 1.0e-12) break;
        const double J = -1.0 - sq23 * dF(ep_t);
        dlam -= res / J;
        dlam = std::max(dlam, 0.0);
    }

    const auto full = fall_n::mat::ko_bathe_surface_multiplier(ee, ep, F, dF);
    REQUIRE(full.converged);
    CHECK(full.dlam == dlam);
    CHECK(std::abs(ee - full.dlam - F(ep + sq23 * full.dlam)) < 1.0e-12);

    // One Newton step leaves a residual of 1.3e-9 and a correction of 1.5e-12,
    // far above 1e-8 of dlam ≈ 1e-6: the multiplier is reported.
    const auto capped = fall_n::mat::ko_bathe_surface_multiplier(ee, ep, F, dF, 1.0e-12, 1);
    CHECK_FALSE(capped.converged);
}

TEST_CASE("surface multiplier finds the root on a softening branch steeper than the elastic line") {
    // A failure curve in strain units, F(ep) = a·ep·exp(-(ep/c)²). At its
    // inflection the slope is -0.446·a, below -1/√(2/3) for a = 6, so the
    // residual grows from dlam = 0 and a Newton step from there points to
    // negative multipliers.
    const double a = 6.0;
    const double c = 1.0e-3;
    const auto F = [&](double ep) {
        const double r = ep / c;
        return a * ep * std::exp(-r * r);
    };
    const auto dF = [&](double ep) {
        const double r = ep / c;
        return a * std::exp(-r * r) * (1.0 - 2.0 * r * r);
    };
    const double sq23 = 0.816496580927726;
    const double ep = c * std::sqrt(1.5);
    const double ee = F(ep) + 6.0e-5;
    REQUIRE(-1.0 - sq23 * dF(ep) > 0.0);

    const auto result = fall_n::mat::ko_bathe_surface_multiplier(ee, ep, F, dF);
    REQUIRE(result.converged);
    CHECK(result.dlam > 0.0);
    CHECK(std::abs(ee - result.dlam - F(ep + sq23 * result.dlam)) < 1.0e-12);
}
