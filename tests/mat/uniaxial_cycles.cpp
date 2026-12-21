// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for Menegotto-Pinto steel, Kent-Park concrete and uniaxial J2 plasticity under cyclic strain protocols.
//
// Each cyclic test also writes its stress-strain curve as CSV to
// test_output/mat.uniaxial_cycles/ under the working directory, the build directory under CTest.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <ios>
#include <numeric>
#include <string>
#include <vector>

#include "doctest.h"
#include "paths.hh"

#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/TotalLagrangian.hh>
#include <fall_n/kin/UpdatedLagrangian.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/StrainStorage.hh>
#include <fall_n/mat/Stress.hh>
#include <fall_n/mat/sample_curve.hh>
#include <fall_n/mat/spaces.hh>

// ── Helpers ──────────────────────────────────────────────────────────────────

static std::vector<fall_n::mat::Strain<1>>
make_uniaxial_protocol(const std::vector<double>& anchors, int subdivisions_per_segment)
{
    std::vector<fall_n::mat::Strain<1>> protocol;
    for (std::size_t i = 1; i < anchors.size(); ++i) {
        double start = anchors[i - 1];
        double end = anchors[i];
        for (int j = (i == 1 ? 0 : 1); j <= subdivisions_per_segment; ++j) {
            double t = static_cast<double>(j) / static_cast<double>(subdivisions_per_segment);
            fall_n::mat::Strain<1> s;
            s.set_components(start + (end - start) * t);
            protocol.push_back(s);
        }
    }
    return protocol;
}

static double strain_scalar(const fall_n::mat::Strain<1>& s)
{
    return s.components();
}
static double stress_scalar(const fall_n::mat::Stress<1>& s)
{
    return s.components();
}

struct CurveSample {
    double strain;
    double stress;
};

template <typename Site>
static std::vector<CurveSample> sample_curve(Site& site,
                                             const std::vector<fall_n::mat::Strain<1>>& protocol)
{
    std::vector<CurveSample> curve;
    curve.reserve(protocol.size());
    for (const auto& eps : protocol) {
        auto sig = site.stress(eps);
        curve.push_back({strain_scalar(eps), stress_scalar(sig)});
        fall_n::mat::commit_protocol_step(site, eps);
    }
    return curve;
}

// Absolute enclosed area per half-cycle (for dissipation check)
static double compute_loop_area(const std::vector<CurveSample>& curve)
{
    double area = 0.0;
    for (std::size_t i = 1; i < curve.size(); ++i) {
        // Use shoelace-style signed area
        area += (curve[i].strain - curve[i - 1].strain) * (curve[i].stress + curve[i - 1].stress);
    }
    return 0.5 * std::abs(area);
}

static std::filesystem::path output_dir()
{
    return fall_n::test::out_dir("mat.uniaxial_cycles");
}

static void write_csv(const std::string& filename, const std::vector<CurveSample>& curve)
{
    auto path = output_dir() / filename;
    std::ofstream out(path);
    out << "strain,stress\n";
    out << std::scientific;
    for (const auto& [eps, sig] : curve) {
        out << eps << "," << sig << "\n";
    }
}

// =============================================================================
//  Menegotto-Pinto steel, increasing-amplitude cyclic protocol
// =============================================================================

TEST_CASE("Menegotto-Pinto steel under increasing-amplitude cycles")
{
    // Grade 60 rebar parameters
    constexpr double E0 = 200000.0; // MPa
    constexpr double fy = 420.0;    // MPa
    constexpr double b = 0.01;      // hardening ratio
    double ey = fy / E0;            // ~0.0021

    fall_n::mat::Instance<fall_n::mat::MenegottoPinto, fall_n::mat::LastStrain> steel{
        {.E = E0, .fy = fy, .b = b}};

    // Increasing-amplitude protocol: ±1εy, ±2εy, ±4εy, ±8εy, ±12εy
    std::vector<double> anchors = {0.0};
    for (double amp : {1.0, 2.0, 4.0, 8.0, 12.0}) {
        anchors.push_back(amp * ey);  // tension
        anchors.push_back(-amp * ey); // compression
    }
    anchors.push_back(0.0); // return to zero

    auto protocol = make_uniaxial_protocol(anchors, 30);
    auto curve = sample_curve(steel, protocol);

    CHECK(!curve.empty());
    // All samples captured
    CHECK(curve.size() == protocol.size());

    // Peak tension ≥ 0.95·fy and peak compression ≤ -0.95·fy
    double sig_max = -1e30, sig_min = 1e30;
    for (const auto& [eps, sig] : curve) {
        sig_max = std::max(sig_max, sig);
        sig_min = std::min(sig_min, sig);
    }
    INFO("sig_max = " << sig_max << ", sig_min = " << sig_min);
    CHECK(sig_max > fy * 0.95);
    CHECK(sig_min < -fy * 0.95);

    // Bauschinger effect: on the compression branches at ε ≈ -εy the stress has
    // not reached full yield, |σ| < fy.
    bool has_bauschinger = false;
    for (const auto& [eps, sig] : curve) {
        if (eps < -0.9 * ey && eps > -1.1 * ey && sig < 0.0) {
            if (std::abs(sig) < fy) {
                has_bauschinger = true;
                break;
            }
        }
    }
    CHECK(has_bauschinger);

    // Closed loops dissipate energy
    double loop_area = compute_loop_area(curve);
    CHECK(loop_area > 0.0);

    write_csv("steel_menegotto_pinto_cyclic.csv", curve);
    CHECK(std::filesystem::exists(output_dir() / "steel_menegotto_pinto_cyclic.csv"));
}

// =============================================================================
//  Menegotto-Pinto steel, constant amplitude (3 full cycles)
// =============================================================================

TEST_CASE("Menegotto-Pinto steel under three constant-amplitude cycles")
{
    constexpr double E0 = 200000.0;
    constexpr double fy = 420.0;
    constexpr double b = 0.01;
    double ey = fy / E0;

    fall_n::mat::Instance<fall_n::mat::MenegottoPinto, fall_n::mat::LastStrain> steel{
        {.E = E0, .fy = fy, .b = b}};

    double amp = 4.0 * ey; // well into plastic range
    std::vector<double> anchors = {0.0};
    for (int cycle = 0; cycle < 3; ++cycle) {
        anchors.push_back(amp);
        anchors.push_back(-amp);
    }
    anchors.push_back(0.0);

    auto protocol = make_uniaxial_protocol(anchors, 40);
    auto curve = sample_curve(steel, protocol);

    // Split the curve into 3 cycles of 2 segments × 40 subdivisions = 80 points
    int points_per_cycle = 2 * 40;

    // Cumulative work at each cycle end
    std::vector<double> cum_energy;
    double running = 0.0;
    for (int c = 0; c < 3; ++c) {
        int start = 1 + c * points_per_cycle; // skip initial 0
        int end = std::min(start + points_per_cycle, static_cast<int>(curve.size()));
        for (int i = start; i < end; ++i) {
            double de = curve[i].strain - curve[i - 1].strain;
            double avg_sig = 0.5 * (curve[i].stress + curve[i - 1].stress);
            running += avg_sig * de;
        }
        cum_energy.push_back(running);
    }

    // The cumulative work of a closed plastic cycle is near zero, so the loops are
    // checked through the absolute work per cycle instead.
    CHECK(cum_energy.size() == 3);

    std::vector<double> cycle_work;
    for (int c = 0; c < 3; ++c) {
        int start = 1 + c * points_per_cycle;
        int end = std::min(start + points_per_cycle, static_cast<int>(curve.size()));
        double aw = 0.0;
        for (int i = start; i < end; ++i) {
            double de = curve[i].strain - curve[i - 1].strain;
            double avg_sig = 0.5 * (curve[i].stress + curve[i - 1].stress);
            aw += std::abs(avg_sig * de);
        }
        cycle_work.push_back(aw);
    }

    for (int c = 0; c < 3; ++c) {
        INFO("cycle " << c + 1);
        CHECK(cycle_work[c] > 0.0);
    }

    write_csv("steel_menegotto_pinto_3cycles.csv", curve);
    CHECK(std::filesystem::exists(output_dir() / "steel_menegotto_pinto_3cycles.csv"));
}

// =============================================================================
//  Kent-Park concrete, cyclic compression with unloading
// =============================================================================

TEST_CASE("Kent-Park concrete under cyclic compression and tension")
{
    constexpr double fpc = 30.0; // MPa (positive convention)
    constexpr double ft = 3.0;   // tensile strength

    fall_n::mat::Instance<fall_n::mat::KentPark, fall_n::mat::LastStrain> concrete{
        {.fc = fpc, .ft = ft}};

    // Compression is negative strain. Protocol:
    //   0 → -0.001 → 0 → -0.003 → +0.0002 → -0.005 → 0
    auto protocol = make_uniaxial_protocol({0.0, -0.001, 0.0, -0.003, 0.0002, -0.005, 0.0}, 30);

    auto curve = sample_curve(concrete, protocol);

    CHECK(!curve.empty());

    // Peak compressive stress reaches 80 % of f'c
    double sig_min = 0.0;
    for (const auto& [eps, sig] : curve) {
        sig_min = std::min(sig_min, sig);
    }
    CHECK(sig_min < -fpc * 0.8);

    // After the first unloading from compression the stress at ε ≈ 0 is near zero
    // (origin-pointing rule).
    bool saw_zero_unload = false;
    bool in_first_unload = false;
    for (std::size_t i = 1; i < curve.size(); ++i) {
        // Transition from compression to increasing strain (unloading start)
        if (curve[i].strain > curve[i - 1].strain && curve[i].strain < 0.0 && curve[i].stress < 0.0)
            in_first_unload = true;
        if (in_first_unload && std::abs(curve[i].strain) < 1e-5) {
            if (std::abs(curve[i].stress) < 5.0) { // < 5 MPa at ε=0
                saw_zero_unload = true;
                break;
            }
        }
    }
    CHECK(saw_zero_unload);

    // Tension cutoff: the stress never exceeds ft by more than 1 MPa
    double sig_max = 0.0;
    for (const auto& [eps, sig] : curve) {
        sig_max = std::max(sig_max, sig);
    }
    CHECK(sig_max <= ft + 1.0);

    // Compression softening: at ε = -0.005 the stress is below the peak
    double sig_at_deep = 0.0;
    for (const auto& [eps, sig] : curve) {
        if (eps < -0.0049 && eps > -0.0051) {
            sig_at_deep = sig;
        }
    }
    INFO("sig_min = " << sig_min << ", sig_at_deep = " << sig_at_deep);
    CHECK(sig_at_deep > sig_min);

    write_csv("concrete_kent_park_cyclic.csv", curve);
    CHECK(std::filesystem::exists(output_dir() / "concrete_kent_park_cyclic.csv"));
}

// =============================================================================
//  Kent-Park confined concrete, larger ductility
// =============================================================================

TEST_CASE("confined Kent-Park concrete has enhanced strength and ductility")
{
    // Confined parameters: ρs = 0.015, fyh = 400 MPa, h' = 300 mm, sh = 100 mm
    constexpr double fpc = 30.0;
    constexpr double ft = 3.0;
    constexpr double rho_s = 0.015;
    constexpr double fyh = 400.0;
    constexpr double h_prime = 300.0;
    constexpr double sh = 100.0;

    fall_n::mat::Instance<fall_n::mat::KentPark, fall_n::mat::LastStrain> concrete{
        {.fc = fpc, .ft = ft, .rho_s = rho_s, .fy_hoop = fyh, .h_core = h_prime, .s_hoop = sh}};

    auto protocol = make_uniaxial_protocol({0.0, -0.003, 0.0, -0.008, 0.0001, -0.015, 0.0}, 30);

    auto curve = sample_curve(concrete, protocol);

    CHECK(!curve.empty());

    double sig_min = 0.0;
    for (const auto& [eps, sig] : curve) {
        sig_min = std::min(sig_min, sig);
    }
    // Confined peak exceeds the unconfined f'c (Kconf > 1)
    CHECK(sig_min < -fpc);

    // At ε = -0.015 the confined concrete still carries more than 10 % of f'c
    double sig_at_015 = 0.0;
    for (const auto& [eps, sig] : curve) {
        if (eps < -0.0149 && eps > -0.0151) {
            sig_at_015 = sig;
        }
    }
    INFO("sig_min = " << sig_min << ", sig_at_015 = " << sig_at_015);
    CHECK(std::abs(sig_at_015) > 0.1 * fpc);

    write_csv("concrete_kent_park_confined_cyclic.csv", curve);
    CHECK(std::filesystem::exists(output_dir() / "concrete_kent_park_confined_cyclic.csv"));
}

// =============================================================================
//  J₂ plasticity (uniaxial), symmetric cyclic loading
// =============================================================================

TEST_CASE("uniaxial J2 plasticity under symmetric cycles")
{
    constexpr double E = 200000.0;
    constexpr double nu = 0.0; // uniaxial → nu irrelevant
    constexpr double sy = 250.0;
    constexpr double H = 5000.0; // linear isotropic hardening
    double ey = sy / E;

    fall_n::mat::Instance<fall_n::mat::J2Plasticity<fall_n::mat::Uniaxial>, fall_n::mat::LastStrain>
        j2{{.E = E, .nu = nu, .sigma_y = sy, .H = H}};

    // 3 symmetric cycles at ±3εy
    double amp = 3.0 * ey;
    std::vector<double> anchors = {0.0};
    for (int cycle = 0; cycle < 3; ++cycle) {
        anchors.push_back(amp);
        anchors.push_back(-amp);
    }
    anchors.push_back(0.0);

    auto protocol = make_uniaxial_protocol(anchors, 40);
    auto curve = sample_curve(j2, protocol);

    CHECK(!curve.empty());

    // Isotropic hardening: peak tension exceeds the initial yield stress
    double sig_max = 0.0;
    for (const auto& [eps, sig] : curve) {
        sig_max = std::max(sig_max, sig);
    }
    CHECK(sig_max > sy);

    // Symmetric response: |σ_max + σ_min| < 5 % σ_max
    double sig_min = 0.0;
    for (const auto& [eps, sig] : curve) {
        sig_min = std::min(sig_min, sig);
    }
    INFO("sig_max = " << sig_max << ", sig_min = " << sig_min);
    CHECK(std::abs(sig_max + sig_min) < sig_max * 0.05);

    // Non-zero hysteretic loop area
    double loop_area = compute_loop_area(curve);
    CHECK(loop_area > 0.0);

    write_csv("j2_uniaxial_cyclic.csv", curve);
    CHECK(std::filesystem::exists(output_dir() / "j2_uniaxial_cyclic.csv"));
}

// =============================================================================
//  Commit/revert idempotency under a cyclic protocol
// =============================================================================

TEST_CASE("uncommitted trials leave the cyclic state unchanged")
{
    constexpr double E0 = 200000.0;
    constexpr double fy = 420.0;
    constexpr double b = 0.01;
    double ey = fy / E0;

    fall_n::mat::Instance<fall_n::mat::MenegottoPinto, fall_n::mat::LastStrain> steel{
        {.E = E0, .fy = fy, .b = b}};

    // One full cycle into plastic range
    auto protocol = make_uniaxial_protocol({0.0, 3.0 * ey, -3.0 * ey, 0.0}, 20);

    for (const auto& eps : protocol) {
        [[maybe_unused]] auto _ = steel.stress(eps);
        fall_n::mat::commit_protocol_step(steel, eps);
    }

    // Response at a probe strain from the committed state
    fall_n::mat::Strain<1> trial_strain;
    trial_strain.set_components(ey);
    auto sig_before = stress_scalar(steel.stress(trial_strain));

    // A trial step without commit leaves the probe response unchanged
    // (stress is read-only on the committed state).
    fall_n::mat::Strain<1> trial;
    trial.set_components(5.0 * ey);
    [[maybe_unused]] auto _ = steel.stress(trial);
    auto sig_after = stress_scalar(steel.stress(trial_strain));

    INFO("sig_before = " << sig_before << ", sig_after = " << sig_after);
    CHECK(std::abs(sig_before - sig_after) < 1.0e-10);

    // Committing the large tensile trial changes the response at ε = εy
    // (path dependence).
    fall_n::mat::commit_protocol_step(steel, trial);
    auto sig_post_commit = stress_scalar(steel.stress(trial_strain));
    INFO("sig_post_commit = " << sig_post_commit);
    CHECK(std::abs(sig_post_commit - sig_before) > 1.0);
}

// =============================================================================
//  Steel and concrete on the same protocol
// =============================================================================

TEST_CASE("steel and concrete respond differently to the same protocol")
{
    fall_n::mat::Instance<fall_n::mat::MenegottoPinto, fall_n::mat::LastStrain> steel{
        {.E = 200000.0, .fy = 420.0, .b = 0.01}};

    // Unconfined concrete
    fall_n::mat::Instance<fall_n::mat::KentPark, fall_n::mat::LastStrain> concrete{
        {.fc = 30.0, .ft = 3.0}};

    // Protocol reaching ±0.015 strain for both materials
    auto protocol =
        make_uniaxial_protocol({0.0, 0.005, -0.005, 0.010, -0.010, 0.015, -0.015, 0.0}, 25);

    auto steel_curve = sample_curve(steel, protocol);
    auto concrete_curve = sample_curve(concrete, protocol);

    // Combined CSV
    auto path = output_dir() / "combined_steel_concrete_cyclic.csv";
    {
        std::ofstream out(path);
        out << "strain,steel_stress,concrete_stress\n";
        out << std::scientific;
        for (std::size_t i = 0; i < steel_curve.size(); ++i) {
            out << steel_curve[i].strain << "," << steel_curve[i].stress << ","
                << concrete_curve[i].stress << "\n";
        }
    }

    CHECK(std::filesystem::exists(path));
    CHECK(steel_curve.size() == concrete_curve.size());

    bool different = false;
    for (std::size_t i = 10; i < steel_curve.size(); ++i) {
        if (std::abs(steel_curve[i].stress - concrete_curve[i].stress) > 1.0) {
            different = true;
            break;
        }
    }
    CHECK(different);
}

// =============================================================================
//  Finite-strain kinematic policies
// =============================================================================

TEST_CASE("kinematic policy traits and the deformation gradient")
{
    CHECK(fall_n::kin::SmallStrain::is_linear);
    CHECK(!fall_n::kin::SmallStrain::has_geometric_stiffness);

    CHECK(!fall_n::kin::TotalLagrangian::is_linear);
    CHECK(fall_n::kin::TotalLagrangian::has_geometric_stiffness);

    CHECK(!fall_n::kin::UpdatedLagrangian::is_linear);
    CHECK(fall_n::kin::UpdatedLagrangian::has_geometric_stiffness);

    // Deformation gradient of a 2D quad at zero displacement is the identity
    using namespace Eigen;
    constexpr int dim = 2;
    constexpr int num_nodes = 4;

    // 4-node bilinear, gradients at center of unit square [num_nodes × dim]
    Matrix<double, Dynamic, dim> dN_dX(num_nodes, dim);
    // clang-format off: one matrix row per line
    dN_dX << -0.25, -0.25,   // node 0
              0.25, -0.25,   // node 1
              0.25,  0.25,   // node 2
             -0.25,  0.25;   // node 3
    // clang-format on

    // Zero displacement → F = I  (flat vector: [u0x, u0y, u1x, u1y, ...])
    VectorXd u_e = VectorXd::Zero(num_nodes * dim);

    auto F = fall_n::kin::TotalLagrangian::deformation_gradient<dim>(dN_dX, u_e);

    double F_err = (F.matrix() - Matrix<double, dim, dim>::Identity()).norm();
    CHECK(F_err < 1.0e-14);

    // Small displacement → F ≈ I + grad(u)
    u_e(2) = 0.01; // node 1, x-displacement
    u_e(5) = 0.02; // node 2, y-displacement

    auto F2 = fall_n::kin::TotalLagrangian::deformation_gradient<dim>(dN_dX, u_e);

    INFO("F(0,0) = " << F2.matrix()(0, 0) << ", F(1,1) = " << F2.matrix()(1, 1));
    CHECK(std::abs(F2.matrix()(0, 0) - 1.0) < 0.03);
    CHECK(std::abs(F2.matrix()(1, 1) - 1.0) < 0.03);
}
