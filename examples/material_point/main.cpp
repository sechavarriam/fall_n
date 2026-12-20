// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Material points driven through strain histories, without any finite element.
//
// Each point is a fall_n::Material, the handle that elements hold: an instance of a law, which
// keeps the committed history, and the update that commits it. At every step the program
// evaluates stress and tangent at the prescribed strain, then commits that strain. The points
// are a Menegotto–Pinto steel bar and a Kent–Park concrete fiber under cyclic strain, and a
// Ko–Bathe 3D concrete point in uniaxial compression. A second bar, seeded with the history of
// a bar that yielded in tension, follows the same path as the virgin one. README.md lists the
// checks and their references. Units: strain [-], stress [MPa]; tension is positive.

#include <fall_n/Material.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/petsc/Session.hh>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace {

using fall_n::mat::Strain;
using fall_n::mat::KentPark, fall_n::mat::KoBathe3D, fall_n::mat::MenegottoPinto;

// Menegotto–Pinto steel with the parameters of Filippou, Popov and Bertero (1983).
constexpr double E = 200000.0;   // initial modulus E₀ [MPa]
constexpr double fy = 420.0;     // yield stress f_y [MPa]
constexpr double b = 0.01;       // hardening ratio E_h/E₀ [-]
constexpr double R0 = 20.0;      // curvature of the first branch [-]
constexpr double cR1 = 18.5;     // curvature degradation amplitude [-]
constexpr double cR2 = 0.15;     // curvature degradation constant [-]
constexpr double eps_y = fy / E; // yield strain [-]

// Concrete.
constexpr double fc = 30.0;      // compressive strength f'c [MPa]
constexpr double ft = 0.10 * fc; // tensile strength of the Kent–Park fiber [MPa]

using UniaxialPoint = fall_n::Material<fall_n::mat::Uniaxial>;
using SolidPoint = fall_n::Material<fall_n::mat::Solid3D>;

// Converged strain [-], stress [MPa] and tangent [MPa] of a point at one step.
struct Row {
    double strain, stress, tangent;
};

// Strain path from zero through the corners in equal steps; each leg is a multiple of step.
std::vector<double> strain_path(std::initializer_list<double> corners, double step)
{
    std::vector<double> path{0.0};
    for (const double corner : corners) {
        const double from = path.back();
        const long n = std::lround(std::abs(corner - from) / step);
        for (long i = 1; i <= n; ++i)
            path.push_back(from + (corner - from) * i / n);
    }
    return path;
}

// Evaluates a uniaxial point at each strain of the path, then commits that strain.
std::vector<Row> drive(UniaxialPoint& point, const std::vector<double>& path)
{
    std::vector<Row> rows;
    for (const double eps : path) {
        const Strain<1> strain{eps};
        rows.push_back({eps, point.stress(strain).components(), point.tangent(strain)(0, 0)});
        point.commit(strain);
    }
    return rows;
}

// Drives a 3D point in uniaxial stress along x. At each axial strain a bisection finds the
// equal lateral strains ε_yy = ε_zz at which the lateral stress vanishes (Voigt order xx, yy,
// zz, yz, xz, xy). The tangent is dσ_xx/dε_xx with the other five stresses held at zero,
// condensed from the 6×6 tangent.
std::vector<Row> drive_uniaxial_stress(SolidPoint& point, const std::vector<double>& path)
{
    std::vector<Row> rows;
    double lateral = 0.0;
    for (const double axial : path) {
        const auto strain_at = [axial](double e) { return Strain<6>{axial, e, e, 0.0, 0.0, 0.0}; };
        const auto lateral_stress = [&](double e) { return point.stress(strain_at(e))[1]; };
        double low = lateral - 1.0e-4, high = lateral + 1.0e-4;
        for (int k = 0; k < 50 && lateral_stress(low) > 0.0; ++k)
            low -= 1.0e-3;
        for (int k = 0; k < 50 && lateral_stress(high) < 0.0; ++k)
            high += 1.0e-3;
        for (int k = 0; k < 50; ++k) {
            const double mid = 0.5 * (low + high);
            (lateral_stress(mid) > 0.0 ? high : low) = mid;
        }
        lateral = 0.5 * (low + high);
        const auto strain = strain_at(lateral);
        const Eigen::Matrix<double, 6, 6> D = point.tangent(strain);
        const Eigen::Vector<double, 5> coupling =
            D.bottomRightCorner<5, 5>().lu().solve(D.col(0).tail<5>());
        const double tangent = D(0, 0) - D.block<1, 5>(0, 1).dot(coupling);
        rows.push_back({axial, point.stress(strain)[0], tangent});
        point.commit(strain);
    }
    return rows;
}

int run()
{
    // Laws with their parameters. Ko–Bathe returns the derivative of its stress as tangent.
    const MenegottoPinto steel_law{{.E = E, .fy = fy, .b = b, .R0 = R0, .cR1 = cR1, .cR2 = cR2}};
    const KentPark concrete_law{{.fc = fc, .ft = ft, .softening = 10.0}};
    KoBathe3D solid_law{fc};
    solid_law.set_tangent_mode(fall_n::mat::Tangent::consistent);

    // Material points, each built from a copy of its law: an instance of the law, which keeps
    // the committed history, and the update that commits it. The space of the point comes from
    // the law, and the update from its tier: these laws have internal variables, so it is the
    // inelastic one.
    fall_n::Material steel{steel_law}; // Material<mat::Uniaxial>
    fall_n::Material seeded{steel_law};
    fall_n::Material concrete{concrete_law};
    fall_n::Material solid{solid_law}; // Material<mat::Solid3D>

    // History to seed: the law advances an explicit state along 0 → 4 ε_y → 0, and the seeded
    // point receives a copy of it.
    fall_n::mat::MenegottoPintoState history{};
    for (const double eps : strain_path({4 * eps_y, 0.0}, eps_y / 10)) {
        steel_law.commit(history, Strain<1>{eps});
    }
    if (!seeded.can_set_state())
        return 1;
    seeded.set_state(fall_n::mat::StateRef::from(history));

    // Steel cycles of 2, 4 and 6 ε_y in steps of ε_y/10; concrete cracks, crushes past its peak
    // and reopens; the 3D point is compressed past its strength.
    const auto steel_path = strain_path(
        {2 * eps_y, -2 * eps_y, 4 * eps_y, -4 * eps_y, 6 * eps_y, -6 * eps_y, 0.0}, eps_y / 10);
    const auto steel_rows = drive(steel, steel_path);
    const auto seeded_rows = drive(seeded, steel_path);
    const auto concrete_rows =
        drive(concrete, strain_path({3.0e-4, -2.0e-3, 6.0e-4, -4.0e-3, 0.0}, 2.5e-5));
    const auto solid_rows = drive_uniaxial_stress(solid, strain_path({-8.0e-3}, 2.0e-5));

    std::ofstream csv{"material_point.csv"};
    csv << "law,step,strain,stress,tangent\n" << std::setprecision(12);
    const auto write = [&csv](const char* law, const std::vector<Row>& rows) {
        for (std::size_t k = 0; k < rows.size(); ++k) {
            csv << law << ',' << k << ',' << rows[k].strain << ',' << rows[k].stress << ','
                << rows[k].tangent << '\n';
        }
    };
    write("menegotto_pinto", steel_rows);
    write("menegotto_pinto_seeded", seeded_rows);
    write("kent_park", concrete_rows);
    write("ko_bathe_3d", solid_rows);
    if (!csv)
        return 1;

    // Menegotto–Pinto: on every branch, with d = ±1 the direction of the strain, d (σ − line) ≤ 0
    // for the elastic line σ_r + E₀ (ε − ε_r) through the last reversal (ε_r, σ_r) and for the
    // hardening asymptote d f_y + E_h (ε − d ε_y). The table shows the reversal points.
    std::cout << std::setprecision(6) << "material_point: steel at the reversals"
              << " (strain/eps_y, virgin and seeded stress [MPa])\n";
    const auto print = [&](std::size_t k) {
        std::cout << std::setw(10) << steel_path[k] / eps_y << std::setw(12) << steel_rows[k].stress
                  << std::setw(12) << seeded_rows[k].stress << '\n';
    };
    print(0);
    double overshoot = 0.0, eps_r = 0.0, sigma_r = 0.0;
    for (std::size_t k = 1; k < steel_rows.size(); ++k) {
        const double eps = steel_path[k], sigma = steel_rows[k].stress;
        const int d = eps > steel_path[k - 1] ? 1 : -1;
        if (k > 1 && d * (steel_path[k - 1] - steel_path[k - 2]) < 0.0) {
            eps_r = steel_path[k - 1];
            sigma_r = steel_rows[k - 1].stress;
            print(k - 1);
        }
        overshoot = std::max({overshoot, d * (sigma - sigma_r - E * (eps - eps_r)),
                              d * (sigma - d * fy - b * E * (eps - d * eps_y))});
    }
    print(steel_rows.size() - 1);

    // Kent–Park: peak compressive stress and the tensile stresses once the fiber has cracked.
    const auto peak = std::ranges::min_element(concrete_rows, {}, &Row::stress);
    bool cracked = false;
    double tension_low = std::numeric_limits<double>::infinity(), tension_high = -tension_low;
    for (const auto& row : concrete_rows) {
        cracked = cracked || row.strain >= concrete_law.cracking_strain();
        if (!cracked || row.strain <= 0.0)
            continue;
        tension_low = std::min(tension_low, row.stress);
        tension_high = std::max(tension_high, row.stress);
    }

    // Each checked value must lie in [low, high].
    bool passed = true;
    const auto check = [&passed](const char* what, double value, double low, double high) {
        const bool ok = low <= value && value <= high;
        std::cout << "  " << std::left << std::setw(46) << what << std::right << std::setw(12)
                  << value << "  in [" << low << ", " << high << (ok ? "]  ok\n" : "]  FAILED\n");
        passed = passed && ok;
    };
    // First branch at ε = ε_y (step 10 of the path), where ε* = 1: σ = f_y [b + (1 − b) 2^(−1/R₀)].
    const double at_yield = fy * (b + (1 - b) * std::pow(2.0, -1 / R0));
    check("Menegotto-Pinto stress at eps_y [MPa]", steel_rows[10].stress, at_yield - 0.01 * fy,
          at_yield + 0.01 * fy);
    check("Menegotto-Pinto overshoot of an asymptote [MPa]", overshoot, 0.0, 1e-6);
    check("Kent-Park peak stress [MPa]", peak->stress, -1.01 * fc, -0.99 * fc);
    check("Kent-Park strain at the peak [-]", peak->strain, -2.0e-3 - 1e-5, -2.0e-3 + 1e-5);
    check("Kent-Park smallest tension once cracked [MPa]", tension_low, 0.0, ft);
    check("Kent-Park largest tension once cracked [MPa]", tension_high, 0.0, ft * (1 + 1e-9));
    const double strength = -std::ranges::min_element(solid_rows, {}, &Row::stress)->stress;
    check("Ko-Bathe 3D strength in compression [MPa]", strength, 0.92 * fc, 1.08 * fc);
    std::cout << "  wrote material_point.csv\n" << (passed ? "PASSED" : "FAILED") << '\n';
    return passed ? 0 : 1;
}

} // namespace

int main()
{
    // The session starts PETSc without command-line options, as the test executables do, and
    // finalizes it when main returns, after run() has released every PETSc object.
    const fall_n::petsc::Session session;
    try {
        return run();
    } catch (const std::exception& error) {
        std::cerr << "material_point: " << error.what() << '\n';
        return 1;
    }
}
