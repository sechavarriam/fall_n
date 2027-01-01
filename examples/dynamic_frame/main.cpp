// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Free vibration of a one-bay, one-story portal frame of two-node Timoshenko beam elements,
// checked against the period of its sway mode and the logarithmic decrement of its damping.
//
// Two columns of height h, clamped at the base, carry a girder that holds the story mass m. The
// girder is a thousand times stiffer than a column and the top joints cannot move vertically,
// so the first mode is the sway of two fixed-guided Timoshenko columns (Chopra, Dynamics of
// Structures), and a damping ratio zeta gives the logarithmic decrement delta:
//
//     k = 2 * 12 E I / (h^3 (1 + phi)),   phi = 12 E I / (kappa G A h^2),
//     T = 2 pi / w = 2 pi sqrt(m / k),     delta = 2 pi zeta / sqrt(1 - zeta^2).
//
// The one-point element shortens the flexibility of a column of n elements by h^3 / (12 E I n^2)
// and the period by 1 / (2 n^2 (1 + phi)) = 4.6e-4 for n = 32; the girder lengthens it by less
// than 1e-5. The trapezoidal rule, the default integrator, lengthens it by (w dt)^2 / 12 =
// 8.2e-5 at 200 steps per period [Hughes2000_FEMlinearStaticDynamic] and lowers the decrement by
// (w dt)^2 / 6 = 1.6e-4. The checks allow 1e-3 on the period and 5e-4 on the decrement.
//
// Units: m, MN, MPa, s; mass in MN s^2/m (1 MN s^2/m = 1000 t).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iostream>
#include <numbers>
#include <print>
#include <stdexcept>
#include <utility>
#include <vector>

#include <petscsys.h>

#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/Session.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Damping.hh>

using namespace fall_n;

namespace {

// Concrete columns of solid square section 0.4 m wide [MPa], [m^2], [m^4].
constexpr double E = 30000.0;
constexpr double G = E / (2.0 * (1.0 + 0.2)); // Poisson ratio 0.2
constexpr double A = 0.16;
constexpr double I = A * A / 12.0;    // about both axes
constexpr double J = 0.141 * A * A;   // Saint-Venant torsion constant of a square
constexpr double kappa = 5.0 / 6.0;   // shear correction factor [-]
constexpr double stiffening = 1000.0; // factor on E and G of the girder [-]

constexpr double h = 3.0;           // story height [m]
constexpr double L = 5.0;           // bay width [m]
constexpr double m = 0.05;          // story mass, 50 t [MN s^2/m]
constexpr double zeta = 0.05;       // damping ratio of the first mode [-]
constexpr double v0 = 0.1;          // initial velocity of the girder [m/s]
constexpr double peak_ground = 1.0; // amplitude of the sine record [m/s^2]

constexpr std::size_t n = 32;       // elements per column
constexpr std::size_t left_top = n; // node ids of the top joints
constexpr std::size_t right_top = 2 * n + 1;
constexpr int steps_per_period = 200;
constexpr int periods = 5;
constexpr double period_tolerance = 1.0e-3;    // relative [-]
constexpr double decrement_tolerance = 5.0e-4; // relative [-]

const double phi = 12.0 * E * I / (kappa * G * A * h * h);       // shear flexibility ratio [-]
const double k = 2.0 * 12.0 * E * I / (h * h * h * (1.0 + phi)); // [MN/m]
const double omega = std::sqrt(k / m);                           // [rad/s]
const double natural_period = 2.0 * std::numbers::pi / omega;    // T [s]
const double omega_d = omega * std::sqrt(1.0 - zeta * zeta);     // damped [rad/s]

// Synthetic record: three cycles of a sine at the period of the frame, then rest [m/s^2].
double ground_acceleration(double t)
{
    return t <= 3.0 * natural_period ? peak_ground * std::sin(omega * t) : 0.0;
}

// Story drift, the x translation of the left top joint [m], at every time level [s].
struct History {
    std::vector<double> time;
    std::vector<double> drift;
};

// Builds the frame, integrates five periods with the given damping and actions, and returns
// the drift, initial state included. Every PETSc object of the model lives in this function.
History integrate(const solve::Damping& damping, const bc::Pattern<3>& actions)
{
    // Nodes 0 to n go up the left column and n + 1 to 2n + 1 up the right one. Cells 0 to
    // 2n - 1 are the column elements and cell 2n is the girder, each with one Gauss point.
    Domain<3> domain;
    for (std::size_t i = 0; i < 2 * (n + 1); ++i) {
        domain.add_node(i, i <= n ? 0.0 : L, 0.0, h * static_cast<double>(i % (n + 1)) / n);
    }
    for (std::size_t e = 0; e <= 2 * n; ++e) {
        const std::size_t bottom = e < n ? e : e + 1;
        PetscInt nodes[2] = {static_cast<PetscInt>(e < 2 * n ? bottom : left_top),
                             static_cast<PetscInt>(e < 2 * n ? bottom + 1 : right_top)};
        domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<1>{}, e, nodes);
    }
    domain.build();

    // Elastic sections; the girder has the column section with E and G scaled up, and only
    // the girder has mass: its density spreads m over its volume.
    mat::Section3DParameters properties{
        .E = E, .G = G, .A = A, .Iy = I, .Iz = I, .J = J, .ky = kappa, .kz = kappa};
    const Material column{mat::ElasticSection3D{properties}};
    properties.E *= stiffening;
    properties.G *= stiffening;
    const Material girder{mat::ElasticSection3D{properties}};
    std::vector<elem::Beam<mat::Timoshenko3D, 3>> elements;
    for (std::size_t e = 0; e <= 2 * n; ++e) {
        elements.emplace_back(&domain.cell(e), e < 2 * n ? column : girder);
    }
    elements.back().set_density(m / (A * L));

    // Clamped bases; the top joints keep their rotations and lose their vertical translation.
    Model model{domain, std::move(elements)};
    model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
    model.prescribe(bc::OnPlane{.axis = 2, .at = h}, 2);

    // The damping and the actions in time are of the model, which keeps a copy of the pattern.
    // The analysis starts from the initial conditions of that pattern.
    model.set_damping(damping);
    model.set_pattern(actions);

    DynamicAnalysis analysis{model};
    History history;
    analysis.set_monitor([&](PetscInt, double t, fall_n::petsc::Unknowns, fall_n::petsc::Unknowns) {
        history.time.push_back(t);
        history.drift.push_back(
            fall_n::io::nodal_dof_value(model, model.displacement(), left_top, 0));
    });
    if (!analysis.solve(
            {.end = periods * natural_period, .dt = natural_period / steps_per_period})) {
        throw std::runtime_error{"the time integration stopped"};
    }
    return history;
}

bool run()
{
    // Free vibration from the velocity v0 of both top joints, undamped, then with Rayleigh
    // damping C = a0 M + a1 K. With both target frequencies at w, the ratio
    // zeta(w') = a0 / (2 w') + a1 w' / 2 has its minimum at w, so the small gap between w and
    // the frequency of the model changes the ratio only to second order.
    bc::Pattern<3> kick;
    for (const std::size_t node : {left_top, right_top}) {
        kick.add_initial_condition({.node_id = node, .velocity = {v0, 0.0, 0.0}});
    }
    const solve::Damping rayleigh =
        solve::Rayleigh::modal({.omega1 = omega, .omega2 = omega, .ratio = zeta});
    const History undamped = integrate(solve::none(), kick);
    const History damped = integrate(rayleigh, kick);
    // Damped response to a uniform base excitation, reported but not checked.
    bc::Pattern<3> shaking;
    shaking.add_excitation({.axis = 0, .acceleration = ground_acceleration});
    const History excited = integrate(rayleigh, shaking);

    // Zero crossings of the undamped drift, interpolated linearly between time levels, and
    // positive peaks of the damped drift, each the vertex of a parabola through three samples.
    const std::vector<double>& t = undamped.time;
    const std::vector<double>& sway = undamped.drift;
    const std::vector<double>& decay = damped.drift;
    if (decay.size() != sway.size() || excited.drift.size() != sway.size()) {
        throw std::runtime_error{"the runs have different time levels"};
    }
    std::vector<double> crossings;
    std::vector<double> crests;
    for (std::size_t i = 1; i + 1 < t.size(); ++i) {
        if (sway[i - 1] * sway[i] < 0.0) {
            const double fraction = sway[i - 1] / (sway[i - 1] - sway[i]);
            crossings.push_back(t[i - 1] + fraction * (t[i] - t[i - 1]));
        }
        if (decay[i] > 0.0 && decay[i] >= decay[i - 1] && decay[i] > decay[i + 1]) {
            const double slope = decay[i + 1] - decay[i - 1];
            const double curvature = decay[i + 1] - 2.0 * decay[i] + decay[i - 1];
            crests.push_back(decay[i] - slope * slope / (8.0 * curvature));
        }
    }
    if (crossings.size() < 2 || crests.size() < 2) {
        throw std::runtime_error{"too few zero crossings or peaks"};
    }
    // Half a period between two crossings; the decrement averaged over the measured cycles.
    const double period =
        2.0 * (crossings.back() - crossings.front()) / static_cast<double>(crossings.size() - 1);
    const double decrement =
        std::log(crests.front() / crests.back()) / static_cast<double>(crests.size() - 1);
    const double reference = 2.0 * std::numbers::pi * zeta / std::sqrt(1.0 - zeta * zeta);
    const double period_error = period / natural_period - 1.0;
    const double decrement_error = decrement / reference - 1.0;
    const bool passed = std::abs(period_error) <= period_tolerance &&
                        std::abs(decrement_error) <= decrement_tolerance;
    const auto magnitude = [](double drift) { return std::abs(drift); };
    const double peak_drift = magnitude(std::ranges::max(excited.drift, {}, magnitude));

    std::ofstream csv{"dynamic_frame.csv"};
    std::println(csv, "t_s,drift_undamped_m,drift_undamped_reference_m,drift_damped_m,"
                      "drift_damped_reference_m,ground_acceleration_m_s2,drift_excited_m");
    for (std::size_t i = 0; i < t.size(); ++i) {
        std::println(csv, "{:.6e},{:.9e},{:.9e},{:.9e},{:.9e},{:.6e},{:.9e}", t[i], sway[i],
                     v0 / omega * std::sin(omega * t[i]), decay[i],
                     v0 / omega_d * std::exp(-zeta * omega * t[i]) * std::sin(omega_d * t[i]),
                     ground_acceleration(t[i]), excited.drift[i]);
    }
    if (!csv) {
        std::println(std::cerr, "dynamic_frame: could not write dynamic_frame.csv");
        return false;
    }

    std::println("dynamic_frame: portal frame, h = {} m, L = {} m, m = {} t, k = {:.4f} MN/m, "
                 "phi = {:.4f}, {} elements per column",
                 h, L, 1000.0 * m, k, phi, n);
    std::println("  period          {:.6e} s, reference {:.6e} s, error {:+.2e} (tolerance {:.0e})",
                 period, natural_period, period_error, period_tolerance);
    std::println("  log decrement   {:.6e}, reference {:.6e}, error {:+.2e} (tolerance {:.0e})",
                 decrement, reference, decrement_error, decrement_tolerance);
    std::println("  base excitation peak drift {:.3e} m, drift ratio {:.2e} (not checked)",
                 peak_drift, peak_drift / h);
    std::println("  time histories in dynamic_frame.csv");
    std::println("  {}", passed ? "PASSED" : "FAILED");
    return passed;
}

} // namespace

int main()
{
    // The session starts PETSc without command-line options, as the test executables do, and
    // finalizes it when main returns, after run() has released every PETSc object.
    const fall_n::petsc::Session session;
    try {
        return run() ? 0 : 1;
    } catch (const std::exception& error) {
        std::println(std::cerr, "dynamic_frame: {}", error.what());
        return 1;
    }
}
