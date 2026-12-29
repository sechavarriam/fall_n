// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Buckling load and natural frequency of a compressed column, checked against the closed forms of
// Euler and of the vibrating beam under an axial force.
//
// A slender steel column is clamped at its foot and free at its head, where a vertical load P of
// constant direction compresses it. BucklingAnalysis finds the load at which it loses stability,
// Euler's P_cr = pi^2 E I / (4 L^2). The column is then loaded in steps up to 0.8 P_cr with
// corotational beams, and ModalAnalysis finds its first frequency at each step from the tangent
// stiffness. The compression takes stiffness from the column, so the frequency falls, and it
// would reach zero at P_cr.
//
// The deflection of the column obeys E I w'''' + P w'' = omega^2 rho A w. With p = P L^2 / (E I)
// and W = omega L^2 sqrt(rho A / (E I)) the solutions have the wave numbers
//
//     a^2 = sqrt(p^2/4 + W^2) + p/2,    b^2 = sqrt(p^2/4 + W^2) - p/2,
//
// and the conditions at the foot (w = w' = 0) and at the head (w'' = 0, E I w''' + P w' = 0) leave
// a determinant whose first root is W. Without load it is 1 + cosh a cos a = 0, W = 3.516.
//
// Units: m, MN, MPa, s, so a density is in MN s^2/m^4.

#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iostream>
#include <numbers>
#include <print>

#include <petscsys.h>

#include <fall_n/BucklingAnalysis.hh>
#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/ModalAnalysis.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/LoadCombination.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/Session.hh>
#include <fall_n/solve/Control.hh>

using namespace fall_n;

namespace {

constexpr double E = 200000.0;  // Young's modulus of steel [MPa]
constexpr double G = E / 2.6;   // shear modulus for a Poisson ratio of 0.3 [MPa]
constexpr double rho = 7.85e-3; // density, 7850 kg/m^3 [MN s^2/m^4]

constexpr double L = 4.0;                                 // height of the column [m]
constexpr double b = 0.20;                                // section along y [m]
constexpr double h = 0.10;                                // section along z [m]
constexpr double A = b * h;                               // [m^2]
constexpr double Iy = b * h * h * h / 12.0;               // weak axis, sway along z [m^4]
constexpr double Iz = h * b * b * b / 12.0;               // strong axis, sway along y [m^4]
constexpr double J = b * h * h * h / 3.0 * (1.0 - 0.315); // Saint-Venant, approximate [m^4]
constexpr double kappa = 5.0 / 6.0;                       // shear correction factor [-]

constexpr std::size_t n = 20;        // elements along the height
constexpr int num_steps = 4;         // load steps up to the largest load
constexpr double highest = 0.8;      // largest load over the buckling load [-]
constexpr double tolerance = 5.0e-3; // relative, on the load and on the frequencies [-]

/// Beam that follows the rotation of its axis, so that its tangent stiffness holds the axial force.
using Column = elem::Beam<mat::Timoshenko3D, 3, kin::beam::Corotational>;

/// Determinant of the end conditions at the dimensionless load p and frequency W.
double end_determinant(double p, double W)
{
    const double s = std::sqrt(0.25 * p * p + W * W);
    const double a = std::sqrt(s + 0.5 * p);
    const double c = std::sqrt(s - 0.5 * p);
    const double head_moment = c * c * std::cosh(c) + a * a * std::cos(a);
    const double head_shear = a * a * c * std::cosh(c) + c * c * c * std::cos(a);
    return head_moment * head_shear - (c * c * std::sinh(c) + a * c * std::sin(a)) *
                                          (a * a * c * std::sinh(c) - a * c * c * std::sin(a));
}

/// First natural frequency of the column under the axial load P [rad/s], by bisection.
double reference_frequency(double P)
{
    const double p = P * L * L / (E * Iy);
    double low = 1.0e-6;
    double high = 4.0; // between the first root without load, 3.516, and the second one
    for (int i = 0; i < 60; ++i) {
        const double middle = 0.5 * (low + high);
        (end_determinant(p, middle) > 0.0 ? low : high) = middle;
    }
    return low / (L * L) * std::sqrt(E * Iy / (rho * A));
}

// Builds and solves the model, writes the CSV and returns true when the checks pass. Every PETSc
// object of the model lives in this function, so it is gone before the PETSc session ends.
bool run()
{
    // Nodes 0 to n from the foot to the head, along x.
    Domain<3> domain;
    for (std::size_t i = 0; i <= n; ++i) {
        domain.add_node(i, L * static_cast<double>(i) / n, 0.0, 0.0);
    }
    for (std::size_t e = 0; e < n; ++e) {
        std::array<PetscInt, 2> nodes{static_cast<PetscInt>(e), static_cast<PetscInt>(e + 1)};
        domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<1>{}, e, nodes.data());
    }
    domain.build();

    const Material section{mat::ElasticSection3D{
        {.E = E, .G = G, .A = A, .Iy = Iy, .Iz = Iz, .J = J, .ky = kappa, .kz = kappa}}};
    Model<Column> model{domain, section};
    model.set_density(rho);
    model.fix(0);
    model.setup();
    model.load_case("axial").add_load(n, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    // The load case is 1 MN, so the factor of the first mode is the buckling load in MN. The
    // analysis leaves the model as it was.
    BucklingAnalysis buckling{model};
    if (!buckling.solve(1, bc::LoadCombination{{"axial", 1.0}})) {
        std::println(std::cerr, "column_stability: no buckling load was found");
        return false;
    }
    const double critical = buckling.critical_factor(0);
    const double euler = std::numbers::pi * std::numbers::pi * E * Iy / (4.0 * L * L);
    bool passed = std::abs(critical / euler - 1.0) <= tolerance;

    std::println("column_stability: clamped-free steel column, L = {} m, {} elements", L, n);
    std::println("  buckling load    {:.6e} MN, reference {:.6e} MN, error {:+.2e}", critical,
                 euler, critical / euler - 1.0);
    std::println("   P/P_cr   f [Hz]     reference   error");

    std::ofstream csv{"column_stability.csv"};
    std::println(csv, "load_MN,frequency_Hz,frequency_reference_Hz");

    // The stiffness of the modes is the tangent at the accepted state, which holds the axial
    // force of the step.
    ModalAnalysis modal{model};
    modal.set_stiffness(solve::Stiffness::tangent);
    const auto check_frequency = [&](double P) {
        if (!modal.solve(1)) {
            std::println(std::cerr, "column_stability: no mode was found under {} MN", P);
            return false;
        }
        const double f = modal.frequency(0);
        const double reference = reference_frequency(P) / (2.0 * std::numbers::pi);
        const double error = f / reference - 1.0;
        std::println("   {:.2f}     {:.5f}    {:.5f}     {:+.2e}", P / critical, f, reference,
                     error);
        std::println(csv, "{:.9e},{:.9e},{:.9e}", P, f, reference);
        return std::abs(error) <= tolerance;
    };
    passed = check_frequency(0.0) && passed;

    // From rest to 0.8 P_cr in four steps, with the modes after each.
    NonlinearAnalysis analysis{model};
    analysis.begin_incremental({.count = num_steps}, solve::LoadControl{bc::LoadCombination{
                                                         {"axial", highest * critical}}});
    for (int i = 0; i < num_steps; ++i) {
        if (!analysis.step()) {
            std::println(std::cerr, "column_stability: load step {} did not converge", i + 1);
            return false;
        }
        passed = check_frequency(model.load_factor("axial")) && passed;
    }
    if (!csv) {
        std::println(std::cerr, "column_stability: could not write column_stability.csv");
        return false;
    }
    std::println("  tolerance {:.0e}; frequencies in column_stability.csv", tolerance);
    std::println("  {}", passed ? "PASSED" : "FAILED");
    return passed;
}

} // namespace

int main()
{
    // The session starts PETSc without command-line options, and finalizes it when main returns,
    // after run() has released every PETSc object.
    const fall_n::petsc::Session session;
    try {
        return run() ? 0 : 1;
    } catch (const std::exception& error) {
        std::println(std::cerr, "column_stability: {}", error.what());
        return 1;
    }
}
