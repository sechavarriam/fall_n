// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Shallow space truss of three bars under a load at its apex, followed with the corotational
// bar up to nine tenths of its limit load and checked against the closed form.
//
// Three supports lie on a circle of radius r in the plane z = 0, 120 degrees apart, and three
// equal bars join them to an apex at height h on the axis. A load P pushes the apex down. By
// symmetry the apex descends along the axis by v, every bar shortens from L to l, and with the
// engineering strain of the corotational bar and a linear elastic steel
//
//     L = sqrt(r^2 + h^2),   l(v) = sqrt(r^2 + (h - v)^2),
//     P(v) = 3 E A (L - l) / L * (h - v) / l.
//
// P grows with v up to a limit load, where the truss snaps through, so the response is not
// linear well before any bar yields. The small-strain bar keeps the stiffness of the reference
// geometry, 3 E A h^2 / L^3, and misses it. The program solves the truss with both, in ten
// load steps, and compares the descent of the corotational model with the closed form at every
// step.
//
// Units: m, MN, MPa.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iostream>
#include <numbers>
#include <print>
#include <vector>

#include <petscsys.h>

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/query.hh>
#include <fall_n/kin/truss/Corotational.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/Session.hh>

using namespace fall_n;

namespace {

constexpr double E = 200000.0; // MPa
constexpr double A = 5.0e-4;   // m²
constexpr double r = 2.0;      // m
constexpr double h = 0.4;      // m
constexpr int num_steps = 10;
constexpr std::size_t apex = 3;

// A descent within 1e-5 of the closed form, relative to the height of the truss.
constexpr double tolerance = 1.0e-5;

// Bars that follow the motion exactly, and the bars of the reference geometry.
using ExactBar = elem::Truss<3, 2, kin::truss::Corotational>;
using LinearBar = elem::Truss<3>;

double reference_length()
{
    return std::sqrt(r * r + h * h);
}

// Load P(v) of the closed form at a descent v of the apex [MN].
double reference_load(double v)
{
    const double L = reference_length();
    const double l = std::sqrt(r * r + (h - v) * (h - v));
    return 3.0 * E * A * (L - l) / L * (h - v) / l;
}

// Descent of the limit load: the maximum of P(v) on (0, h), by golden-section search.
double limit_descent()
{
    const double ratio = (std::sqrt(5.0) - 1.0) / 2.0;
    double low = 0.0;
    double high = h;
    for (int i = 0; i < 80; ++i) {
        const double a = high - ratio * (high - low);
        const double b = low + ratio * (high - low);
        if (reference_load(a) < reference_load(b)) {
            low = a;
        } else {
            high = b;
        }
    }
    return 0.5 * (low + high);
}

// Descent of the closed form under a load below the limit, by bisection on the rising branch.
double reference_descent(double load, double v_limit)
{
    double low = 0.0;
    double high = v_limit;
    for (int i = 0; i < 80; ++i) {
        const double mid = 0.5 * (low + high);
        if (reference_load(mid) < load) {
            low = mid;
        } else {
            high = mid;
        }
    }
    return 0.5 * (low + high);
}

// Three supports on the circle and the apex, with one line cell per bar.
void build(Domain<3>& domain)
{
    for (std::size_t k = 0; k < 3; ++k) {
        const double angle = 2.0 * std::numbers::pi * static_cast<double>(k) / 3.0;
        domain.add_node(k, r * std::cos(angle), r * std::sin(angle), 0.0);
    }
    domain.add_node(apex, 0.0, 0.0, h);
    for (PetscInt k = 0; k < 3; ++k) {
        PetscInt nodes[2] = {k, static_cast<PetscInt>(apex)};
        domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<2>{}, k, nodes);
    }
    domain.build();
}

// Solves the truss of bars of type Bar under the load at the apex in num_steps equal steps.
// Returns the descent of the apex after every step, or nothing when a step does not converge.
template <class Bar>
std::vector<double> descents(double load)
{
    Domain<3> domain;
    build(domain);

    // One material for the three bars. A model of bars is built from its domain, the material
    // and the area, and names its element type when the bar is not the default one.
    const Material steel{mat::LinearElastic1D{E}};
    Model<Bar> model{domain, steel, A};
    for (std::size_t support = 0; support < 3; ++support) {
        model.fix(support);
    }
    model.setup();
    model.add_load(apex, 0.0, 0.0, -load);

    NonlinearAnalysis analysis{model};
    analysis.set_log(solve::Trace::off);
    analysis.begin_incremental({.count = num_steps, .max_bisections = 4});
    std::vector<double> values;
    for (int step = 1; step <= num_steps; ++step) {
        if (!analysis.step() || !analysis.report().converged) {
            return {};
        }
        values.push_back(-io::translation(model, apex)[2]);
    }
    return values;
}

bool run()
{
    const double v_limit = limit_descent();
    const double limit_load = reference_load(v_limit);
    const double load = 0.9 * limit_load;

    const std::vector<double> exact = descents<ExactBar>(load);
    const std::vector<double> linear = descents<LinearBar>(load);
    if (exact.empty() || linear.empty()) {
        std::println(std::cerr, "space_truss: a load step did not converge");
        return false;
    }

    std::ofstream csv{"space_truss.csv"};
    std::println(csv, "load_MN,descent_m,descent_reference_m,descent_small_strain_m");
    double worst = 0.0;
    for (int step = 1; step <= num_steps; ++step) {
        const auto i = static_cast<std::size_t>(step - 1);
        const double p = load * static_cast<double>(step) / static_cast<double>(num_steps);
        const double reference = reference_descent(p, v_limit);
        worst = std::max(worst, std::abs(exact[i] - reference) / h);
        std::println(csv, "{:.9e},{:.9e},{:.9e},{:.9e}", p, exact[i], reference, linear[i]);
    }
    if (!csv) {
        std::println(std::cerr, "space_truss: could not write space_truss.csv");
        return false;
    }

    const bool passed = worst <= tolerance;
    std::println("space_truss: three bars, r = {} m, h = {} m, E A = {} MN", r, h, E * A);
    std::println("  limit load             {:.6e} MN at a descent of {:.6e} m", limit_load,
                 v_limit);
    std::println("  applied load           {:.6e} MN in {} steps", load, num_steps);
    std::println("  descent, corotational  {:.6e} m", exact.back());
    std::println("  descent, closed form   {:.6e} m", reference_descent(load, v_limit));
    std::println("  descent, small strain  {:.6e} m", linear.back());
    std::println("  largest gap            {:.3e} h  (tolerance {:.1e})", worst, tolerance);
    std::println("  load and descents in space_truss.csv");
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
        std::println(std::cerr, "space_truss: {}", error.what());
        return 1;
    }
}
