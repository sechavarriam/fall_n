// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Reinforced-concrete cantilever column of fiber-section beam elements under a constant axial
// load and a cyclic lateral drift at the top, solved with Newton's method under displacement
// control. The column is the reference column of the library, rc::reference_column: 3.2 m
// tall, 0.25 m x 0.25 m, eight 16 mm bars, Kent-Park concrete (confined in the core) and
// Menegotto-Pinto bars. Clamped at z = 0, it carries P = 0.10 f'c A_g and its top is driven
// along x through two cycles at each drift of 0.25, 0.5, 1 and 2 %. Checks, with the
// references derived in README.md: (1) the first lateral step has the stiffness 3 EI / L^3 of
// the elastic section within 5 %; (2) every step converged; (3) the base shear at the first
// +2 % peak lies between M_y / L and 1.5 M_n / L; (4) at every drift level the peak base shear
// of the second cycle is within 15 % of the first.
//
// Units: m, MN, MPa.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iostream>
#include <print>
#include <vector>

#include <petscsys.h>

#include <fall_n/Domain.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/Cyclic.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/gauss/Lobatto.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/sections.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/petsc/Session.hh>
#include <fall_n/petsc/check.hh>

using namespace fall_n;

namespace {

constexpr auto& specimen = rc::reference_column;
constexpr double L = specimen.height; // [m]
constexpr double P =                  // axial load 0.10 f'c A_g [MN]
    0.10 * specimen.concrete_fpc_mpa * specimen.section_b_m * specimen.section_h_m;

// Protocol: cycles 0 -> +A -> 0 -> -A -> 0 with A = drift L, each quarter in equal steps.
constexpr std::array<double, 4> drift_levels{0.0025, 0.005, 0.01, 0.02}; // [-]
constexpr std::size_t cycles_per_level = 2;
constexpr std::size_t steps_per_quarter = 8;
constexpr std::size_t steps_per_cycle = 4 * steps_per_quarter;
constexpr int preload_steps = 4; // steps that bring the axial load to P

// Shears derived by hand in README.md from the section data and P [MN].
constexpr double first_yield_shear = 21.7e-3; // V_y = M_y / L
constexpr double nominal_shear = 25.5e-3;     // V_n = M_n / L, ACI 318-19 stress block

// Four-node Timoshenko elements with three Gauss-Lobatto sections each, so one section sits
// at the base, where the moment is largest.
constexpr std::size_t num_elements = 4;
constexpr std::size_t nodes_per_element = 4;
constexpr std::size_t top = num_elements * (nodes_per_element - 1); // id of the top node

using BeamElement = elem::TimoshenkoBeam<nodes_per_element>;
using ColumnModel = Model<BeamElement>;

// Top displacement u_x at the end of every lateral step, from 0 at step 0 [m].
std::vector<double> lateral_protocol()
{
    std::vector<double> u{0.0};
    for (const double drift : drift_levels) {
        for (std::size_t cycle = 0; cycle < cycles_per_level; ++cycle) {
            for (const double end : {drift * L, 0.0, -drift * L, 0.0}) {
                const double start = u.back();
                for (std::size_t s = 1; s <= steps_per_quarter; ++s) {
                    u.push_back(start + (end - start) * double(s) / double(steps_per_quarter));
                }
            }
        }
    }
    return u;
}

// Base shear [MN]: the x force of the top element at the top node, which holds the prescribed
// drift. No other lateral force acts, so it equals the shear at the base.
double base_shear(ColumnModel& model)
{
    auto& element = model.elements().back();
    const Eigen::VectorXd f = element.internal_force(element.gather(model.displacement()));
    return f[6 * (nodes_per_element - 1)]; // u_x of the last node of the element
}

// Builds and runs the model, writes the CSV and returns true when every check passes. Every
// PETSc object lives in this function, so it is gone before the PETSc session ends.
bool run()
{
    Domain<3> domain;
    for (std::size_t i = 0; i <= top; ++i) {
        domain.add_node(i, 0.0, 0.0, L * static_cast<double>(i) / static_cast<double>(top));
    }
    for (std::size_t e = 0; e < num_elements; ++e) {
        PetscInt nodes[nodes_per_element];
        for (std::size_t k = 0; k < nodes_per_element; ++k) {
            nodes[k] = static_cast<PetscInt>(e * (nodes_per_element - 1) + k);
        }
        domain.add_cell<mesh::Lagrange<3, nodes_per_element>>(gauss::Lobatto<3>{}, e, nodes);
    }
    domain.build();

    // The fiber section of the specimen, 84 concrete fibers and 8 bars, copied to every station.
    const rc::ColumnSpec section = rc::column_spec(specimen);
    const auto material = rc::make_section(section);
    std::vector<BeamElement> elements;
    for (auto& cell : domain.cells()) {
        elements.emplace_back(&cell, material);
    }

    // The model type, Model<Element>, comes from the elements.
    Model model{domain, std::move(elements)};
    model.fix(bc::OnPlane{.axis = 2, .at = 0.0}); // clamp at the base
    model.prescribe(top, 0, 0.0);                 // u_x of the top node is driven by the protocol
    model.setup();
    model.add_load(top, 0.0, 0.0, -P, 0.0, 0.0, 0.0); // reference load, scaled by the control

    // Control law, absolute in the pseudo-time p as solve::Control asks: the axial load grows
    // to P over the preload steps with u_x = 0 at the top, then stays while u_x follows the
    // protocol, one sample per step.
    const std::vector<double> history = lateral_protocol();
    const int total_steps = preload_steps + static_cast<int>(history.size()) - 1;
    const double p_preload = static_cast<double>(preload_steps) / total_steps;
    auto loading = solve::make_control([&](double p, Vec f_full, Vec f_ext, ColumnModel* column) {
        FALL_N_PETSC_CHECK(VecCopy(f_full, f_ext));
        FALL_N_PETSC_CHECK(VecScale(f_ext, std::min(p / p_preload, 1.0)));
        const double q = std::max(p - p_preload, 0.0) / (1.0 - p_preload);
        column->set_prescribed(top, 0, bc::sampled_displacement(q, history));
    });

    // Newton with backtracking and a direct LU solve, the default profile; a step that fails
    // is bisected up to 4 levels before the run stops.
    NonlinearAnalysis analysis{model};
    analysis.set_log(fall_n::solve::Trace::off);
    analysis.begin_incremental({.count = total_steps, .max_bisections = 4}, std::move(loading));

    std::ofstream csv{"rc_column_cyclic.csv"};
    std::println(csv, "step,drift_pct,top_displacement_mm,base_shear_kN,converged");
    std::vector<double> shear; // base shear after lateral step k, k = 0 after the preload [MN]
    bool converged = true;
    int iterations = 0;
    for (int k = 1; k <= total_steps && converged; ++k) {
        // Converged means SNES converged, not accepted on a small residual.
        converged =
            analysis.step() && analysis.report().converged && !analysis.report().by_residual;
        iterations += analysis.report().num_iter;
        if (k < preload_steps)
            continue;
        // A failed step leaves the last accepted state, so its row gives the target and flag 0.
        const auto step = static_cast<std::size_t>(k - preload_steps);
        const double u = converged ? io::translation(model, top)[0] : history[step];
        shear.push_back(converged ? base_shear(model) : 0.0);
        std::println(csv, "{},{:.4f},{:.4f},{:.4f},{:d}", step, 100.0 * u / L, 1.0e3 * u,
                     1.0e3 * shear.back(), converged ? 1 : 0);
    }
    std::println("rc_column_cyclic: L = {} m, P = {:.1f} kN, {} four-node fiber elements, {} steps",
                 L, 1.0e3 * P, num_elements, total_steps);
    if (!csv || !converged) {
        std::println("  {}\n  FAILED", converged ? "could not write the CSV" : "a step failed");
        return false;
    }

    // 1. Initial stiffness, with EI_y = sum of E A z^2 over the fibers of the elastic section.
    const double EI = rc::make_elastic_section(section).tangent()(1, 1); // [MN m^2]
    const double stiffness = shear[1] / history[1];
    const double stiffness_ratio = stiffness / (3.0 * EI / (L * L * L));
    // 3. Shear at the end of the first quarter of the first 2 % cycle.
    const double peak_shear =
        shear[(drift_levels.size() - 1) * cycles_per_level * steps_per_cycle + steps_per_quarter];
    // 4. Largest |V| of each cycle, then cycle 2 over cycle 1 at each level. Cycle n holds the
    //    steps n steps_per_cycle + 1 to (n + 1) steps_per_cycle.
    std::array<double, drift_levels.size() * cycles_per_level> cycle_peak{};
    for (std::size_t k = 1; k < shear.size(); ++k) {
        auto& peak = cycle_peak[(k - 1) / steps_per_cycle];
        peak = std::max(peak, std::abs(shear[k]));
    }
    std::array<double, drift_levels.size()> cycle_ratio{};
    for (std::size_t level = 0; level < drift_levels.size(); ++level) {
        cycle_ratio[level] =
            cycle_peak[level * cycles_per_level + 1] / cycle_peak[level * cycles_per_level];
    }

    const bool passed =
        std::abs(stiffness_ratio - 1.0) <= 0.05 && peak_shear >= first_yield_shear &&
        peak_shear <= 1.5 * nominal_shear &&
        std::ranges::all_of(cycle_ratio, [](double r) { return std::abs(r - 1.0) <= 0.15; });
    std::println("  initial stiffness {:.4f} MN/m, 3 EI/L^3 = {:.4f} MN/m, ratio {:.3f} (5 %)",
                 stiffness, 3.0 * EI / (L * L * L), stiffness_ratio);
    std::println("  every step converged, {} Newton iterations", iterations);
    std::println("  shear at the first +2 % peak {:.2f} kN, bounds {:.2f} and {:.2f} kN",
                 1.0e3 * peak_shear, 1.0e3 * first_yield_shear, 1.5e3 * nominal_shear);
    std::println("  cycle 2 / cycle 1 peak shear, 0.25 to 2 %: {::.3f} (15 %)", cycle_ratio);
    std::println("  hysteresis in rc_column_cyclic.csv\n  {}", passed ? "PASSED" : "FAILED");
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
        std::println(std::cerr, "rc_column_cyclic: {}", error.what());
        return 1;
    }
}
