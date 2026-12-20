// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Moment–curvature response of a reinforced-concrete fiber section under constant axial load.
//
// A 300 x 500 mm rectangle of Kent–Park concrete with four 20 mm Menegotto–Pinto bars at each
// of its top and bottom faces carries the axial compression P = 0.1 f'c A_g while the
// curvature κ_y grows in equal steps, the top face (z = +h/2) in compression. At each step
// Newton's method finds the centroid strain ε₀ that keeps N = −P, and the fibers commit the
// converged state. The program writes κ_y, M_y and ε₀ to fiber_section.csv and checks three
// hand calculations of README.md: the initial EI, the first-yield moment, and a moment that
// does not decrease before the extreme compression fiber reaches ε_c0 = 0.002.
//
// Units: m, MN, MPa (MN/m²). Moments are printed and written in kN·m.

#include <fall_n/Material.hh>
#include <fall_n/mat/BeamStrain.hh>
#include <fall_n/mat/FiberSection.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/rc/modulus.hh>
#include <fall_n/rc/sections.hh>
#include <fall_n/petsc/Session.hh>

#include <array>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <utility>
#include <vector>

namespace {

constexpr double b = 0.30;                         // section width along y [m]
constexpr double h = 0.50;                         // section depth along z [m]
constexpr double cover = 0.040;                    // distance from a face to the bar centres [m]
constexpr double bar_diameter = 0.020;             // longitudinal bar diameter [m]
constexpr double fpc = 30.0;                       // concrete compressive strength f'c [MPa]
constexpr double fy = 420.0;                       // steel yield stress f_y [MPa]
constexpr double Es = fall_n::rc::bar_modulus_MPa; // steel modulus E_s, 200 000 [MPa]
constexpr double hardening = 0.01;                 // Menegotto–Pinto hardening ratio b [-]
constexpr double R0 = 20.0;             // Menegotto–Pinto curvature R₀, the law's default [-]
constexpr double eps_c0 = 0.002;        // Kent–Park strain at the peak stress f'c [-]
constexpr double P = 0.1 * fpc * b * h; // axial compression 0.1 f'c A_g [MN]

constexpr int num_rows = 50;       // concrete fiber rows over the depth h [-]
constexpr int num_steps = 400;     // curvature steps after the axial load [-]
constexpr double kappa_max = 0.04; // final curvature [1/m]

constexpr double z_bar = 0.5 * h - cover; // distance from the centroid to each bar row [m]
constexpr double d = h - cover;           // effective depth of the bottom bars [m]
constexpr double eps_y = fy / Es;         // yield strain of the bars [-]
constexpr double bar_area = fall_n::rc::bar_area(bar_diameter); // one bar [m²]

using SectionStrain = fall_n::mat::Timoshenko3D::strain_type; // (ε₀, κ_y, κ_z, γ_y, γ_z, θ')
using Section = fall_n::Material<fall_n::mat::Timoshenko3D>;

// Fiber section: one concrete patch over the whole b x h, split into rows (the strain does
// not vary across the width under κ_y), and the eight bars on top of it.
Section make_rc_section()
{
    // Concrete without tensile strength, as flexural theory assumes. Kent–Park reads an
    // empty f_t as 0.10 f'c, so a negligible positive f_t stands for zero.
    const fall_n::mat::KentParkParameters no_tension{.fc = fpc, .ft = 1.0e-6 * fpc};
    const auto concrete = [&] { return fall_n::rc::make_concrete(no_tension); };
    const auto steel = [] { return fall_n::rc::make_steel({.E = Es, .fy = fy, .b = hardening}); };

    std::vector<fall_n::mat::Fiber> fibers;
    fall_n::rc::add_patch(fibers,
                          {.y = {-0.5 * b, 0.5 * b},
                           .z = {-0.5 * h, 0.5 * h},
                           .num_y = 1,
                           .num_z = num_rows,
                           .role = fall_n::mat::FiberRole::unconfined},
                          concrete);

    const double y_bar = 0.5 * b - cover; // outer bars of a row [m]
    const std::array<std::pair<double, double>, 8> bars{{{-y_bar, z_bar},
                                                         {-y_bar / 3, z_bar},
                                                         {y_bar / 3, z_bar},
                                                         {y_bar, z_bar},
                                                         {-y_bar, -z_bar},
                                                         {-y_bar / 3, -z_bar},
                                                         {y_bar / 3, -z_bar},
                                                         {y_bar, -z_bar}}};
    fall_n::rc::add_bars(
        fibers, {.positions = bars, .area = bar_area, .role = fall_n::mat::FiberRole::steel},
        steel);

    // Shear and torsion close elastically; they do not enter the bending response.
    const double G = fall_n::mat::shear_modulus(fall_n::rc::kent_park_modulus(fpc), 0.2);
    fall_n::mat::FiberSection3D section{
        {.G = G, .ky = 5.0 / 6.0, .kz = 5.0 / 6.0, .J = fall_n::rc::torsion_constant(b, h)},
        std::move(fibers)};
    // The section keeps the fiber histories, so the material takes the inelastic update.
    return fall_n::Material{std::move(section)};
}

// Newton's method on N(ε₀) = −P at fixed κ_y, with the slope dN/dε₀ = D(0,0) of the section
// tangent. The committed fiber histories do not change. Returns false without convergence.
bool solve_axial_strain(const Section& section, double kappa, double& eps_axial)
{
    for (int iteration = 0; iteration < 50; ++iteration) {
        const SectionStrain e{eps_axial, kappa, 0.0, 0.0, 0.0, 0.0};
        const double residual = section.stress(e).axial_force() + P;
        if (std::abs(residual) <= 1.0e-10 * P)
            return true;
        eps_axial -= residual / section.tangent(e)(0, 0);
    }
    return false;
}

// First-yield moment by strain compatibility (README.md): bottom bars at ε_y, top bars
// elastic, Kent–Park parabola over the compression depth c, no concrete in tension. The
// depth c solves C_c + C_s − T = P by bisection; returns M_y [MN·m] about the centroid.
double hand_yield_moment()
{
    const double steel_area = 4.0 * bar_area; // one bar row [m²]
    const double sigma_y = fy * (hardening + (1.0 - hardening) * std::pow(2.0, -1.0 / R0));
    const auto resultants = [&](double c) {
        const double kappa = eps_y / (d - c);
        const double eta = kappa * c / eps_c0; // top strain over ε_c0
        const double Cc = b * fpc * c * (eta - eta * eta / 3.0);
        const double Mc = // about the centroid, through the first moment about the axis
            Cc * (0.5 * h - c) + b * fpc * c * c * (2.0 * eta / 3.0 - eta * eta / 4.0);
        const double Cs = steel_area * Es * kappa * (c - cover);
        const double T = steel_area * sigma_y;
        return std::pair{Cc + Cs - T - P, Mc + (Cs + T) * z_bar};
    };
    // The parabola holds while the top strain stays below ε_c0, so c < ε_c0 d/(ε_y + ε_c0).
    double lower = 1.0e-3 * h;
    double upper = eps_c0 * d / (eps_y + eps_c0);
    for (int iteration = 0; iteration < 100; ++iteration) {
        const double middle = 0.5 * (lower + upper);
        if (resultants(middle).first > 0.0)
            upper = middle;
        else
            lower = middle;
    }
    return resultants(0.5 * (lower + upper)).second;
}

int run()
{
    Section section = make_rc_section();

    // Check 1: initial EI against the gross section plus the bars, E_c b h³/12 + E_s Σ A z².
    // The Kent–Park law starts with the slope E_c = 2 f'c/ε_c0 = 1000 f'c.
    const double Ec = 2.0 * fpc / eps_c0;
    const double EI_bars = Es * 8.0 * bar_area * z_bar * z_bar;
    const double EI_hand = Ec * b * h * h * h / 12.0 + EI_bars;
    const double EI_aci = fall_n::rc::aci_modulus(fpc) * b * h * h * h / 12.0 + EI_bars;
    const auto D0 = section.tangent(SectionStrain{}); // tangent of the unloaded section
    const double EI_fibers = D0(1, 1);
    const double Ec_fibers = (D0(0, 0) - Es * 8.0 * bar_area) / (b * h); // from EA [MPa]
    const double EI_gap = std::abs(EI_fibers - EI_hand) / EI_hand;

    // Axial load at κ_y = 0, then the curvature steps; row 0 of the CSV is the loaded state.
    std::ofstream csv{"fiber_section.csv"};
    csv << "step,curvature,moment,axial_strain\n" << std::setprecision(10);
    double eps_axial = 0.0;
    double previous_moment = 0.0;
    double prior_bar_strain = 0.0;
    double yield_moment = 0.0; // M_y interpolated to the bottom-bar strain ε_y [MN·m]
    double yield_kappa = 0.0;  // κ_y at that point [1/m]
    int yield_step = -1;
    int crush_step = -1; // first step with the top face past ε_c0
    bool monotonic = true;
    for (int step = 0; step <= num_steps; ++step) {
        const double kappa = kappa_max * step / num_steps;
        if (!solve_axial_strain(section, kappa, eps_axial)) {
            std::cerr << "fiber_section: no axial equilibrium at step " << step << '\n';
            return 1;
        }
        const SectionStrain e{eps_axial, kappa, 0.0, 0.0, 0.0, 0.0};
        const double moment = section.stress(e).moment_y();
        section.commit(e);
        csv << step << ',' << kappa << ',' << 1000.0 * moment << ',' << eps_axial << '\n';

        const double top_strain = eps_axial - 0.5 * h * kappa; // extreme compression fiber
        const double bar_strain = eps_axial + z_bar * kappa;   // bottom bars, z = −z_bar
        if (step > 0 && yield_step < 0 && bar_strain >= eps_y) {
            const double t = (eps_y - prior_bar_strain) / (bar_strain - prior_bar_strain);
            yield_moment = previous_moment + t * (moment - previous_moment);
            yield_kappa = kappa - (1.0 - t) * kappa_max / num_steps;
            yield_step = step;
        }
        if (crush_step < 0 && top_strain < -eps_c0)
            crush_step = step;
        // Check 3: no decrease while the top face is within ε_c0.
        if (step > 0 && crush_step < 0 && moment < previous_moment)
            monotonic = false;
        previous_moment = moment;
        prior_bar_strain = bar_strain;
    }
    if (!csv) {
        std::cerr << "fiber_section: cannot write fiber_section.csv\n";
        return 1;
    }

    // Check 2: first-yield moment against strain compatibility.
    const double yield_hand = hand_yield_moment();
    const double yield_gap = std::abs(yield_moment - yield_hand) / yield_hand;
    const bool passed = EI_gap <= 0.02 && yield_step > 0 && yield_gap <= 0.05 && monotonic;

    std::cout << std::fixed << std::setprecision(1) << "fiber_section: 300 x 500 mm, " << num_rows
              << " concrete rows + 8 bars, P = " << 1000 * P << " kN\n"
              << "  E_c of the concrete fibers = " << Ec_fibers
              << " MPa; Kent-Park 1000 f'c = " << Ec
              << " MPa, ACI 318 4700 sqrt(f'c) = " << fall_n::rc::aci_modulus(fpc) << " MPa\n"
              << std::setprecision(2) << "  EI: fibers " << EI_fibers << " MN m2, hand " << EI_hand
              << " MN m2, gap " << 100 * EI_gap << " % (tolerance 2 %); hand with "
              << "the ACI modulus " << EI_aci << " MN m2\n"
              << "  first yield at step " << yield_step << ", kappa = " << std::setprecision(5)
              << yield_kappa << " 1/m: M = " << std::setprecision(2) << 1000 * yield_moment
              << " kN m, hand " << 1000 * yield_hand << " kN m, gap " << 100 * yield_gap
              << " % (tolerance 5 %)\n"
              << "  moment nondecreasing until the top face passes 0.002 at step " << crush_step
              << ": " << (monotonic ? "yes" : "no") << '\n'
              << "  M = " << 1000 * previous_moment << " kN m at kappa = " << kappa_max
              << " 1/m; wrote fiber_section.csv (" << num_steps + 1 << " rows)\n"
              << (passed ? "PASSED" : "FAILED") << '\n';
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
        std::cerr << "fiber_section: " << error.what() << '\n';
        return 1;
    }
}
