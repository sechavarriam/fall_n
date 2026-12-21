// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Two-scale (FE²) analysis of a reinforced-concrete cantilever column, two-way coupled, under a
// constant axial load and a monotonic lateral drift.
//
// Macro scale: rc::reference_column (3.2 m, 0.25 m x 0.25 m, eight 16 mm bars, f'c = 30 MPa),
// clamped at z = 0, of eight two-node Timoshenko beams with one section point each; the seven
// upper ones keep the elastic fiber section of the column. Local scale: the base element is a
// block of 2 x 2 x 2 quadratic hexahedra of Ko-Bathe concrete with the bars embedded as
// Menegotto-Pinto trusses, as fe2::ContinuumLocal builds it. Its end faces move with the end
// sections of the beam, and its homogenized forces and tangent, carried to the section point by
// fe2::ConjugateLocal, are the section law of the base element. The top carries
// P = 0.10 f'c A_g, reached in two steps, then a drift that grows to 1 % in 40 steps. Checks:
//   1. Before the first crack, the base shear matches an independent single-scale run of the same
//      column whose base element has the elastic section D_P, the homogenized tangent of the
//      local model under P, within a bound that grows with the drift (derived in run_all): the
//      Ko-Bathe concrete is not linear before it cracks.
//   2. Every step meets the tolerance of the two-way loop; the program prints the staggered
//      iterations of each step.
//
// Units: m, MN, MPa.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iostream>
#include <print>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petscsys.h>

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/fe2/Analysis.hh>
#include <fall_n/fe2/BeamBridge.hh>
#include <fall_n/fe2/ConjugateLocal.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/CoupledModel.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/Session.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/sections.hh>
#include <fall_n/solve/Control.hh>

using namespace fall_n;

namespace {

constexpr auto& specimen = rc::reference_column;
constexpr double L = specimen.height;                          // [m]
constexpr double b = specimen.section_b_m;                     // section width [m]
constexpr double h = specimen.section_h_m;                     // section depth [m]
constexpr double P = 0.10 * specimen.concrete_fpc_mpa * b * h; // axial load 0.10 f'c A_g [MN]
constexpr std::size_t num_elements = 8;                        // beams of 0.4 m
constexpr double Le = L / num_elements;                        // element length [m]
constexpr std::size_t top = num_elements;                      // id of the top node
constexpr int preload_steps = 2;                               // steps that bring the load to P
constexpr int lateral_steps = 40;                              // steps of 0.025 % drift
constexpr int total_steps = preload_steps + lateral_steps;
constexpr double max_drift = 0.01;         // drift at the last step [-]
constexpr double local_tolerance = 1.0e-3; // residual reduction of a local solve [-]
constexpr double force_tolerance = 1.0e-3; // force residual of the two-way loop [-]

using BeamElement = elem::Beam<mat::Timoshenko3D, 3>;
using ColumnModel = Model<BeamElement>;
using Block = fe2::ContinuumLocal<>;          // Ko-Bathe concrete and bars, small strains
using SiteModel = fe2::ConjugateLocal<Block>; // the block, read at the section point
using Matrix6 = Eigen::Matrix<double, 6, 6>;

// Nodes 0 to 8 on the z axis, one two-node cell with one Gauss point per element.
void build_column(Domain<3>& domain)
{
    for (std::size_t i = 0; i <= num_elements; ++i)
        domain.add_node(i, 0.0, 0.0, static_cast<double>(i) * Le);
    for (std::size_t e = 0; e < num_elements; ++e) {
        PetscInt nodes[2] = {static_cast<PetscInt>(e), static_cast<PetscInt>(e + 1)};
        domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<1>{}, e, nodes);
    }
    domain.build();
}

// Clamps the base, frees u_x of the top for the control law and sets the reference load -P.
void load_column(ColumnModel& model)
{
    model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
    model.prescribe(top, 0, 0.0);
    model.setup();
    model.add_load(top, 0.0, 0.0, -P, 0.0, 0.0, 0.0);
}

// Control law, absolute in the pseudo-time p as solve::Control asks: the axial load grows to P
// over the preload steps and stays, while u_x of the top is 0 and then grows linearly to
// max_drift L.
auto loading()
{
    return solve::make_control([](double p, Vec f_full, Vec f_ext, ColumnModel* column) {
        const double p_preload = static_cast<double>(preload_steps) / total_steps;
        FALL_N_PETSC_CHECK(VecCopy(f_full, f_ext));
        FALL_N_PETSC_CHECK(VecScale(f_ext, std::min(p / p_preload, 1.0)));
        const double q = std::max(p - p_preload, 0.0) / (1.0 - p_preload);
        column->set_prescribed(top, 0, q * max_drift * L);
    });
}

// Base shear [MN]: the x force of the top element at the top node, which holds the prescribed
// drift. No other lateral force acts, so it equals the shear at the base.
double base_shear(ColumnModel& model)
{
    auto& element = model.elements().back();
    const Eigen::VectorXd f = element.internal_force(element.gather(model.displacement()));
    return f[6]; // u_x of the second node
}

// One accepted step of the two-scale run.
struct Step {
    double drift{0.0};     // drift u_x / L of the top [-]
    double shear{0.0};     // base shear [MN]
    double stiffness{0.0}; // EI_y = D(1,1) of the homogenized tangent [MN m^2]
    int iterations{0};     // staggered iterations of the step [-]
    double residual{0.0};  // force residual of the two-way loop at acceptance [-]
    int cracked{0};        // cracked material points of the local model [-]
};

// Runs the two-scale model and returns its steps and D_P, with fewer steps when one fails. Every
// PETSc object lives in this function, so it is gone before the PETSc session ends.
std::pair<std::vector<Step>, Matrix6> run_two_scale(const rc::ColumnSpec& section)
{
    // Every element gets the elastic fiber section; in every coupled step the analysis replaces
    // the one of the base element by the law of its local model.
    Domain<3> domain;
    build_column(domain);
    ColumnModel model{domain, rc::make_elastic_section(section)};
    load_column(model);
    fe2::BeamBridge bridge{model};

    // The block of the base element: the section of the column, its bars at their positions.
    fe2::LocalSpec spec{
        .width = b, .height = h, .nx = 2, .ny = 2, .nz = 2, .hex_order = mesh::Hex::hex27};
    for (const auto& [y, z] : rc::place_bars(section))
        spec.bars.push_back(
            {.y = y, .z = z, .area = rc::bar_area(section), .diameter = section.bar_diameter});
    fe2::Coordinator coordinator;
    coordinator.add(bridge.extract_ends(0));
    coordinator.build(spec);

    // Ko-Bathe concrete of f'c and the default bars (f_y = 420 MPa). A local solve converges when
    // its residual falls to local_tolerance of its initial value, and the first one, at rest,
    // takes one increment. The tangent is the condensed one without correction, every crack
    // counts, whatever its opening, and no VTK is written.
    Block block{coordinator.domains()[0],
                specimen.concrete_fpc_mpa,
                ".",
                {.newton = {.max_iter = 100, .atol = 1.0e-10, .rtol = local_tolerance},
                 .first = {.count = 1, .max_bisections = 0},
                 .substep = {.when = fe2::Substep::on_failure},
                 .tangent = {.correction = fe2::Correction::none, .floor = 0.0},
                 .min_opening = 0.0,
                 .vtk = {.interval = 0}}};
    std::vector<std::pair<fe2::Site, SiteModel>> locals;
    locals.emplace_back(bridge.find_site(0),
                        SiteModel{std::move(block), {.station = fe2::Station::midspan}});

    NonlinearAnalysis solver{model};
    solver.set_log(fall_n::solve::Trace::off);
    fe2::Analysis analysis{solver,
                           fe2::CoupledModel{bridge, std::move(locals)},
                           {.coupling = fe2::Coupling::two_way,
                            .max_iter = 20,
                            .rtol = {.force = force_tolerance, .tangent = 1.0e-2},
                            .section = {.width = b, .height = h}}};
    std::vector<Step> steps;
    Matrix6 tangent = Matrix6::Zero();
    if (!analysis.initialize())
        return {steps, tangent};

    solver.begin_incremental({.count = total_steps, .max_bisections = 0}, loading());
    for (int k = 1; k <= total_steps; ++k) {
        // A step counts only when the exchange met the tolerance (stop reason converged).
        const bool accepted = analysis.step();
        const auto& report = analysis.report();
        if (!accepted || report.stop_reason != fe2::StopReason::converged) {
            std::println(std::cerr, "fe2_column: step {} stopped: {}", k,
                         fe2::to_string(report.stop_reason));
            break;
        }
        const auto& response = analysis.responses()[0]; // forces and tangent at the section point
        if (k == preload_steps)
            tangent = response.tangent;
        const auto& block_model = analysis.model().locals()[0].inner();
        steps.push_back({.drift = io::translation(model, top)[0] / L,
                         .shear = base_shear(model),
                         .stiffness = response.tangent(1, 1),
                         .iterations = report.num_iter,
                         .residual = report.worst.force,
                         .cracked = block_model.crack_report().num_cracked_points});
    }
    return {steps, tangent};
}

// Base shear [MN] after every step of the same column whose base element has the elastic section
// D and whose other elements keep the elastic fiber section.
std::vector<double> run_reference(const rc::ColumnSpec& section, const Matrix6& D)
{
    Domain<3> domain;
    build_column(domain);
    mat::ElasticSection3D homogenized{mat::Section3DParameters{}};
    homogenized.set_matrix(D);
    const Material base{homogenized};
    const auto upper = rc::make_elastic_section(section);
    std::vector<BeamElement> elements;
    for (auto& cell : domain.cells())
        elements.emplace_back(&cell, elements.empty() ? base : upper);
    Model model{domain, std::move(elements)};
    load_column(model);

    NonlinearAnalysis solver{model};
    solver.set_log(fall_n::solve::Trace::off);
    solver.begin_incremental({.count = total_steps, .max_bisections = 0}, loading());
    std::vector<double> shear;
    for (int k = 1; k <= total_steps && solver.step(); ++k)
        shear.push_back(base_shear(model));
    return shear;
}

// Runs both models, writes the CSV, prints the summary and returns true when both checks pass.
bool run_all()
{
    const rc::ColumnSpec section = rc::column_spec(specimen);
    std::println("fe2_column: L = {} m, P = {:.1f} kN, {} beam elements, base element from a "
                 "2 x 2 x 2 hex27 block with {} bars",
                 L, 1.0e3 * P, num_elements, section.num_bars);
    const auto [steps, D_P] = run_two_scale(section);
    const std::vector<double> reference = run_reference(section, D_P);
    if (steps.size() != static_cast<std::size_t>(total_steps) || reference.size() != steps.size()) {
        std::println("  reached {:.3f} % of {} % drift\n  FAILED",
                     steps.empty() ? 0.0 : 100.0 * steps.back().drift, 100.0 * max_drift);
        return false;
    }

    // Check 1. A change delta of the secant EI of the base element changes the base shear by
    // f delta to first order, with f the share of the top drift due to the curvature of the base
    // element: element i, with its section point at x_i, adds V (L - x_i)^2 Le / EI_i to the
    // drift. The secant EI lies between the tangents met since P, so delta is at most the largest
    // change of D(1,1) since P. Two solver tolerances add to the bound: a local solve stops when
    // its residual has fallen to local_tolerance of its initial value, which leaves about that
    // fraction of the force increment of the step in the local forces, and the two-way loop
    // accepts macro section forces within force_tolerance of the local ones.
    const double EI_upper = rc::make_elastic_section(section).tangent()(1, 1); // [MN m^2]
    double flexibility = 0.0;
    for (std::size_t e = 0; e < num_elements; ++e) {
        const double arm = L - (static_cast<double>(e) + 0.5) * Le;
        flexibility += arm * arm / (e == 0 ? D_P(1, 1) : EI_upper);
    }
    const double share = (L - 0.5 * Le) * (L - 0.5 * Le) / D_P(1, 1) / flexibility;

    std::ofstream csv{"fe2_column.csv"};
    std::println(csv, "step,drift_pct,top_displacement_mm,base_shear_kN,reference_shear_kN,"
                      "EIy_MNm2,iterations,force_residual,cracked_points");
    double change = 0.0;                // largest |D(1,1) / D_P(1,1) - 1| so far [-]
    double gap = 0.0, bound = 0.0;      // of the last uncracked step [-]
    double ratio = 0.0, residual = 0.0; // largest gap / bound and force residual [-]
    std::size_t last = 0;               // index of the last uncracked step
    int elastic_steps = 0;
    std::vector<int> iterations;
    for (std::size_t k = 0; k < steps.size(); ++k) {
        const Step& step = steps[k];
        iterations.push_back(step.iterations);
        residual = std::max(residual, step.residual);
        if (step.drift > 0.0 && step.cracked == 0) {
            change = std::max(change, std::abs(step.stiffness / D_P(1, 1) - 1.0));
            gap = std::abs(step.shear - reference[k]) / std::abs(reference[k]);
            bound = share * change + local_tolerance + force_tolerance;
            ratio = std::max(ratio, gap / bound);
            last = k;
            ++elastic_steps;
        }
        std::println(csv, "{},{:.4f},{:.4f},{:.5f},{:.5f},{:.5f},{},{:.3e},{}", k + 1,
                     100.0 * step.drift, 1.0e3 * step.drift * L, 1.0e3 * step.shear,
                     1.0e3 * reference[k], step.stiffness, step.iterations, step.residual,
                     step.cracked);
    }
    const bool passed = elastic_steps > 0 && ratio <= 1.0 && csv;

    std::println("  D_P: EA = {:.1f} MN, EI_y = {:.3f} MN m^2; base element share of the drift "
                 "f = {:.3f}",
                 D_P(0, 0), D_P(1, 1), share);
    std::println("  check 1: {} steps before the first crack, largest gap / bound {:.2f}",
                 elastic_steps, ratio);
    std::println("           at {:.3f} % drift: base shear {:.3f} kN, single-scale {:.3f} kN, "
                 "gap {:.2e}, bound {:.2e}",
                 100.0 * steps[last].drift, 1.0e3 * steps[last].shear, 1.0e3 * reference[last], gap,
                 bound);
    std::println("  check 2: staggered iterations per step {}", iterations);
    std::println("           largest force residual {:.1e} (tolerance {:.0e})", residual,
                 force_tolerance);
    std::println("  at {:.2f} % drift: base shear {:.2f} kN, single-scale {:.2f} kN, local EI_y "
                 "{:.2f} MN m^2, {} cracked points",
                 100.0 * steps.back().drift, 1.0e3 * steps.back().shear, 1.0e3 * reference.back(),
                 steps.back().stiffness, steps.back().cracked);
    std::println("  results per step in fe2_column.csv\n  {}", passed ? "PASSED" : "FAILED");
    return passed;
}

} // namespace

int main()
{
    // The session starts PETSc without command-line options, as the test executables do, and
    // finalizes it when main returns, after run_all() has released every PETSc object.
    const fall_n::petsc::Session session;
    try {
        return run_all() ? 0 : 1;
    } catch (const std::exception& error) {
        std::println(std::cerr, "fe2_column: {}", error.what());
        return 1;
    }
}
