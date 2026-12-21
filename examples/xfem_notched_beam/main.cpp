// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Three-point bending of a notched plain-concrete beam with one cohesive crack, modeled with
// xfem::Continuum under displacement control. The beam rests on line supports at its bottom ends
// and is pushed down at midspan through the top nodes of the central column of cells, which is
// left out below the ligament as a notch one cell wide. The plane x = S/2 cuts the ligament cells
// through their middle and carries the bilinear cohesive law of xfem, a linear rise to f_t and a
// linear softening to zero at δ_f = 2 G_f / f_t [HillerborgModeerPetersson1976_FictitiousCrack],
// [Wells2001_StrongDiscontinuityCohesive]. The bulk is linear elastic, the kinematics small strain.
//
// Check: at every step the external work W, the trapezoidal sum of the load P over the deflection
// δ, equals the stored energy U plus the energy Γ dissipated by the cohesive law. Every law is
// secant-elastic at its history, so U = ½ uᵀ f_int(u). A crack point whose effective opening has
// reached κ has dissipated the work of the envelope up to κ less the energy κ t(κ) / 2 that an
// unloading along the secant returns, per unit area
//
//     Γ(κ) = G_f (κ − δ0) / (δ_f − δ0),  clamped to [0, G_f],  with δ0 = f_t / K_n.
//
// Units: m, MN, MPa (MN/m²); energies in MN·m = MJ, printed in J.

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/Session.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/xfem.hh>

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iostream>
#include <print>
#include <vector>

using namespace fall_n;

namespace {

constexpr double S = 2.0;                    // span, also the length of the beam [m]
constexpr double D = 0.2;                    // depth [m]
constexpr double b = 0.05;                   // thickness [m]
constexpr double a0 = 0.1;                   // depth of the notch [m]
constexpr double E = 30000.0;                // Young's modulus of the concrete [MPa]
constexpr double nu = 0.2;                   // Poisson's ratio [-]
constexpr double tensile_strength = 3.33;    // f_t [MPa]
constexpr double fracture_energy = 124.0e-6; // G_f, 124 N/m [MN/m]
constexpr double crack_stiffness = 1.0e8;    // K_n, so that δ0 = f_t / K_n is 0.04 % of δ_f [MPa/m]

constexpr std::size_t nx = 81;         // cells along x, odd so that one column holds x = S/2
constexpr std::size_t ny = 8;          // cells over the depth, 25 mm high and 24.7 mm wide
constexpr std::size_t notch_rows = 4;  // rows of cells below the ligament, a0 / (D / ny)
constexpr std::size_t middle = nx / 2; // index of the central column
constexpr double deflection = 1.0e-3;  // deflection at the last step [m]
constexpr std::size_t num_steps = 100; // equal steps of 10 µm

using BeamModel = Model<xfem::Continuum<mat::Solid3D>>;

// Id of the grid node (i, j, k): i along x, j along y, k = 0 or 1 on the faces z = 0 and z = b.
std::size_t node_id(std::size_t i, std::size_t j, std::size_t k)
{
    return (k * (ny + 1) + j) * (nx + 1) + i;
}

// Hex8 cells of the beam, one through the thickness, without the cells of the notch.
void build_beam(Domain<3>& domain)
{
    for (std::size_t k = 0; k <= 1; ++k) {
        for (std::size_t j = 0; j <= ny; ++j) {
            for (std::size_t i = 0; i <= nx; ++i) {
                domain.add_node(node_id(i, j, k), S * double(i) / nx, D * double(j) / ny,
                                b * double(k));
            }
        }
    }
    std::size_t cell = 0;
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            if (i == middle && j < notch_rows) {
                continue;
            }
            // Corners in the tensor order of mesh::Lagrange<3, 2, 2, 2>: x fastest, then y, z.
            std::array<PetscInt, 8> corners{};
            for (std::size_t c = 0; c < 8; ++c) {
                corners[c] = PetscInt(node_id(i + (c & 1), j + ((c >> 1) & 1), (c >> 2) & 1));
            }
            domain.add_cell<mesh::Lagrange<3, 2, 2, 2>>(gauss::Legendre<2, 2, 2>{}, cell++,
                                                        corners.data());
        }
    }
    domain.build();
}

// Γ(κ), the energy dissipated per unit area by a crack point with the history κ [MN/m].
double dissipated_per_area(double kappa)
{
    constexpr double delta_0 = tensile_strength / crack_stiffness;
    constexpr double delta_f = 2.0 * fracture_energy / tensile_strength;
    return fracture_energy * std::clamp((kappa - delta_0) / (delta_f - delta_0), 0.0, 1.0);
}

// Converged state of one step: deflection δ [m], load P of the plate [MN], energies U and Γ [MJ].
struct Sample {
    double delta{0.0};
    double load{0.0};
    double stored{0.0};
    double dissipated{0.0};
};

// Reads the converged state. kappa holds κ of every crack point, cell after cell, and each
// point first raises it to its effective opening √(⟨δ_n⟩² + |δ_t|²) (mode mixity weight 1).
Sample measure(BeamModel& model,
               const std::vector<solve::DisplacementControl::Target>& plate,
               const std::vector<PetscInt>& plate_dofs,
               std::vector<double>& kappa)
{
    Sample state{.delta = -io::translation(model, plate.front().node)[1]};
    std::size_t q = 0;
    for (auto& element : model.elements()) {
        const Eigen::VectorXd u_e = element.gather(model.displacement());
        const Eigen::VectorXd f_e = element.internal_force(u_e);
        state.stored += 0.5 * u_e.dot(f_e);
        for (std::size_t k = 0; k < element.dofs().size(); ++k) {
            if (std::ranges::find(plate_dofs, element.dofs()[k]) != plate_dofs.end()) {
                state.load -= f_e[Eigen::Index(k)];
            }
        }
        if (!element.is_cut()) {
            continue;
        }
        // The plane cuts the cell in a rectangle, which the element splits from its center into
        // four triangles of equal area with three points each: every point carries area / 12.
        const auto points = element.crack_records(model.displacement());
        const double weight = element.cut_report(0).area / double(points.size());
        for (const auto& point : points) {
            const Eigen::Vector3d slip = point.displacement - point.opening_1 * point.normal_1;
            kappa.resize(std::max(kappa.size(), q + 1), 0.0);
            kappa[q] = std::max(kappa[q], std::hypot(std::max(point.opening_1, 0.0), slip.norm()));
            state.dissipated += weight * dissipated_per_area(kappa[q++]);
        }
    }
    return state;
}

// Builds and runs the model, writes the CSV and returns true when every check passes. Every
// PETSc object lives in this function, so it is gone before the PETSc session ends.
bool run()
{
    Domain<3> domain;
    build_beam(domain);

    // Every cell gets the plane, and only the cells of the ligament are cut and enriched.
    const Material material{mat::LinearElastic3D{E, nu}};
    const xfem::PlaneLevelSet crack{Eigen::Vector3d{S / 2, 0.0, 0.0}, Eigen::Vector3d::UnitX()};
    const xfem::CohesiveParameters law{.normal_stiffness = crack_stiffness,
                                       .shear_stiffness = crack_stiffness,
                                       .tensile_strength = tensile_strength,
                                       .fracture_energy = fracture_energy,
                                       .mode_mixity_weight = 1.0,
                                       .contact_stiffness = crack_stiffness,
                                       .tangent_mode = xfem::CohesiveTangent::consistent};
    std::vector<xfem::Continuum<mat::Solid3D>> elements;
    for (auto& cell : domain.cells()) {
        elements.emplace_back(&cell, material, crack, law);
    }
    BeamModel model{domain, std::move(elements)};

    // Line supports: u_y = 0 at both bottom ends, u_x = 0 at x = 0 and u_z = 0 at one corner.
    // The loading plate: the four top nodes of the central column move down together.
    std::vector<solve::DisplacementControl::Target> plate;
    for (std::size_t k = 0; k <= 1; ++k) {
        model.prescribe(node_id(0, 0, k), 0);
        model.prescribe(node_id(0, 0, k), 1);
        model.prescribe(node_id(nx, 0, k), 1);
        for (const std::size_t i : {middle, middle + 1}) {
            model.prescribe(node_id(i, ny, k), 1);
            plate.push_back({.node = node_id(i, ny, k), .dof = 1, .value = -deflection});
        }
    }
    model.prescribe(node_id(0, 0, 0), 2);
    model.setup();
    std::vector<PetscInt> plate_dofs;
    for (const auto& target : plate) {
        plate_dofs.push_back(model.domain().node(target.node).dofs()[1]);
    }
    std::size_t cut_cells = 0;
    double crack_area = 0.0;
    for (const auto& element : model.elements()) {
        cut_cells += element.is_cut() ? 1 : 0;
        crack_area += element.is_cut() ? element.cut_report(0).area : 0.0;
    }

    // Newton with backtracking and a direct LU solve, the default profile, here with the
    // consistent tangent of the law; a step that fails is bisected up to 4 levels.
    NonlinearAnalysis analysis{model};
    analysis.set_log(solve::Trace::off);
    analysis.begin_incremental({.count = int(num_steps), .max_bisections = 4},
                               solve::DisplacementControl{plate});
    std::vector<double> kappa;
    std::vector<Sample> samples{Sample{}};
    int iterations = 0;
    while (samples.size() <= num_steps && analysis.step() && analysis.report().converged &&
           !analysis.report().by_residual) {
        iterations += analysis.report().num_iter;
        samples.push_back(measure(model, plate, plate_dofs, kappa));
    }
    const std::size_t steps = samples.size() - 1;

    // Tolerance of the balance. On a step of length h the trapezoidal rule errs by at most
    // h² V / 8, with V the variation of the slope P' within the step, so it integrates a straight
    // piece exactly. Each sampled slope s_i = ΔP / Δδ is a mean of P' over its step, so where P'
    // is monotone over three steps, V ≤ |s_i − s_(i−1)| + |s_(i+1) − s_i| (an end step takes the
    // slope of its neighbour). The tolerance sums these bounds and adds 1e-9 W for the round-off
    // of the sums, which leaves about 1e-12 W in the elastic steps.
    const auto slope = [&](std::size_t i) {
        i = std::clamp<std::size_t>(i, 1, steps);
        return (samples[i].load - samples[i - 1].load) / (samples[i].delta - samples[i - 1].delta);
    };
    std::ofstream csv{"xfem_notched_beam.csv"};
    std::println(csv, "step,deflection_mm,load_kN,work_J,stored_J,dissipated_J,tolerance_J");
    double work = 0.0, bound = 0.0, worst = 0.0, largest = 0.0, peak = 0.0;
    for (std::size_t i = 0; i <= steps; ++i) {
        const auto& [delta, load, stored, dissipated] = samples[i];
        if (i > 0) {
            const double h = delta - samples[i - 1].delta;
            work += 0.5 * (load + samples[i - 1].load) * h;
            bound += h * h / 8.0 *
                     (std::abs(slope(i) - slope(i - 1)) + std::abs(slope(i + 1) - slope(i)));
        }
        const double imbalance = std::abs(work - stored - dissipated);
        const double tolerance = bound + 1.0e-9 * work;
        worst = std::max(worst, i > 0 ? imbalance / tolerance : 0.0);
        largest = std::max(largest, imbalance);
        peak = std::max(peak, load);
        std::println(csv, "{},{:.4f},{:.6f},{:.9f},{:.9f},{:.9f},{:.3e}", i, 1.0e3 * delta,
                     1.0e3 * load, 1.0e6 * work, 1.0e6 * stored, 1.0e6 * dissipated,
                     1.0e6 * tolerance);
    }

    const bool passed = steps == num_steps && worst <= 1.0 && csv.good();
    const auto& last = samples.back();
    std::println("xfem_notched_beam: {} Hex8 cells, {} cut by the crack plane over {:.2f} cm^2 "
                 "= b (D - a0); {} of {} steps converged, {} Newton iterations",
                 domain.num_cells(), cut_cells, 1.0e4 * crack_area, steps, num_steps, iterations);
    std::println("  peak load {:.4f} kN; at {:.2f} mm: P = {:.4f} kN, W = {:.6f} J, U = {:.6f} J, "
                 "Gamma = {:.6f} J = {:.1f} % of G_f b (D - a0)",
                 1.0e3 * peak, 1.0e3 * last.delta, 1.0e3 * last.load, 1.0e6 * work,
                 1.0e6 * last.stored, 1.0e6 * last.dissipated,
                 100.0 * last.dissipated / (fracture_energy * b * (D - a0)));
    std::println("  energy balance: largest |W - U - Gamma| = {:.2e} J, at most {:.3f} of the "
                 "trapezoidal error bound (limit 1)\n  wrote xfem_notched_beam.csv\n{}",
                 1.0e6 * largest, worst, passed ? "PASSED" : "FAILED");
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
        std::println(std::cerr, "xfem_notched_beam: {}", error.what());
        return 1;
    }
}
