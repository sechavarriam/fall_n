// Two-scale (FE²) analysis of an elastic cantilever, the smallest FE² model of fall_n.
//
// Macro scale: a cantilever on the x axis, clamped at x = 0, of two-node Timoshenko beams with
// one section point each (mid-span) and an elastic section, under a tip force in two steps.
// Local scale: at two sites, a prism of the length and section of the element, 2 × 2 × 4
// quadratic hexahedra of an isotropic linear elastic material. Downscaling moves both end faces
// of the prism as the rigid end sections of the element; homogenization takes the face-B
// reactions as section forces and condenses the prism stiffness onto the face motions as the
// section tangent, and fe2::ConjugateLocal carries both to mid-span, where the beam reads them.
//
// The analysis runs one-way (macro step, then the local solves) and two-way (staggered
// iteration until macro and local forces agree), and the program checks:
//   1. EA, EI_y, EI_z of the homogenized tangent against E A, E I_y, E I_z (1 %, 2 %, 2 %).
//      With nu = 0, uniform stretch and pure bending are exact 3D solutions that do not deform
//      the section in its plane, so the rigid faces do not restrain them, and quadratic
//      hexahedra contain them: the stiffnesses agree to round-off.
//   2. N, M_y, M_z of each local model against the macro section forces at its site (1 %).
//   3. Two-way tip deflections against P L^3 / (3 E I) + P L / (kappa G A) (2 %).
//
// Units: m, MN, MPa.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <print>
#include <string_view>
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
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/box.hh>
// ConcreteMaterialFactory, the interface that gives the local model its material, has no
// public header yet.
#include <fall_n/rc/detail/LocalMaterialFactory.hh>
#include <fall_n/petsc/Session.hh>

using namespace fall_n;

namespace {

constexpr double E     = 30000.0;                 // Young's modulus [MPa]
constexpr double nu    = 0.0;                     // Poisson's ratio [-]
constexpr double G     = E / (2.0 * (1.0 + nu));  // shear modulus [MPa]
constexpr double kappa = 5.0 / 6.0;               // shear correction factor [-]

constexpr double b  = 0.30;                   // section width along the local z axis [m]
constexpr double h  = 0.50;                   // section height along the local y axis [m]
constexpr double A  = b * h;                  // [m^2]
constexpr double Iy = h * b * b * b / 12.0;   // integral of z^2 [m^4]
constexpr double Iz = b * h * h * h / 12.0;   // integral of y^2 [m^4]
constexpr double J  = b * b * b * h / 3.0 * (1.0 - 0.63 * b / h);  // approximate; unloaded [m^4]

constexpr double L = 3.0;                                    // span [m]
constexpr std::size_t num_elements = 8;                      // macro beam elements
constexpr double Le = L / num_elements;                      // element length [m]
constexpr std::array<std::size_t, 2> coupled{0, 4};          // elements with a local model
constexpr int num_steps = 2;                                 // load steps
constexpr std::array<double, 3> tip_force{0.5, 0.05, 0.02};  // F_x, F_y, F_z [MN]

// Two-node beam with small rotations. The macro model stores the beams by value, built from the
// domain and the section material like any other model, and BeamBridge reads and writes them.
using BeamElement = elem::Beam<mat::Timoshenko3D, 3>;
using Block       = fe2::ContinuumLocal<>;      // hexahedral prism, small strains
using SiteModel   = fe2::ConjugateLocal<Block>;  // the prism, read at mid-span

// Material of every hexahedron of the prism.
struct ElasticBlockFactory final : ConcreteMaterialFactory {
    Material<mat::Solid3D> create() const override {
        return Material{mat::LinearElastic3D{E, nu}};
    }
    std::unique_ptr<ConcreteMaterialFactory> clone() const override {
        return std::make_unique<ElasticBlockFactory>(*this);
    }
};

// Largest relative errors over all steps and sites.
struct Errors {
    std::array<double, 3> stiffness{};  // EA, EI_y, EI_z against E A, E I_y, E I_z [-]
    double forces{0.0};                 // N, M_y, M_z, local against macro [-]
};

// Builds both scales, runs the load steps in the mode `coupling`, writes one CSV row per step
// and site and returns the tip translation [m], or nothing when a step fails. Every PETSc object
// lives in this function, so it is gone before the PETSc session ends.
std::optional<Eigen::Vector3d> run(std::string_view name, fe2::Coupling coupling,
                                   std::ofstream& csv, Errors& errors) {
    // Macro mesh: nodes 0 to n on the x axis, one two-node cell with one Gauss point per element.
    Domain<3> domain;
    for (std::size_t i = 0; i <= num_elements; ++i) domain.add_node(i, i * Le, 0.0, 0.0);
    for (std::size_t e = 0; e < num_elements; ++e) {
        PetscInt nodes[2] = {static_cast<PetscInt>(e), static_cast<PetscInt>(e + 1)};
        domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<1>{}, e, nodes);
    }
    domain.build();

    const Material material{mat::ElasticSection3D{{.E = E, .G = G, .A = A, .Iy = Iy, .Iz = Iz,
                                                   .J = J, .ky = kappa, .kz = kappa}}};
    Model<BeamElement> model{domain, material};
    model.fix_x(0.0);
    model.setup();
    model.add_load(num_elements, tip_force[0], tip_force[1], tip_force[2], 0.0, 0.0, 0.0);

    // The bridge reads the macro beams; its beam type is the element type of the model.
    fe2::BeamBridge bridge{model};

    // One prism per coupled element, laid on the element between its end sections; its width
    // runs along the local z axis of the beam and its height along the local y axis.
    fe2::Coordinator coordinator;
    for (const std::size_t e : coupled) coordinator.add(bridge.extract_ends(e));
    coordinator.build({.width = b, .height = h, .nx = 2, .ny = 2, .nz = 4,
                       .hex_order = mesh::Hex::hex27});

    // Each site couples the section point of its element (xi = 0) to its prism. The prism takes
    // its material from the factory (the strength f'c, 0 here, is not used), has no bars
    // (nullptr bar material) and writes no VTK (interval 0).
    std::vector<std::pair<fe2::Site, SiteModel>> locals;
    for (std::size_t i = 0; i < coupled.size(); ++i) {
        // First solve in one increment, tight tolerances (atol in MN), the condensed tangent
        // without correction, and no VTK.
        Block block{coordinator.domains()[i], 0.0, std::make_unique<ElasticBlockFactory>(),
                    nullptr, ".",
                    {.newton = {.max_iter = 20, .atol = 1.0e-12, .rtol = 1.0e-12},
                     .first = {.count = 1, .max_bisections = 0},
                     .tangent = {.correction = fe2::Correction::none, .floor = 0.0},
                     .vtk = {.interval = 0}}};
        locals.emplace_back(bridge.find_site(coupled[i]),
                            SiteModel{std::move(block), {.station = fe2::Station::midspan}});
    }
    fe2::CoupledModel sites{bridge, std::move(locals)};

    NonlinearAnalysis solver{model};
    solver.set_log(fall_n::solve::Trace::off);
    // The predictor of each two-way step is the local law of the last accepted state, which in
    // the elastic case is already the fixed point, so a tight tolerance costs no iterations. A
    // two-way step runs at most 8 staggered iterations; the one-way run ignores the budget and
    // the tolerances.
    fe2::Analysis analysis{solver, std::move(sites),
                           {.coupling = coupling,
                            .max_iter = 8,
                            .rtol = {.force = 1.0e-8, .tangent = 1.0e-8},
                            .section = {.width = b, .height = h}}};
    // Builds every prism and solves it once in the unloaded state.
    if (!analysis.initialize()) return std::nullopt;

    const std::array<double, 3> reference{E * A, E * Iy, E * Iz};
    solver.begin_incremental({.count = num_steps, .max_bisections = 0});
    for (int step = 1; step <= num_steps; ++step) {
        // A two-way step counts only when the exchange met the tolerance (stop reason
        // converged), not when the fallback regime accepted it.
        const bool accepted = analysis.step();
        const auto& report  = analysis.report();
        if (!accepted || (report.coupling == fe2::Coupling::two_way
                          && report.stop_reason != fe2::StopReason::converged)) {
            std::println(std::cerr, "fe2_cantilever: {} step {} failed", name, step);
            return std::nullopt;
        }
        std::println("  {:8} step {}: {} staggered iteration(s)", name, step, report.num_iter);

        for (std::size_t i = 0; i < coupled.size(); ++i) {
            const auto& local = analysis.responses()[i];  // forces and tangent at mid-span
            const auto macro  = analysis.model().bridge().extract(analysis.model().site(i));
            for (std::size_t k = 0; k < 3; ++k) {
                errors.stiffness[k] = std::max(errors.stiffness[k],
                    std::abs(local.tangent(k, k) - reference[k]) / reference[k]);
                errors.forces = std::max(errors.forces,
                    std::abs(local.forces[k] - macro.forces[k]) / std::abs(macro.forces[k]));
            }
            std::println(csv, "{},{},{},{},{:.4f},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},"
                              "{:.9e},{:.9e},{:.9e},{:.9e},{:.9e},{:.9e}",
                         name, step, i, coupled[i], (static_cast<double>(coupled[i]) + 0.5) * Le,
                         macro.strain[0], macro.strain[1], macro.strain[2],
                         local.forces[0], local.forces[1], local.forces[2],
                         macro.forces[0], macro.forces[1], macro.forces[2],
                         local.tangent(0, 0), local.tangent(1, 1), local.tangent(2, 2));
        }
    }
    return io::translation(model, num_elements);
}

bool run_all() {
    std::println("fe2_cantilever: L = {} m, {} beam elements, prisms of 2 x 2 x 4 hex27 at "
                 "elements {} and {}", L, num_elements, coupled[0], coupled[1]);
    std::ofstream csv{"fe2_cantilever.csv"};
    std::println(csv, "run,step,site,element,x_m,eps,kappa_y_1pm,kappa_z_1pm,N_MN,My_MNm,Mz_MNm,"
                      "N_macro_MN,My_macro_MNm,Mz_macro_MNm,EA_MN,EIy_MNm2,EIz_MNm2");

    Errors errors;
    const auto one_way = run("one_way", fe2::Coupling::one_way, csv, errors);
    const auto two_way = run("two_way", fe2::Coupling::two_way, csv, errors);
    if (!one_way || !two_way || !csv) return false;

    // Timoshenko cantilever: F_y bends the beam about its local z axis, F_z about local y [m].
    const auto exact = [](double P, double I) {
        return P * L * L * L / (3.0 * E * I) + P * L / (kappa * G * A);
    };
    const std::array<double, 2> reference{exact(tip_force[1], Iz), exact(tip_force[2], Iy)};
    double tip_error = 0.0;
    for (int k = 0; k < 2; ++k) {
        std::println("  tip u_{}: one-scale beam {:.6e} m, two-way {:.6e} m, closed form {:.6e} m",
                     k == 0 ? 'y' : 'z', (*one_way)[k + 1], (*two_way)[k + 1], reference[k]);
        tip_error = std::max(tip_error, std::abs((*two_way)[k + 1] - reference[k]) / reference[k]);
    }

    const bool passed = errors.stiffness[0] <= 0.01 && errors.stiffness[1] <= 0.02
                     && errors.stiffness[2] <= 0.02 && errors.forces <= 0.01
                     && tip_error <= 0.02;
    std::println("  relative errors: EA {:.1e}, EI_y {:.1e}, EI_z {:.1e} (1e-2, 2e-2, 2e-2); "
                 "N, M_y, M_z {:.1e} (1e-2); tip {:.1e} (2e-2)", errors.stiffness[0],
                 errors.stiffness[1], errors.stiffness[2], errors.forces, tip_error);
    std::println("  results per step and site in fe2_cantilever.csv\n  {}",
                 passed ? "PASS" : "FAIL");
    return passed;
}

}  // namespace

int main() {
    // The session starts PETSc without command-line options, as the test executables do, and
    // finalizes it when main returns, after run_all() has released every PETSc object.
    const fall_n::petsc::Session session;
    try {
        return run_all() ? 0 : 1;
    } catch (const std::exception& error) {
        std::println(std::cerr, "fe2_cantilever: {}", error.what());
        return 1;
    }
}
