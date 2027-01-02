// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The cultural algorithm of fall_n::optim tunes the options of solve::RegularizedNewton on a
// block that a dead load stretches to 2.5 times its length.
//
// A cube of edge a of Saint Venant–Kirchhoff material, total Lagrangian, with symmetry planes
// x = 0, y = 0 and z = 0, carries a nominal traction P along z on its face z = a. With ν = 0 the
// exact solution is the uniform stretch λ along z, which the trilinear cells reproduce, and P
// is the first Piola stress of the Green strain (λ² − 1) / 2 [BonetWood2008]:
//
//     u_x = u_y = 0,    u_z = (λ − 1) z,    P = E λ (λ² − 1) / 2.
//
// The response stiffens. From the unloaded block the Newton step for λ = 2.5 predicts
// λ = 1 + P / E ≈ 7.6, where the residual is larger, so the solver rejects it and grows its
// shift μ. With the default options μ starts at 0.01 MN/m and stops at μ_max = 0.1 ‖diag K_T‖₂,
// which shortens the step too little: the step stalls, and the driver halves the load
// increment and retries.
//
// The cultural algorithm [Reynolds1994_CulturalAlgorithms] searches five traits: log10 μ₀, the
// growth and drop factors of μ, log10 shift_cap and the number of equal load steps. The fitness
// is minus the iterations of every attempt, failed ones included, with a penalty for a path
// that stops short. Checks: (1) the tuned options need fewer iterations than the default
// options with their best number of steps from 1 to 6; (2) every path ends at the exact field;
// (3) a second run with the same seed returns the same best traits, bit for bit.
//
// Units: m, MN, MPa.

#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/io/query.hh>
#include <fall_n/kin/TotalLagrangian.hh>
#include <fall_n/mat/Hyperelastic.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/optim.hh>
#include <fall_n/petsc/Session.hh>
#include <fall_n/solve/RegularizedNewton.hh>

#include <Eigen/Dense>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <print>
#include <span>
#include <utility>
#include <vector>

using namespace fall_n;

namespace {

constexpr double E = 10.0;      // Young's modulus [MPa]
constexpr double nu = 0.0;      // Poisson's ratio; zero keeps the lateral faces in place [-]
constexpr double a = 1.0;       // edge of the cube [m]
constexpr double stretch = 2.5; // target stretch λ along z [-]
constexpr double P = E * stretch * (stretch * stretch - 1.0) / 2.0; // nominal traction [MPa]

constexpr int max_cutbacks = 6;            // halvings of the load increment in one path [-]
constexpr int iteration_budget = 300;      // iterations after which a path stops [-]
constexpr double failure_penalty = 1000.0; // cost of stopping short, in iterations [-]
// Bound on the largest nodal error over (λ − 1) a. A converged step ends with ‖R‖₂ at most
// max(1e-6 ‖f‖₂, 1e-5 MN) = 2.5e-5 MN, with ‖f‖₂ = 24.6 MN the norm of the nodal loads, and the
// smallest eigenvalue of K_T at the end state is 0.46 MN/m, so every nodal error is below
// 5.3e-5 m, 3.5e-5 of the elongation (λ − 1) a = 1.5 m.
constexpr double tolerance = 1.0e-4;
constexpr std::uint64_t tuner_seed = 271828; // seed of the cultural algorithm

// Options of one path: those of the solver, its shift schedule and the number of equal load
// steps. The defaults are those of the library, with the whole load in one step.
struct PathOptions {
    solve::RegularizedOptions newton{};
    solve::LevenbergMarquardt shift{};
    int num_steps{1};
};

// Result of one path from the unloaded block toward the target load.
struct Path {
    int iterations{0};   // iterations of every attempt, failed ones included [-]
    int steps{0};        // converged steps [-]
    int cutbacks{0};     // halvings of the load increment [-]
    double reached{0.0}; // load factor of the last converged step [-]
    double error{0.0};   // largest nodal error over (λ − 1) a [-]

    // Iterations, plus failure_penalty (2 − reached) for a path that stops short, which ranks
    // it below every path that arrives and above the paths that stop earlier.
    [[nodiscard]] double cost() const
    {
        return reached == 1.0 ? iterations : iterations + failure_penalty * (2.0 - reached);
    }
};

// Builds the block, drives it toward the target load and compares the end state with the
// exact field. Every PETSc object of the path lives in this function.
Path run_path(const PathOptions& options)
{
    auto [domain, grid] = mesh::make_box({.width = a,
                                          .height = a,
                                          .length = a,
                                          .num_cells_x = 2,
                                          .num_cells_y = 2,
                                          .num_cells_z = 2,
                                          .origin = {a / 2, a / 2, 0.0}});
    const Material material{mat::SvkElastic<3>{mat::SaintVenantKirchhoff<3>::from_E_nu(E, nu)}};
    Model<elem::Continuum<mat::Solid3D, kin::TotalLagrangian>> model{domain, material};
    model.prescribe(bc::OnPlane{0, 0.0}, 0); // u_x = 0 on x = 0
    model.prescribe(bc::OnPlane{1, 0.0}, 1); // u_y = 0 on y = 0
    model.prescribe(bc::OnPlane{2, 0.0}, 2); // u_z = 0 on z = 0
    model.setup();
    // Consistent nodal forces of P on the reference face, so the load is dead.
    domain.add_plane_faces("loaded", 2, a);
    model.apply_surface_traction("loaded", 0.0, 0.0, P);

    // begin_incremental installs load control, f_ext = p f; the solver below chooses p.
    NonlinearAnalysis analysis{model};
    analysis.begin_incremental({.count = 1});
    solve::RegularizedNewton solver{solve::AnalysisAdapter{analysis}, options.newton,
                                    options.shift};

    // Equal steps of the load factor p; a step that fails is halved and retried.
    Path path;
    double increment = 1.0 / options.num_steps;
    while (path.reached < 1.0 && path.iterations < iteration_budget) {
        const double p = path.reached + increment > 1.0 - 1.0e-9 ? 1.0 : path.reached + increment;
        const auto report = solver.advance(p);
        path.iterations += report.num_iter;
        if (report.converged) {
            path.reached = p;
            ++path.steps;
        } else if (++path.cutbacks > max_cutbacks) {
            break;
        } else {
            increment /= 2.0;
        }
    }

    for (const auto& node : domain.vertices()) {
        const Eigen::Vector3d exact{0.0, 0.0, (stretch - 1.0) * node.coord(2)};
        const double error = (io::translation(model, node.id()) - exact).cwiseAbs().maxCoeff();
        path.error = std::max(path.error, error / ((stretch - 1.0) * a));
    }
    return path;
}

// Traits → options: log10 μ₀ [MN/m], growth and drop factors of μ [-], log10 shift_cap [-] and
// the number of equal load steps, rounded [-].
PathOptions decode(std::span<const double> traits)
{
    PathOptions options;
    options.shift.start = std::pow(10.0, traits[0]);
    options.shift.grow = traits[1];
    options.shift.drop = traits[2];
    options.newton.shift_cap = std::pow(10.0, traits[3]);
    options.num_steps = static_cast<int>(std::lround(traits[4]));
    return options;
}

// One seeded run of the cultural algorithm over a box that holds the defaults (−2, 4, 0.3, −1, 1).
optim::Result tune()
{
    using Tuner = optim::CulturalAlgorithm<optim::BoxSpace, optim::NormativeKnowledge,
                                           optim::SituationalKnowledge>;
    const optim::BoxSpace box{{-3.0, 1.5, 0.05, -2.0, 1.0}, {2.0, 10.0, 0.90, 1.0, 6.0}};
    Tuner tuner{box, {.num_individuals = 12, .max_generations = 20, .seed = tuner_seed}};
    return tuner.maximize(
        [](std::span<const double> traits) { return -run_path(decode(traits)).cost(); });
}

int run()
{
    // Default options with the whole load in one step, and with the cheapest of 1 to 6 steps.
    const Path one_step = run_path(PathOptions{});
    Path best_default = one_step;
    for (int num_steps = 2; num_steps <= 6; ++num_steps) {
        const Path path = run_path(PathOptions{.num_steps = num_steps});
        if (path.cost() < best_default.cost())
            best_default = path;
    }

    const optim::Result result = tune();
    const optim::Result repeat = tune();
    const PathOptions best = decode(result.best.traits);
    const Path tuned = run_path(best);

    // Best and mean cost of each generation, with the options of the best individual so far.
    std::ofstream csv{"solver_tuner.csv"};
    std::println(csv, "generation,best_cost,mean_cost,shift_start,shift_grow,shift_drop,"
                      "shift_cap,num_steps");
    for (std::size_t generation = 0; generation < result.num_generations; ++generation) {
        const PathOptions options = decode(result.best_traits_history[generation]);
        std::println(csv, "{},{},{:.4f},{:.9e},{:.9f},{:.9f},{:.9e},{}", generation + 1,
                     -result.best_fitness_history[generation],
                     -result.mean_fitness_history[generation], options.shift.start,
                     options.shift.grow, options.shift.drop, options.newton.shift_cap,
                     options.num_steps);
    }
    if (!csv) {
        std::println(std::cerr, "solver_tuner: cannot write solver_tuner.csv");
        return 1;
    }

    const auto arrives = [](const Path& path) {
        return path.reached == 1.0 && path.error <= tolerance;
    };
    const auto bitwise_equal = [](const std::vector<double>& first,
                                  const std::vector<double>& second) {
        return std::ranges::equal(first, second, [](double left, double right) {
            return std::bit_cast<std::uint64_t>(left) == std::bit_cast<std::uint64_t>(right);
        });
    };
    const bool same = bitwise_equal(repeat.best.traits, result.best.traits) &&
                      bitwise_equal(repeat.best_fitness_history, result.best_fitness_history);
    const bool passed = arrives(one_step) && arrives(best_default) && arrives(tuned) &&
                        tuned.iterations < best_default.iterations && same;

    std::println("solver_tuner: SVK cube stretched to lambda = {} by a dead traction P = {} MPa",
                 stretch, P);
    std::println("  {:<32} iterations  steps  cutbacks  error (tolerance {:.0e})", "", tolerance);
    for (const auto& [label, path] : {std::pair{"default options, whole load", one_step},
                                      std::pair{"default options, best of 1 to 6", best_default},
                                      std::pair{"tuned options", tuned}}) {
        std::println("  {:<32} {:>10} {:>6} {:>9}  {:.2e}", label, path.iterations, path.steps,
                     path.cutbacks, path.error);
    }
    std::println("  error: largest nodal error / ((lambda - 1) a)");
    std::println("  best traits after {} generations: mu0 = {:.4g} MN/m, grow = {:.4g}, "
                 "drop = {:.4g}, shift_cap = {:.4g}, steps = {}",
                 result.num_generations, best.shift.start, best.shift.grow, best.shift.drop,
                 best.newton.shift_cap, best.num_steps);
    std::println("  second run with seed {}: {}", tuner_seed,
                 same ? "same best traits, bit for bit" : "DIFFERENT best traits");
    std::println("  wrote solver_tuner.csv\n{}", passed ? "PASSED" : "FAILED");
    return passed ? 0 : 1;
}

} // namespace

int main()
{
    // The session starts PETSc without command-line options and finalizes it when main
    // returns, after run() has released every PETSc object.
    const petsc::Session session;
    try {
        return run();
    } catch (const std::exception& error) {
        std::println(std::cerr, "solver_tuner: {}", error.what());
        return 1;
    }
}
