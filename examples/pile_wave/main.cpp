// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Stress wave of a hammer blow in a pile on rock, checked against the solution of d'Alembert.
//
// A concrete pile stands on rigid rock and receives a blow of duration T on its head. The
// compression travels down at the wave speed c = sqrt(E / rho), reaches the toe at L / c,
// doubles there against the rock, and returns to the head at 2 L / c, which it then lifts. Before
// the second reflection the head moves down by
//
//     u(t) = [ I(t) - 2 I(t - 2 L / c) ] / (rho c A),   I(t) = integral of the force from 0 to t,
//
// and the force on the rock is 2 P(t - L / c). With a Poisson ratio of zero the solid pile follows
// this one-dimensional solution exactly.
//
// The mesh has ten spectral cells of degree 4, whose mass is diagonal without lumping, and the
// central-difference method takes one evaluation of the internal force per step. The program runs
// on any number of MPI ranks (mpiexec -n 4 fall_n_example_pile_wave) and prints the same table.
//
// Units: m, MN, MPa, s, so a density is in MN s^2/m^4.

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
#include <petscvec.h>

#include <fall_n/Domain.hh>
#include <fall_n/ExplicitAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/Spectral.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/Session.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>

using namespace fall_n;

namespace {

constexpr double E = 30000.0;     // Young's modulus of concrete [MPa]
constexpr double rho = 2.4e-3;    // density, 2400 kg/m^3 [MN s^2/m^4]
constexpr double L = 20.0;        // length of the pile [m]
constexpr double side = 0.40;     // side of its square section [m]
constexpr double A = side * side; // [m^2]

constexpr double peak = 1.0;         // largest force of the hammer [MN]
constexpr double duration = 4.0e-3;  // T, duration of the blow [s]
constexpr int num_cells = 10;        // cells along the pile
constexpr double tolerance = 2.0e-3; // relative to the largest value [-]

const double c = std::sqrt(E / rho);                       // wave speed [m/s]
const double transit = L / c;                              // time from the head to the toe [s]
const double drop = 0.5 * peak * duration / (rho * c * A); // movement of the head by the blow [m]

/// Hexahedron of degree 4, with five nodes per axis at the Gauss-Lobatto points.
using Cell = mesh::Spectral<3, 5, 5, 5>;

/// Force of the hammer at time t [MN], a sine squared.
double hammer(double t)
{
    if (t <= 0.0 || t >= duration) {
        return 0.0;
    }
    const double s = std::sin(std::numbers::pi * t / duration);
    return peak * s * s;
}

/// Impulse of the hammer up to time t, the integral of its force [MN s].
double impulse(double t)
{
    const double s = std::clamp(t / duration, 0.0, 1.0);
    return 0.5 * peak * duration *
           (s - std::sin(2.0 * std::numbers::pi * s) / (2.0 * std::numbers::pi));
}

/// Settlement of the head at time t, positive downwards [m], before the second reflection.
double head_reference(double t)
{
    return (impulse(t) - 2.0 * impulse(t - 2.0 * transit)) / (rho * c * A);
}

// Builds and integrates the model and returns true when the checks pass. Every PETSc object of
// the model lives in this function, so it is gone before the PETSc session ends.
bool run()
{
    int rank = 0;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);

    // Every rank describes the whole pile and keeps its part of the cells.
    auto [domain, grid] = mesh::make_box<Cell>({.width = side,
                                                .height = side,
                                                .length = L,
                                                .num_cells_x = 1,
                                                .num_cells_y = 1,
                                                .num_cells_z = num_cells},
                                               PETSC_COMM_WORLD);
    domain.add_plane_faces("head", 2, L);

    Model model{domain, Material{mat::LinearElastic3D{E, 0.0}}};
    model.set_density(rho);
    model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
    model.setup();

    // The nodal forces of a unit push on the head. The hammer scales them in time.
    model.apply_surface_traction("head", 0.0, 0.0, -1.0 / A);
    const petsc::OwnedUnknowns push = model.make_vector();
    model.reference_force(push);
    model.set_force_function(
        [&push](double t, petsc::Unknowns f) { FALL_N_PETSC_CHECK(VecAXPY(f, hammer(t), push)); });

    ExplicitAnalysis analysis{model};
    const double end = 3.5 * transit; // before the second reflection reaches the head
    const auto steps = static_cast<int>(std::ceil(end / (0.8 * analysis.critical_time_step())));
    const double dt = end / steps;

    // The settlement of the head at every step, and the force on the rock at its peak.
    const auto head = static_cast<std::size_t>(grid.face_nodes(mesh::BoxFace::z_max).front());
    const auto toe = grid.face_nodes(mesh::BoxFace::z_min);
    const auto peak_step = static_cast<int>(std::lround((transit + 0.5 * duration) / dt));
    std::vector<double> settlement{0.0};
    double toe_force = 0.0;
    analysis.set_monitor([&](PetscInt step, double, petsc::Unknowns, petsc::Unknowns) {
        settlement.push_back(-io::translation(model, head)[2]);
        if (step == peak_step) {
            for (const PetscInt node : toe) {
                toe_force += io::reaction(model, static_cast<std::size_t>(node))[2];
            }
        }
    });
    if (!analysis.solve({.end = end, .dt = dt})) {
        std::println(std::cerr, "pile_wave: the time integration stopped");
        return false;
    }

    // Every rank has the same readings, so every rank reaches the same verdict.
    double head_error = 0.0;
    for (std::size_t i = 0; i < settlement.size(); ++i) {
        head_error = std::max(
            head_error, std::abs(settlement[i] - head_reference(static_cast<double>(i) * dt)));
    }
    head_error /= drop;
    const double toe_error = toe_force / (2.0 * peak) - 1.0;
    const bool passed = head_error <= tolerance && std::abs(toe_error) <= tolerance;
    if (rank != 0) {
        return passed;
    }

    std::ofstream csv{"pile_wave.csv"};
    std::println(csv, "t_s,force_MN,settlement_m,settlement_reference_m");
    for (std::size_t i = 0; i < settlement.size(); ++i) {
        const double t = static_cast<double>(i) * dt;
        std::println(csv, "{:.6e},{:.6e},{:.9e},{:.9e}", t, hammer(t), settlement[i],
                     head_reference(t));
    }
    if (!csv) {
        std::println(std::cerr, "pile_wave: could not write pile_wave.csv");
        return false;
    }

    std::println("pile_wave: concrete pile, L = {} m, {} spectral cells of degree 4", L, num_cells);
    std::println("  wave speed       {:.1f} m/s, {:.3f} ms from the head to the toe", c,
                 1000.0 * transit);
    std::println("  head             {:.4e} m by the blow, largest error {:.1e} of it", drop,
                 head_error);
    std::println("  force on rock    {:.5f} MN, reference {:.5f} MN, error {:+.1e}", toe_force,
                 2.0 * peak, toe_error);
    std::println("  tolerance {:.0e}; settlement of the head in pile_wave.csv", tolerance);
    std::println("  {}", passed ? "PASSED" : "FAILED");
    return passed;
}

} // namespace

int main()
{
    // The session starts MPI and PETSc without command-line options, and finalizes them when main
    // returns, after run() has released every PETSc object.
    const fall_n::petsc::Session session;
    try {
        return run() ? 0 : 1;
    } catch (const std::exception& error) {
        std::println(std::cerr, "pile_wave: {}", error.what());
        return 1;
    }
}
