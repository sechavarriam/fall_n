// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Cantilever of two-node Timoshenko beam elements under a tip load, checked against the
// closed-form tip deflection of Timoshenko beam theory.
//
// A prismatic cantilever of length L lies on the x axis, is clamped at x = 0 and carries a
// transverse load P in +z at its free end x = L. Timoshenko beam theory adds the shear
// deformation of the section to the bending deflection of Euler-Bernoulli theory
// (Timoshenko and Gere, Mechanics of Materials; Timoshenko and Goodier, Theory of
// Elasticity):
//
//     w(x)  = P x^2 (3 L - x) / (6 E I) + P x / (kappa G A)
//     delta = w(L) = P L^3 / (3 E I) + P L / (kappa G A)
//
// The model uses elem::Beam, the two-node Timoshenko element of the frame models, with one
// integration point per element, which keeps slender elements free of shear locking. Under
// a tip shear its nodal deflections fall short of w(x) by P x h^2 / (12 E I), with h the
// element length. At the tip this is 1 / (4 n^2) of the bending part for n elements, so 20
// elements give a relative error of about 6e-4, and the check allows 1e-3.
//
// Units: m, MN, MPa.

#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iostream>
#include <print>

#include <petscsys.h>

#include <fall_n/Domain.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/Session.hh>

using namespace fall_n;

namespace {

// Linear elastic material [MPa].
constexpr double E = 30000.0;
constexpr double nu = 0.2;
constexpr double G = E / (2.0 * (1.0 + nu));

// Solid rectangular section, width along y and depth along z, so a load in z bends it about
// its strong axis y.
constexpr double width = 0.30;                              // [m]
constexpr double depth = 0.50;                              // [m]
constexpr double A = width * depth;                         // [m^2]
constexpr double Iy = width * depth * depth * depth / 12.0; // integral of z^2 [m^4]
constexpr double Iz = depth * width * width * width / 12.0; // integral of y^2 [m^4]
constexpr double kappa = 5.0 / 6.0;                         // shear correction factor [-]
// Saint-Venant torsion constant of a rectangle, approximate; torsion does not enter the
// result [m^4].
constexpr double J = width * width * width * depth / 3.0 * (1.0 - 0.63 * width / depth);

constexpr double L = 3.0; // span [m]
constexpr double P = 0.1; // tip load [MN]

constexpr std::size_t num_elements = 20;
constexpr double tolerance = 1.0e-3; // on the relative error of the tip deflection [-]

// Two-node beam with small rotations; six DOFs per node (u_x, u_y, u_z, theta_x, theta_y,
// theta_z). The model stores the elements by value and takes its space and its six DOFs per
// node from the element.
using BeamElement = elem::Beam<mat::Timoshenko3D, 3>;

// Closed-form Timoshenko deflection w(x) of the cantilever [m].
double reference_deflection(double x)
{
    const double bending = P * x * x * (3.0 * L - x) / (6.0 * E * Iy);
    const double shear = P * x / (kappa * G * A);
    return bending + shear;
}

// Builds and solves the model, writes the CSV and returns true when the check passes. Every
// PETSc object of the model lives in this function, so it is gone before the PETSc session ends.
bool run()
{
    // Nodes 0 to n on the x axis: node 0 at the clamp, node n at the tip.
    const double h = L / static_cast<double>(num_elements); // element length [m]
    Domain<3> domain;
    for (std::size_t i = 0; i <= num_elements; ++i) {
        domain.add_node(i, static_cast<double>(i) * h, 0.0, 0.0);
    }
    // One two-node line cell per element, integrated with one Gauss-Legendre point.
    for (std::size_t e = 0; e < num_elements; ++e) {
        PetscInt nodes[2] = {static_cast<PetscInt>(e), static_cast<PetscInt>(e + 1)};
        domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<1>{}, e, nodes);
    }
    domain.build();

    // The same linear elastic section at every integration point. The section law has no
    // internal variables, and its space, mat::Timoshenko3D, gives the type of the material.
    const Material material{mat::ElasticSection3D{
        {.E = E, .G = G, .A = A, .Iy = Iy, .Iz = Iz, .J = J, .ky = kappa, .kz = kappa}}};

    // One element per cell. A beam model names its element type: only continuum models take
    // it from the material. The clamp fixes all six DOFs of the node at x = 0; the tip load is
    // given as (F_x, F_y, F_z, M_x, M_y, M_z) [MN, MN m] and goes in after setup().
    Model<BeamElement> model{domain, material};
    model.fix(bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();
    model.add_load(num_elements, 0.0, 0.0, P, 0.0, 0.0, 0.0);

    // One assembly and one direct LU solve of K u = f.
    LinearAnalysis analysis{model};
    if (!analysis.solve()) {
        std::println(std::cerr, "cantilever_beam: the linear solve did not converge");
        return false;
    }

    // Deflection u_z along the axis, next to the closed form, at every node.
    std::ofstream csv{"cantilever_beam.csv"};
    std::println(csv, "x_m,w_m,w_reference_m");
    for (std::size_t i = 0; i <= num_elements; ++i) {
        const double x = static_cast<double>(i) * h;
        std::println(csv, "{:.4f},{:.12e},{:.12e}", x, io::translation(model, i)[2],
                     reference_deflection(x));
    }
    if (!csv) {
        std::println(std::cerr, "cantilever_beam: could not write cantilever_beam.csv");
        return false;
    }

    const double tip = io::translation(model, num_elements)[2];
    const double reference = reference_deflection(L);
    const double error = std::abs(tip - reference) / reference;
    const bool passed = error <= tolerance;

    std::println("cantilever_beam: {} two-node Timoshenko elements, L = {} m, P = {} MN",
                 num_elements, L, P);
    std::println("  tip deflection   {:.6e} m", tip);
    std::println("  reference        {:.6e} m  (bending {:.6e} m, shear {:.6e} m)", reference,
                 P * L * L * L / (3.0 * E * Iy), P * L / (kappa * G * A));
    std::println("  relative error   {:.3e}  (tolerance {:.1e})", error, tolerance);
    std::println("  deflection along the axis in cantilever_beam.csv");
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
        std::println(std::cerr, "cantilever_beam: {}", error.what());
        return 1;
    }
}
