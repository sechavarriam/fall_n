// Uniaxial tension of an elastic block, the smallest complete linear analysis of fall_n.
//
// A block [0, W] x [0, H] x [0, L] of Hex8 cells carries a uniform traction σ on its face
// z = L. The faces x = 0, y = 0 and z = 0 are planes of symmetry: each holds the
// displacement normal to it at zero and lets the block contract freely across it. The exact
// solution is the homogeneous field
//
//     u_x = −ν σ x / E,    u_y = −ν σ y / E,    u_z = σ z / E,
//
// which is linear in x, y and z, so the trilinear cells reproduce it up to round-off. The
// program solves the problem, compares every nodal displacement with the exact field, and
// writes the displacements of the loaded face to cube_linear.csv.
//
// Units: m, MN, MPa (MN/m²).

#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Selector.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mesh/box.hh>

#include <Eigen/Dense>
#include <petscsys.h>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {

constexpr double E     = 200000.0;  // Young's modulus [MPa]
constexpr double nu    = 0.3;       // Poisson's ratio [-]
constexpr double sigma = 100.0;     // traction on the face z = L [MPa]
constexpr double W = 1.0;           // width along x [m]
constexpr double H = 1.0;           // height along y [m]
constexpr double L = 1.0;           // length along z, the load direction [m]

constexpr double tolerance = 1.0e-8;  // largest accepted error relative to σ L / E [-]

// Exact displacement of the point (x, y, z) [m].
Eigen::Vector3d exact_displacement(double x, double y, double z) {
    return {-nu * sigma * x / E, -nu * sigma * y / E, sigma * z / E};
}

int run() {
    // [core]
    // Hex8 mesh of the block, 4 x 4 x 4 cells. make_box centres the section on its origin,
    // so the origin (W/2, H/2, 0) puts the corner of the block at (0, 0, 0).
    auto [domain, grid] = fall_n::mesh::make_box({.width = W, .height = H, .length = L,
                                                  .num_cells_x = 4, .num_cells_y = 4,
                                                  .num_cells_z = 4,
                                                  .origin = {W / 2, H / 2, 0.0}});

    // Isotropic linear elastic material, integrated without internal variables.
    fall_n::Material<fall_n::mat::Solid3D> material{
        fall_n::mat::ContinuumIsotropicElasticMaterial{E, nu}, fall_n::mat::ElasticUpdate{}};

    // One small-strain continuum element per cell, all with the same material.
    fall_n::Model<fall_n::mat::Solid3D> model{domain, material};

    // Symmetry planes: each one holds only the displacement normal to it.
    model.prescribe(fall_n::bc::PlaneSelector{0, 0.0}, 0);  // u_x = 0 on x = 0
    model.prescribe(fall_n::bc::PlaneSelector{1, 0.0}, 1);  // u_y = 0 on y = 0
    model.prescribe(fall_n::bc::PlaneSelector{2, 0.0}, 2);  // u_z = 0 on z = 0
    model.setup();

    // Uniform traction σ e_z on the face z = L, integrated into consistent nodal forces.
    domain.add_faces_on_plane("loaded", 2, L);
    model.apply_surface_traction("loaded", 0.0, 0.0, sigma);

    // Assembles K u = f on the free degrees of freedom and solves it (direct LU).
    fall_n::LinearAnalysis<fall_n::mat::Solid3D> analysis{&model};
    if (!analysis.solve()) {
        std::cerr << "cube_linear: the linear solve did not converge\n";
        return 1;
    }
    // [core]

    // Largest difference from the exact field over every node and component [m].
    double max_error = 0.0;
    for (const auto& node : domain.nodes()) {
        const auto u = fall_n::io::translation(model, node.id());
        const auto u_exact = exact_displacement(node.coord(0), node.coord(1), node.coord(2));
        max_error = std::max(max_error, (u - u_exact).cwiseAbs().maxCoeff());
    }

    // Displacements of the loaded face, computed and exact.
    const auto loaded_face = grid.face_nodes(fall_n::mesh::BoxFace::z_max);
    std::ofstream csv{"cube_linear.csv"};
    csv << "node,x,y,z,ux,uy,uz,ux_exact,uy_exact,uz_exact\n" << std::setprecision(12);
    for (const auto id : loaded_face) {
        const auto& node = domain.node(static_cast<std::size_t>(id));
        const auto u = fall_n::io::translation(model, node.id());
        const auto u_exact = exact_displacement(node.coord(0), node.coord(1), node.coord(2));
        csv << node.id() << ',' << node.coord(0) << ',' << node.coord(1) << ','
            << node.coord(2) << ',' << u[0] << ',' << u[1] << ',' << u[2] << ','
            << u_exact[0] << ',' << u_exact[1] << ',' << u_exact[2] << '\n';
    }
    if (!csv) {
        std::cerr << "cube_linear: cannot write cube_linear.csv\n";
        return 1;
    }

    // Displacement of the corner (W, H, L), the node farthest from the symmetry planes.
    const auto corner_id = static_cast<std::size_t>(
        grid.node_id(grid.num_nodes_x() - 1, grid.num_nodes_y() - 1, grid.num_nodes_z() - 1));
    const auto corner = fall_n::io::translation(model, corner_id);
    const auto corner_exact = exact_displacement(W, H, L);
    const double reference = sigma * L / E;  // elongation of the block [m]
    const double relative_error = max_error / reference;
    const bool passed = relative_error <= tolerance;

    std::cout << std::setprecision(6)
              << "cube_linear: uniaxial tension of a " << W << " x " << H << " x " << L
              << " m block, " << domain.num_cells() << " Hex8 cells, "
              << domain.num_nodes() << " nodes\n"
              << "  elongation    u_z(W,H,L) = " << corner[2]
              << " m, exact sigma L / E = " << corner_exact[2] << " m\n"
              << "  contraction   u_x(W,H,L) = " << corner[0]
              << " m, exact -nu sigma W / E = " << corner_exact[0] << " m\n"
              << "  largest nodal error / (sigma L / E) = " << relative_error
              << " (tolerance " << tolerance << ")\n"
              << "  wrote cube_linear.csv (" << loaded_face.size()
              << " nodes of the face z = L)\n"
              << (passed ? "PASSED" : "FAILED") << '\n';
    return passed ? 0 : 1;
}

}  // namespace

int main() {
    // PETSc starts without command-line arguments, as in the tests, and finalizes after run()
    // has destroyed the model, so every PETSc object is released before PetscFinalize.
    if (PetscInitializeNoArguments() != PETSC_SUCCESS) return 1;
    int status = 1;
    try {
        status = run();
    } catch (const std::exception& error) {
        std::cerr << "cube_linear: " << error.what() << '\n';
    }
    if (PetscFinalize() != PETSC_SUCCESS) status = 1;
    return status;
}
