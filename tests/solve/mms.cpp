// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Method of manufactured solutions for 3D linear elasticity: convergence in h of Hex8,
// Hex20 and Hex27 elements on the unit cube.
//
// Divergence-free harmonic fields satisfy Navier's equations
//     mu lap(u) + (lambda + mu) grad(div u) = 0
// for every lambda and mu, so they need no body force and run through the regular solve
// path: the exact field is prescribed on every boundary node and NonlinearAnalysis::solve()
// (one Newton step with the default direct LU profile) finds the interior nodes.
//     quadratic field  u = (x^2 - y^2, -2 x y, 0)
//     cubic field      u = (x^3 - 3 x y^2, y^3 - 3 x^2 y, 0)
//
// Meshes come from mesh::make_box on [0, 1]^3 with n x n x n cells, graded in x and
// y by exponential maps (cell sizes vary by factors 1.65 and 1.49 across the cube). Every
// cell stays a box, so all three families keep the quadratic polynomials and the a priori
// estimates apply, but no two neighbouring cells are equal. A uniform grid would hide the
// Hex8 error at the nodes (last test case); a trilinear distortion would take the quadratic
// polynomials out of the Hex20 space (Arnold, Boffi and Falk 2002), so neither the
// reproduction nor the cubic rate would hold for it.
//
// Error measures: the largest and the root-mean-square nodal error over the interior nodes,
// and the L2 error over the cube with a 4-point Gauss rule per direction, exact for these
// polynomial degrees on boxes. Observed orders use the two finest meshes,
// p = log(e_coarse / e_fine) / log 2 (Roache 2002).
//
// References:
//   Roache PJ (2002) Code verification by the method of manufactured solutions.
//     J. Fluids Eng. 124(1):4-10.
//   Ciarlet PG (1978) The Finite Element Method for Elliptic Problems, North-Holland,
//     sec. 3.2: ||u - u_h||_0 <= C h^(k+1) |u|_(k+1) for elements of degree k.
//   Arnold DN, Boffi D, Falk RS (2002) Approximation by quadrilateral finite elements.
//     Math. Comp. 71:909-922.
//   Wahlbin LB (1995) Superconvergence in Galerkin Finite Element Methods, Lecture Notes
//     in Mathematics 1605, Springer: supercloseness of tensor-product elements on boxes.

#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>

#include "doctest.h"

#include "check.hh"
#include "record.hh"

#include <array>
#include <cmath>
#include <cstddef>
#include <ios>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

namespace {

using Vec3 = Eigen::Vector3d;

constexpr const char* test_name = "solve.mms";

constexpr double modulus = 1000.0;
constexpr double poisson = 0.3;

// Exponential grading exponents along x and y; z stays uniform (the fields do not
// depend on z).
constexpr double grade_x = 0.5;
constexpr double grade_y = -0.4;

// Nodal values and L2 errors of fields that lie in the discrete space: rounding in assembly
// and in the LU solve, bounded by eps * cond(K) with cond(K) below 1e4 for these meshes,
// relative to the largest nodal displacement, as in tests/elem/patch.cpp.
constexpr double exact_tol = 1.0e-10;

// Order tolerance where theory fixes the asymptotic order (L2 errors).
constexpr double order_tol = 0.15;

// Nodal orders of Hex8 on graded boxes: supercloseness bounds the nodal error by C h^2
// (Wahlbin 1995) but no theory fixes its order, which is infinite on uniform grids. The
// observed orders decrease towards 2 (root-mean-square 3.06, 2.40, 2.17; largest 2.52,
// 2.08, 2.00), so the band around 2 is widened to 0.25: it still rejects a first-order
// loss and a jump to exactness.
constexpr double nodal_order_tol = 0.25;

// Closed-form L2 interpolation error of the cubic field (see the Hex20/Hex27 cubic case):
// the computed L2 error sums 64 n^3 squared differences of size h^3 taken from O(1) values,
// so its relative rounding is about 1e-16 / h^3, 1e-13 at n = 8.
constexpr double closed_form_tol = 1.0e-10;

const char* source_l2 = "Ciarlet (1978) sec. 3.2";
const char* source_nodal = "Wahlbin (1995), supercloseness on boxes";
const char* source_exact = "exact: the field lies in the discrete space";

Vec3 quadratic_field(const Vec3& x)
{
    return {x[0] * x[0] - x[1] * x[1], -2.0 * x[0] * x[1], 0.0};
}

Vec3 cubic_field(const Vec3& x)
{
    return {x[0] * x[0] * x[0] - 3.0 * x[0] * x[1] * x[1],
            x[1] * x[1] * x[1] - 3.0 * x[0] * x[0] * x[1], 0.0};
}

using Field = Vec3 (*)(const Vec3&);

// Raises `worst` to `value`; a NaN sticks so that it fails the check.
void keep_largest(double& worst, double value)
{
    if (std::isnan(worst))
        return;
    if (!(value <= worst))
        worst = value;
}

// Corner levels in the builder's local coordinates [-1/2, 1/2]: x(s) = (e^(b s) - 1) /
// (e^b - 1) - 1/2, smooth and increasing, so the mesh family refines smoothly.
std::vector<double> graded_levels(int n, double b)
{
    std::vector<double> levels(static_cast<std::size_t>(n + 1));
    for (int i = 0; i <= n; ++i) {
        const double s = static_cast<double>(i) / n;
        levels[static_cast<std::size_t>(i)] = std::expm1(b * s) / std::expm1(b) - 0.5;
    }
    levels.front() = -0.5;
    levels.back() = 0.5;
    return levels;
}

struct Errors {
    double nodal_max = 0.0;   // largest nodal error component over the interior nodes
    double nodal_rms = 0.0;   // root mean square of |u_h - u| over the interior nodes
    double l2 = 0.0;          // L2 norm of u_h - u over the cube
    double closed_form = 0.0; // L2 interpolation error of the cubic field on these cells
    double scale = 0.0;       // largest nodal displacement component
};

Errors solve_cube(fall_n::mesh::Hex order, int n, Field field, bool graded)
{
    using ModelType =
        fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>>;
    using Solver = fall_n::NonlinearAnalysis<ModelType>;

    fall_n::mesh::BoxSpec spec{.width = 1.0,
                               .height = 1.0,
                               .length = 1.0,
                               .num_cells_x = n,
                               .num_cells_y = n,
                               .num_cells_z = n,
                               .hex = order};
    spec.origin = {0.5, 0.5, 0.0};
    if (graded) {
        spec.x_levels = graded_levels(n, grade_x);
        spec.y_levels = graded_levels(n, grade_y);
    }
    auto [D, grid] = fall_n::mesh::make_box(spec);

    fall_n::mat::ElasticMaterial3D site{modulus, poisson};
    fall_n::Material<fall_n::mat::Solid3D> material{site, fall_n::mat::ElasticUpdate{}};
    ModelType model{D, material};

    // The builder places the faces exactly at 0 and 1.
    constexpr double face_tol = 1.0e-12;
    Errors e;
    std::vector<std::size_t> interior;
    for (const auto& node : D.nodes()) {
        if (node.num_dofs() == 0)
            continue; // Hex20 grids keep unused face and body centres
        const Vec3 x(node.coord(0), node.coord(1), node.coord(2));
        const Vec3 u = field(x);
        keep_largest(e.scale, u.cwiseAbs().maxCoeff());
        if (x.minCoeff() < face_tol || x.maxCoeff() > 1.0 - face_tol) {
            model.prescribe(node.id(), {u[0], u[1], u[2]});
        } else {
            interior.push_back(node.id());
        }
    }
    REQUIRE(!interior.empty());
    model.setup();

    Solver solver{model};
    REQUIRE(solver.solve());

    std::vector<Vec3> uh(D.num_nodes(), Vec3::Zero());
    const PetscScalar* values = nullptr;
    VecGetArrayRead(model.displacement(), &values);
    for (const auto& node : D.nodes()) {
        const auto dofs = node.dofs();
        if (dofs.size() < 3)
            continue;
        uh[node.id()] = Vec3(values[dofs[0]], values[dofs[1]], values[dofs[2]]);
    }
    VecRestoreArrayRead(model.displacement(), &values);

    double sum = 0.0;
    for (const auto id : interior) {
        const auto& node = D.node(id);
        const Vec3 d = uh[id] - field(Vec3(node.coord(0), node.coord(1), node.coord(2)));
        for (Eigen::Index c = 0; c < 3; ++c)
            keep_largest(e.nodal_max, std::abs(d[c]));
        sum += d.squaredNorm();
    }
    e.nodal_rms = std::sqrt(sum / static_cast<double>(interior.size()));

    // 4-point Gauss-Legendre rule, exact for degree 7 per direction: the squared error is
    // of degree 6 per direction for all three families on boxes.
    constexpr std::array<double, 4> point{-0.8611363115940526, -0.3399810435848563,
                                          0.3399810435848563, 0.8611363115940526};
    constexpr std::array<double, 4> weight{0.3478548451374538, 0.6521451548625461,
                                           0.6521451548625461, 0.3478548451374538};
    double l2 = 0.0;
    for (const auto& element : model.elements()) {
        const auto* g = element.cell();
        for (std::size_t a = 0; a < 4; ++a) {
            for (std::size_t b = 0; b < 4; ++b) {
                for (std::size_t c = 0; c < 4; ++c) {
                    const std::array<double, 3> xi{point[a], point[b], point[c]};
                    const auto x = g->position(xi);
                    Vec3 u_h = Vec3::Zero();
                    for (std::size_t i = 0; i < g->num_nodes(); ++i) {
                        u_h += g->shape(i, xi) * uh[g->node(i).id()];
                    }
                    const Vec3 d = u_h - field(Vec3(x[0], x[1], x[2]));
                    l2 += weight[a] * weight[b] * weight[c] * g->measure_density(xi) *
                          d.squaredNorm();
                }
            }
        }
    }
    e.l2 = std::sqrt(l2);

    // Quadratic interpolation leaves, of the cubic field, only b(x) = x^3 - P2 x^3 along
    // each cell's x edges in u_x and b(y) in u_y (x y^2 and x^2 y lie in both quadratic
    // spaces). On a cell of length h, b = (h/2)^3 (t^3 - t) with t in [-1, 1] and the
    // integral of b^2 over the cell is |K| (h/2)^6 8/105.
    const int step = grid.step;
    double closed = 0.0;
    for (int i = 0; i < n; ++i) {
        const double hx = grid.x(step * (i + 1)) - grid.x(step * i);
        for (int j = 0; j < n; ++j) {
            const double hy = grid.y(step * (j + 1)) - grid.y(step * j);
            for (int k = 0; k < n; ++k) {
                const double hz = grid.z(step * (k + 1)) - grid.z(step * k);
                closed +=
                    hx * hy * hz * (std::pow(0.5 * hx, 6) + std::pow(0.5 * hy, 6)) * 8.0 / 105.0;
            }
        }
    }
    e.closed_form = std::sqrt(closed);
    return e;
}

std::vector<Errors> refine(fall_n::mesh::Hex order, const std::vector<int>& sizes, Field field)
{
    std::vector<Errors> out;
    for (const int n : sizes)
        out.push_back(solve_cube(order, n, field, true));
    return out;
}

// Error table for failure messages and for runs with --success.
std::string table(const std::vector<int>& sizes, const std::vector<Errors>& errors)
{
    std::ostringstream os;
    os.precision(4);
    os << std::scientific;
    for (std::size_t k = 0; k < sizes.size(); ++k) {
        os << "\n  n = " << sizes[k] << ": largest nodal " << errors[k].nodal_max << ", rms nodal "
           << errors[k].nodal_rms << ", L2 " << errors[k].l2;
    }
    return os.str();
}

void report(
    const std::string& quantity, double observed, double reference, double tol, const char* source)
{
    INFO(quantity << ": " << observed << ", reference " << reference << ", tolerance " << tol);
    CHECK(std::abs(observed - reference) <= tol);
    fall_n::test::record({test_name, quantity, observed, reference, tol, source});
}

double finest_order(const std::vector<Errors>& errors, double Errors::* measure)
{
    const std::size_t last = errors.size() - 1;
    return fall_n::test::observed_order(errors[last - 1].*measure, errors[last].*measure, 2.0);
}

const char* family(fall_n::mesh::Hex order)
{
    return order == fall_n::mesh::Hex::hex20 ? "hex20" : "hex27";
}

} // namespace

TEST_CASE("Hex20 and Hex27 reproduce a quadratic harmonic field on graded meshes")
{
    const std::vector<int> sizes{2, 4};
    for (const auto order : {fall_n::mesh::Hex::hex20, fall_n::mesh::Hex::hex27}) {
        const auto errors = refine(order, sizes, quadratic_field);
        double nodal = 0.0;
        double l2 = 0.0;
        double scale = 0.0;
        for (const auto& e : errors) {
            keep_largest(nodal, e.nodal_max);
            keep_largest(l2, e.l2);
            keep_largest(scale, e.scale);
        }
        INFO(family(order) << table(sizes, errors));
        const std::string prefix = std::string{family(order)} + " quadratic field, n = 2 and 4";
        report(prefix + ", largest nodal error", nodal, 0.0, exact_tol * scale, source_exact);
        report(prefix + ", largest L2 error", l2, 0.0, exact_tol * scale, source_exact);
    }
}

TEST_CASE("Hex8 converges at second order for a cubic harmonic field")
{
    const std::vector<int> sizes{2, 4, 8, 16};
    const auto errors = refine(fall_n::mesh::Hex::hex8, sizes, cubic_field);
    INFO("hex8" << table(sizes, errors));
    report("hex8 cubic field, order in h of the L2 error, n = 8 to 16",
           finest_order(errors, &Errors::l2), 2.0, order_tol, source_l2);
    report("hex8 cubic field, order in h of the largest nodal error, n = 8 to 16",
           finest_order(errors, &Errors::nodal_max), 2.0, nodal_order_tol, source_nodal);
    report("hex8 cubic field, order in h of the rms nodal error, n = 8 to 16",
           finest_order(errors, &Errors::nodal_rms), 2.0, nodal_order_tol, source_nodal);
}

// On boxes the interpolation error of the cubic field in either quadratic space is
// e = -(b(x), b(y), 0) (see solve_cube). On each cell b' is orthogonal to the linear
// functions of its variable, which removes the terms b'(x) dv_x/dx; the other terms of
// a(e, v) are b'(x) times a derivative along y or z of a test function that vanishes on the
// boundary, and integrate to zero along those lines. So a(e, v) = 0 for every test function:
// the discrete solution is the interpolant, exact at the nodes, and its L2 error is the
// closed-form interpolation error. This holds on graded boxes too, so the nodal values give
// no order here; the L2 order is the theoretical 3.
TEST_CASE("Hex20 and Hex27 converge at third order for a cubic harmonic field")
{
    const std::vector<int> sizes{2, 4, 8};
    for (const auto order : {fall_n::mesh::Hex::hex20, fall_n::mesh::Hex::hex27}) {
        const auto errors = refine(order, sizes, cubic_field);
        double nodal = 0.0;
        double closed = 0.0;
        double scale = 0.0;
        for (const auto& e : errors) {
            keep_largest(nodal, e.nodal_max);
            keep_largest(closed, std::abs(e.l2 - e.closed_form) / e.closed_form);
            keep_largest(scale, e.scale);
        }
        INFO(family(order) << table(sizes, errors));
        const std::string prefix = std::string{family(order)} + " cubic field";
        report(prefix + ", n = 2, 4 and 8, largest nodal error", nodal, 0.0, exact_tol * scale,
               "exact: the solution is the interpolant on boxes");
        report(prefix + ", n = 2, 4 and 8, L2 error against the closed-form interpolation "
                        "error, largest relative difference",
               closed, 0.0, closed_form_tol, "exact: integral of (h/2)^6 (t^3 - t)^2");
        report(prefix + ", order in h of the L2 error, n = 4 to 8",
               finest_order(errors, &Errors::l2), 3.0, order_tol, source_l2);
    }
}

// On a uniform grid the assembled Hex8 stencil is the same at every interior node and
// symmetric under the point reflection k -> -k of its offsets. Applied to the nodal values
// of a cubic, the odd Taylor terms cancel and the even ones give exactly the consistent
// second-order operator, a multiple of Navier's operator, which vanishes for this field:
// the nodal values solve the discrete equations. This is why the convergence cases above
// use graded meshes.
TEST_CASE("Hex8 is exact at the nodes of a uniform mesh for the cubic field")
{
    const Errors e = solve_cube(fall_n::mesh::Hex::hex8, 4, cubic_field, false);
    report("hex8 cubic field, uniform n = 4, largest nodal error", e.nodal_max, 0.0,
           exact_tol * e.scale, "exact: symmetric stencil on a uniform grid");
}
