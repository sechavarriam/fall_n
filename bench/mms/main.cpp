// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Method of manufactured solutions for 3D linear elasticity: order of convergence in h of
// Hex8, Hex20 and Hex27 on graded meshes of the unit cube.
//
// The manufactured field
//
//     u = (x³ − 3 x y²,  y³ − 3 x² y,  0)
//
// is harmonic and divergence free, so it satisfies Navier's equations
// μ ∇²u + (λ + μ) ∇(∇·u) = 0 for every λ and μ, and its body force is zero. The program
// prescribes it at the nodes on the faces of the cube [0, 1]³ and solves for the other nodes on
// meshes of n × n × n cells that mesh::make_box grades in x and y by exponential maps, so that
// no two neighboring cells are equal and the superconvergence of uniform grids stays out.
// Every cell stays a box, so the three families keep the quadratic polynomials and the a priori
// estimates apply.
//
// It measures the L2 error and the H1 seminorm error over the cube with a 4-point Gauss rule
// per direction, exact for these polynomial degrees on boxes, and the observed order
// p = log(e_coarse / e_fine) / log 2 between successive meshes
// [Roache2002_ManufacturedSolutions]. Elements of degree k converge at the orders k + 1 in L2
// and k in H1 [Ciarlet1978_EllipticFEM, Sec. 3.2]: 2 and 1 for Hex8, 3 and 2 for Hex20 and
// Hex27. The finest pair of each family must show these orders.
//
// On boxes the Hex20 and Hex27 solutions of this field are its interpolants, whose errors have
// closed forms (README.md); reference.csv holds them. For Hex8 it holds the errors that this
// program recorded. The path of reference.csv is the first argument (reference.csv in the
// working directory by default); the table goes to mms.csv.

#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/Session.hh>

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <print>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;

constexpr double E = 1000.0; // Young's modulus [F/L²]
constexpr double nu = 0.3;   // Poisson's ratio [-]

// Exponents of the grading along x and y; z stays uniform, as the field does not depend on it.
// The cell sizes vary by factors of 1.65 and 1.49 across the cube.
constexpr double grade_x = 0.5;
constexpr double grade_y = -0.4;

// Errors against the closed forms: the solution is the interpolant, so only the rounding of the
// solve and of the quadrature remains, about 1e-16 / h³ relative to the L2 error, a few times
// 1e-13 at n = 8.
constexpr double closed_rtol = 1.0e-10;
// Errors against the recorded Hex8 values: another compiler or linear algebra library changes
// the nodal values only by rounding, orders of magnitude below this bound, which still catches
// any change of the element or of the quadrature.
constexpr double recorded_rtol = 1.0e-6;
// Observed orders against the asymptotic ones on the finest pair of meshes.
constexpr double order_tol = 0.15;

// The family of an element and the meshes it runs on.
struct Family {
    fall_n::mesh::Hex hex;
    const char* name;  // in the printed table
    const char* label; // in the CSV files
    int degree;
    std::vector<int> sizes;
};

Vec3 field(const Vec3& x)
{
    return {x[0] * x[0] * x[0] - 3.0 * x[0] * x[1] * x[1],
            x[1] * x[1] * x[1] - 3.0 * x[0] * x[0] * x[1], 0.0};
}

// Gradient of the field, G(a, b) = ∂u_a/∂x_b.
Mat3 gradient(const Vec3& x)
{
    const double d = 3.0 * (x[0] * x[0] - x[1] * x[1]);
    const double s = -6.0 * x[0] * x[1];
    Mat3 G;
    // clang-format off: one matrix row per line
    G << d,  s, 0.0,
         s, -d, 0.0,
       0.0, 0.0, 0.0;
    // clang-format on
    return G;
}

// Corner levels in the local coordinates [−1/2, 1/2] of the box builder,
// x(s) = (e^(b s) − 1) / (e^b − 1) − 1/2 for s = i / n: smooth and increasing, so successive
// meshes are nested and refine smoothly.
std::vector<double> graded_levels(int n, double b)
{
    std::vector<double> levels(static_cast<std::size_t>(n + 1));
    for (int i = 0; i <= n; ++i)
        levels[static_cast<std::size_t>(i)] =
            std::expm1(b * static_cast<double>(i) / n) / std::expm1(b) - 0.5;
    levels.front() = -0.5;
    levels.back() = 0.5;
    return levels;
}

struct Errors {
    double l2 = 0.0; // L2 norm of u_h − u over the cube
    double h1 = 0.0; // H1 seminorm of u_h − u over the cube
};

Errors solve_cube(fall_n::mesh::Hex hex, int n)
{
    fall_n::mesh::BoxSpec spec{.width = 1.0,
                               .height = 1.0,
                               .length = 1.0,
                               .num_cells_x = n,
                               .num_cells_y = n,
                               .num_cells_z = n,
                               .hex = hex};
    spec.x_levels = graded_levels(n, grade_x);
    spec.y_levels = graded_levels(n, grade_y);
    spec.origin = {0.5, 0.5, 0.0};
    auto [domain, grid] = fall_n::mesh::make_box(spec);

    fall_n::Material material{fall_n::mat::LinearElastic3D{E, nu}};
    fall_n::Model model{domain, material};

    // The builder places the faces exactly at 0 and 1.
    constexpr double face_tol = 1.0e-12;
    for (const auto& node : model.nodes()) {
        if (node.num_dofs() == 0)
            continue; // Hex20 grids keep the unused face and body centers
        const Vec3 x(node.coord(0), node.coord(1), node.coord(2));
        if (x.minCoeff() < face_tol || x.maxCoeff() > 1.0 - face_tol) {
            const Vec3 u = field(x);
            model.prescribe(node.id(), {u[0], u[1], u[2]});
        }
    }
    model.setup();

    fall_n::LinearAnalysis analysis{model};
    if (!analysis.solve())
        throw std::runtime_error("the linear solve did not converge");

    std::vector<Vec3> uh(domain.num_nodes(), Vec3::Zero());
    for (const auto& node : domain.vertices())
        uh[node.id()] = fall_n::io::translation(model, node.id());

    // 4-point Gauss-Legendre rule, exact to degree 7 per direction; on boxes the squared errors
    // are of degree 6 per direction at most.
    constexpr std::array<double, 4> point{-0.8611363115940526, -0.3399810435848563,
                                          0.3399810435848563, 0.8611363115940526};
    constexpr std::array<double, 4> weight{0.3478548451374538, 0.6521451548625461,
                                           0.6521451548625461, 0.3478548451374538};
    double l2 = 0.0;
    double h1 = 0.0;
    for (const auto& element : model.elements()) {
        const auto* cell = element.cell();
        const std::size_t n_nodes = cell->num_nodes();
        for (std::size_t a = 0; a < 4; ++a) {
            for (std::size_t b = 0; b < 4; ++b) {
                for (std::size_t c = 0; c < 4; ++c) {
                    const std::array<double, 3> xi{point[a], point[b], point[c]};
                    const auto p = cell->position(xi);
                    const Vec3 x(p[0], p[1], p[2]);
                    const Mat3 J = cell->jacobian(xi);
                    const Mat3 J_inv_t = J.inverse().transpose();
                    Vec3 u = Vec3::Zero();
                    Mat3 G = Mat3::Zero();
                    for (std::size_t i = 0; i < n_nodes; ++i) {
                        const Vec3& u_i = uh[static_cast<std::size_t>(cell->node_id(i))];
                        const Vec3 dN_xi(cell->shape_derivative(i, 0, xi),
                                         cell->shape_derivative(i, 1, xi),
                                         cell->shape_derivative(i, 2, xi));
                        u += cell->shape(i, xi) * u_i;
                        G += u_i * (J_inv_t * dN_xi).transpose();
                    }
                    const double w = weight[a] * weight[b] * weight[c] * J.determinant();
                    l2 += w * (u - field(x)).squaredNorm();
                    h1 += w * (G - gradient(x)).squaredNorm();
                }
            }
        }
    }
    return {std::sqrt(l2), std::sqrt(h1)};
}

// Fields of each line of a CSV file without quotes, the header line first; empty when the
// file cannot be read.
std::vector<std::vector<std::string>> read_csv(const std::string& path)
{
    std::ifstream in{path};
    std::vector<std::vector<std::string>> rows;
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty())
            continue;
        std::vector<std::string> fields;
        std::stringstream text{line};
        for (std::string field; std::getline(text, field, ',');)
            fields.push_back(field);
        rows.push_back(std::move(fields));
    }
    return rows;
}

// A row of reference.csv: the errors of one family on one mesh and where they come from.
struct Reference {
    Errors errors;
    std::string source; // closed_form or recorded
};

std::map<std::pair<std::string, int>, Reference> read_reference(const std::string& path)
{
    const auto rows = read_csv(path);
    const std::vector<std::string> header{"family", "n", "l2_error", "h1_error", "source"};
    if (rows.empty() || rows.front() != header)
        throw std::runtime_error("cannot read " + path +
                                 " with the header family,n,l2_error,h1_error,source");
    std::map<std::pair<std::string, int>, Reference> out;
    for (std::size_t r = 1; r < rows.size(); ++r) {
        const auto& row = rows[r];
        if (row.size() != header.size() || (row[4] != "closed_form" && row[4] != "recorded"))
            throw std::runtime_error("unexpected row " + std::to_string(r) + " in " + path);
        out[{row[0], std::stoi(row[1])}] = {{std::stod(row[2]), std::stod(row[3])}, row[4]};
    }
    return out;
}

double observed_order(double coarse, double fine)
{
    return std::log(coarse / fine) / std::log(2.0);
}

int run(const std::string& reference_path)
{
    const auto references = read_reference(reference_path);
    const std::vector<Family> families{
        {fall_n::mesh::Hex::hex8, "Hex8", "hex8", 1, {2, 4, 8, 16}},
        {fall_n::mesh::Hex::hex20, "Hex20", "hex20", 2, {2, 4, 8}},
        {fall_n::mesh::Hex::hex27, "Hex27", "hex27", 2, {2, 4, 8}},
    };

    std::ofstream csv{"mms.csv"};
    std::println(csv, "family,n,l2_error,l2_order,h1_error,h1_order,l2_reference,h1_reference,"
                      "source");
    std::println("mms: manufactured field u = (x^3 - 3 x y^2, y^3 - 3 x^2 y, 0) on graded meshes "
                 "of the unit cube, E = {:g}, nu = {:g}",
                 E, nu);
    std::println("  reference errors from {}", reference_path);
    std::println("  {:<6} {:>3} {:>11} {:>6} {:>11} {:>6}  {:<11} {:>10}", "family", "n",
                 "L2 error", "order", "H1 error", "order", "reference", "difference");

    bool passed = true;
    std::vector<std::string> verdicts;
    for (const auto& family : families) {
        Errors prior{};
        double l2_order = 0.0;
        double h1_order = 0.0;
        for (std::size_t k = 0; k < family.sizes.size(); ++k) {
            const int n = family.sizes[k];
            const Errors e = solve_cube(family.hex, n);
            const auto it = references.find({family.label, n});
            if (it == references.end())
                throw std::runtime_error(std::string{"no reference for "} + family.label +
                                         ", n = " + std::to_string(n));
            const Reference& ref = it->second;
            const double gap = std::max(std::abs(e.l2 - ref.errors.l2) / ref.errors.l2,
                                        std::abs(e.h1 - ref.errors.h1) / ref.errors.h1);
            const double rtol = ref.source == "closed_form" ? closed_rtol : recorded_rtol;
            passed = passed && gap <= rtol;

            std::string l2_text = "-";
            std::string h1_text = "-";
            if (k > 0) {
                l2_order = observed_order(prior.l2, e.l2);
                h1_order = observed_order(prior.h1, e.h1);
                l2_text = std::format("{:.3f}", l2_order);
                h1_text = std::format("{:.3f}", h1_order);
            }
            std::println("  {:<6} {:>3} {:>11.4e} {:>6} {:>11.4e} {:>6}  {:<11} {:>10.1e}",
                         family.name, n, e.l2, l2_text, e.h1, h1_text, ref.source, gap);
            std::println(csv, "{},{},{:.10e},{},{:.10e},{},{:.10e},{:.10e},{}", family.label, n,
                         e.l2, k > 0 ? std::format("{:.6f}", l2_order) : "", e.h1,
                         k > 0 ? std::format("{:.6f}", h1_order) : "", ref.errors.l2, ref.errors.h1,
                         ref.source);
            prior = e;
        }
        const int l2_expected = family.degree + 1;
        const int h1_expected = family.degree;
        const bool orders_ok = std::abs(l2_order - l2_expected) <= order_tol &&
                               std::abs(h1_order - h1_expected) <= order_tol;
        passed = passed && orders_ok;
        verdicts.push_back(std::format("{} on n = {} to {}: L2 {:.3f} (expected {}), H1 {:.3f} "
                                       "(expected {})",
                                       family.name, family.sizes[family.sizes.size() - 2],
                                       family.sizes.back(), l2_order, l2_expected, h1_order,
                                       h1_expected));
    }
    if (!csv) {
        std::println(std::cerr, "mms: cannot write mms.csv");
        return 1;
    }
    std::println("  observed orders on the finest pair, tolerance {} (Ciarlet 1978, Sec. 3.2):",
                 order_tol);
    for (const auto& verdict : verdicts)
        std::println("    {}", verdict);
    std::println("  difference: largest relative difference of the two errors from the "
                 "reference, tolerance {:.0e} (closed_form) and {:.0e} (recorded)",
                 closed_rtol, recorded_rtol);
    std::println("  wrote mms.csv");
    std::println("{}", passed ? "PASSED" : "FAILED");
    return passed ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    // PETSc starts without the command line, whose only argument is the reference file. The
    // session finalizes PETSc when main returns, after run() has released every PETSc object.
    const fall_n::petsc::Session session;
    try {
        return run(argc > 1 ? argv[1] : "reference.csv");
    } catch (const std::exception& error) {
        std::println(std::cerr, "mms: {}", error.what());
        return 1;
    }
}
