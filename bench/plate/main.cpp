// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Simply supported square plate under uniform pressure: MITC4 and MITC9 shells against the
// Navier series of plate theory.
//
// A square plate of side a = 1 and thickness t = a / 100 (E = 1e6, ν = 0.3) carries a uniform
// pressure q = 1 and is simply supported on its four edges: the deflection w and the rotation
// about the edge normal vanish there (hard support). The Navier double series gives the center
// deflection of Kirchhoff plate theory [TimoshenkoWoinowsky1959_PlatesShells] (Ch. 5),
//
//     w_K = α q a⁴ / D,   α = 16/π⁶ Σ s / (m n (m² + n²)²),   D = E t³ / (12 (1 − ν²)),
//
// and first-order shear theory adds a shear part [Reddy2007_PlatesShells] (Ch. 10),
//
//     w_M = w_K + β q a² / (κ G t),   β = 16/π⁴ Σ s / (m n (m² + n²)),   κ = 5/6,
//
// with the sums over odd m and n and s = (−1)^((m + n)/2 − 1), the sign of the mode at the
// center. The program sums both series, compares the partial sums with reference.csv, and
// solves the plate on N × N meshes (N = 4, 8 and 16) of MITC4 and MITC9 elements, which
// converge to w_M. At a / t = 100 the shear part is 0.05 % of the deflection, so the plate is
// thin and the deflection is compared with w_K: within 5 % on the coarse meshes, which a
// locking element would miss by orders of magnitude, and within 1 % on the finest. The error
// against w_M, the limit of the discretization, must fall at every refinement.
//
// The path of reference.csv is the first argument (reference.csv in the working directory by
// default); the table goes to plate.csv.

#include <fall_n/Domain.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/traction.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/geom/LagrangeCell.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/Session.hh>

#include <petscsys.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <format>
#include <fstream>
#include <iostream>
#include <numbers>
#include <print>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double side = 1.0;               // a [L]
constexpr double thickness = 0.01;         // t = a / 100 [L]
constexpr double E = 1.0e6;                // Young's modulus [F/L²]
constexpr double nu = 0.3;                 // Poisson's ratio [-]
constexpr double pressure = 1.0;           // q [F/L²]
constexpr double shear_factor = 5.0 / 6.0; // κ, the default of mat::ElasticShellSection [-]

// α of [TimoshenkoWoinowsky1959_PlatesShells] (Table 8) for b / a = 1 and ν = 0.3, printed
// with three significant digits; the summed series must round to it.
constexpr double table_alpha = 0.00406;
constexpr double table_atol = 0.5e-5;

// Partial sums against reference.csv: the summation order is fixed, and the rounding of up to
// a million terms stays below 1e6 times the unit roundoff, about 1e-10 of the sum.
constexpr double series_rtol = 1.0e-10;
// Deflection over w_K: two to four elements per half span of a MITC mesh are a few percent
// off; a locking mesh is off by orders of magnitude.
constexpr double coarse_rtol = 0.05;
// Deflection over w_K on the finest mesh: room for the shear part, 0.05 %, and for the
// discretization error of a converging element on 16 × 16 cells.
constexpr double fine_rtol = 0.01;

double rigidity()
{
    return E * thickness * thickness * thickness / (12.0 * (1.0 - nu * nu));
}

double shear_stiffness()
{
    return shear_factor * E / (2.0 * (1.0 + nu)) * thickness;
}

// Center coefficients α and β of the series summed over odd m and n up to last.
struct Series {
    int last = 0;
    double alpha = 0.0;
    double beta = 0.0;
};

Series navier_center(int last)
{
    double bending = 0.0;
    double shear = 0.0;
    for (int m = 1; m <= last; m += 2) {
        for (int n = 1; n <= last; n += 2) {
            const double s = ((m + n) / 2 - 1) % 2 == 0 ? 1.0 : -1.0;
            const double mn = static_cast<double>(m) * n;
            const double sum2 = static_cast<double>(m) * m + static_cast<double>(n) * n;
            bending += s / (mn * sum2 * sum2);
            shear += s / (mn * sum2);
        }
    }
    const double pi2 = std::numbers::pi * std::numbers::pi;
    return {last, 16.0 / (pi2 * pi2 * pi2) * bending, 16.0 / (pi2 * pi2) * shear};
}

// Center deflection of the plate on an N × N mesh of MITC shells with (P + 1)² nodes, P = 1
// for MITC4 and P = 2 for MITC9, under hard simple support and consistent nodal loads.
template <typename ElementType, std::size_t P>
double solve_plate(int cells)
{
    constexpr int degree = static_cast<int>(P);
    constexpr auto reference = fall_n::geom::LagrangeCell<P + 1, P + 1>::reference_nodes;
    const int count = degree * cells + 1; // nodes per side; cells is even, so one is central
    const double h = side / (degree * cells);
    const auto id = [count](int i, int j) { return static_cast<std::size_t>(j * count + i); };

    fall_n::Domain<3> domain;
    domain.reserve_nodes(static_cast<std::size_t>(count * count));
    for (int j = 0; j < count; ++j) {
        for (int i = 0; i < count; ++i)
            domain.add_node(id(i, j), i * h, j * h, 0.0);
    }
    for (int cj = 0; cj < cells; ++cj) {
        for (int ci = 0; ci < cells; ++ci) {
            std::array<PetscInt, (P + 1) * (P + 1)> conn{};
            for (std::size_t a = 0; a < conn.size(); ++a) {
                const auto offset = [&](std::size_t d) {
                    return static_cast<int>(
                        std::lround(0.5 * (reference[a].coord(d) + 1.0) * degree));
                };
                conn[a] =
                    static_cast<PetscInt>(id(degree * ci + offset(0), degree * cj + offset(1)));
            }
            domain.template add_cell<fall_n::mesh::Lagrange<3, P + 1, P + 1>>(
                fall_n::gauss::Legendre<P + 1, P + 1>{}, static_cast<std::size_t>(cj * cells + ci),
                conn.data());
        }
    }
    domain.build();

    const fall_n::Material material{
        fall_n::mat::ElasticShellSection{{.E = E, .nu = nu, .t = thickness}}};
    fall_n::Model<ElementType> model{domain, material};

    // Hard simple support: w and the slope along the edge vanish, and the in-plane
    // displacements are held on the edges to remove the in-plane rigid motion, which does not
    // couple with bending in a flat plate. The rotation vector θ turns the director e₃ by
    // θ × e₃, so θ_x carries the slope along an edge x = const and θ_y the slope along an edge
    // y = const.
    const auto on_edge = [count](int k) { return k == 0 || k == count - 1; };
    for (int j = 0; j < count; ++j) {
        for (int i = 0; i < count; ++i) {
            if (!on_edge(i) && !on_edge(j))
                continue;
            for (std::size_t dof = 0; dof < 3; ++dof)
                model.prescribe(id(i, j), dof);
            if (on_edge(i))
                model.prescribe(id(i, j), 3);
            if (on_edge(j))
                model.prescribe(id(i, j), 4);
        }
    }
    model.setup();

    // Consistent nodal forces of the pressure; those at the edge nodes go into the supports.
    fall_n::bc::apply_traction<3>(domain.cells(), {0.0, 0.0, pressure}, model.dof_map(),
                                  model.loads());

    fall_n::LinearAnalysis analysis{model};
    if (!analysis.solve())
        throw std::runtime_error("the linear solve did not converge");
    return fall_n::io::translation(model, id(count / 2, count / 2))[2];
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

// The partial sums of reference.csv, columns last_term, alpha and beta, in file order.
std::vector<Series> read_reference(const std::string& path)
{
    const auto rows = read_csv(path);
    if (rows.empty() || rows.front() != std::vector<std::string>{"last_term", "alpha", "beta"})
        throw std::runtime_error("cannot read " + path + " with the header last_term,alpha,beta");
    std::vector<Series> out;
    for (std::size_t r = 1; r < rows.size(); ++r) {
        if (rows[r].size() != 3)
            throw std::runtime_error("unexpected row " + std::to_string(r) + " in " + path);
        out.push_back({std::stoi(rows[r][0]), std::stod(rows[r][1]), std::stod(rows[r][2])});
    }
    if (out.empty())
        throw std::runtime_error(path + " holds no partial sum");
    return out;
}

// One mesh: the center deflection over w_K and the error against w_M.
struct Row {
    int cells;
    double ratio;
    double error;
};

// The meshes of one element, from the coarsest to the finest.
struct Refinement {
    const char* name;  // in the printed table
    const char* label; // in plate.csv
    std::vector<Row> rows;
};

template <typename ElementType, std::size_t P>
std::vector<Row> refine(double w_kirchhoff, double w_mindlin)
{
    std::vector<Row> rows;
    for (const int cells : {4, 8, 16}) {
        const double w = solve_plate<ElementType, P>(cells);
        rows.push_back({cells, w / w_kirchhoff, std::abs(w - w_mindlin) / w_mindlin});
    }
    return rows;
}

int run(const std::string& reference_path)
{
    const auto references = read_reference(reference_path);

    std::println("plate: simply supported square plate, a = {:g}, a/t = {:g}, E = {:g}, "
                 "nu = {:g}, uniform pressure q = {:g}",
                 side, side / thickness, E, nu, pressure);
    std::println("  Navier series at the center, odd m and n up to the last term ({}):",
                 reference_path);
    std::println("  {:>9} {:>20} {:>20} {:>10}", "last term", "alpha", "beta", "difference");
    bool passed = true;
    for (const auto& ref : references) {
        const Series sum = navier_center(ref.last);
        const double gap = std::max(std::abs(sum.alpha - ref.alpha) / ref.alpha,
                                    std::abs(sum.beta - ref.beta) / ref.beta);
        passed = passed && gap <= series_rtol;
        std::println("  {:>9} {:>20.15f} {:>20.15f} {:>10.1e}", sum.last, sum.alpha, sum.beta, gap);
    }
    const Series& series = references.back();
    const bool table_ok = std::abs(series.alpha - table_alpha) <= table_atol;
    passed = passed && table_ok;
    const double w_kirchhoff = series.alpha * pressure * std::pow(side, 4) / rigidity();
    const double w_mindlin = w_kirchhoff + series.beta * pressure * side * side / shear_stiffness();
    std::println("  alpha {:.8f} against {} of Timoshenko and Woinowsky-Krieger (1959), "
                 "Table 8: {}",
                 series.alpha, table_alpha, table_ok ? "rounds to it" : "does not round to it");
    std::println("  w_K = {:.8e} (Kirchhoff), w_M = {:.8e} (first-order shear)", w_kirchhoff,
                 w_mindlin);

    const std::vector<Refinement> refinements{
        {"MITC4", "mitc4", refine<fall_n::elem::MITC4<>, 1>(w_kirchhoff, w_mindlin)},
        {"MITC9", "mitc9", refine<fall_n::elem::MITC9<>, 2>(w_kirchhoff, w_mindlin)},
    };

    std::ofstream csv{"plate.csv"};
    std::println(csv, "element,cells_per_side,ratio_kirchhoff,error_mindlin,tolerance");
    std::println("  {:<7} {:>7} {:>10} {:>13} {:>9}", "element", "mesh", "w / w_K", "|w - w_M|/w_M",
                 "tolerance");
    for (const auto& [name, label, rows] : refinements) {
        for (std::size_t k = 0; k < rows.size(); ++k) {
            const Row& r = rows[k];
            const double rtol = k + 1 == rows.size() ? fine_rtol : coarse_rtol;
            const bool falls = k == 0 || r.error < rows[k - 1].error;
            passed = passed && std::abs(r.ratio - 1.0) <= rtol && falls;
            const std::string mesh = std::format("{}x{}", r.cells, r.cells);
            std::println("  {:<7} {:>7} {:>10.6f} {:>13.3e} {:>8.0f}%{}", name, mesh, r.ratio,
                         r.error, 100.0 * rtol, falls ? "" : "  error did not fall");
            std::println(csv, "{},{},{:.10f},{:.6e},{}", label, r.cells, r.ratio, r.error, rtol);
        }
    }
    if (!csv) {
        std::println(std::cerr, "plate: cannot write plate.csv");
        return 1;
    }
    std::println("  tolerance on |w / w_K - 1|; the error against w_M must fall at every "
                 "refinement");
    std::println("  wrote plate.csv");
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
        std::println(std::cerr, "plate: {}", error.what());
        return 1;
    }
}
