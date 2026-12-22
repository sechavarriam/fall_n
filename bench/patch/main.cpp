// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Patch test of the solid elements on the distorted mesh of MacNeal and Harder
// [MacNealHarder1985_StandardProblems].
//
// The unit cube is cut into seven hexahedra: an inner one through eight interior nodes at the
// coordinates of MacNeal and Harder (Table 1), and six that join each face of the inner one to
// the facing face of the cube. The nodes on the faces of the cube carry the linear field
//
//     u_x = 1e-3 (2x + y + z) / 2,   u_y = 1e-3 (x + 2y + z) / 2,   u_z = 1e-3 (x + y + 2z) / 2,
//
// and the elastic problem, E = 1e6 and ν = 0.25, is solved for the other nodes. An element
// family whose space contains the linear functions reproduces the field at every node and the
// constant strain and stress of MacNeal and Harder at every integration point:
//
//     ε_xx = ε_yy = ε_zz = γ_yz = γ_xz = γ_xy = 1e-3,
//     σ_xx = σ_yy = σ_zz = 2000,   τ_yz = τ_xz = τ_xy = 400.
//
// Families: Hex8 on the seven cells; Hex20 and Hex27 on the same cells with straight edges;
// Tet4 and Tet10 on 168 tetrahedra, which split every hexahedron through the centers of its
// faces and of its body. The program prints the largest errors of each family, writes them to
// patch.csv and compares the strain and stress of every integration point with the values of
// reference.csv, whose path is the first argument (reference.csv in the working directory by
// default).

#include <fall_n/Domain.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/SimplexRule.hh>
#include <fall_n/geom/LagrangeCell.hh>
#include <fall_n/geom/SerendipityCell.hh>
#include <fall_n/geom/SimplexCell.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Serendipity.hh>
#include <fall_n/mesh/Simplex.hh>
#include <fall_n/petsc/Session.hh>

#include <Eigen/Dense>
#include <petscsys.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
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
using Voigt = std::array<double, 6>;

constexpr double E = 1.0e6; // Young's modulus [F/L²]
constexpr double nu = 0.25; // Poisson's ratio [-]

// Nodal values: the field lies in every discrete space, so only the rounding of assembly and of
// the direct LU solve of a small, well-conditioned system remains, relative to the largest
// nodal displacement.
constexpr double nodal_rtol = 1.0e-10;
// Strain and stress: nodal values differenced over cells whose edges are no shorter than about
// 0.1, so the rounding of the nodal values grows by up to a decade.
constexpr double point_rtol = 1.0e-9;
// Volume of the tetrahedra against that of the cube: a tetrahedron turned inside out would
// count twice, which this bound on the rounding of 168 volumes excludes.
constexpr double volume_rtol = 1.0e-12;

// The eight interior nodes of [MacNealHarder1985_StandardProblems] (Table 1), listed by the
// corner of the cube that each one faces, (i, j, k) = (0,0,0), (1,0,0), (0,1,0), (1,1,0),
// (0,0,1), (1,0,1), (0,1,1), (1,1,1). In the numbering of the table they are nodes 1, 2, 4, 3,
// 5, 6, 8 and 7.
constexpr std::array<std::array<double, 3>, 8> interior{{
    {0.249, 0.342, 0.192},
    {0.826, 0.288, 0.288},
    {0.273, 0.750, 0.230},
    {0.850, 0.649, 0.263},
    {0.320, 0.186, 0.643},
    {0.677, 0.305, 0.683},
    {0.165, 0.745, 0.702},
    {0.788, 0.693, 0.644},
}};

// Voigt order of the strain and stress of fall_n, as reference.csv names the components.
constexpr std::array<const char*, 6> components{"xx", "yy", "zz", "yz", "xz", "xy"};

// Displacement prescribed on the faces of the cube [L].
Vec3 field(const Vec3& x)
{
    return 0.5e-3 *
           Vec3(2.0 * x[0] + x[1] + x[2], x[0] + 2.0 * x[1] + x[2], x[0] + x[1] + 2.0 * x[2]);
}

// The sixteen vertices: corner (i, j, k) of the cube at index c = i + 2 j + 4 k, and the
// interior node that faces it at index 8 + c.
std::vector<Vec3> vertices()
{
    std::vector<Vec3> out;
    for (std::size_t c = 0; c < 8; ++c)
        out.emplace_back(static_cast<double>(c & 1), static_cast<double>((c >> 1) & 1),
                         static_cast<double>((c >> 2) & 1));
    for (const auto& x : interior)
        out.emplace_back(x[0], x[1], x[2]);
    return out;
}

// The seven hexahedra, each as the vertices at its local corners (i, j, k), in the order
// i + 2 j + 4 k. The local axes follow the global ones, so every cell keeps a positive
// orientation.
std::vector<std::array<std::size_t, 8>> hexahedra()
{
    std::vector<std::array<std::size_t, 8>> cells;
    std::array<std::size_t, 8> inner{};
    for (std::size_t c = 0; c < 8; ++c)
        inner[c] = 8 + c;
    cells.push_back(inner);
    // The cell between the face x_d = s of the cube and the facing face of the inner cell: its
    // local corners with bit d equal to s lie on the cube, the others are interior nodes.
    for (std::size_t d = 0; d < 3; ++d) {
        for (std::size_t s = 0; s < 2; ++s) {
            std::array<std::size_t, 8> cell{};
            for (std::size_t b = 0; b < 8; ++b) {
                const std::size_t corner = (b & ~(std::size_t{1} << d)) | (s << d);
                cell[b] = ((b >> d) & 1) == s ? corner : 8 + corner;
            }
            cells.push_back(cell);
        }
    }
    return cells;
}

// Nodes made from the vertices. A node is either the mean of a set of vertices (a vertex, an
// edge, a face or a cell) or the midpoint of two nodes, and the cells that share the set or the
// pair share the node, so the mesh is conforming.
class NodeSet {
public:
    explicit NodeSet(std::vector<Vec3> vertices) : vertices_{std::move(vertices)} {}

    // Id of the mean of the given vertices, added on first use.
    std::size_t add_mean(std::vector<std::size_t> ids)
    {
        std::ranges::sort(ids);
        const auto [it, added] = means_.try_emplace(ids, x_.size());
        if (added) {
            Vec3 x = Vec3::Zero();
            for (const auto id : ids)
                x += vertices_[id];
            x_.push_back(x / static_cast<double>(ids.size()));
        }
        return it->second;
    }

    // Id of the midpoint of nodes a and b, added on first use.
    std::size_t add_midpoint(std::size_t a, std::size_t b)
    {
        const auto [it, added] = midpoints_.try_emplace(std::minmax(a, b), x_.size());
        if (added)
            x_.push_back(0.5 * (x_[a] + x_[b]));
        return it->second;
    }

    const std::vector<Vec3>& positions() const { return x_; }

private:
    std::vector<Vec3> vertices_;
    std::map<std::vector<std::size_t>, std::size_t> means_;
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> midpoints_;
    std::vector<Vec3> x_;
};

// Adds the nodes and then the cells to the domain and builds it; returns the node positions.
template <typename CellType, typename Rule, std::size_t n>
std::vector<Vec3> fill_domain(fall_n::Domain<3>& domain,
                              const NodeSet& nodes,
                              const std::vector<std::array<PetscInt, n>>& conns)
{
    const auto& x = nodes.positions();
    for (std::size_t id = 0; id < x.size(); ++id)
        domain.add_node(id, x[id][0], x[id][1], x[id][2]);
    for (std::size_t e = 0; e < conns.size(); ++e) {
        auto conn = conns[e]; // add_cell reads a mutable array
        domain.template add_cell<CellType>(Rule{}, e, conn.data());
    }
    domain.build();
    return x;
}

// Hexahedra of the given cell type on the seven cells. Every local node, at reference
// coordinates ξ in {−1, 0, 1}³, is the mean of the corners of its cell that it lies between:
// per direction ξ = −1 takes the corners with bit 0, ξ = 1 those with bit 1 and ξ = 0 both.
// The edges stay straight, so the map of each cell is its trilinear map.
template <typename CellType, typename Rule>
std::vector<Vec3> build_hex(fall_n::Domain<3>& domain, const auto& reference)
{
    constexpr std::size_t n = CellType::num_nodes;
    NodeSet nodes{vertices()};
    std::vector<std::array<PetscInt, n>> conns;
    for (const auto& hex : hexahedra()) {
        std::array<PetscInt, n> conn{};
        for (std::size_t a = 0; a < n; ++a) {
            std::vector<std::size_t> corners{0};
            for (std::size_t d = 0; d < 3; ++d) {
                const double xi = reference[a].coord(d);
                const std::size_t bit = std::size_t{1} << d;
                if (xi > 0.5) {
                    for (auto& c : corners)
                        c |= bit;
                } else if (xi > -0.5) {
                    const std::size_t count = corners.size();
                    for (std::size_t k = 0; k < count; ++k)
                        corners.push_back(corners[k] | bit);
                }
            }
            std::vector<std::size_t> ids;
            for (const auto c : corners)
                ids.push_back(hex[c]);
            conn[a] = static_cast<PetscInt>(nodes.add_mean(ids));
        }
        conns.push_back(conn);
    }
    return fill_domain<CellType, Rule>(domain, nodes, conns);
}

// Tetrahedra of the given degree: each face of a hexahedron is split into four triangles
// through its center, and each triangle forms a tetrahedron with the center of the body. The
// faces of the seven cells are not planar, and both cells of an inner face use the same
// center, so the split is conforming. Degree 2 adds the midpoint of every edge.
template <std::size_t degree>
std::vector<Vec3> build_tet(fall_n::Domain<3>& domain)
{
    using CellType = fall_n::mesh::Simplex<3, 3, degree>;
    using Rule = fall_n::gauss::SimplexRule<3, degree>;
    constexpr std::size_t n = CellType::num_nodes;
    constexpr auto reference = fall_n::geom::SimplexCell<3, degree>::reference_nodes;

    NodeSet nodes{vertices()};
    std::vector<std::array<PetscInt, n>> conns;
    double volume = 0.0;
    for (const auto& hex : hexahedra()) {
        const std::size_t body = nodes.add_mean({hex.begin(), hex.end()});
        for (std::size_t d = 0; d < 3; ++d) {
            for (std::size_t s = 0; s < 2; ++s) {
                // Corners of the face x_d = s in cyclic order.
                const std::size_t p = std::size_t{1} << ((d + 1) % 3);
                const std::size_t q = std::size_t{1} << ((d + 2) % 3);
                const std::size_t base = s << d;
                const std::array<std::size_t, 4> cycle{base, base | p, base | p | q, base | q};
                std::vector<std::size_t> face_ids;
                for (const auto c : cycle)
                    face_ids.push_back(hex[c]);
                const std::size_t center = nodes.add_mean(face_ids);
                for (std::size_t e = 0; e < 4; ++e) {
                    std::array<std::size_t, 4> v{nodes.add_mean({hex[cycle[e]]}),
                                                 nodes.add_mean({hex[cycle[(e + 1) % 4]]}), center,
                                                 body};
                    const auto& x = nodes.positions();
                    double six_vol =
                        (x[v[1]] - x[v[0]]).cross(x[v[2]] - x[v[0]]).dot(x[v[3]] - x[v[0]]);
                    if (six_vol < 0.0) {
                        std::swap(v[1], v[2]);
                        six_vol = -six_vol;
                    }
                    volume += six_vol / 6.0;

                    std::array<PetscInt, n> conn{};
                    for (std::size_t a = 0; a < n; ++a) {
                        // Barycentric weights of the reference node pick a vertex or an edge.
                        const double l1 = reference[a].coord(0);
                        const double l2 = reference[a].coord(1);
                        const double l3 = reference[a].coord(2);
                        const std::array<double, 4> l{1.0 - l1 - l2 - l3, l1, l2, l3};
                        std::vector<std::size_t> ends;
                        for (std::size_t b = 0; b < 4; ++b) {
                            if (l[b] > 0.25)
                                ends.push_back(v[b]);
                        }
                        conn[a] = static_cast<PetscInt>(
                            ends.size() == 1 ? ends[0] : nodes.add_midpoint(ends[0], ends[1]));
                    }
                    conns.push_back(conn);
                }
            }
        }
    }
    if (std::abs(volume - 1.0) > volume_rtol)
        throw std::runtime_error("the tetrahedra do not fill the cube");
    return fill_domain<CellType, Rule>(domain, nodes, conns);
}

// Largest errors of one family, each relative to the largest magnitude of its quantity.
struct Result {
    std::size_t num_cells = 0;
    std::size_t num_nodes = 0;
    std::size_t num_points = 0;
    double nodal = 0.0;  // displacement of the nodes off the faces of the cube
    double strain = 0.0; // strain at the integration points
    double stress = 0.0; // stress at the integration points
};

// Raises worst to value; a NaN sticks, so that it fails the comparison.
void keep_largest(double& worst, double value)
{
    if (!std::isnan(worst) && !(value <= worst))
        worst = value;
}

double largest_magnitude(const Voigt& v)
{
    double out = 0.0;
    for (const double c : v)
        out = std::max(out, std::abs(c));
    return out;
}

// Prescribes the field on the faces of the cube, solves for the other nodes and measures the
// errors against the field and against the reference strain and stress.
Result solve_patch(fall_n::Domain<3>& domain,
                   const std::vector<Vec3>& x,
                   const Voigt& eps_ref,
                   const Voigt& sigma_ref)
{
    fall_n::Material material{fall_n::mat::LinearElastic3D{E, nu}};
    fall_n::Model model{domain, material};

    // The corners lie exactly at 0 and 1, and the means of points on a face stay on it.
    constexpr double face_tol = 1.0e-12;
    std::vector<std::size_t> inside;
    double u_scale = 0.0;
    for (std::size_t id = 0; id < x.size(); ++id) {
        const Vec3 u = field(x[id]);
        u_scale = std::max(u_scale, u.cwiseAbs().maxCoeff());
        if (x[id].minCoeff() < face_tol || x[id].maxCoeff() > 1.0 - face_tol)
            model.prescribe(id, {u[0], u[1], u[2]});
        else
            inside.push_back(id);
    }
    model.setup();

    fall_n::LinearAnalysis analysis{model};
    if (!analysis.solve())
        throw std::runtime_error("the linear solve did not converge");

    Result out{.num_cells = domain.num_cells(), .num_nodes = domain.num_nodes()};
    for (const auto id : inside) {
        const Vec3 gap = fall_n::io::translation(model, id) - field(x[id]);
        keep_largest(out.nodal, gap.cwiseAbs().maxCoeff() / u_scale);
    }
    const double eps_scale = largest_magnitude(eps_ref);
    const double sigma_scale = largest_magnitude(sigma_ref);
    for (const auto& element : model.snapshot().elements) {
        for (const auto& gp : element.points) {
            for (std::size_t c = 0; c < 6; ++c) {
                const auto k = static_cast<Eigen::Index>(c);
                keep_largest(out.strain, std::abs(gp.strain[k] - eps_ref[c]) / eps_scale);
                keep_largest(out.stress, std::abs(gp.stress[k] - sigma_ref[c]) / sigma_scale);
            }
            ++out.num_points;
        }
    }
    return out;
}

template <typename CellType, typename Rule>
Result run_hex(const auto& reference, const Voigt& eps_ref, const Voigt& sigma_ref)
{
    fall_n::Domain<3> domain;
    const auto x = build_hex<CellType, Rule>(domain, reference);
    return solve_patch(domain, x, eps_ref, sigma_ref);
}

template <std::size_t degree>
Result run_tet(const Voigt& eps_ref, const Voigt& sigma_ref)
{
    fall_n::Domain<3> domain;
    const auto x = build_tet<degree>(domain);
    return solve_patch(domain, x, eps_ref, sigma_ref);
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

// Reads the columns component, strain and stress of reference.csv into Voigt order.
void read_reference(const std::string& path, Voigt& eps_ref, Voigt& sigma_ref)
{
    const auto rows = read_csv(path);
    if (rows.empty() || rows.front() != std::vector<std::string>{"component", "strain", "stress"})
        throw std::runtime_error("cannot read " + path +
                                 " with the header component,strain,stress");
    std::array<bool, 6> found{};
    for (std::size_t r = 1; r < rows.size(); ++r) {
        const auto it = std::ranges::find(components, rows[r].at(0));
        if (it == components.end() || rows[r].size() != 3)
            throw std::runtime_error("unexpected row " + rows[r].at(0) + " in " + path);
        const auto c = static_cast<std::size_t>(it - components.begin());
        eps_ref[c] = std::stod(rows[r][1]);
        sigma_ref[c] = std::stod(rows[r][2]);
        found[c] = true;
    }
    if (!std::ranges::all_of(found, [](bool f) { return f; }))
        throw std::runtime_error(path + " lacks a component");
}

int run(const std::string& reference_path)
{
    Voigt eps_ref{};
    Voigt sigma_ref{};
    read_reference(reference_path, eps_ref, sigma_ref);

    using Hex8 = fall_n::mesh::Lagrange<3, 2, 2, 2>;
    using Hex20 = fall_n::mesh::Serendipity<3, 3, 2>;
    using Hex27 = fall_n::mesh::Lagrange<3, 3, 3, 3>;
    using Rule2 = fall_n::gauss::Legendre<2, 2, 2>;
    using Rule3 = fall_n::gauss::Legendre<3, 3, 3>;
    struct Row {
        const char* name;  // in the printed table
        const char* label; // in patch.csv
        Result result;
    };
    const std::vector<Row> rows{
        {"Hex8", "hex8",
         run_hex<Hex8, Rule2>(fall_n::geom::LagrangeCell<2, 2, 2>::reference_nodes, eps_ref,
                              sigma_ref)},
        {"Hex20", "hex20",
         run_hex<Hex20, Rule3>(fall_n::geom::SerendipityCell<3, 2>::reference_nodes, eps_ref,
                               sigma_ref)},
        {"Hex27", "hex27",
         run_hex<Hex27, Rule3>(fall_n::geom::LagrangeCell<3, 3, 3>::reference_nodes, eps_ref,
                               sigma_ref)},
        {"Tet4", "tet4", run_tet<1>(eps_ref, sigma_ref)},
        {"Tet10", "tet10", run_tet<2>(eps_ref, sigma_ref)},
    };

    std::ofstream csv{"patch.csv"};
    std::println(csv, "family,num_cells,num_nodes,num_points,nodal_error,strain_error,"
                      "stress_error");
    bool passed = true;
    std::println("patch: solid patch test of MacNeal and Harder (1985), unit cube, E = {:g}, "
                 "nu = {:g}",
                 E, nu);
    std::println("  reference ({}): strain {:g} in every component, stress {:g} (normal) and "
                 "{:g} (shear)",
                 reference_path, eps_ref[0], sigma_ref[0], sigma_ref[3]);
    std::println("  {:<6} {:>5} {:>5} {:>6} {:>12} {:>12} {:>12}", "family", "cells", "nodes",
                 "points", "nodal error", "strain error", "stress error");
    for (const auto& [name, label, r] : rows) {
        std::println("  {:<6} {:>5} {:>5} {:>6} {:>12.2e} {:>12.2e} {:>12.2e}", name, r.num_cells,
                     r.num_nodes, r.num_points, r.nodal, r.strain, r.stress);
        std::println(csv, "{},{},{},{},{:.6e},{:.6e},{:.6e}", label, r.num_cells, r.num_nodes,
                     r.num_points, r.nodal, r.strain, r.stress);
        passed =
            passed && r.nodal <= nodal_rtol && r.strain <= point_rtol && r.stress <= point_rtol;
    }
    if (!csv) {
        std::println(std::cerr, "patch: cannot write patch.csv");
        return 1;
    }
    std::println("  errors relative to the largest component; tolerance {:.0e} at the nodes, "
                 "{:.0e} at the integration points",
                 nodal_rtol, point_rtol);
    std::println("  wrote patch.csv");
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
        std::println(std::cerr, "patch: {}", error.what());
        return 1;
    }
}
