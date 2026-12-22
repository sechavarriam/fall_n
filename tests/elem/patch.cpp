// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Patch tests: every element family reproduces a linear displacement field exactly.
//
// Each case builds a small mesh node by node with distorted interior nodes, prescribes the
// exact field on the boundary nodes and solves the linear elastic problem for the interior
// nodes. The interior nodal values must match the field, and every integration point must
// carry the constant strain and stress of the field.
//
// Families: Hex8, Hex20 (also through mesh::make_box), Hex27, Tet4, Tet10, two- and
// three-node trusses, the two-node elem::Beam, elem::TimoshenkoBeam with two to four nodes, and
// the MITC4, MITC9 and MITC16 shells (membrane and bending fields).
//
// The solve is NonlinearAnalysis::solve() on elastic materials: one Newton step with the
// default direct LU profile. The prescribed values enter the residual through the imposed
// solution. tests/bc/constraints.cpp runs the same kind of check through
// LinearAnalysis.

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/SimplexRule.hh>
#include <fall_n/geom/LagrangeCell.hh>
#include <fall_n/geom/SerendipityCell.hh>
#include <fall_n/geom/SimplexCell.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Serendipity.hh>
#include <fall_n/mesh/Simplex.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/elem/Truss.hh>

#include "doctest.h"
#include "record.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

namespace {

using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;

// Nodal values: the exact field lies in every discrete space below, so the only error is
// rounding in assembly and in the direct LU solve of a small, well-conditioned system.
constexpr double nodal_tol = 1.0e-10;
// Strains and stresses: nodal values differenced over elements no smaller than 0.2, with
// the rigid part of the field cancelling in the sum; one decade looser than nodal_tol.
constexpr double point_tol = 1.0e-9;

// Elastic constants shared by all families.
constexpr double E = 1000.0;
constexpr double nu = 0.25;

// Beam section: stocky, with different bending inertias to expose an axis mix-up.
constexpr double G_beam = 400.0;
constexpr double area = 0.09;
constexpr double Iy = 6.75e-4;
constexpr double Iz = 4.0e-4;
constexpr double J = 1.1e-3;
constexpr double shear_factor = 5.0 / 6.0;

constexpr double truss_area = 0.02;
constexpr double thickness = 0.2;

// ── Reporting ───────────────────────────────────────────────────────────────────

// Largest error found by a check and where it occurred.
struct Worst {
    double err = 0.0;
    std::size_t item = 0;  // node or element
    std::size_t point = 0; // integration point
    std::size_t comp = 0;  // component

    void update(double e, std::size_t i, std::size_t p, std::size_t c)
    {
        if (std::isnan(err))
            return; // keep the first NaN
        if (!(e <= err)) {
            err = e;
            item = i;
            point = p;
            comp = c;
        }
    }
};

// Checks the largest error against its limit and writes the verification record, whose
// quantity names the test case (the element family and the field) and what was measured.
void check_worst(const Worst& w, double limit, const char* what)
{
    INFO(what << ": largest error " << w.err << " at item " << w.item << ", point " << w.point
              << ", component " << w.comp << "; limit " << limit);
    CHECK(w.err <= limit);
    const std::string quantity = std::format(
        "{}: {}, largest error", doctest::getContextOptions()->currentTest->m_name, what);
    fall_n::test::record({"elem.patch", quantity, w.err, 0.0, limit,
                          "the prescribed field, which lies in the discrete space"});
}

// All DOF values of one node in the converged state vector.
template <typename ModelType>
std::vector<double> nodal_values(const ModelType& model, std::size_t node_id)
{
    const auto dofs = model.domain().node(node_id).dofs();
    const PetscScalar* values = nullptr;
    VecGetArrayRead(model.displacement(), &values);
    std::vector<double> out(dofs.size());
    for (std::size_t k = 0; k < dofs.size(); ++k) {
        out[k] = static_cast<double>(values[dofs[k]]);
    }
    VecRestoreArrayRead(model.displacement(), &values);
    return out;
}

// ── Solid field ─────────────────────────────────────────────────────────────────

// u(x) = a + G x; G is not symmetric, so the field carries a rigid rotation.
struct LinearField {
    Vec3 a;
    Eigen::Matrix3d G;
    Vec3 operator()(const Vec3& x) const { return a + G * x; }
};

LinearField solid_field()
{
    LinearField f;
    f.a = Vec3(1.0e-3, -0.5e-3, 0.8e-3);
    // clang-format off: one matrix row per line
    f.G << 1.2, -0.4, 0.7,
           0.3, -0.9, 0.5,
          -0.6,  0.2, 1.1;
    // clang-format on
    f.G *= 1.0e-3;
    return f;
}

// Engineering Voigt order {e11, e22, e33, g23, g13, g12}.
std::array<double, 6> engineering_strain(const Eigen::Matrix3d& G)
{
    return {G(0, 0), G(1, 1), G(2, 2), G(1, 2) + G(2, 1), G(0, 2) + G(2, 0), G(0, 1) + G(1, 0)};
}

std::array<double, 6> isotropic_stress(const std::array<double, 6>& e)
{
    const double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    const double mu = E / (2.0 * (1.0 + nu));
    const double tr = e[0] + e[1] + e[2];
    return {lambda * tr + 2.0 * mu * e[0],
            lambda * tr + 2.0 * mu * e[1],
            lambda * tr + 2.0 * mu * e[2],
            mu * e[3],
            mu * e[4],
            mu * e[5]};
}

// ── Solid meshes ────────────────────────────────────────────────────────────────

// Node coordinates and boundary flags, indexed by node id.
struct MeshNodes {
    std::vector<Vec3> x;
    std::vector<bool> on_boundary;
};

// Box [0, 1.0] x [0, 0.8] x [0, 1.2] cut into n^3 cells. Interior vertices move by up to
// `amplitude` cell sizes per direction, small enough that no element inverts.
struct VertexGrid {
    int n = 2;
    double amplitude = 0.12;
    Vec3 L = Vec3(1.0, 0.8, 1.2);

    Vec3 h() const { return L / static_cast<double>(n); }

    bool interior(int i, int j, int k) const
    {
        return i > 0 && i < n && j > 0 && j < n && k > 0 && k < n;
    }

    Vec3 vertex(int i, int j, int k) const
    {
        const Vec3 hh = h();
        Vec3 x(i * hh[0], j * hh[1], k * hh[2]);
        if (interior(i, j, k)) {
            x[0] += amplitude * hh[0] * std::sin(1.7 * i + 2.3 * j + 0.9 * k);
            x[1] += amplitude * hh[1] * std::sin(0.6 * i + 1.9 * j + 2.9 * k + 0.4);
            x[2] += amplitude * hh[2] * std::sin(2.2 * i + 0.8 * j + 1.3 * k + 1.1);
        }
        return x;
    }

    // Trilinear image of the point r in [0, 1]^3 of cell (ci, cj, ck).
    Vec3 map(int ci, int cj, int ck, const Vec3& r) const
    {
        Vec3 x = Vec3::Zero();
        for (int c = 0; c < 8; ++c) {
            const int a = c & 1;
            const int b = (c >> 1) & 1;
            const int d = (c >> 2) & 1;
            const double w =
                (a ? r[0] : 1.0 - r[0]) * (b ? r[1] : 1.0 - r[1]) * (d ? r[2] : 1.0 - r[2]);
            x += w * vertex(ci + a, cj + b, ck + d);
        }
        return x;
    }
};

// Hexahedra of order p on the vertex grid. `ref` holds the reference coordinates (in
// [-1, 1]^3) of the element's local nodes in local order. Every node sits at the trilinear
// image of its cell, so edges are straight; only the fine-grid points an element uses
// become nodes (Hex20 has no face or body centres).
template <typename ElementType, typename Integrator, typename RefNodes>
MeshNodes build_hex_mesh(fall_n::Domain<3>& D, const VertexGrid& g, int p, const RefNodes& ref)
{
    constexpr std::size_t nn = ElementType::num_nodes;
    static_assert(std::tuple_size_v<RefNodes> == nn);

    const int m = p * g.n + 1;
    const auto fine = [m](int i, int j, int k) {
        return static_cast<std::size_t>(i + m * (j + m * k));
    };

    std::vector<std::array<std::size_t, nn>> cells;
    std::vector<long> id_of(static_cast<std::size_t>(m) * m * m, -1);
    for (int ck = 0; ck < g.n; ++ck) {
        for (int cj = 0; cj < g.n; ++cj) {
            for (int ci = 0; ci < g.n; ++ci) {
                std::array<std::size_t, nn> cell{};
                for (std::size_t a = 0; a < nn; ++a) {
                    const auto offset = [&](std::size_t d) {
                        return static_cast<int>(std::lround(0.5 * (ref[a].coord(d) + 1.0) * p));
                    };
                    cell[a] = fine(p * ci + offset(0), p * cj + offset(1), p * ck + offset(2));
                    id_of[cell[a]] = 0; // used
                }
                cells.push_back(cell);
            }
        }
    }

    MeshNodes mesh;
    for (int k = 0; k < m; ++k) {
        for (int j = 0; j < m; ++j) {
            for (int i = 0; i < m; ++i) {
                const std::size_t f = fine(i, j, k);
                if (id_of[f] < 0)
                    continue;
                id_of[f] = static_cast<long>(mesh.x.size());
                const int ci = std::min(i / p, g.n - 1);
                const int cj = std::min(j / p, g.n - 1);
                const int ck = std::min(k / p, g.n - 1);
                const Vec3 r((i - p * ci) / static_cast<double>(p),
                             (j - p * cj) / static_cast<double>(p),
                             (k - p * ck) / static_cast<double>(p));
                const Vec3 x = g.map(ci, cj, ck, r);
                D.add_node(mesh.x.size(), x[0], x[1], x[2]);
                mesh.x.push_back(x);
                mesh.on_boundary.push_back(i == 0 || j == 0 || k == 0 || i == m - 1 || j == m - 1 ||
                                           k == m - 1);
            }
        }
    }

    std::size_t tag = 0;
    for (const auto& cell : cells) {
        std::array<PetscInt, nn> conn{};
        for (std::size_t a = 0; a < nn; ++a) {
            conn[a] = static_cast<PetscInt>(id_of[cell[a]]);
        }
        D.template add_cell<ElementType>(Integrator{}, tag++, conn.data());
    }
    D.build();
    return mesh;
}

// Tetrahedra on the vertex grid: each cell splits into six tetrahedra along its main
// diagonal (a split that is conforming across cells). Order 2 adds a node at the midpoint
// of every edge, so every tetrahedron is affine.
template <std::size_t Order>
MeshNodes build_tet_mesh(fall_n::Domain<3>& D, const VertexGrid& g)
{
    using ElementType = fall_n::mesh::Simplex<3, 3, Order>;
    using Integrator = fall_n::gauss::SimplexRule<3, Order>;
    using Index3 = std::array<int, 3>;
    constexpr std::size_t nn = ElementType::num_nodes;
    constexpr auto ref = fall_n::geom::SimplexCell<3, Order>::reference_nodes;

    const int nv = g.n + 1;
    const auto vertex_id = [nv](const Index3& v) {
        return static_cast<std::size_t>(v[0] + nv * (v[1] + nv * v[2]));
    };

    MeshNodes mesh;
    for (int k = 0; k < nv; ++k) {
        for (int j = 0; j < nv; ++j) {
            for (int i = 0; i < nv; ++i) {
                mesh.x.push_back(g.vertex(i, j, k));
                mesh.on_boundary.push_back(!g.interior(i, j, k));
            }
        }
    }

    // One tetrahedron per ordering of the axes along the path (0,0,0) -> (1,1,1).
    constexpr std::array<Index3, 6> orders{
        {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}};

    std::map<std::pair<std::size_t, std::size_t>, std::size_t> edge_node;
    std::vector<std::array<PetscInt, nn>> conns;
    for (int ck = 0; ck < g.n; ++ck) {
        for (int cj = 0; cj < g.n; ++cj) {
            for (int ci = 0; ci < g.n; ++ci) {
                for (const auto& order : orders) {
                    std::array<Index3, 4> v{};
                    v[0] = {ci, cj, ck};
                    for (std::size_t s = 0; s < 3; ++s) {
                        v[s + 1] = v[s];
                        v[s + 1][static_cast<std::size_t>(order[s])] += 1;
                    }

                    // Positive orientation.
                    const Vec3 x0 = mesh.x[vertex_id(v[0])];
                    const Vec3 x1 = mesh.x[vertex_id(v[1])];
                    const Vec3 x2 = mesh.x[vertex_id(v[2])];
                    const Vec3 x3 = mesh.x[vertex_id(v[3])];
                    if ((x1 - x0).cross(x2 - x0).dot(x3 - x0) < 0.0) {
                        std::swap(v[1], v[2]);
                    }

                    std::array<PetscInt, nn> conn{};
                    for (std::size_t a = 0; a < nn; ++a) {
                        // Barycentric weights of the reference node pick a vertex or an edge.
                        const double l1 = ref[a].coord(0);
                        const double l2 = ref[a].coord(1);
                        const double l3 = ref[a].coord(2);
                        const std::array<double, 4> l{1.0 - l1 - l2 - l3, l1, l2, l3};
                        std::array<std::size_t, 2> ends{};
                        std::size_t count = 0;
                        for (std::size_t b = 0; b < 4; ++b) {
                            if (l[b] > 0.25 && count < 2)
                                ends[count++] = b;
                        }
                        if (count == 1) {
                            conn[a] = static_cast<PetscInt>(vertex_id(v[ends[0]]));
                            continue;
                        }

                        const std::size_t ia = vertex_id(v[ends[0]]);
                        const std::size_t ib = vertex_id(v[ends[1]]);
                        const auto key = std::make_pair(std::min(ia, ib), std::max(ia, ib));
                        auto it = edge_node.find(key);
                        if (it == edge_node.end()) {
                            const Vec3 mid = 0.5 * (mesh.x[ia] + mesh.x[ib]);
                            bool boundary = false;
                            for (std::size_t d = 0; d < 3; ++d) {
                                const int c = v[ends[0]][d];
                                if (c == v[ends[1]][d] && (c == 0 || c == g.n))
                                    boundary = true;
                            }
                            it = edge_node.emplace(key, mesh.x.size()).first;
                            mesh.x.push_back(mid);
                            mesh.on_boundary.push_back(boundary);
                        }
                        conn[a] = static_cast<PetscInt>(it->second);
                    }
                    conns.push_back(conn);
                }
            }
        }
    }

    for (std::size_t id = 0; id < mesh.x.size(); ++id) {
        D.add_node(id, mesh.x[id][0], mesh.x[id][1], mesh.x[id][2]);
    }
    std::size_t tag = 0;
    for (auto& conn : conns) {
        D.template add_cell<ElementType>(Integrator{}, tag++, conn.data());
    }
    D.build();
    return mesh;
}

// Solves the solid patch on D and checks nodes and integration points.
void run_continuum_patch(fall_n::Domain<3>& D, const MeshNodes& mesh)
{
    using ModelType =
        fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>>;
    using Solver = fall_n::NonlinearAnalysis<ModelType>;

    fall_n::mat::ElasticMaterial3D site{E, nu};
    fall_n::Material<fall_n::mat::Solid3D> material{site, fall_n::mat::ElasticUpdate{}};
    ModelType model{D, material};

    const LinearField field = solid_field();

    std::vector<std::size_t> interior;
    double u_scale = 0.0;
    for (std::size_t id = 0; id < mesh.x.size(); ++id) {
        // Grid points outside every element carry no DOFs.
        if (D.node(id).num_dofs() == 0)
            continue;
        const Vec3 u = field(mesh.x[id]);
        u_scale = std::max(u_scale, u.cwiseAbs().maxCoeff());
        if (mesh.on_boundary[id]) {
            model.prescribe(id, {u[0], u[1], u[2]});
        } else {
            interior.push_back(id);
        }
    }
    REQUIRE(!interior.empty());
    model.setup();

    Solver solver{model};
    REQUIRE(solver.solve());

    Worst nodal;
    for (const std::size_t id : interior) {
        const Vec3 u = field(mesh.x[id]);
        const auto uh = nodal_values(model, id);
        REQUIRE(uh.size() == 3);
        for (std::size_t c = 0; c < 3; ++c) {
            nodal.update(std::abs(uh[c] - u[static_cast<Eigen::Index>(c)]), id, 0, c);
        }
    }
    check_worst(nodal, nodal_tol * u_scale, "interior displacement");

    const auto eps = engineering_strain(field.G);
    const auto sig = isotropic_stress(eps);
    double eps_scale = 0.0;
    double sig_scale = 0.0;
    for (std::size_t c = 0; c < 6; ++c) {
        eps_scale = std::max(eps_scale, std::abs(eps[c]));
        sig_scale = std::max(sig_scale, std::abs(sig[c]));
    }

    const auto state = model.snapshot();
    REQUIRE(state.num_elements() == D.num_cells());
    Worst strain_err;
    Worst stress_err;
    std::size_t n_points = 0;
    for (const auto& element : state.elements) {
        for (std::size_t g = 0; g < element.points.size(); ++g) {
            const auto& gp = element.points[g];
            for (std::size_t c = 0; c < 6; ++c) {
                strain_err.update(std::abs(gp.strain[c] - eps[c]), element.element, g, c);
                stress_err.update(std::abs(gp.stress[c] - sig[c]), element.element, g, c);
            }
            ++n_points;
        }
    }
    REQUIRE(n_points > 0);
    check_worst(strain_err, point_tol * eps_scale, "integration-point strain");
    check_worst(stress_err, point_tol * sig_scale, "integration-point stress");
}

// ── Trusses and beams ───────────────────────────────────────────────────────────

// Oblique unit axis with a non-zero x component.
Vec3 line_axis()
{
    return Vec3(2.0, 1.0, 2.0) / 3.0;
}
Vec3 line_origin()
{
    return Vec3(0.3, -0.2, 0.1);
}

// Straight chain of NN-node bars along the axis; node id = e (NN - 1) + local index.
template <std::size_t NN>
void run_truss_patch(const std::vector<double>& s)
{
    using ModelType = fall_n::Model<fall_n::Element, fall_n::mat::Solid3D, 3>;
    using Solver = fall_n::NonlinearAnalysis<ModelType>;

    REQUIRE((s.size() - 1) % (NN - 1) == 0);
    const std::size_t ne = (s.size() - 1) / (NN - 1);
    const std::size_t last = s.size() - 1;
    const Vec3 x0 = line_origin();
    const Vec3 t = line_axis();

    fall_n::Domain<3> D;
    for (std::size_t id = 0; id <= last; ++id) {
        const Vec3 x = x0 + s[id] * t;
        D.add_node(id, x[0], x[1], x[2]);
    }
    for (std::size_t e = 0; e < ne; ++e) {
        std::array<PetscInt, NN> conn{};
        for (std::size_t a = 0; a < NN; ++a) {
            conn[a] = static_cast<PetscInt>(e * (NN - 1) + a);
        }
        D.template add_cell<fall_n::mesh::Lagrange<3, NN>>(fall_n::gauss::Legendre<NN>{}, e,
                                                           conn.data());
    }
    D.build();

    fall_n::Material<fall_n::mat::Uniaxial> bar{fall_n::mat::ElasticMaterial1D{E},
                                                fall_n::mat::ElasticUpdate{}};
    std::vector<fall_n::Element> elements;
    elements.reserve(ne);
    for (std::size_t e = 0; e < ne; ++e) {
        elements.emplace_back(fall_n::elem::Truss<3, NN>{&D.cell(e), bar, truss_area});
    }
    ModelType model{D, std::move(elements)};

    const LinearField field = solid_field();
    double u_scale = 0.0;
    for (std::size_t id = 0; id <= last; ++id) {
        const Vec3 u = field(x0 + s[id] * t);
        u_scale = std::max(u_scale, u.cwiseAbs().maxCoeff());
        if (id == 0 || id == last) {
            model.prescribe(id, {u[0], u[1], u[2]});
        } else {
            // A straight chain has no transverse stiffness: the y and z components carry
            // the field and only x, which has a share of the axis, is solved for.
            model.prescribe(id, 1, u[1]);
            model.prescribe(id, 2, u[2]);
        }
    }
    REQUIRE(last >= 2);
    model.setup();

    Solver solver{model};
    REQUIRE(solver.solve());

    Worst nodal;
    for (std::size_t id = 1; id < last; ++id) {
        const Vec3 u = field(x0 + s[id] * t);
        const auto uh = nodal_values(model, id);
        REQUIRE(uh.size() == 3);
        nodal.update(std::abs(uh[0] - u[0]), id, 0, 0);
    }
    check_worst(nodal, nodal_tol * u_scale, "interior axial displacement");

    const double eps = t.dot(field.G * t);
    Worst strain_err;
    Worst stress_err;
    std::size_t n_points = 0;
    std::size_t e = 0;
    for (const auto& elem : model.elements()) {
        const auto records = elem.fields(model.displacement());
        for (std::size_t g = 0; g < records.size(); ++g) {
            REQUIRE(!records[g].strain.empty());
            REQUIRE(!records[g].stress.empty());
            strain_err.update(std::abs(records[g].strain[0] - eps), e, g, 0);
            stress_err.update(std::abs(records[g].stress[0] - E * eps), e, g, 0);
            ++n_points;
        }
        ++e;
    }
    // gauss::Legendre<NN> has NN points.
    CHECK(n_points == ne * NN);
    check_worst(strain_err, point_tol * std::abs(eps), "axial strain");
    check_worst(stress_err, point_tol * E * std::abs(eps), "axial stress");
}

// Small-rotation beam field along the axis t, with arc length s from the origin:
//   theta(s) = omega + s K
//   u(s)     = c + omega x (s t) + eps s t - (s^2 / 2) t x K
// K is the curvature vector (its component along t is the twist rate). The transverse
// shear strains of this field vanish, and its generalized strains are constant.
struct BeamField {
    Vec3 c;
    Vec3 omega;
    Vec3 K;
    double eps;

    Vec3 u(double s, const Vec3& t) const
    {
        return c + omega.cross(s * t) + eps * s * t - 0.5 * s * s * t.cross(K);
    }
    Vec3 theta(double s) const { return omega + s * K; }
};

BeamField general_beam_field()
{
    return BeamField{Vec3(1.0e-3, -2.0e-3, 1.5e-3), Vec3(0.8e-3, -0.5e-3, 1.2e-3),
                     Vec3(0.6e-3, -0.4e-3, 0.7e-3), 0.9e-3};
}

// Rigid motion, stretching and twist only: u is linear in s.
BeamField twist_beam_field()
{
    return BeamField{Vec3(1.0e-3, -2.0e-3, 1.5e-3), Vec3(0.8e-3, -0.5e-3, 1.2e-3),
                     0.7e-3 * line_axis(), 0.9e-3};
}

// Chain of N-node beam elements with uneven element lengths. Inner element nodes are
// equally spaced within each element so that s(xi) is affine: the bending field is
// quadratic in s and lies in the element space only for an affine map.
template <std::size_t N, typename Integrator>
std::vector<double> build_beam_chain(fall_n::Domain<3>& D, const std::vector<double>& s_end)
{
    constexpr auto ref = fall_n::geom::LagrangeCell<N>::reference_nodes;
    const Vec3 x0 = line_origin();
    const Vec3 t = line_axis();
    const std::size_t ne = s_end.size() - 1;

    std::vector<double> s;
    for (std::size_t e = 0; e < ne; ++e) {
        for (std::size_t a = (e == 0 ? 0 : 1); a < N; ++a) {
            const double r = 0.5 * (ref[a].coord(0) + 1.0);
            s.push_back(s_end[e] + r * (s_end[e + 1] - s_end[e]));
        }
    }
    for (std::size_t id = 0; id < s.size(); ++id) {
        const Vec3 x = x0 + s[id] * t;
        D.add_node(id, x[0], x[1], x[2]);
    }
    for (std::size_t e = 0; e < ne; ++e) {
        std::array<PetscInt, N> conn{};
        for (std::size_t a = 0; a < N; ++a) {
            conn[a] = static_cast<PetscInt>(e * (N - 1) + a);
        }
        D.template add_cell<fall_n::mesh::Lagrange<3, N>>(Integrator{}, e, conn.data());
    }
    D.build();
    return s;
}

template <typename ElementType, std::size_t N, typename Integrator>
void run_beam_patch(const BeamField& field)
{
    using ModelType = fall_n::Model<ElementType>;
    using Solver = fall_n::NonlinearAnalysis<ModelType>;

    const Vec3 t = line_axis();
    fall_n::Domain<3> D;
    const std::vector<double> s = build_beam_chain<N, Integrator>(D, {0.0, 0.8, 1.5, 2.6, 3.0});

    fall_n::mat::TimoshenkoMaterial3D section{{.E = E,
                                               .G = G_beam,
                                               .A = area,
                                               .Iy = Iy,
                                               .Iz = Iz,
                                               .J = J,
                                               .ky = shear_factor,
                                               .kz = shear_factor}};
    fall_n::Material<fall_n::mat::Timoshenko3D> material{section, fall_n::mat::ElasticUpdate{}};
    ModelType model{D, material};

    const std::size_t last = s.size() - 1;
    REQUIRE(last >= 2);
    double u_scale = 0.0;
    double r_scale = 0.0;
    for (std::size_t id = 0; id <= last; ++id) {
        const Vec3 u = field.u(s[id], t);
        const Vec3 th = field.theta(s[id]);
        u_scale = std::max(u_scale, u.cwiseAbs().maxCoeff());
        r_scale = std::max(r_scale, th.cwiseAbs().maxCoeff());
        if (id == 0 || id == last) {
            model.prescribe(id, {u[0], u[1], u[2], th[0], th[1], th[2]});
        }
    }
    model.setup();

    Solver solver{model};
    REQUIRE(solver.solve());

    Worst u_err;
    Worst r_err;
    for (std::size_t id = 1; id < last; ++id) {
        const Vec3 u = field.u(s[id], t);
        const Vec3 th = field.theta(s[id]);
        const auto uh = nodal_values(model, id);
        REQUIRE(uh.size() == 6);
        for (std::size_t c = 0; c < 3; ++c) {
            const auto ci = static_cast<Eigen::Index>(c);
            u_err.update(std::abs(uh[c] - u[ci]), id, 0, c);
            r_err.update(std::abs(uh[c + 3] - th[ci]), id, 0, c + 3);
        }
    }
    check_worst(u_err, nodal_tol * u_scale, "interior translation");
    check_worst(r_err, nodal_tol * r_scale, "interior rotation");

    // Section stiffness in the generalized-strain order below.
    const std::array<double, 6> stiffness{
        E * area,  E * Iy, E * Iz, shear_factor * G_beam * area, shear_factor * G_beam * area,
        G_beam * J};
    const double strain_scale = std::max(std::abs(field.eps), field.K.cwiseAbs().maxCoeff());

    Worst strain_err;
    Worst force_err;
    std::size_t n_points = 0;
    std::size_t e = 0;
    for (const auto& elem : model.elements()) {
        const auto u_loc = elem.local_dofs(model.displacement());
        const Vec3 k_loc = elem.rotation() * field.K;
        // Axial strain, curvatures about local y and z, shear strains, twist rate.
        const std::array<double, 6> expected{field.eps, k_loc[1], k_loc[2], 0.0, 0.0, k_loc[0]};
        for (std::size_t gp = 0; gp < elem.num_points(); ++gp) {
            const auto strain = elem.point_strain(gp, u_loc);
            const auto force = elem.point_resultants(gp, u_loc);
            for (std::size_t c = 0; c < 6; ++c) {
                const auto ci = static_cast<Eigen::Index>(c);
                strain_err.update(std::abs(strain.components()[ci] - expected[c]) / strain_scale, e,
                                  gp, c);
                force_err.update(std::abs(force.components()[ci] - stiffness[c] * expected[c]) /
                                     (stiffness[c] * strain_scale),
                                 e, gp, c);
            }
            ++n_points;
        }
        ++e;
    }
    REQUIRE(n_points > 0);
    check_worst(strain_err, point_tol, "generalized strain over the strain scale");
    check_worst(force_err, point_tol, "section force over stiffness times strain scale");
}

// ── Shells ──────────────────────────────────────────────────────────────────────

// Flat plate through x0 spanned by the orthonormal t1, t2, with normal n = t1 x t2. Plate
// coordinates cover [0, Lx] x [0, Ly], cut into cells x cells; interior vertices move in
// the plane.
struct Plate {
    Vec3 x0 = Vec3(0.2, -0.1, 0.3);
    Vec3 t1 = Vec3(2.0, 2.0, 1.0) / 3.0;
    Vec3 t2 = Vec3(-1.0, 2.0, -2.0) / 3.0;
    Vec3 n = Vec3(-2.0, 1.0, 2.0) / 3.0;
    double Lx = 2.0;
    double Ly = 1.5;
    int cells = 2;

    Vec2 vertex(int i, int j) const
    {
        const double hx = Lx / cells;
        const double hy = Ly / cells;
        Vec2 p(i * hx, j * hy);
        if (i > 0 && i < cells && j > 0 && j < cells) {
            p[0] += 0.12 * hx * std::sin(1.3 * i + 2.1 * j);
            p[1] += 0.12 * hy * std::sin(2.4 * i + 0.7 * j + 0.5);
        }
        return p;
    }

    // Bilinear image of (r, s) in [0, 1]^2 of cell (ci, cj).
    Vec2 map(int ci, int cj, double r, double s) const
    {
        return (1.0 - r) * (1.0 - s) * vertex(ci, cj) + r * (1.0 - s) * vertex(ci + 1, cj) +
               (1.0 - r) * s * vertex(ci, cj + 1) + r * s * vertex(ci + 1, cj + 1);
    }

    Vec3 to_global(const Vec2& p) const { return x0 + p[0] * t1 + p[1] * t2; }
};

Plate make_plate(int cells)
{
    Plate plate;
    plate.cells = cells;
    return plate;
}

struct PlateNodes {
    std::vector<Vec2> p; // plate coordinates
    std::vector<bool> on_boundary;
};

// Quadrilaterals with (P + 1)^2 nodes at the bilinear image of each cell: straight edges.
template <std::size_t P>
PlateNodes build_plate_mesh(fall_n::Domain<3>& D, const Plate& plate)
{
    constexpr int q = static_cast<int>(P);
    constexpr auto ref = fall_n::geom::LagrangeCell<P + 1, P + 1>::reference_nodes;
    const int m = q * plate.cells + 1;

    PlateNodes mesh;
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < m; ++i) {
            const int ci = std::min(i / q, plate.cells - 1);
            const int cj = std::min(j / q, plate.cells - 1);
            const Vec2 p = plate.map(ci, cj, (i - q * ci) / static_cast<double>(q),
                                     (j - q * cj) / static_cast<double>(q));
            const Vec3 x = plate.to_global(p);
            D.add_node(mesh.p.size(), x[0], x[1], x[2]);
            mesh.p.push_back(p);
            mesh.on_boundary.push_back(i == 0 || j == 0 || i == m - 1 || j == m - 1);
        }
    }

    std::size_t tag = 0;
    for (int cj = 0; cj < plate.cells; ++cj) {
        for (int ci = 0; ci < plate.cells; ++ci) {
            std::array<PetscInt, (P + 1) * (P + 1)> conn{};
            for (std::size_t a = 0; a < conn.size(); ++a) {
                const int oi = static_cast<int>(std::lround(0.5 * (ref[a].coord(0) + 1.0) * q));
                const int oj = static_cast<int>(std::lround(0.5 * (ref[a].coord(1) + 1.0) * q));
                conn[a] = static_cast<PetscInt>((q * cj + oj) * m + (q * ci + oi));
            }
            D.template add_cell<fall_n::mesh::Lagrange<3, P + 1, P + 1>>(
                fall_n::gauss::Legendre<P + 1, P + 1>{}, tag++, conn.data());
        }
    }
    D.build();
    return mesh;
}

// Shell field in plate coordinates p (x - x0 = p1 t1 + p2 t2):
//   u     = a + (g p)_1 t1 + (g p)_2 t2 + omega x (x - x0) + w n,   w = p.k p / 2
//   theta = omega + grad(w) x n
// omega lies in the plate plane: the drilling rotation is a penalty that does not follow
// the in-plane rotation of the displacements, so the field carries none. The rotation
// grad(w) x n makes the transverse shear vanish.
struct ShellField {
    Vec3 a = Vec3::Zero();
    Vec3 omega = Vec3::Zero();
    Eigen::Matrix2d g = Eigen::Matrix2d::Zero();
    Eigen::Matrix2d k = Eigen::Matrix2d::Zero(); // symmetric
};

Vec3 shell_u(const ShellField& f, const Plate& pl, const Vec2& p)
{
    const Vec3 d = p[0] * pl.t1 + p[1] * pl.t2;
    const Vec2 gp = f.g * p;
    const double w = 0.5 * p.dot(f.k * p);
    return f.a + gp[0] * pl.t1 + gp[1] * pl.t2 + f.omega.cross(d) + w * pl.n;
}

Vec3 shell_theta(const ShellField& f, const Plate& pl, const Vec2& p)
{
    const Vec2 kp = f.k * p;
    const Vec3 grad_w = kp[0] * pl.t1 + kp[1] * pl.t2;
    return f.omega + grad_w.cross(pl.n);
}

ShellField membrane_field(const Plate& pl)
{
    ShellField f;
    f.a = Vec3(0.6e-3, -0.4e-3, 0.9e-3);
    f.omega = 0.8e-3 * pl.t1 - 0.5e-3 * pl.t2;
    // clang-format off: one matrix row per line
    f.g << 1.1e-3, 0.5e-3,
          -0.3e-3, -0.7e-3;
    // clang-format on
    return f;
}

ShellField bending_field(const Plate& pl)
{
    ShellField f;
    f.a = Vec3(0.6e-3, -0.4e-3, 0.9e-3);
    f.omega = 0.8e-3 * pl.t1 - 0.5e-3 * pl.t2;
    // clang-format off: one matrix row per line
    f.k << 0.9e-3, 0.35e-3,
           0.35e-3, -0.6e-3;
    // clang-format on
    return f;
}

// Generalized strains {e11, e22, g12, k11, k22, k12, g13, g23} in the element frame R
// (rows e1, e2, e3). The rotations act as beta = theta x e3, so the curvature is minus the
// Hessian of w when e3 = n and plus it when e3 = -n.
std::array<double, 8> shell_strain(const ShellField& f, const Plate& pl, const Eigen::Matrix3d& R)
{
    const Vec3 e1 = R.row(0).transpose();
    const Vec3 e2 = R.row(1).transpose();
    const Vec3 e3 = R.row(2).transpose();
    const std::array<Vec3, 2> t{pl.t1, pl.t2};
    Eigen::Matrix3d G = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    for (std::size_t a = 0; a < 2; ++a) {
        for (std::size_t b = 0; b < 2; ++b) {
            const auto ai = static_cast<Eigen::Index>(a);
            const auto bi = static_cast<Eigen::Index>(b);
            G += f.g(ai, bi) * t[a] * t[b].transpose();
            H += f.k(ai, bi) * t[a] * t[b].transpose();
        }
    }
    const double s = e3.dot(pl.n); // +1 or -1
    return {e1.dot(G * e1),
            e2.dot(G * e2),
            e1.dot(G * e2) + e2.dot(G * e1),
            -s * e1.dot(H * e1),
            -s * e2.dot(H * e2),
            -2.0 * s * e1.dot(H * e2),
            0.0,
            0.0};
}

std::array<double, 8> shell_resultants(const std::array<double, 8>& e)
{
    const double dm = E * thickness / (1.0 - nu * nu);
    const double db = E * thickness * thickness * thickness / (12.0 * (1.0 - nu * nu));
    return {dm * (e[0] + nu * e[1]),
            dm * (nu * e[0] + e[1]),
            dm * 0.5 * (1.0 - nu) * e[2],
            db * (e[3] + nu * e[4]),
            db * (nu * e[3] + e[4]),
            db * 0.5 * (1.0 - nu) * e[5],
            0.0,
            0.0};
}

template <typename ElementType, std::size_t P>
void run_shell_patch(const Plate& plate, const ShellField& field)
{
    using ModelType = fall_n::Model<ElementType>;
    using Solver = fall_n::NonlinearAnalysis<ModelType>;

    fall_n::Domain<3> D;
    const PlateNodes mesh = build_plate_mesh<P>(D, plate);

    fall_n::mat::MindlinShellMaterial section{{.E = E, .nu = nu, .t = thickness}};
    fall_n::Material<fall_n::mat::Shell3D> material{section, fall_n::mat::ElasticUpdate{}};
    ModelType model{D, material};

    std::vector<std::size_t> interior;
    double u_scale = 0.0;
    double r_scale = 0.0;
    for (std::size_t id = 0; id < mesh.p.size(); ++id) {
        const Vec3 u = shell_u(field, plate, mesh.p[id]);
        const Vec3 th = shell_theta(field, plate, mesh.p[id]);
        u_scale = std::max(u_scale, u.cwiseAbs().maxCoeff());
        r_scale = std::max(r_scale, th.cwiseAbs().maxCoeff());
        if (mesh.on_boundary[id]) {
            model.prescribe(id, {u[0], u[1], u[2], th[0], th[1], th[2]});
        } else {
            interior.push_back(id);
        }
    }
    REQUIRE(!interior.empty());
    model.setup();

    Solver solver{model};
    REQUIRE(solver.solve());

    Worst u_err;
    Worst r_err;
    for (const std::size_t id : interior) {
        const Vec3 u = shell_u(field, plate, mesh.p[id]);
        const Vec3 th = shell_theta(field, plate, mesh.p[id]);
        const auto uh = nodal_values(model, id);
        REQUIRE(uh.size() == 6);
        for (std::size_t c = 0; c < 3; ++c) {
            const auto ci = static_cast<Eigen::Index>(c);
            u_err.update(std::abs(uh[c] - u[ci]), id, 0, c);
            r_err.update(std::abs(uh[c + 3] - th[ci]), id, 0, c + 3);
        }
    }
    check_worst(u_err, nodal_tol * u_scale, "interior translation");
    check_worst(r_err, nodal_tol * r_scale, "interior rotation");

    Worst strain_err;
    Worst force_err;
    double strain_scale = 0.0;
    double force_scale = 0.0;
    std::size_t n_points = 0;
    std::size_t e = 0;
    for (const auto& elem : model.elements()) {
        const auto u_loc = elem.local_dofs(model.displacement());
        const auto expected = shell_strain(field, plate, elem.rotation());
        const auto expected_force = shell_resultants(expected);
        for (std::size_t gp = 0; gp < elem.num_points(); ++gp) {
            const auto strain = elem.point_strain(gp, u_loc);
            const auto force = elem.point_resultants(gp, u_loc);
            for (std::size_t c = 0; c < 8; ++c) {
                const auto ci = static_cast<Eigen::Index>(c);
                strain_err.update(std::abs(strain.components()[ci] - expected[c]), e, gp, c);
                force_err.update(std::abs(force.components()[ci] - expected_force[c]), e, gp, c);
                strain_scale = std::max(strain_scale, std::abs(expected[c]));
                force_scale = std::max(force_scale, std::abs(expected_force[c]));
            }
            ++n_points;
        }
        ++e;
    }
    REQUIRE(n_points > 0);
    check_worst(strain_err, point_tol * strain_scale, "generalized strain");
    check_worst(force_err, point_tol * force_scale, "stress resultant");
}

} // namespace

// =============================================================================
//  Solids
// =============================================================================

TEST_CASE("Hex8 elements reproduce a linear field on a distorted mesh")
{
    fall_n::Domain<3> D;
    const MeshNodes mesh =
        build_hex_mesh<fall_n::mesh::Lagrange<3, 2, 2, 2>, fall_n::gauss::Legendre<2, 2, 2>>(
            D, VertexGrid{.n = 3, .amplitude = 0.12}, 1,
            fall_n::geom::LagrangeCell<2, 2, 2>::reference_nodes);
    run_continuum_patch(D, mesh);
}

TEST_CASE("Hex20 elements reproduce a linear field on a distorted mesh")
{
    fall_n::Domain<3> D;
    const MeshNodes mesh =
        build_hex_mesh<fall_n::mesh::Serendipity<3, 3, 2>, fall_n::gauss::Legendre<3, 3, 3>>(
            D, VertexGrid{.n = 2, .amplitude = 0.15}, 2,
            fall_n::geom::SerendipityCell<3, 2>::reference_nodes);
    run_continuum_patch(D, mesh);
}

TEST_CASE("Hex27 elements reproduce a linear field on a distorted mesh")
{
    fall_n::Domain<3> D;
    const MeshNodes mesh =
        build_hex_mesh<fall_n::mesh::Lagrange<3, 3, 3, 3>, fall_n::gauss::Legendre<3, 3, 3>>(
            D, VertexGrid{.n = 2, .amplitude = 0.15}, 2,
            fall_n::geom::LagrangeCell<3, 3, 3>::reference_nodes);
    run_continuum_patch(D, mesh);
}

TEST_CASE("Hex20 elements reproduce a linear field on a graded prismatic mesh")
{
    auto built = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{
        .width = 0.8,
        .height = 0.6,
        .length = 1.5,
        .num_cells_x = 2,
        .num_cells_y = 2,
        .num_cells_z = 3,
        .hex = fall_n::mesh::Hex::hex20,
        .bias_power = 1.6,
    });
    fall_n::Domain<3>& D = built.first;

    // Box faces: x = +-0.4, y = +-0.3, z = 0 and z = 1.5; the builder places them exactly.
    constexpr double tol = 1.0e-12;
    MeshNodes mesh;
    mesh.x.resize(D.num_nodes());
    mesh.on_boundary.resize(D.num_nodes());
    for (const auto& node : D.nodes()) {
        const Vec3 x(node.coord(0), node.coord(1), node.coord(2));
        mesh.x[node.id()] = x;
        mesh.on_boundary[node.id()] = std::abs(std::abs(x[0]) - 0.4) < tol ||
                                      std::abs(std::abs(x[1]) - 0.3) < tol ||
                                      std::abs(x[2]) < tol || std::abs(x[2] - 1.5) < tol;
    }
    run_continuum_patch(D, mesh);
}

TEST_CASE("Tet4 elements reproduce a linear field on a distorted mesh")
{
    fall_n::Domain<3> D;
    // Eight interior vertices; their small motion keeps every tetrahedron positive.
    const MeshNodes mesh = build_tet_mesh<1>(D, VertexGrid{.n = 3, .amplitude = 0.05});
    run_continuum_patch(D, mesh);
}

TEST_CASE("Tet10 elements reproduce a linear field on a distorted mesh")
{
    fall_n::Domain<3> D;
    const MeshNodes mesh = build_tet_mesh<2>(D, VertexGrid{.n = 2, .amplitude = 0.15});
    run_continuum_patch(D, mesh);
}

// =============================================================================
//  Trusses
// =============================================================================

TEST_CASE("two-node trusses reproduce a linear field along an oblique chain")
{
    run_truss_patch<2>({0.0, 0.7, 1.6, 2.2, 3.0});
}

TEST_CASE("three-node trusses with off-centre middle nodes reproduce a linear field")
{
    // Middle nodes at 42 %, 57 %, 45 % and 61 % of each element.
    run_truss_patch<3>({0.0, 0.294, 0.7, 1.213, 1.6, 1.87, 2.2, 2.688, 3.0});
}

// =============================================================================
//  Timoshenko beams
// =============================================================================

TEST_CASE("two-node beam with one section point reproduces rigid motion, stretching, bending "
          "and twist")
{
    run_beam_patch<
        fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::SmallRotation>, 2,
        fall_n::gauss::Legendre<1>>(general_beam_field());
}

TEST_CASE("two-node beam with two section points reproduces rigid motion, stretching and "
          "twist")
{
    // Two points integrate the shear of a bending field away from the midpoint, where it
    // is not zero; bending is left to the one-point rule above.
    run_beam_patch<
        fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::SmallRotation>, 2,
        fall_n::gauss::Legendre<2>>(twist_beam_field());
}

TEST_CASE("two-node TimoshenkoBeam reproduces rigid motion, stretching, bending and twist")
{
    run_beam_patch<fall_n::elem::TimoshenkoBeam<2>, 2, fall_n::gauss::Legendre<1>>(
        general_beam_field());
}

TEST_CASE("three-node TimoshenkoBeam reproduces rigid motion, stretching, bending and twist")
{
    run_beam_patch<fall_n::elem::TimoshenkoBeam<3>, 3, fall_n::gauss::Legendre<2>>(
        general_beam_field());
}

TEST_CASE("four-node TimoshenkoBeam reproduces rigid motion, stretching, bending and twist")
{
    run_beam_patch<fall_n::elem::TimoshenkoBeam<4>, 4, fall_n::gauss::Legendre<3>>(
        general_beam_field());
}

// =============================================================================
//  MITC shells
// =============================================================================

TEST_CASE("MITC4 shell reproduces a membrane field with rigid motion on a distorted mesh")
{
    const Plate plate = make_plate(3);
    run_shell_patch<fall_n::elem::MITC4<>, 1>(plate, membrane_field(plate));
}

TEST_CASE("MITC9 shell reproduces a membrane field with rigid motion on a distorted mesh")
{
    const Plate plate = make_plate(2);
    run_shell_patch<fall_n::elem::MITC9<>, 2>(plate, membrane_field(plate));
}

TEST_CASE("MITC16 shell reproduces a membrane field with rigid motion on a distorted mesh")
{
    const Plate plate = make_plate(2);
    run_shell_patch<fall_n::elem::MITC16<>, 3>(plate, membrane_field(plate));
}

TEST_CASE("MITC4 shell reproduces a constant-curvature field on a distorted mesh")
{
    const Plate plate = make_plate(3);
    run_shell_patch<fall_n::elem::MITC4<>, 1>(plate, bending_field(plate));
}

TEST_CASE("MITC9 shell reproduces a constant-curvature field on a distorted mesh")
{
    const Plate plate = make_plate(2);
    run_shell_patch<fall_n::elem::MITC9<>, 2>(plate, bending_field(plate));
}

TEST_CASE("MITC16 shell reproduces a constant-curvature field on a distorted mesh")
{
    const Plate plate = make_plate(2);
    run_shell_patch<fall_n::elem::MITC16<>, 3>(plate, bending_field(plate));
}
