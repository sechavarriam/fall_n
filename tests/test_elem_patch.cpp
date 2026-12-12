// Patch tests: every element family reproduces a linear displacement field exactly.
//
// Each case builds a small mesh node by node with distorted interior nodes, prescribes the
// exact field on the boundary nodes and solves the linear elastic problem for the interior
// nodes. The interior nodal values must match the field, and every integration point must
// carry the constant strain and stress of the field.
//
// Families: Hex8, Hex20 (also through make_prismatic_domain), Hex27, Tet4, Tet10, two- and
// three-node trusses, the two-node BeamElement and TimoshenkoBeamN with two to four nodes.
// The MITC shells are not covered yet: on a quadrilateral that is not a parallelogram
// their rigid rotations about in-plane axes are not strain free.
//
// The solve is NonlinearAnalysis::solve() on elastic materials: one Newton step with the
// default direct LU profile. The prescribed values enter the residual through the imposed
// solution; LinearAnalysis does not carry them to its right-hand side.

#include "header_files.hh"
#include "src/elements/TrussElement.hh"

#include "doctest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;

// Nodal values: the exact field lies in every discrete space below, so the only error is
// rounding in assembly and in the direct LU solve of a small, well-conditioned system.
constexpr double kNodalTol = 1.0e-10;
// Strains and stresses: nodal values differenced over elements no smaller than 0.2, with
// the rigid part of the field cancelling in the sum; one decade looser than kNodalTol.
constexpr double kPointTol = 1.0e-9;

// Elastic constants shared by all families.
constexpr double kE  = 1000.0;
constexpr double kNu = 0.25;

// Beam section: stocky, with different bending inertias to expose an axis mix-up.
constexpr double kG     = 400.0;
constexpr double kArea  = 0.09;
constexpr double kIy    = 6.75e-4;
constexpr double kIz    = 4.0e-4;
constexpr double kJ     = 1.1e-3;
constexpr double kShear = 5.0 / 6.0;

constexpr double kTrussArea = 0.02;
constexpr double kThickness = 0.2;

// ── Reporting ───────────────────────────────────────────────────────────────────

// Largest error found by a check and where it occurred.
struct Worst {
    double err = 0.0;
    std::size_t item = 0;   // node or element
    std::size_t point = 0;  // integration point
    std::size_t comp = 0;   // component

    void update(double e, std::size_t i, std::size_t p, std::size_t c) {
        if (std::isnan(err)) return;  // keep the first NaN
        if (!(e <= err)) {
            err = e;
            item = i;
            point = p;
            comp = c;
        }
    }
};

void check_worst(const Worst& w, double limit, const char* what) {
    INFO(what << ": largest error " << w.err << " at item " << w.item << ", point "
              << w.point << ", component " << w.comp << "; limit " << limit);
    CHECK(w.err <= limit);
}

// All DOF values of one node in the converged state vector.
template <typename ModelT>
std::vector<double> nodal_values(const ModelT& model, std::size_t node_id) {
    const auto dofs = model.get_domain().node(node_id).dof_index();
    const PetscScalar* values = nullptr;
    VecGetArrayRead(model.state_vector(), &values);
    std::vector<double> out(dofs.size());
    for (std::size_t k = 0; k < dofs.size(); ++k) {
        out[k] = static_cast<double>(values[dofs[k]]);
    }
    VecRestoreArrayRead(model.state_vector(), &values);
    return out;
}

// ── Solid field ─────────────────────────────────────────────────────────────────

// u(x) = a + G x; G is not symmetric, so the field carries a rigid rotation.
struct LinearField {
    Vec3 a;
    Eigen::Matrix3d G;
    Vec3 operator()(const Vec3& x) const { return a + G * x; }
};

LinearField solid_field() {
    LinearField f;
    f.a = Vec3(1.0e-3, -0.5e-3, 0.8e-3);
    f.G << 1.2, -0.4, 0.7,
           0.3, -0.9, 0.5,
          -0.6,  0.2, 1.1;
    f.G *= 1.0e-3;
    return f;
}

// Engineering Voigt order {e11, e22, e33, g23, g13, g12}.
std::array<double, 6> engineering_strain(const Eigen::Matrix3d& G) {
    return {G(0, 0), G(1, 1), G(2, 2),
            G(1, 2) + G(2, 1), G(0, 2) + G(2, 0), G(0, 1) + G(1, 0)};
}

std::array<double, 6> isotropic_stress(const std::array<double, 6>& e) {
    const double lambda = kE * kNu / ((1.0 + kNu) * (1.0 - 2.0 * kNu));
    const double mu = kE / (2.0 * (1.0 + kNu));
    const double tr = e[0] + e[1] + e[2];
    return {lambda * tr + 2.0 * mu * e[0], lambda * tr + 2.0 * mu * e[1],
            lambda * tr + 2.0 * mu * e[2], mu * e[3], mu * e[4], mu * e[5]};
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

    bool interior(int i, int j, int k) const {
        return i > 0 && i < n && j > 0 && j < n && k > 0 && k < n;
    }

    Vec3 vertex(int i, int j, int k) const {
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
    Vec3 map(int ci, int cj, int ck, const Vec3& r) const {
        Vec3 x = Vec3::Zero();
        for (int c = 0; c < 8; ++c) {
            const int a = c & 1;
            const int b = (c >> 1) & 1;
            const int d = (c >> 2) & 1;
            const double w = (a ? r[0] : 1.0 - r[0]) * (b ? r[1] : 1.0 - r[1]) *
                             (d ? r[2] : 1.0 - r[2]);
            x += w * vertex(ci + a, cj + b, ck + d);
        }
        return x;
    }
};

// Hexahedra of order p on the vertex grid. `ref` holds the reference coordinates (in
// [-1, 1]^3) of the element's local nodes in local order. Every node sits at the trilinear
// image of its cell, so edges are straight; only the fine-grid points an element uses
// become nodes (Hex20 has no face or body centres).
template <typename ElementT, typename IntegratorT, typename RefNodes>
MeshNodes build_hex_mesh(Domain<3>& D, const VertexGrid& g, int p, const RefNodes& ref) {
    constexpr std::size_t nn = ElementT::num_nodes;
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
                    id_of[cell[a]] = 0;  // used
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
                if (id_of[f] < 0) continue;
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
                mesh.on_boundary.push_back(i == 0 || j == 0 || k == 0 ||
                                           i == m - 1 || j == m - 1 || k == m - 1);
            }
        }
    }

    std::size_t tag = 0;
    for (const auto& cell : cells) {
        std::array<PetscInt, nn> conn{};
        for (std::size_t a = 0; a < nn; ++a) {
            conn[a] = static_cast<PetscInt>(id_of[cell[a]]);
        }
        D.template make_element<ElementT>(IntegratorT{}, tag++, conn.data());
    }
    D.assemble_sieve();
    return mesh;
}

// Tetrahedra on the vertex grid: each cell splits into six tetrahedra along its main
// diagonal (a split that is conforming across cells). Order 2 adds a node at the midpoint
// of every edge, so every tetrahedron is affine.
template <std::size_t Order>
MeshNodes build_tet_mesh(Domain<3>& D, const VertexGrid& g) {
    using ElementT    = SimplexElement<3, 3, Order>;
    using IntegratorT = SimplexIntegrator<3, Order>;
    using Index3      = std::array<int, 3>;
    constexpr std::size_t nn = ElementT::num_nodes;
    constexpr auto ref = geometry::simplex::SimplexCell<3, Order>::reference_nodes;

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
                            if (l[b] > 0.25 && count < 2) ends[count++] = b;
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
                                if (c == v[ends[1]][d] && (c == 0 || c == g.n)) boundary = true;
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
        D.template make_element<ElementT>(IntegratorT{}, tag++, conn.data());
    }
    D.assemble_sieve();
    return mesh;
}

// Solves the solid patch on D and checks nodes and integration points.
void run_continuum_patch(Domain<3>& D, const MeshNodes& mesh) {
    using ModelT  = Model<ThreeDimensionalMaterial, continuum::SmallStrain, 3>;
    using SolverT = fall_n::NonlinearAnalysis<ThreeDimensionalMaterial, continuum::SmallStrain>;

    ContinuumIsotropicElasticMaterial site{kE, kNu};
    Material<ThreeDimensionalMaterial> material{site, ElasticUpdate{}};
    ModelT model{D, material};

    const LinearField field = solid_field();

    std::vector<std::size_t> interior;
    double u_scale = 0.0;
    for (std::size_t id = 0; id < mesh.x.size(); ++id) {
        // Grid points outside every element carry no DOFs.
        if (D.node(id).num_dof() == 0) continue;
        const Vec3 u = field(mesh.x[id]);
        u_scale = std::max(u_scale, u.cwiseAbs().maxCoeff());
        if (mesh.on_boundary[id]) {
            model.constrain_node(id, {u[0], u[1], u[2]});
        } else {
            interior.push_back(id);
        }
    }
    REQUIRE(!interior.empty());
    model.setup();

    SolverT solver{&model};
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
    check_worst(nodal, kNodalTol * u_scale, "interior displacement");

    const auto eps = engineering_strain(field.G);
    const auto sig = isotropic_stress(eps);
    double eps_scale = 0.0;
    double sig_scale = 0.0;
    for (std::size_t c = 0; c < 6; ++c) {
        eps_scale = std::max(eps_scale, std::abs(eps[c]));
        sig_scale = std::max(sig_scale, std::abs(sig[c]));
    }

    const auto state = model.capture_state();
    REQUIRE(state.num_elements() == D.num_elements());
    Worst strain_err;
    Worst stress_err;
    std::size_t n_points = 0;
    for (const auto& element : state.elements) {
        for (std::size_t g = 0; g < element.gauss_points.size(); ++g) {
            const auto& gp = element.gauss_points[g];
            for (std::size_t c = 0; c < 6; ++c) {
                strain_err.update(std::abs(gp.strain[c] - eps[c]), element.element_index, g, c);
                stress_err.update(std::abs(gp.stress[c] - sig[c]), element.element_index, g, c);
            }
            ++n_points;
        }
    }
    REQUIRE(n_points > 0);
    check_worst(strain_err, kPointTol * eps_scale, "integration-point strain");
    check_worst(stress_err, kPointTol * sig_scale, "integration-point stress");
}

// ── Trusses and beams ───────────────────────────────────────────────────────────

// Oblique unit axis with a non-zero x component.
Vec3 line_axis() { return Vec3(2.0, 1.0, 2.0) / 3.0; }
Vec3 line_origin() { return Vec3(0.3, -0.2, 0.1); }

// Straight chain of NN-node bars along the axis; node id = e (NN - 1) + local index.
template <std::size_t NN>
void run_truss_patch(const std::vector<double>& s) {
    using ModelT  = Model<ThreeDimensionalMaterial, continuum::SmallStrain, 3, MultiElementPolicy>;
    using SolverT = fall_n::NonlinearAnalysis<ThreeDimensionalMaterial, continuum::SmallStrain,
                                              3, MultiElementPolicy>;

    REQUIRE((s.size() - 1) % (NN - 1) == 0);
    const std::size_t ne = (s.size() - 1) / (NN - 1);
    const std::size_t last = s.size() - 1;
    const Vec3 x0 = line_origin();
    const Vec3 t = line_axis();

    Domain<3> D;
    for (std::size_t id = 0; id <= last; ++id) {
        const Vec3 x = x0 + s[id] * t;
        D.add_node(id, x[0], x[1], x[2]);
    }
    for (std::size_t e = 0; e < ne; ++e) {
        std::array<PetscInt, NN> conn{};
        for (std::size_t a = 0; a < NN; ++a) {
            conn[a] = static_cast<PetscInt>(e * (NN - 1) + a);
        }
        D.template make_element<LagrangeElement3D<NN>>(
            GaussLegendreCellIntegrator<NN>{}, e, conn.data());
    }
    D.assemble_sieve();

    Material<UniaxialMaterial> bar{UniaxialIsotropicElasticMaterial{kE}, ElasticUpdate{}};
    std::vector<FEM_Element> elements;
    elements.reserve(ne);
    for (std::size_t e = 0; e < ne; ++e) {
        elements.emplace_back(TrussElement<3, NN>{&D.element(e), bar, kTrussArea});
    }
    ModelT model{D, std::move(elements)};

    const LinearField field = solid_field();
    double u_scale = 0.0;
    for (std::size_t id = 0; id <= last; ++id) {
        const Vec3 u = field(x0 + s[id] * t);
        u_scale = std::max(u_scale, u.cwiseAbs().maxCoeff());
        if (id == 0 || id == last) {
            model.constrain_node(id, {u[0], u[1], u[2]});
        } else {
            // A straight chain has no transverse stiffness: the y and z components carry
            // the field and only x, which has a share of the axis, is solved for.
            model.constrain_dof(id, 1, u[1]);
            model.constrain_dof(id, 2, u[2]);
        }
    }
    REQUIRE(last >= 2);
    model.setup();

    SolverT solver{&model};
    REQUIRE(solver.solve());

    Worst nodal;
    for (std::size_t id = 1; id < last; ++id) {
        const Vec3 u = field(x0 + s[id] * t);
        const auto uh = nodal_values(model, id);
        REQUIRE(uh.size() == 3);
        nodal.update(std::abs(uh[0] - u[0]), id, 0, 0);
    }
    check_worst(nodal, kNodalTol * u_scale, "interior axial displacement");

    const double eps = t.dot(field.G * t);
    Worst strain_err;
    Worst stress_err;
    std::size_t n_points = 0;
    std::size_t e = 0;
    for (const auto& elem : model.elements()) {
        const auto records = elem.collect_gauss_fields(model.state_vector());
        for (std::size_t g = 0; g < records.size(); ++g) {
            REQUIRE(!records[g].strain.empty());
            REQUIRE(!records[g].stress.empty());
            strain_err.update(std::abs(records[g].strain[0] - eps), e, g, 0);
            stress_err.update(std::abs(records[g].stress[0] - kE * eps), e, g, 0);
            ++n_points;
        }
        ++e;
    }
    // GaussLegendreCellIntegrator<NN> has NN points.
    CHECK(n_points == ne * NN);
    check_worst(strain_err, kPointTol * std::abs(eps), "axial strain");
    check_worst(stress_err, kPointTol * kE * std::abs(eps), "axial stress");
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

    Vec3 u(double s, const Vec3& t) const {
        return c + omega.cross(s * t) + eps * s * t - 0.5 * s * s * t.cross(K);
    }
    Vec3 theta(double s) const { return omega + s * K; }
};

BeamField general_beam_field() {
    return BeamField{Vec3(1.0e-3, -2.0e-3, 1.5e-3), Vec3(0.8e-3, -0.5e-3, 1.2e-3),
                     Vec3(0.6e-3, -0.4e-3, 0.7e-3), 0.9e-3};
}

// Rigid motion, stretching and twist only: u is linear in s.
BeamField twist_beam_field() {
    return BeamField{Vec3(1.0e-3, -2.0e-3, 1.5e-3), Vec3(0.8e-3, -0.5e-3, 1.2e-3),
                     0.7e-3 * line_axis(), 0.9e-3};
}

// Chain of N-node beam elements with uneven element lengths. Inner element nodes are
// equally spaced within each element so that s(xi) is affine: the bending field is
// quadratic in s and lies in the element space only for an affine map.
template <std::size_t N, typename IntegratorT>
std::vector<double> build_beam_chain(Domain<3>& D, const std::vector<double>& s_end) {
    constexpr auto ref = geometry::cell::cell_nodes<N>();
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
        D.template make_element<LagrangeElement3D<N>>(IntegratorT{}, e, conn.data());
    }
    D.assemble_sieve();
    return s;
}

template <typename ElemT, typename KinematicT, std::size_t N, typename IntegratorT>
void run_beam_patch(const BeamField& field) {
    using PolicyT = SingleElementPolicy<ElemT>;
    using ModelT  = Model<TimoshenkoBeam3D, KinematicT, 6, PolicyT>;
    using SolverT = fall_n::NonlinearAnalysis<TimoshenkoBeam3D, KinematicT, 6, PolicyT>;

    const Vec3 t = line_axis();
    Domain<3> D;
    const std::vector<double> s =
        build_beam_chain<N, IntegratorT>(D, {0.0, 0.8, 1.5, 2.6, 3.0});

    TimoshenkoBeamMaterial3D section{kE, kG, kArea, kIy, kIz, kJ, kShear, kShear};
    Material<TimoshenkoBeam3D> material{section, ElasticUpdate{}};
    ModelT model{D, material};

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
            model.constrain_node(id, {u[0], u[1], u[2], th[0], th[1], th[2]});
        }
    }
    model.setup();

    SolverT solver{&model};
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
    check_worst(u_err, kNodalTol * u_scale, "interior translation");
    check_worst(r_err, kNodalTol * r_scale, "interior rotation");

    // Section stiffness in the generalized-strain order below.
    const std::array<double, 6> stiffness{kE * kArea, kE * kIy, kE * kIz,
                                          kShear * kG * kArea, kShear * kG * kArea, kG * kJ};
    const double strain_scale = std::max(std::abs(field.eps), field.K.cwiseAbs().maxCoeff());

    Worst strain_err;
    Worst force_err;
    std::size_t n_points = 0;
    std::size_t e = 0;
    for (const auto& elem : model.elements()) {
        const auto u_loc = elem.local_state_vector(model.state_vector());
        const Vec3 k_loc = elem.rotation_matrix() * field.K;
        // Axial strain, curvatures about local y and z, shear strains, twist rate.
        const std::array<double, 6> expected{field.eps, k_loc[1], k_loc[2], 0.0, 0.0, k_loc[0]};
        for (std::size_t gp = 0; gp < elem.num_integration_points(); ++gp) {
            const auto strain = elem.sample_generalized_strain_at_gp(gp, u_loc);
            const auto force = elem.sample_resultants_at_gp(gp, u_loc);
            for (std::size_t c = 0; c < 6; ++c) {
                const auto ci = static_cast<Eigen::Index>(c);
                strain_err.update(
                    std::abs(strain.components()[ci] - expected[c]) / strain_scale, e, gp, c);
                force_err.update(
                    std::abs(force.components()[ci] - stiffness[c] * expected[c]) /
                        (stiffness[c] * strain_scale),
                    e, gp, c);
            }
            ++n_points;
        }
        ++e;
    }
    REQUIRE(n_points > 0);
    check_worst(strain_err, kPointTol, "generalized strain over the strain scale");
    check_worst(force_err, kPointTol, "section force over stiffness times strain scale");
}

}  // namespace

// =============================================================================
//  Solids
// =============================================================================

TEST_CASE("Hex8 elements reproduce a linear field on a distorted mesh") {
    Domain<3> D;
    const MeshNodes mesh =
        build_hex_mesh<LagrangeElement3D<2, 2, 2>, GaussLegendreCellIntegrator<2, 2, 2>>(
            D, VertexGrid{.n = 3, .amplitude = 0.12}, 1, geometry::cell::cell_nodes<2, 2, 2>());
    run_continuum_patch(D, mesh);
}

TEST_CASE("Hex20 elements reproduce a linear field on a distorted mesh") {
    Domain<3> D;
    const MeshNodes mesh =
        build_hex_mesh<SerendipityElement<3, 3, 2>, GaussLegendreCellIntegrator<3, 3, 3>>(
            D, VertexGrid{.n = 2, .amplitude = 0.15}, 2,
            geometry::cell::SerendipityCell<3, 2>::reference_nodes);
    run_continuum_patch(D, mesh);
}

TEST_CASE("Hex27 elements reproduce a linear field on a distorted mesh") {
    Domain<3> D;
    const MeshNodes mesh =
        build_hex_mesh<LagrangeElement3D<3, 3, 3>, GaussLegendreCellIntegrator<3, 3, 3>>(
            D, VertexGrid{.n = 2, .amplitude = 0.15}, 2, geometry::cell::cell_nodes<3, 3, 3>());
    run_continuum_patch(D, mesh);
}

TEST_CASE("Hex20 elements reproduce a linear field on a graded prismatic mesh") {
    auto built = fall_n::make_prismatic_domain(fall_n::PrismaticSpec{
        .width = 0.8, .height = 0.6, .length = 1.5,
        .nx = 2, .ny = 2, .nz = 3,
        .hex_order = fall_n::HexOrder::Serendipity,
        .longitudinal_bias_power = 1.6,
    });
    Domain<3>& D = built.first;

    // Box faces: x = +-0.4, y = +-0.3, z = 0 and z = 1.5; the builder places them exactly.
    constexpr double tol = 1.0e-12;
    MeshNodes mesh;
    mesh.x.resize(D.num_nodes());
    mesh.on_boundary.resize(D.num_nodes());
    for (const auto& node : D.nodes()) {
        const Vec3 x(node.coord(0), node.coord(1), node.coord(2));
        mesh.x[node.id()] = x;
        mesh.on_boundary[node.id()] =
            std::abs(std::abs(x[0]) - 0.4) < tol || std::abs(std::abs(x[1]) - 0.3) < tol ||
            std::abs(x[2]) < tol || std::abs(x[2] - 1.5) < tol;
    }
    run_continuum_patch(D, mesh);
}

TEST_CASE("Tet4 elements reproduce a linear field on a distorted mesh") {
    Domain<3> D;
    // Eight interior vertices; their small motion keeps every tetrahedron positive.
    const MeshNodes mesh = build_tet_mesh<1>(D, VertexGrid{.n = 3, .amplitude = 0.05});
    run_continuum_patch(D, mesh);
}

TEST_CASE("Tet10 elements reproduce a linear field on a distorted mesh") {
    Domain<3> D;
    const MeshNodes mesh = build_tet_mesh<2>(D, VertexGrid{.n = 2, .amplitude = 0.15});
    run_continuum_patch(D, mesh);
}

// =============================================================================
//  Trusses
// =============================================================================

TEST_CASE("two-node trusses reproduce a linear field along an oblique chain") {
    run_truss_patch<2>({0.0, 0.7, 1.6, 2.2, 3.0});
}

TEST_CASE("three-node trusses with off-centre middle nodes reproduce a linear field") {
    // Middle nodes at 42 %, 57 %, 45 % and 61 % of each element.
    run_truss_patch<3>({0.0, 0.294, 0.7, 1.213, 1.6, 1.87, 2.2, 2.688, 3.0});
}

// =============================================================================
//  Timoshenko beams
// =============================================================================

TEST_CASE("two-node beam with one section point reproduces rigid motion, stretching, bending "
          "and twist") {
    run_beam_patch<BeamElement<TimoshenkoBeam3D, 3, beam::SmallRotation>, beam::SmallRotation, 2,
                   GaussLegendreCellIntegrator<1>>(general_beam_field());
}

TEST_CASE("two-node beam with two section points reproduces rigid motion, stretching and "
          "twist") {
    // Two points integrate the shear of a bending field away from the midpoint, where it
    // is not zero; bending is left to the one-point rule above.
    run_beam_patch<BeamElement<TimoshenkoBeam3D, 3, beam::SmallRotation>, beam::SmallRotation, 2,
                   GaussLegendreCellIntegrator<2>>(twist_beam_field());
}

TEST_CASE("two-node TimoshenkoBeamN reproduces rigid motion, stretching, bending and twist") {
    run_beam_patch<TimoshenkoBeamN<2>, continuum::SmallStrain, 2,
                   GaussLegendreCellIntegrator<1>>(general_beam_field());
}

TEST_CASE("three-node TimoshenkoBeamN reproduces rigid motion, stretching, bending and twist") {
    run_beam_patch<TimoshenkoBeamN<3>, continuum::SmallStrain, 3,
                   GaussLegendreCellIntegrator<2>>(general_beam_field());
}

TEST_CASE("four-node TimoshenkoBeamN reproduces rigid motion, stretching, bending and twist") {
    run_beam_patch<TimoshenkoBeamN<4>, continuum::SmallStrain, 4,
                   GaussLegendreCellIntegrator<3>>(general_beam_field());
}
