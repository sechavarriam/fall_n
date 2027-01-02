// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// An elastic solid discretized by a discontinuous Galerkin method, with the elements of the
// library in the cells and one term of the program on the faces.
//
// The cells of the mesh share no node, so the displacement may jump from a cell to the next one.
// Inside each cell the weak form is that of any finite element, and elem::Continuum evaluates it.
// The faces carry the rest: InteriorPenalty adds the traction between neighbors, its symmetric
// counterpart and a penalty on the jump [Arnold1982_InteriorPenalty]. The same integrals on the
// boundary impose the displacement weakly. Model takes the term with add_term, asks it for its
// unknowns and gives its matrices room for the coupling of each face. Nothing in the library knows
// that the method is discontinuous.
//
// Two checks, derived in README.md: a patch of distorted cells under a linear displacement field,
// and the order of the error of a smooth field on three meshes.
//
// Units: m, MN, MPa.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <format>
#include <functional>
#include <iostream>
#include <map>
#include <numbers>
#include <print>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <petscmat.h>
#include <petscvec.h>

#include <fall_n/DofMap.hh>
#include <fall_n/Domain.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/gradients.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/Session.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>

using namespace fall_n;

namespace {

using Point = Eigen::Vector3d;
using Cell = mesh::Cell<3>;
using VectorField = std::function<Point(const Point&)>;
using Solid = elem::Continuum<mat::Solid3D, kin::SmallStrain>;
using Tangent = mat::SpaceTangent<mat::Solid3D>;

constexpr double E = 30000.0; // concrete [MPa]
constexpr double nu = 0.2;
constexpr double penalty = 40.0; // factor of the penalty on the jumps [-]

Point to_point(const std::array<double, 3>& x)
{
    return {x[0], x[1], x[2]};
}

/// Key of a place, equal for two points closer than a micrometer.
std::array<long, 3> key(const Point& x)
{
    return {std::lround(1.0e6 * x[0]), std::lround(1.0e6 * x[1]), std::lround(1.0e6 * x[2])};
}

// ---------------------------------------------------------------------------------------------
//  Mesh
// ---------------------------------------------------------------------------------------------

/// Unit cube of n x n x n hexahedra with eight nodes of its own in each one.
///
/// `skew` moves the points inside the cube [m]. The points of the boundary stay.
void build_cells(Domain<3>& domain, int n, double skew)
{
    const auto place = [&](int i, int j, int k) {
        Point x{1.0 * i / n, 1.0 * j / n, 1.0 * k / n};
        const auto inside = [&](int m) { return m > 0 && m < n; };
        if (inside(i) && inside(j) && inside(k)) {
            x += ((i + j + k) % 2 == 0 ? skew : -skew) * Point{1.0, -0.7, 0.5};
        }
        return x;
    };
    PetscInt node = 0;
    std::size_t cell = 0;
    for (int k = 0; k < n; ++k) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                std::array<PetscInt, 8> nodes{};
                for (int a = 0; a < 8; ++a) {
                    const Point x = place(i + a % 2, j + a / 2 % 2, k + a / 4);
                    domain.add_node(node, x[0], x[1], x[2]);
                    nodes[static_cast<std::size_t>(a)] = node++;
                }
                domain.add_cell<mesh::Lagrange<3, 2, 2, 2>>(gauss::Legendre<2, 2, 2>{}, cell++,
                                                            nodes.data());
            }
        }
    }
    domain.build();
}

/// Natural coordinates of the point x in a cell, by Newton iterations on its map.
std::array<double, 3> natural(const Cell& cell, const Point& x)
{
    std::array<double, 3> xi{};
    for (int i = 0; i < 20; ++i) {
        const Point gap = x - to_point(cell.position(xi));
        if (gap.norm() < 1.0e-14) {
            break;
        }
        const Point step = cell.jacobian(xi).inverse() * gap;
        for (std::size_t c = 0; c < 3; ++c) {
            xi[c] += step[static_cast<Eigen::Index>(c)];
        }
    }
    return xi;
}

// ---------------------------------------------------------------------------------------------
//  The term of the faces
// ---------------------------------------------------------------------------------------------

/// Matrix S(g) with S(g) v the strain of the displacement gradient v g^T, in the Voigt order of
/// mat::Solid3D. Its transpose gives the stress vector on the plane of normal g from the stress.
Eigen::MatrixXd strain_matrix(const Point& g)
{
    Eigen::MatrixXd S{6, 3};
    S.topRows<3>() = g.asDiagonal();
    S.bottomRows<3>() << 0.0, g[2], g[1], g[2], 0.0, g[0], g[1], g[0], 0.0;
    return S;
}

/// Shape functions of a cell at a point, for its 24 unknowns.
struct Trace {
    Eigen::Matrix3Xd N; ///< displacement [-]
    Eigen::MatrixXd B;  ///< strain [1/m]
};

Trace trace(Cell& cell, const Point& x)
{
    const std::array<double, 3> xi = natural(cell, x);
    const auto slopes = kin::material_gradients<3>(&cell, 8, xi);
    Trace at{.N = Eigen::Matrix3Xd::Zero(3, 24), .B = Eigen::MatrixXd::Zero(6, 24)};
    for (Eigen::Index a = 0; a < 8; ++a) {
        at.N.middleCols<3>(3 * a).diagonal().setConstant(
            cell.shape(static_cast<std::size_t>(a), xi));
        at.B.middleCols<3>(3 * a) = strain_matrix(slopes.row(a));
    }
    return at;
}

/// Symmetric interior penalty on every face of a mesh whose cells share no node.
///
/// With the jump [u] = u_1 - u_2 across a face of normal n, from cell 1 to cell 2, and the mean
/// traction t(u) of the two cells, a face adds
///
///     r(u; v) = integral of -t(u) . [v] - t(v) . [u] + (penalty / h) [u] . [v].
///
/// On the boundary there is one cell, and [u] = u - g with the given displacement g. The term is
/// linear, so its tangent is K, and it keeps no history.
class InteriorPenalty {
    struct Face {
        std::vector<PetscInt> nodes; ///< ids of the nodes of its one or two cells
        std::vector<PetscInt> dofs;  ///< local indices of their unknowns
        Eigen::MatrixXd K;           ///< stiffness [MN/m]
        Eigen::VectorXd f;           ///< force of the given displacement [MN]
    };
    std::vector<Face> faces_;

public:
    /// \param domain   mesh whose cells share no node
    /// \param D        elastic tangent [MPa]
    /// \param given    displacement of the boundary [m]
    InteriorPenalty(Domain<3>& domain, const Tangent& D, const VectorField& given)
    {
        // Two faces are the same when their centers are: the cells have no common node to tell.
        struct Side {
            std::size_t cell;
            std::size_t face;
        };
        std::map<std::array<long, 3>, std::vector<Side>> sides;
        for (std::size_t c = 0; c < domain.num_cells(); ++c) {
            const Cell& cell = domain.cell(c);
            for (std::size_t f = 0; f < cell.num_faces(); ++f) {
                Point center = Point::Zero();
                for (const std::size_t a : cell.face_nodes(f)) {
                    center += 0.25 * to_point(cell.node_point(a).coord());
                }
                sides[key(center)].push_back({c, f});
            }
        }
        for (const auto& [center, pair] : sides) {
            faces_.push_back(integrate(domain, pair, D, given));
        }
    }

    /// Reads the indices of the unknowns, which the model asks for once they are numbered.
    void index_dofs(const DofMap& map)
    {
        for (Face& face : faces_) {
            face.dofs.clear();
            for (const PetscInt node : face.nodes) {
                for (const PetscInt dof :
                     map.dofs<elem::Displacement<3>>(static_cast<std::size_t>(node))) {
                    face.dofs.push_back(dof);
                }
            }
        }
    }

    /// Each face couples the unknowns of its two cells. The model gives them room in its matrices.
    [[nodiscard]] std::size_t num_couplings() const { return faces_.size(); }
    [[nodiscard]] std::vector<PetscInt> dofs(std::size_t i) const { return faces_[i].dofs; }

    void add_K(Mat K) const
    {
        for (const Face& face : faces_) {
            const auto size = static_cast<PetscInt>(face.dofs.size());
            // PETSc reads the entries by rows and Eigen keeps them by columns. K is symmetric.
            FALL_N_PETSC_CHECK(MatSetValuesLocal(K, size, face.dofs.data(), size, face.dofs.data(),
                                                 face.K.data(), ADD_VALUES));
        }
    }

    void add_internal_force(petsc::DofField u, petsc::DofField f) const
    {
        for (const Face& face : faces_) {
            const auto size = static_cast<PetscInt>(face.dofs.size());
            Eigen::VectorXd values{size};
            FALL_N_PETSC_CHECK(VecGetValues(u, size, face.dofs.data(), values.data()));
            values = face.K * values - face.f;
            FALL_N_PETSC_CHECK(VecSetValues(f, size, face.dofs.data(), values.data(), ADD_VALUES));
        }
    }

    void add_K_T(petsc::DofField /*u*/, Mat K) const { add_K(K); }
    void commit(petsc::DofField /*u*/) {}
    void revert() {}

private:
    template <class Sides>
    static Face
    integrate(Domain<3>& domain, const Sides& sides, const Tangent& D, const VectorField& given)
    {
        Cell& first = domain.cell(sides.front().cell);
        std::vector<PetscInt> corners;
        for (const std::size_t a : first.face_nodes(sides.front().face)) {
            corners.push_back(first.node_id(a));
        }
        Cell surface = first.make_face(sides.front().face, 0, corners);
        for (std::size_t a = 0; a < surface.num_nodes(); ++a) {
            surface.bind_point(a, &first.node_point(first.face_nodes(sides.front().face)[a]));
        }
        const Point middle = to_point(first.position(std::array{0.0, 0.0, 0.0}));
        const double volume = first.integrate([](auto) { return 1.0; });
        const double area = surface.integrate([](auto) { return 1.0; });

        const Eigen::Index size = 24 * std::ssize(sides);
        const double weight = sides.size() == 2 ? 0.5 : 1.0;
        Face out;
        out.K.setZero(size, size);
        out.f.setZero(size);
        for (const auto& side : sides) {
            for (std::size_t a = 0; a < 8; ++a) {
                out.nodes.push_back(domain.cell(side.cell).node_id(a));
            }
        }
        for (std::size_t q = 0; q < surface.num_points(); ++q) {
            const auto xi = surface.xi(q);
            const Point x = to_point(surface.position(xi));
            const auto J = surface.jacobian(xi);
            const Point first_edge = J.col(0);
            const Point second_edge = J.col(1);
            Point n = first_edge.cross(second_edge).normalized();
            if (n.dot(x - middle) < 0.0) {
                n = -n;
            }
            Eigen::MatrixXd jump{3, size};
            Eigen::MatrixXd force{3, size};
            for (Eigen::Index s = 0; s < std::ssize(sides); ++s) {
                const Trace t = trace(domain.cell(sides[static_cast<std::size_t>(s)].cell), x);
                jump.middleCols<24>(24 * s) = s == 0 ? t.N : Eigen::Matrix3Xd{-t.N};
                force.middleCols<24>(24 * s) = weight * strain_matrix(n).transpose() * D * t.B;
            }
            const double scale = surface.weight(q) * surface.measure_density(xi);
            const Eigen::MatrixXd dual = penalty * D(0, 0) * area / volume * jump - force;
            out.K += scale * (dual.transpose() * jump - jump.transpose() * force);
            if (sides.size() == 1) {
                out.f += scale * dual.transpose() * given(x);
            }
        }
        return out;
    }
};

// ---------------------------------------------------------------------------------------------
//  Checks
// ---------------------------------------------------------------------------------------------

struct Errors {
    double displacement; ///< L2 norm of the error of u over that of u [-]
    double jump;         ///< largest gap between the nodes of two cells at one place [m]
    double insertions;   ///< entries of K that found no room [-]
};

/// Solves the unit cube with the displacement `exact` on its boundary. The field must be in
/// equilibrium without a body force.
Errors solve_cube(int n, double skew, const VectorField& exact)
{
    const Material<mat::Solid3D> concrete{mat::LinearElastic3D{E, nu}};
    Domain<3> domain;
    build_cells(domain, n, skew);
    Model<Solid> model{domain, concrete};
    model.add_term(InteriorPenalty{domain, concrete.initial_tangent(), exact});
    model.setup();

    LinearAnalysis analysis{model};
    analysis.solve();

    const PetscScalar* u = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(model.displacement(), &u));
    double error = 0.0;
    double norm = 0.0;
    std::map<std::array<long, 3>, std::vector<Point>> places;
    for (std::size_t c = 0; c < domain.num_cells(); ++c) {
        const Cell& cell = domain.cell(c);
        Eigen::Matrix3Xd values{3, 8};
        for (std::size_t a = 0; a < 8; ++a) {
            const auto node = model.node(static_cast<std::size_t>(cell.node_id(a)));
            const auto col = static_cast<Eigen::Index>(a);
            for (std::size_t i = 0; i < 3; ++i) {
                values(static_cast<Eigen::Index>(i), col) = u[node.dof(i)];
            }
            places[key(to_point(cell.node_point(a).coord()))].push_back(values.col(col));
        }
        for (std::size_t q = 0; q < cell.num_points(); ++q) {
            const auto xi = cell.xi(q);
            Point here = Point::Zero();
            for (std::size_t a = 0; a < 8; ++a) {
                here += cell.shape(a, xi) * values.col(static_cast<Eigen::Index>(a));
            }
            const Point target = exact(to_point(cell.position(xi)));
            const double scale = cell.weight(q) * cell.measure_density(xi);
            error += scale * (here - target).squaredNorm();
            norm += scale * target.squaredNorm();
        }
    }
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(model.displacement(), &u));

    double gap = 0.0;
    for (const auto& [place, values] : places) {
        for (const Point& value : values) {
            gap = std::max(gap, (value - values.front()).norm());
        }
    }
    const auto K = model.make_matrix();
    model.assemble_K(K);
    MatInfo info{};
    FALL_N_PETSC_CHECK(MatGetInfo(K, MAT_LOCAL, &info));
    return {std::sqrt(error / norm), gap, info.mallocs};
}

bool check(const char* name, double value, double limit)
{
    std::println("{:<44} {:10.3e}   limit {:9.2e}   {}", name, value, limit,
                 value <= limit ? "ok" : "FAILED");
    return value <= limit;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        petsc::Session session{argc, argv};
        bool passed = true;

        // A linear field on distorted cells: the method holds it to round-off, without jumps.
        Eigen::Matrix3d slope;
        slope << 1.0, 0.4, -0.2, 0.3, -0.5, 0.6, 0.1, 0.2, 0.8;
        const VectorField linear = [&](const Point& x) -> Point {
            return 1.0e-3 * (slope * x + Point{0.2, -0.1, 0.3});
        };
        const Errors patch = solve_cube(3, 0.05, linear);
        passed &= check("patch, relative error", patch.displacement, 1.0e-10);
        passed &= check("patch, largest jump [m]", patch.jump, 1.0e-12);
        passed &= check("patch, entries of K without room", patch.insertions, 0.0);

        // The gradient of a harmonic function: no change of volume and no body force.
        const VectorField smooth = [](const Point& x) -> Point {
            constexpr double k = std::numbers::pi / 2.0;
            constexpr double m = k / std::numbers::sqrt2;
            const double scale = 1.0e-3 * std::exp(k * (x[0] - 1.0));
            const double cy = std::cos(m * x[1]), sy = std::sin(m * x[1]);
            const double cz = std::cos(m * x[2]), sz = std::sin(m * x[2]);
            return scale * Point{cy * cz, -m / k * sy * cz, -m / k * cy * sz};
        };
        std::println("\n{:>5} {:>14} {:>8} {:>14}", "cells", "error", "order", "jump [m]");
        double order = 0.0;
        Errors coarse{};
        for (const int n : {2, 4, 8}) {
            const Errors fine = solve_cube(n, 0.0, smooth);
            order = n > 2 ? std::log2(coarse.displacement / fine.displacement) : 0.0;
            std::println("{:>5} {:>14.4e} {:>8} {:>14.3e}", n * n * n, fine.displacement,
                         n > 2 ? std::format("{:.2f}", order) : "-", fine.jump);
            coarse = fine;
        }
        std::println("");
        passed &= check("2 minus the order of the error", 2.0 - order, 0.1);
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
