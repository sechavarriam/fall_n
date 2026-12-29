// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// A plane-strain solid discretized by the element-free Galerkin method, written with the public
// interfaces of the library and solved by its analyses.
//
// The program has no mesh, no Domain and no Model. Its class Body is a discrete problem: it
// writes the residual r(u) and the stiffness K_T(u), keeps an accepted and a trial state, and
// takes its material points from a Material. LinearAnalysis and NonlinearAnalysis ask a problem
// for those operations and for nothing else, so they solve Body as they solve a Model.
//
// The displacement is u(x) = sum_I N_I(x) u_I over the nodes near x, with moving least squares
// shape functions N_I of linear basis [Belytschko1994_ElementFreeGalerkin]. They reproduce every
// linear field and are not 1 at their node, so the coefficients u_I are not displacements of the
// nodes and an essential condition cannot be written on them. The conditions enter the weak form
// by the method of Nitsche [FernandezHuerta2004_EssentialMeshfree].
//
// The integrals use a grid of rectangular zones that knows nothing of the nodes. The strain of a
// zone is the mean of the strain over it, taken from the displacement on its four sides by the
// divergence theorem [Chen2001_ConformingNodalIntegration]. The sums over the sides of two
// neighboring zones cancel, so a constant stress is in equilibrium to round-off, and the shape
// functions need no derivatives.
//
// Three checks, derived in README.md: a patch of irregular nodes under a linear displacement
// field, a cantilever of an elastic material against its closed form on three clouds of nodes, and
// the same cantilever of an elastoplastic material loaded and unloaded.
//
// Units: m, MN, MPa. The solid is 1 m thick.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <print>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <petscmat.h>
#include <petscvec.h>

#include <fall_n/Error.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/Session.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/solve/Steps.hh>
#include <fall_n/solve/capabilities.hh>

using namespace fall_n;

namespace {

using Point = Eigen::Vector2d;

// Steel [MPa]. A plane-strain state of modulus E and ratio nu is the plane-stress state of
// modulus E_plane and ratio nu_plane.
constexpr double E = 200000.0;
constexpr double nu = 0.3;
constexpr double E_plane = E / (1.0 - nu * nu);
constexpr double nu_plane = nu / (1.0 - nu);
constexpr double sigma_y = 250.0; // yield stress of the elastoplastic run
constexpr double H = E / 100.0;   // hardening modulus of the elastoplastic run

// Cantilever: 0 <= x <= L and -D/2 <= y <= D/2, held at x = 0, with the shear P at x = L.
constexpr double L = 4.0;                    // [m]
constexpr double D = 1.0;                    // [m]
constexpr double P = 15.0;                   // [MN]
constexpr double inertia = D * D * D / 12.0; // [m^4]

// ---------------------------------------------------------------------------------------------
//  Shape functions
// ---------------------------------------------------------------------------------------------

/// The shape functions that are not zero at a point: their nodes and their values there.
struct Shape {
    std::vector<std::size_t> nodes; ///< nodes whose support holds the point
    std::vector<double> values;     ///< value N_I of each one [-]
};

/// Nodes in the plane with moving least squares shape functions of linear basis.
///
/// The support of a node is a circle of the given radius. The nodes are kept in square bins of
/// that side, so the nodes near a point are in its bin and the eight around it.
class Cloud {
    std::vector<Point> nodes_;
    double radius_;
    std::map<std::array<int, 2>, std::vector<std::size_t>> bins_;

    [[nodiscard]] std::array<int, 2> bin(const Point& x) const
    {
        return {static_cast<int>(std::floor(x.x() / radius_)),
                static_cast<int>(std::floor(x.y() / radius_))};
    }

    /// Cubic spline of the distance s to the node, as a fraction of the radius.
    [[nodiscard]] static double spline(double s)
    {
        if (s >= 1.0) {
            return 0.0;
        }
        return s <= 0.5 ? 2.0 / 3.0 - 4.0 * s * s * (1.0 - s)
                        : 4.0 / 3.0 * (1.0 - s) * (1.0 - s) * (1.0 - s);
    }

public:
    Cloud(std::vector<Point> nodes, double radius) : nodes_{std::move(nodes)}, radius_{radius}
    {
        for (std::size_t i = 0; i < nodes_.size(); ++i) {
            bins_[bin(nodes_[i])].push_back(i);
        }
    }

    [[nodiscard]] std::size_t num_nodes() const { return nodes_.size(); }

    /// N_I(x) = w_I c . p_I, with p_I the basis (1, x_I - x, y_I - y) and M c = (1, 0, 0), where
    /// M is the sum of w_I p_I p_I^T. The offsets are in fractions of the radius.
    [[nodiscard]] Shape shape(const Point& x) const
    {
        Shape at;
        std::vector<Eigen::Vector3d> basis;
        Eigen::Matrix3d moment = Eigen::Matrix3d::Zero();
        const auto [column, row] = bin(x);
        for (int i = column - 1; i <= column + 1; ++i) {
            for (int j = row - 1; j <= row + 1; ++j) {
                const auto found = bins_.find({i, j});
                if (found == bins_.end()) {
                    continue;
                }
                for (const std::size_t node : found->second) {
                    const Point offset = (nodes_[node] - x) / radius_;
                    const double weight = spline(offset.norm());
                    if (weight > 0.0) {
                        basis.emplace_back(1.0, offset.x(), offset.y());
                        moment += weight * basis.back() * basis.back().transpose();
                        at.nodes.push_back(node);
                        at.values.push_back(weight);
                    }
                }
            }
        }
        const Eigen::Vector3d c = moment.ldlt().solve(Eigen::Vector3d::UnitX());
        for (std::size_t i = 0; i < basis.size(); ++i) {
            at.values[i] *= c.dot(basis[i]);
        }
        return at;
    }
};

// ---------------------------------------------------------------------------------------------
//  The discrete problem
// ---------------------------------------------------------------------------------------------

/// The rectangle 0 <= x <= length, -depth/2 <= y <= depth/2.
struct Rectangle {
    double length; // [m]
    double depth;  // [m]

    [[nodiscard]] bool contains(const Point& x) const
    {
        return x.x() >= 0.0 && x.x() <= length && std::abs(x.y()) <= 0.5 * depth;
    }
};

/// A vector at each point of the boundary, and one that also depends on the outward normal.
using PointField = std::function<Point(const Point&)>;
using SideField = std::function<Point(const Point&, const Point&)>;

/// What acts on the boundary, at the load factor 1. A side is either held or loaded.
struct Boundary {
    /// Whether the side of outward normal n is held.
    std::function<bool(const Point&)> held;
    /// Displacement of the held sides at a point [m].
    PointField displacement;
    /// Stress vector of the other sides at a point, given the outward normal [MPa].
    SideField traction;
};

/// An integration zone, with the parts of the discrete equations that do not depend on u.
///
/// With the stress s = (xx, yy, xy) of its material point and the coefficients u_z of its nodes,
/// the zone gives r_z = C s(B u_z) + G u_z - lambda f and K_z = C D B + G. Inside the solid
/// C = area B^T and G is zero. On a held side the terms of Nitsche enter C and G.
struct Zone {
    Point center;               ///< center of the rectangle [m]
    double area;                ///< its area, which is its volume per meter of thickness [m^2]
    std::vector<PetscInt> dofs; ///< unknowns of the nodes that reach the zone
    Eigen::MatrixXd B;          ///< mean strain (xx, yy, engineering xy) [1/m]
    Eigen::MatrixXd C;          ///< force of a stress [m]
    Eigen::MatrixXd G;          ///< stiffness of the held sides [MPa]
    Eigen::VectorXd f;          ///< force of the boundary data [MN/m]
};

/// Components xx, yy and xy of the Voigt order of mat::Solid3D. The other strains are zero.
constexpr std::array<Eigen::Index, 3> in_plane{0, 1, 5};

/// Zone of the given center and size, with two Gauss points on each side.
Zone make_zone(const Cloud& cloud,
               const Rectangle& region,
               const Point& center,
               const Point& size,
               const Eigen::Matrix3d& D0,
               double penalty,
               const Boundary& boundary)
{
    struct Sample {
        Point x, n;
        double weight;
        Shape shape;
    };
    using Rule = gauss::Legendre<2>;
    const std::array<Point, 4> normals{Point{1.0, 0.0}, Point{-1.0, 0.0}, Point{0.0, 1.0},
                                       Point{0.0, -1.0}};
    const Point half = 0.5 * size;

    std::vector<Sample> samples;
    std::map<std::size_t, Eigen::Index> columns; // place of each node in the matrices of the zone
    for (const Point& n : normals) {
        const Point along = Point{-n.y(), n.x()}.cwiseProduct(half);
        for (std::size_t i = 0; i < Rule::num_points; ++i) {
            const Point x = center + n.cwiseProduct(half) + Rule::xi(i)[0] * along;
            samples.push_back({x, n, Rule::weight(i) * along.norm(), cloud.shape(x)});
            for (const std::size_t node : samples.back().shape.nodes) {
                columns.try_emplace(node, std::ssize(columns));
            }
        }
    }

    const Eigen::Index num_dofs = 2 * std::ssize(columns);
    Zone zone{
        .center = center, .area = size.prod(), .dofs = {}, .B = {}, .C = {}, .G = {}, .f = {}};
    zone.dofs.resize(static_cast<std::size_t>(num_dofs));
    for (const auto& [node, column] : columns) {
        zone.dofs[static_cast<std::size_t>(2 * column)] = static_cast<PetscInt>(2 * node);
        zone.dofs[static_cast<std::size_t>(2 * column + 1)] = static_cast<PetscInt>(2 * node + 1);
    }

    // Mean strain: the integral of N_I n over the sides, divided by the area.
    zone.B.setZero(3, num_dofs);
    for (const auto& [x, n, weight, shape] : samples) {
        for (std::size_t i = 0; i < shape.nodes.size(); ++i) {
            const Eigen::Index j = 2 * columns.at(shape.nodes[i]);
            const Point slope = weight * shape.values[i] / zone.area * n;
            zone.B(0, j) += slope.x();
            zone.B(1, j + 1) += slope.y();
            zone.B(2, j) += slope.y();
            zone.B(2, j + 1) += slope.x();
        }
    }

    zone.C = zone.area * zone.B.transpose();
    zone.G.setZero(num_dofs, num_dofs);
    zone.f.setZero(num_dofs);
    for (const auto& [x, n, weight, shape] : samples) {
        if (region.contains(x + 0.5 * n.cwiseProduct(size))) {
            continue; // a side between two zones
        }
        Eigen::MatrixXd N = Eigen::MatrixXd::Zero(2, num_dofs);
        for (std::size_t i = 0; i < shape.nodes.size(); ++i) {
            const Eigen::Index j = 2 * columns.at(shape.nodes[i]);
            N(0, j) = shape.values[i];
            N(1, j + 1) = shape.values[i];
        }
        if (!boundary.held(n)) {
            zone.f += weight * N.transpose() * boundary.traction(x, n);
            continue;
        }
        // Nitsche: minus v . (s n), minus u . (s(v) n) with the initial tangent, and the penalty.
        Eigen::Matrix2Xd T{2, 3};
        T << n.x(), 0.0, n.y(), 0.0, n.y(), n.x();
        const Eigen::MatrixXd dual = penalty * N - T * D0 * zone.B;
        zone.C -= weight * N.transpose() * T;
        zone.G += weight * dual.transpose() * N;
        zone.f += weight * dual.transpose() * boundary.displacement(x);
    }
    return zone;
}

/// A solid in plane strain on a cloud of nodes: a problem for the analyses of the library.
///
/// The unknowns are the two coefficients of each node. The load factor scales the tractions and
/// the prescribed displacements together. The state is in two slots, as in a Model: an evaluation
/// writes the trial one, commit() accepts it with the history of the material points, and revert()
/// discards it.
class Body {
    Cloud cloud_;
    std::vector<Zone> zones_;
    mat::Block<mat::Solid3D> points_; // one material point per zone
    std::vector<double> accepted_;    // [m]
    std::vector<double> trial_;       // [m]
    double load_factor_{0.0};
    double trial_factor_{0.0};

    [[nodiscard]] PetscInt num_unknowns() const { return static_cast<PetscInt>(accepted_.size()); }

    [[nodiscard]] static Eigen::VectorXd gather(const Zone& zone, const std::vector<double>& u)
    {
        Eigen::VectorXd local{std::ssize(zone.dofs)};
        for (Eigen::Index i = 0; i < local.size(); ++i) {
            local[i] = u[static_cast<std::size_t>(zone.dofs[static_cast<std::size_t>(i)])];
        }
        return local;
    }

    [[nodiscard]] static mat::Strain<6> strain(const Zone& zone, const Eigen::VectorXd& u)
    {
        const Eigen::Vector3d mean = zone.B * u;
        return {mean[0], mean[1], 0.0, 0.0, 0.0, mean[2]};
    }

    static void read(petsc::Unknowns u, std::vector<double>& values)
    {
        const PetscScalar* entries = nullptr;
        FALL_N_PETSC_CHECK(VecGetArrayRead(u, &entries));
        std::copy_n(entries, values.size(), values.begin());
        FALL_N_PETSC_CHECK(VecRestoreArrayRead(u, &entries));
    }

    static void add(Vec v, const Zone& zone, const Eigen::VectorXd& values)
    {
        FALL_N_PETSC_CHECK(VecSetValues(v, static_cast<PetscInt>(zone.dofs.size()),
                                        zone.dofs.data(), values.data(), ADD_VALUES));
    }

    static void add(Mat A, const Zone& zone, const Eigen::MatrixXd& values)
    {
        // PETSc reads the entries by rows, so it is given the transpose of a matrix by columns.
        const Eigen::MatrixXd rows = values.transpose();
        const auto size = static_cast<PetscInt>(zone.dofs.size());
        FALL_N_PETSC_CHECK(MatSetValues(A, size, zone.dofs.data(), size, zone.dofs.data(),
                                        rows.data(), ADD_VALUES));
    }

    static void close(Vec v)
    {
        FALL_N_PETSC_CHECK(VecAssemblyBegin(v));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(v));
    }

    static void close(Mat A)
    {
        FALL_N_PETSC_CHECK(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
    }

    /// Stops the evaluation when a law has no solution. The analyses take a DomainError as a step
    /// that failed, and try a smaller one.
    static void require_solved(mat::LawStatus status)
    {
        if (status != mat::LawStatus::solved) {
            throw DomainError{"meshfree_efg: the law has no solution at a zone"};
        }
    }

public:
    /// What a checkpoint keeps: the unknowns, the load factor and the material points.
    struct Kept {
        std::vector<double> unknowns;
        double load_factor;
        mat::Block<mat::Solid3D> points;
    };
    using checkpoint_type = Kept;

    /// \param cloud      nodes with their shape functions
    /// \param region     the solid
    /// \param counts     zones along x and y
    /// \param material   any material of the solid space of the library
    /// \param boundary   what acts on the sides
    Body(Cloud cloud,
         const Rectangle& region,
         const std::array<int, 2>& counts,
         const Material<mat::Solid3D>& material,
         const Boundary& boundary)
        : cloud_{std::move(cloud)},
          zones_{make_zones(cloud_, region, counts, material, boundary)},
          // The host of the points is the list of zones: the source of a graded material would
          // read at.host<std::vector<Zone>>()[at.index()].center.
          points_{material.points(zones_.size(), zones_)},
          accepted_(2 * cloud_.num_nodes(), 0.0),
          trial_(accepted_)
    {
    }

    [[nodiscard]] static std::vector<Zone> make_zones(const Cloud& cloud,
                                                      const Rectangle& region,
                                                      const std::array<int, 2>& counts,
                                                      const Material<mat::Solid3D>& material,
                                                      const Boundary& boundary)
    {
        const Eigen::Matrix3d D0 = material.initial_tangent()(in_plane, in_plane);
        const Point size{region.length / counts[0], region.depth / counts[1]};
        const double penalty = 50.0 * E / size.minCoeff();
        std::vector<Zone> zones;
        for (int j = 0; j < counts[1]; ++j) {
            for (int i = 0; i < counts[0]; ++i) {
                const Point center{(i + 0.5) * size.x(), (j + 0.5) * size.y() - 0.5 * region.depth};
                zones.push_back(make_zone(cloud, region, center, size, D0, penalty, boundary));
            }
        }
        return zones;
    }

    // Vectors and matrices of the unknowns.

    [[nodiscard]] petsc::OwnedUnknowns make_vector() const
    {
        petsc::OwnedUnknowns v;
        FALL_N_PETSC_CHECK(VecCreateSeq(PETSC_COMM_SELF, num_unknowns(), v.ptr()));
        FALL_N_PETSC_CHECK(VecSet(v, 0.0));
        return v;
    }

    /// A zero matrix with an entry for each two unknowns that share a zone.
    [[nodiscard]] petsc::OwnedMat make_matrix() const
    {
        petsc::OwnedMat A;
        FALL_N_PETSC_CHECK(MatCreate(PETSC_COMM_SELF, A.ptr()));
        FALL_N_PETSC_CHECK(
            MatSetSizes(A.get(), num_unknowns(), num_unknowns(), num_unknowns(), num_unknowns()));
        FALL_N_PETSC_CHECK(MatSetType(A.get(), MATSEQAIJ));
        FALL_N_PETSC_CHECK(MatSetUp(A.get()));
        for (const Zone& zone : zones_) {
            const auto size = std::ssize(zone.dofs);
            add(A.get(), zone, Eigen::MatrixXd::Zero(size, size));
        }
        close(A.get());
        return A;
    }

    // Evaluations.

    /// r(u) = f_int(u) - lambda f, at the trial load factor.
    void assemble_residual(petsc::Unknowns u, petsc::Unknowns r)
    {
        set_trial(u);
        FALL_N_PETSC_CHECK(VecSet(r, 0.0));
        for (std::size_t i = 0; i < zones_.size(); ++i) {
            const Zone& zone = zones_[i];
            const Eigen::VectorXd local = gather(zone, trial_);
            mat::Stress<6> stress;
            require_solved(points_.respond(i, strain(zone, local), stress));
            const Eigen::Vector3d s{stress[0], stress[1], stress[5]};
            add(r, zone, zone.C * s + zone.G * local - trial_factor_ * zone.f);
        }
        close(r);
    }

    /// K_T(u), the derivative of the residual.
    void assemble_K_T(petsc::Unknowns u, Mat K_T)
    {
        set_trial(u);
        FALL_N_PETSC_CHECK(MatZeroEntries(K_T));
        for (std::size_t i = 0; i < zones_.size(); ++i) {
            const Zone& zone = zones_[i];
            mat::SpaceTangent<mat::Solid3D> tangent;
            require_solved(points_.linearize(i, strain(zone, gather(zone, trial_)), tangent));
            const Eigen::Matrix3d D_T = tangent(in_plane, in_plane);
            add(K_T, zone, zone.C * D_T * zone.B + zone.G);
        }
        close(K_T);
    }

    /// The stiffness K of the virgin material.
    void assemble_K(Mat K)
    {
        const Eigen::Matrix3d D0 = points_.initial_tangent()(in_plane, in_plane);
        FALL_N_PETSC_CHECK(MatZeroEntries(K));
        for (const Zone& zone : zones_) {
            add(K, zone, zone.C * D0 * zone.B + zone.G);
        }
        close(K);
    }

    // State.

    void set_trial(petsc::Unknowns u) { read(u, trial_); }

    void commit(petsc::Unknowns u)
    {
        set_trial(u);
        for (std::size_t i = 0; i < zones_.size(); ++i) {
            require_solved(points_.commit(i, strain(zones_[i], gather(zones_[i], trial_))));
        }
        accepted_ = trial_;
        load_factor_ = trial_factor_;
    }

    void revert()
    {
        points_.revert();
        trial_ = accepted_;
        trial_factor_ = load_factor_;
    }

    void unknowns(petsc::Unknowns u) const
    {
        PetscScalar* entries = nullptr;
        FALL_N_PETSC_CHECK(VecGetArrayWrite(u, &entries));
        std::ranges::copy(accepted_, entries);
        FALL_N_PETSC_CHECK(VecRestoreArrayWrite(u, &entries));
    }

    [[nodiscard]] checkpoint_type checkpoint() const { return {accepted_, load_factor_, points_}; }

    void restore(const checkpoint_type& kept)
    {
        accepted_ = kept.unknowns;
        load_factor_ = kept.load_factor;
        points_ = kept.points;
        revert();
    }

    // Load.

    void set_load_factor(double lambda) { trial_factor_ = lambda; }
    [[nodiscard]] double load_factor() const { return load_factor_; }
    [[nodiscard]] double trial_load_factor() const { return trial_factor_; }

    void reference_force(petsc::Unknowns f) const
    {
        FALL_N_PETSC_CHECK(VecSet(f, 0.0));
        for (const Zone& zone : zones_) {
            add(f, zone, zone.f);
        }
        close(f);
    }

    // Results, of the accepted state.

    [[nodiscard]] const std::vector<Zone>& zones() const { return zones_; }

    /// Displacement at a point of the solid [m].
    [[nodiscard]] Point displacement(const Point& x) const
    {
        const Shape at = cloud_.shape(x);
        Point u = Point::Zero();
        for (std::size_t i = 0; i < at.nodes.size(); ++i) {
            u.x() += at.values[i] * accepted_[2 * at.nodes[i]];
            u.y() += at.values[i] * accepted_[2 * at.nodes[i] + 1];
        }
        return u;
    }

    /// Stress (xx, yy, xy) of zone i [MPa].
    [[nodiscard]] Eigen::Vector3d stress(std::size_t i) const
    {
        const mat::Stress<6> s = points_.stress(i, strain(zones_[i], gather(zones_[i], accepted_)));
        return {s[0], s[1], s[5]};
    }
};

// What the two analyses ask of a problem.
static_assert(solve::ResidualAssembling<Body> && solve::TangentAssembling<Body>);
static_assert(solve::StiffnessAssembling<Body>);
static_assert(solve::HistoryCommitting<Body> && solve::StateCheckpointing<Body>);
static_assert(solve::LoadScalable<Body>);

// ---------------------------------------------------------------------------------------------
//  The checks
// ---------------------------------------------------------------------------------------------

/// Nodes on a grid of the given spacing over the solid, with the inner ones moved off the grid by
/// up to a fifth of the spacing along each axis.
Cloud make_cloud(const Rectangle& region, double spacing)
{
    const auto nx = static_cast<int>(std::lround(region.length / spacing));
    const auto ny = static_cast<int>(std::lround(region.depth / spacing));
    std::vector<Point> nodes;
    for (int j = 0; j <= ny; ++j) {
        for (int i = 0; i <= nx; ++i) {
            Point shift = Point::Zero();
            if (i > 0 && i < nx && j > 0 && j < ny) {
                shift = 0.2 * spacing *
                        Point{std::sin(7.0 * i + 3.0 * j), std::cos(5.0 * i - 11.0 * j)};
            }
            nodes.push_back(Point{i * spacing, j * spacing - 0.5 * region.depth} + shift);
        }
    }
    return Cloud{std::move(nodes), 2.5 * spacing};
}

/// Two zones per spacing of the nodes along each axis.
std::array<int, 2> zone_counts(const Rectangle& region, double spacing)
{
    return {static_cast<int>(std::lround(2.0 * region.length / spacing)),
            static_cast<int>(std::lround(2.0 * region.depth / spacing))};
}

/// Stress vector on the plane of normal n of a stress (xx, yy, xy).
Point traction_of(const Eigen::Vector3d& s, const Point& n)
{
    return {s[0] * n.x() + s[2] * n.y(), s[2] * n.x() + s[1] * n.y()};
}

/// A linear displacement field, held on the left side and loaded by its tractions on the others.
bool run_patch(const Material<mat::Solid3D>& material)
{
    constexpr double tolerance = 1.0e-10;
    const Rectangle region{2.0, 1.0};
    constexpr double spacing = 0.25;

    Eigen::Matrix2d slope;
    slope << 1.0e-3, 4.0e-4, -2.0e-4, 5.0e-4;
    const Eigen::Vector3d strain{slope(0, 0), slope(1, 1), slope(0, 1) + slope(1, 0)};
    const Eigen::Matrix3d D0 = material.initial_tangent()(in_plane, in_plane);
    const Eigen::Vector3d stress = D0 * strain;

    Body body{make_cloud(region, spacing),
              region,
              zone_counts(region, spacing),
              material,
              {.held = [](const Point& n) { return n.x() < -0.5; },
               .displacement = [&](const Point& x) -> Point { return slope * x; },
               .traction = [&](const Point&, const Point& n) { return traction_of(stress, n); }}};
    LinearAnalysis analysis{body};
    if (!analysis.solve()) {
        return false;
    }

    double field = 0.0, error = 0.0, stress_error = 0.0;
    for (std::size_t i = 0; i < body.zones().size(); ++i) {
        const Point& x = body.zones()[i].center;
        const Point exact = slope * x;
        field = std::max(field, exact.norm());
        error = std::max(error, (body.displacement(x) - exact).norm());
        stress_error = std::max(stress_error, (body.stress(i) - stress).norm());
    }
    error /= field;
    stress_error /= stress.norm();
    const bool passed = error < tolerance && stress_error < tolerance;
    std::println("  patch: largest error of the displacement {:.1e}, of the stress {:.1e} "
                 "(tolerance {:.0e})  {}",
                 error, stress_error, tolerance, passed ? "PASSED" : "FAILED");
    return passed;
}

/// Displacement of the cantilever under the end shear P (Timoshenko and Goodier, Theory of
/// Elasticity). The stress is s_xx = -P (L - x) y / I, s_yy = 0, s_xy = P (D^2/4 - y^2) / (2 I).
Point beam_displacement(const Point& at)
{
    const double x = at.x(), y = at.y(), q = 0.25 * D * D;
    const double factor = P / (6.0 * E_plane * inertia);
    return {-factor * y * ((6.0 * L - 3.0 * x) * x + (2.0 + nu_plane) * (y * y - q)),
            factor * (3.0 * nu_plane * y * y * (L - x) + (4.0 + 5.0 * nu_plane) * q * x +
                      (3.0 * L - x) * x * x)};
}

/// Stress (xx, yy, xy) of the same solution.
Eigen::Vector3d beam_stress(const Point& at)
{
    return {-P * (L - at.x()) * at.y() / inertia, 0.0,
            P * (0.25 * D * D - at.y() * at.y()) / (2.0 * inertia)};
}

/// The cantilever on a cloud of the given spacing. Its end at x = 0 is held at the displacement of
/// the closed form, and the closed-form tractions act on the other three sides.
Body make_beam(double spacing, const Material<mat::Solid3D>& material)
{
    const Rectangle region{L, D};
    return Body{make_cloud(region, spacing),
                region,
                zone_counts(region, spacing),
                material,
                {.held = [](const Point& n) { return n.x() < -0.5; },
                 .displacement = beam_displacement,
                 .traction = [](const Point& x,
                                const Point& n) { return traction_of(beam_stress(x), n); }}};
}

/// The elastic cantilever on three clouds: the error of the field falls with the square of the
/// spacing.
bool run_elastic(const Material<mat::Solid3D>& material)
{
    constexpr double tip_tolerance = 2.0e-3;
    constexpr double least_order = 1.8;
    const Point tip{L, 0.0};
    const double reference = beam_displacement(tip).y();
    std::println("  elastic cantilever: closed-form tip deflection {:.6e} m", reference);

    double tip_error = 0.0, order = 0.0, previous = 0.0;
    for (const int divisions : {4, 8, 16}) {
        Body body = make_beam(D / divisions, material);
        LinearAnalysis analysis{body};
        if (!analysis.solve()) {
            return false;
        }

        double square = 0.0, scale = 0.0;
        for (const Zone& zone : body.zones()) {
            const Point exact = beam_displacement(zone.center);
            square += zone.area * (body.displacement(zone.center) - exact).squaredNorm();
            scale += zone.area * exact.squaredNorm();
        }
        const double error = std::sqrt(square / scale);
        tip_error = std::abs(body.displacement(tip).y() - reference) / reference;
        order = previous > 0.0 ? std::log2(previous / error) : 0.0;
        previous = error;
        std::println(
            "    spacing D/{:<2}  tip {:.6e} m, relative error {:.2e}; field error {:.2e}{}",
            divisions, body.displacement(tip).y(), tip_error, error,
            order > 0.0 ? std::format(", order {:.2f}", order) : "");

        if (divisions == 16) {
            std::ofstream csv{"meshfree_efg.csv"};
            std::println(csv, "x_m,y_m,ux_m,uy_m,ux_reference_m,uy_reference_m,sigma_xx_MPa,"
                              "sigma_xx_reference_MPa");
            for (std::size_t i = 0; i < body.zones().size(); ++i) {
                const Point& x = body.zones()[i].center;
                const Point u = body.displacement(x), exact = beam_displacement(x);
                std::println(csv, "{:.8g},{:.8g},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e}", x.x(),
                             x.y(), u.x(), u.y(), exact.x(), exact.y(), body.stress(i)[0],
                             beam_stress(x)[0]);
            }
        }
    }
    const bool passed = tip_error < tip_tolerance && order > least_order;
    std::println("    tolerance {:.0e} at the tip, order above {}  {}", tip_tolerance, least_order,
                 passed ? "PASSED" : "FAILED");
    return passed;
}

/// The same cantilever with a yield stress, loaded past yield and unloaded. The unloading is
/// elastic, so the tip comes back by the deflection of the elastic body.
bool run_plastic(const Material<mat::Solid3D>& elastic)
{
    constexpr double tolerance = 1.0e-6;
    constexpr double spacing = D / 8;
    const Point tip{L, 0.0};

    Body reference = make_beam(spacing, elastic);
    LinearAnalysis linear{reference};
    if (!linear.solve()) {
        return false;
    }
    const double recoverable = reference.displacement(tip).y();

    const Material steel{
        mat::J2Plasticity<mat::Solid3D>{{.E = E, .nu = nu, .sigma_y = sigma_y, .H = H}}};
    Body body = make_beam(spacing, steel);
    NonlinearAnalysis analysis{body};
    if (!analysis.solve_incremental({.count = 10})) {
        return false;
    }
    const double loaded = body.displacement(tip).y();
    const auto unloading =
        solve::make_control([](double p, auto* problem) { problem->set_load_factor(1.0 - p); });
    if (!analysis.solve_incremental({.count = 5}, unloading, solve::Start::converged)) {
        return false;
    }
    const double permanent = body.displacement(tip).y();

    const double error = std::abs(loaded - permanent - recoverable) / recoverable;
    const bool passed = error < tolerance && permanent > 0.01 * recoverable;
    std::println("  elastoplastic cantilever: tip deflection {:.6e} m under P, {:.6e} m after the "
                 "unloading",
                 loaded, permanent);
    std::println("    recovered {:.6e} m, elastic {:.6e} m, relative difference {:.1e} "
                 "(tolerance {:.0e})  {}",
                 loaded - permanent, recoverable, error, tolerance, passed ? "PASSED" : "FAILED");
    return passed;
}

bool run()
{
    std::println("meshfree_efg: element-free Galerkin in plane strain, E = {} MPa, nu = {}", E, nu);
    const Material elastic{mat::LinearElastic3D{E, nu}};
    const bool patch = run_patch(elastic);
    const bool beam = run_elastic(elastic);
    const bool plastic = run_plastic(elastic);
    std::println("  displacement and stress of the finest cloud in meshfree_efg.csv");
    return patch && beam && plastic;
}

} // namespace

int main()
{
    const petsc::Session session;
    try {
        return run() ? 0 : 1;
    } catch (const std::exception& error) {
        std::println(std::cerr, "meshfree_efg: {}", error.what());
        return 1;
    }
}
