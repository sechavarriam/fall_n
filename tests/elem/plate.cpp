// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Simply supported square plate under uniform pressure: MITC4, MITC9 and MITC16 shells against the
// Navier series of plate theory.
//
// A square plate of side a and thickness t = a / 100 carries a uniform pressure q and is
// simply supported on its four edges. The centre deflection on N x N meshes (N = 4, 8, 16)
// is compared with the Navier double series of Kirchhoff plate theory,
//   w(a/2, a/2) = alpha q a^4 / D,   D = E t^3 / (12 (1 - nu^2)),
// with alpha = 0.00406 for a square plate and nu = 0.3 (Timoshenko and Woinowsky-Krieger,
// Theory of Plates and Shells, 2nd ed., 1959, Ch. 5, Navier solution, Table 8). The test sums
// the series itself, far beyond the three digits of the table.
//
// The shells are Reissner-Mindlin elements. With w and the edge-tangent rotation fixed (hard
// simple support) they converge to the Navier solution of the first-order shear theory,
// which is the Kirchhoff series plus a shear term (Reddy, Theory and Analysis of Elastic
// Plates and Shells, 2nd ed., 2007, Ch. 10). At a / t = 100 that term is 0.05 % of the
// deflection. The 1 % check on the finest mesh uses Kirchhoff, as the plate is thin; the
// error that must decrease under refinement is measured against the shear-deformable
// value, which is the limit of the discretization.
//
// Shear locking: MITC interpolation of the transverse shear is meant to keep a thin plate
// from locking. The coarsest mesh must already be within a few percent of the reference,
// at a / t = 100 and at a / t = 10000; a locking element would be stiffer by a factor of
// order (h / t)^2, that is, its deflection would be off by orders of magnitude.
//
// Mesh and load are symmetric about x = a/2, so the discrete deflection must be too; the
// whole plate is modelled so that this can be checked.
//
// The membrane and bending problems of a flat plate are uncoupled, so the in-plane
// displacements are fixed on the edges only to remove the in-plane rigid motion. The
// drilling rotation is held by the element's own penalty spring.

#include <fall_n/Domain.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/traction.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/geom/LagrangeCell.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>

#include "doctest.h"

#include "check.hh"
#include "record.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

namespace {

constexpr double side = 1.0;
constexpr double young = 1.0e6;
constexpr double poisson = 0.3;
constexpr double pressure = 1.0;

// Shear correction factor of mat::ElasticShellSection (its default).
constexpr double shear_factor = 5.0 / 6.0;

// a / t = 100: thin enough that Kirchhoff theory applies to 0.05 %.
constexpr double thick = side / 100.0;
// a / t = 10000: a locking element would be stiffer by another factor of 10^4.
constexpr double thin = side / 10000.0;

// Alpha for b / a = 1 and nu = 0.3, as printed in Table 8 of Timoshenko and
// Woinowsky-Krieger (three significant digits).
constexpr double table_alpha = 0.00406;

constexpr const char* kirchhoff_source =
    "Navier series, Kirchhoff plate (Timoshenko & Woinowsky-Krieger 1959, Ch. 5, Table 8)";

double rigidity(double t)
{
    return young * t * t * t / (12.0 * (1.0 - poisson * poisson));
}

double shear_stiffness(double t)
{
    return shear_factor * young / (2.0 * (1.0 + poisson)) * t;
}

// Centre value of the Navier series of a simply supported square plate under uniform
// pressure. With q_mn = 16 q / (pi^2 m n) for odd m, n and lambda^2 = (m^2 + n^2) / a^2,
// the first-order shear theory gives the modal amplitude
//   W_mn = q_mn / (D pi^4 lambda^4) + q_mn / (kappa G t pi^2 lambda^2),
// whose first part is the Kirchhoff amplitude. At the centre the modes carry the sign
// sin(m pi / 2) sin(n pi / 2) = (-1)^((m + n) / 2 - 1). Hence
//   w_bending = bending * q a^4 / D,           bending = 16 / pi^6 sum s / (m n (m^2 + n^2)^2)
//   w_shear   = shear * q a^2 / (kappa G t),   shear   = 16 / pi^4 sum s / (m n (m^2 + n^2))
struct Navier {
    double bending = 0.0;
    double shear = 0.0;
};

Navier navier_centre()
{
    // Odd m, n up to 1999. The bending terms fall as k^-6, so the tail is below 1e-15 of
    // the sum; the shear terms alternate in sign and fall as k^-4, so their tail is below
    // 1e-8 of a term that is itself 5e-4 of the deflection.
    constexpr int last = 1999;
    double bending = 0.0;
    double shear = 0.0;
    for (int m = 1; m <= last; m += 2) {
        for (int n = 1; n <= last; n += 2) {
            const double sign = ((m + n) / 2 - 1) % 2 == 0 ? 1.0 : -1.0;
            const double mn = static_cast<double>(m) * n;
            const double sum2 = static_cast<double>(m) * m + static_cast<double>(n) * n;
            bending += sign / (mn * sum2 * sum2);
            shear += sign / (mn * sum2);
        }
    }
    const double pi2 = std::numbers::pi * std::numbers::pi;
    return {16.0 / (pi2 * pi2 * pi2) * bending, 16.0 / (pi2 * pi2) * shear};
}

double kirchhoff_deflection(const Navier& series, double t)
{
    return series.bending * pressure * side * side * side * side / rigidity(t);
}

double mindlin_deflection(const Navier& series, double t)
{
    return kirchhoff_deflection(series, t) +
           series.shear * pressure * side * side / shear_stiffness(t);
}

// Centre deflection, and the largest difference between the deflections of mirror nodes
// (x, y) and (a - x, y) relative to the centre deflection.
struct Deflection {
    double centre = 0.0;
    double asymmetry = 0.0;
};

// The plate on a cells x cells mesh of P-th order MITC shells (P = 1 for MITC4, P = 2 for
// MITC9, P = 3 for MITC16), under hard simple support and consistent nodal loads.
template <typename ElementType, std::size_t P>
Deflection solve_plate(int cells, double t)
{
    using ModelType = fall_n::Model<ElementType>;
    using Solver = fall_n::LinearAnalysis<ModelType>;
    using Conn = std::array<PetscInt, (P + 1) * (P + 1)>;

    REQUIRE(cells % 2 == 0); // a node at the centre
    constexpr int order = static_cast<int>(P);
    constexpr auto ref = fall_n::geom::LagrangeCell<P + 1, P + 1>::reference_nodes;
    const int count = order * cells + 1; // nodes per side
    const double h = side / (order * cells);
    const auto id = [count](int i, int j) { return static_cast<std::size_t>(j * count + i); };

    fall_n::Domain<3> D;
    D.reserve_nodes(static_cast<std::size_t>(count * count));
    for (int j = 0; j < count; ++j) {
        for (int i = 0; i < count; ++i) {
            D.add_node(id(i, j), i * h, j * h, 0.0);
        }
    }
    std::vector<Conn> conns;
    for (int cj = 0; cj < cells; ++cj) {
        for (int ci = 0; ci < cells; ++ci) {
            Conn conn{};
            for (std::size_t a = 0; a < conn.size(); ++a) {
                const int oi = static_cast<int>(std::lround(0.5 * (ref[a].coord(0) + 1.0) * order));
                const int oj = static_cast<int>(std::lround(0.5 * (ref[a].coord(1) + 1.0) * order));
                conn[a] = static_cast<PetscInt>(id(order * ci + oi, order * cj + oj));
            }
            D.template add_cell<fall_n::mesh::Lagrange<3, P + 1, P + 1>>(
                fall_n::gauss::Legendre<P + 1, P + 1>{}, conns.size(), conn.data());
            conns.push_back(conn);
        }
    }
    D.build();

    fall_n::mat::MindlinShellMaterial section{{.E = young, .nu = poisson, .t = t}};
    fall_n::Material<fall_n::mat::Shell3D> material{section, fall_n::mat::ElasticUpdate{}};
    ModelType model{D, material};

    // Hard simple support: w and the slope along the edge vanish. The rotations act through
    // beta = theta x e3, so theta_x carries the slope along an edge x = const and theta_y
    // the slope along an edge y = const.
    const auto on_edge = [count](int k) { return k == 0 || k == count - 1; };
    for (int j = 0; j < count; ++j) {
        for (int i = 0; i < count; ++i) {
            if (!on_edge(i) && !on_edge(j))
                continue;
            const std::size_t node = id(i, j);
            model.prescribe(node, 0);
            model.prescribe(node, 1);
            model.prescribe(node, 2);
            if (on_edge(i))
                model.prescribe(node, 3);
            if (on_edge(j))
                model.prescribe(node, 4);
        }
    }
    model.setup();

    // Consistent nodal forces f_I = integral of N_I q over each element; the Gauss rule of
    // the element geometry integrates N_I exactly.
    std::vector<double> load(static_cast<std::size_t>(count * count), 0.0);
    for (std::size_t e = 0; e < conns.size(); ++e) {
        const Eigen::VectorXd f = fall_n::bc::detail::integrate_traction(
            D.cell(e), std::array<double, 3>{0.0, 0.0, pressure});
        for (std::size_t a = 0; a < conns[e].size(); ++a) {
            load[static_cast<std::size_t>(conns[e][a])] += f[static_cast<Eigen::Index>(3 * a + 2)];
        }
    }
    double total = 0.0;
    for (int j = 0; j < count; ++j) {
        for (int i = 0; i < count; ++i) {
            const std::size_t node = id(i, j);
            total += load[node];
            // Edge loads go straight into the supports.
            if (on_edge(i) || on_edge(j))
                continue;
            model.add_load(node, 0.0, 0.0, load[node], 0.0, 0.0, 0.0);
        }
    }
    CHECK_NEAR(total, pressure * side * side, 1.0e-12);

    Solver solver{model};
    REQUIRE(solver.solve());

    std::vector<double> w(static_cast<std::size_t>(count * count));
    const PetscScalar* values = nullptr;
    VecGetArrayRead(model.displacement(), &values);
    for (std::size_t node = 0; node < w.size(); ++node) {
        w[node] = static_cast<double>(values[model.domain().node(node).dofs()[2]]);
    }
    VecRestoreArrayRead(model.displacement(), &values);

    Deflection out;
    out.centre = w[id(count / 2, count / 2)];
    for (int j = 0; j < count; ++j) {
        for (int i = 0; i < count; ++i) {
            const double gap = std::abs(w[id(i, j)] - w[id(count - 1 - i, j)]);
            out.asymmetry = std::max(out.asymmetry, gap / std::abs(out.centre));
        }
    }
    return out;
}

// Coarse-mesh bound for "no locking": two to four elements per half span of a MITC mesh
// are a few percent off; a locking mesh is off by orders of magnitude.
constexpr double lock_tol = 0.05;
// Finest mesh against Kirchhoff, as required of the release verification.
constexpr double fine_tol = 0.01;
// Mirror symmetry is exact for the discrete problem; only the rounding of assembly and of
// the direct solve remains, far below this bound for a few thousand unknowns.
constexpr double mirror_tol = 1.0e-9;

template <typename ElementType, std::size_t P>
void run_refinement(const char* name)
{
    const Navier series = navier_centre();
    const double kirchhoff = kirchhoff_deflection(series, thick);
    const double mindlin = mindlin_deflection(series, thick);

    constexpr std::array<int, 3> meshes{4, 8, 16};
    std::array<double, meshes.size()> error{};
    for (std::size_t k = 0; k < meshes.size(); ++k) {
        const int cells = meshes[k];
        const double w = solve_plate<ElementType, P>(cells, thick).centre;
        const double ratio = w / kirchhoff;
        error[k] = std::abs(w - mindlin) / mindlin;
        const bool finest = k + 1 == meshes.size();
        const double tol = finest ? fine_tol : lock_tol;

        const std::string quantity = std::string{name} + " " + std::to_string(cells) + "x" +
                                     std::to_string(cells) +
                                     " centre deflection over Kirchhoff, a/t = 100";
        INFO(quantity << ": " << ratio << ", error against the shear-deformable value "
                      << error[k]);
        CHECK(std::abs(ratio - 1.0) <= tol);
        fall_n::test::record({"elem.plate", quantity, ratio, 1.0, tol, kirchhoff_source});
    }

    // The error against the limit of the discretization falls with every refinement.
    for (std::size_t k = 1; k < meshes.size(); ++k) {
        INFO(std::string{name} << ": error " << error[k - 1] << " on " << meshes[k - 1] << "x"
                               << meshes[k - 1] << ", " << error[k] << " on " << meshes[k] << "x"
                               << meshes[k]);
        CHECK(error[k] < error[k - 1]);
    }
}

template <typename ElementType, std::size_t P>
void run_thin(const char* name)
{
    const Navier series = navier_centre();
    const double kirchhoff = kirchhoff_deflection(series, thin);
    const double ratio = solve_plate<ElementType, P>(4, thin).centre / kirchhoff;

    const std::string quantity =
        std::string{name} + " 4x4 centre deflection over Kirchhoff, a/t = 10000";
    INFO(quantity << ": " << ratio);
    CHECK(std::abs(ratio - 1.0) <= lock_tol);
    fall_n::test::record({"elem.plate", quantity, ratio, 1.0, lock_tol, kirchhoff_source});
}

template <typename ElementType, std::size_t P>
void run_mirror(const char* name)
{
    const double asymmetry = solve_plate<ElementType, P>(8, thick).asymmetry;
    const std::string quantity =
        std::string{name} + " 8x8 mirror asymmetry of w over the centre deflection, a/t = 100";
    INFO(quantity << ": " << asymmetry);
    CHECK(asymmetry <= mirror_tol);
    fall_n::test::record(
        {"elem.plate", quantity, asymmetry, 0.0, mirror_tol, "exact: symmetric mesh and load"});
}

} // namespace

TEST_CASE("Navier series reproduces the tabulated deflection coefficient of a square plate")
{
    const Navier series = navier_centre();
    // Table 8 rounds alpha to three significant digits: half a unit in the last place.
    constexpr double tol = 0.5e-5;
    INFO("alpha = " << series.bending);
    CHECK(std::abs(series.bending - table_alpha) <= tol);
    fall_n::test::record({"elem.plate", "alpha of the Navier series, square plate", series.bending,
                          table_alpha, tol, "Timoshenko & Woinowsky-Krieger 1959, Ch. 5, Table 8"});
}

// bc::apply_traction on shell nodes, which carry six DOFs: the traction loads the
// three translations of each node with the consistent forces f_I = integral of N_I t dA,
// and the rotations stay unloaded. The nodal forces of a uniform pressure q on the plate
// add up to q times its area.
TEST_CASE("surface traction on six-DOF shell nodes loads only the translations")
{
    using ModelType = fall_n::Model<fall_n::elem::MITC4<>>;
    constexpr int cells = 2;
    constexpr int count = cells + 1;
    constexpr auto ref = fall_n::geom::LagrangeCell<2, 2>::reference_nodes;
    const double h = side / cells;
    const auto id = [](int i, int j) { return static_cast<std::size_t>(j * count + i); };

    fall_n::Domain<3> D;
    D.reserve_nodes(static_cast<std::size_t>(count * count));
    for (int j = 0; j < count; ++j)
        for (int i = 0; i < count; ++i)
            D.add_node(id(i, j), i * h, j * h, 0.0);
    for (int cj = 0; cj < cells; ++cj) {
        for (int ci = 0; ci < cells; ++ci) {
            std::array<PetscInt, 4> conn{};
            for (std::size_t a = 0; a < conn.size(); ++a) {
                const int oi = static_cast<int>(std::lround(0.5 * (ref[a].coord(0) + 1.0)));
                const int oj = static_cast<int>(std::lround(0.5 * (ref[a].coord(1) + 1.0)));
                conn[a] = static_cast<PetscInt>(id(ci + oi, cj + oj));
            }
            D.template add_cell<fall_n::mesh::Lagrange<3, 2, 2>>(
                fall_n::gauss::Legendre<2, 2>{}, static_cast<std::size_t>(cj * cells + ci),
                conn.data());
        }
    }
    D.build();
    fall_n::mat::MindlinShellMaterial section{{.E = young, .nu = poisson, .t = thick}};
    fall_n::Material<fall_n::mat::Shell3D> material{section, fall_n::mat::ElasticUpdate{}};
    ModelType model{D, material};
    model.setup();
    REQUIRE(D.node(0).dofs().size() == 6);

    fall_n::bc::apply_traction<3>(D.cells(), std::array<double, 3>{0.0, 0.0, pressure},
                                  model.loads());

    std::vector<double> expected(static_cast<std::size_t>(count * count), 0.0);
    for (std::size_t e = 0; e < D.num_cells(); ++e) {
        const Eigen::VectorXd f = fall_n::bc::detail::integrate_traction(
            D.cell(e), std::array<double, 3>{0.0, 0.0, pressure});
        for (std::size_t a = 0; a < D.cell(e).num_nodes(); ++a)
            expected[static_cast<std::size_t>(D.cell(e).node_id(a))] +=
                f[static_cast<Eigen::Index>(3 * a + 2)];
    }

    const PetscScalar* values = nullptr;
    VecGetArrayRead(model.loads(), &values);
    double total = 0.0, worst_w = 0.0, worst_other = 0.0;
    for (std::size_t node = 0; node < expected.size(); ++node) {
        const auto dofs = D.node(node).dofs();
        const double fz = static_cast<double>(values[dofs[2]]);
        total += fz;
        worst_w = std::max(worst_w, std::abs(fz - expected[node]));
        for (const std::size_t k : {0, 1, 3, 4, 5})
            worst_other = std::max(worst_other, std::abs(static_cast<double>(values[dofs[k]])));
    }
    VecRestoreArrayRead(model.loads(), &values);
    CHECK_NEAR(total, pressure * side * side, 1.0e-12);
    CHECK(worst_w < 1.0e-14);
    CHECK(worst_other == 0.0);
}

TEST_CASE("MITC4 simply supported plate converges to the Navier solution without locking")
{
    run_refinement<fall_n::elem::MITC4<>, 1>("MITC4");
}

TEST_CASE("MITC9 simply supported plate converges to the Navier solution without locking")
{
    run_refinement<fall_n::elem::MITC9<>, 2>("MITC9");
}

TEST_CASE("MITC4 and MITC9 coarse meshes do not lock on a very thin plate")
{
    run_thin<fall_n::elem::MITC4<>, 1>("MITC4");
    run_thin<fall_n::elem::MITC9<>, 2>("MITC9");
}

TEST_CASE("MITC4 plate deflection is mirror-symmetric")
{
    run_mirror<fall_n::elem::MITC4<>, 1>("MITC4");
}

// The MITC9 assumed shear interpolates each component at six tying points; with the
// weights indexed like the tying points the element is symmetric under reflections.
TEST_CASE("MITC9 plate deflection is mirror-symmetric")
{
    run_mirror<fall_n::elem::MITC9<>, 2>("MITC9");
}

TEST_CASE("MITC16 simply supported plate converges to the Navier solution without locking")
{
    run_refinement<fall_n::elem::MITC16<>, 3>("MITC16");
}

TEST_CASE("MITC16 coarse mesh does not lock on a very thin plate")
{
    run_thin<fall_n::elem::MITC16<>, 3>("MITC16");
}

TEST_CASE("MITC16 plate deflection is mirror-symmetric")
{
    run_mirror<fall_n::elem::MITC16<>, 3>("MITC16");
}
