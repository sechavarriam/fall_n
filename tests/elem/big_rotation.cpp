// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Corotational cantilever rolled up by an end moment: tip position against the elastica.
//
// A straight cantilever of length L and bending stiffness EI carries a moment M at its free
// end. The exact solution is a circular arc of curvature kappa = M / EI, so the tip sits at
//   x = sin(kappa L) / kappa,   y = (1 - cos(kappa L)) / kappa,
// and at M_full = 2 pi EI / L the beam closes into a full circle with the tip back at the
// root. The arc carries no axial or shear force, so it also solves the extensible,
// shear-deformable beam: EA and GA do not enter. This is the roll-up benchmark of Simo and
// Vu-Quoc (A three-dimensional finite-strain rod model, Part II: computational aspects,
// Comput. Methods Appl. Mech. Engrg. 58, 1986).
//
// The moment grows in equal load steps of 0.025 M_full (9 degrees of tip rotation each)
// through NonlinearAnalysis::solve_incremental, and the tip is compared with the arc at
// M / M_full = 0.25, 0.5 and 1.0, to 0.5 % of L in each coordinate. Twenty two-node
// elements keep the discretization error below 0.08 % of L at any load level: in
// equilibrium the nodes lie on a circle of radius (phi / sin phi) / kappa with
// phi = kappa L / (2 N), so the tip is off by (phi / sin phi - 1) times its distance from
// the root.
//
// Both corotational elem::Beam variants are checked, the 2D one (mat::Timoshenko2D) and
// the 3D one (mat::Timoshenko3D), up to the full circle.

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/solve/Profile.hh>
#include <fall_n/solve/Steppable.hh>

#include "doctest.h"

#include "record.hh"

#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

#include <petsc.h>

namespace {

constexpr double length = 1.0;
constexpr int elements = 20;

// Square section of side L / 10 with EI = 1 and EA L^2 / EI = 1200. The arc does not depend
// on EA or GA; a far more slender section only adds roundoff, through EA times the chord
// stretch, to a residual that is of the order of the applied moment.
constexpr double side = 0.1;
constexpr double young = 1.2e5;
constexpr double shear = young / 2.6; // nu = 0.3
constexpr double area = side * side;
constexpr double inertia = side * side * side * side / 12.0;
constexpr double torsion = 0.1406 * side * side * side * side; // Saint-Venant, square
constexpr double shear_factor = 5.0 / 6.0;
constexpr double stiffness = young * inertia; // EI
constexpr double full_moment = 2.0 * std::numbers::pi * stiffness / length;

// Load steps per M_full and bisection depth of a failed step.
constexpr int steps = 40;
constexpr int bisections = 4;

// Tip coordinates against the arc, absolute, relative to L.
constexpr double tip_tol = 0.005;

constexpr const char* arc_source =
    "exact: circular arc kappa = M / EI (Simo & Vu-Quoc 1986, roll-up benchmark)";

constexpr double missing = std::numeric_limits<double>::quiet_NaN();

struct Tip {
    double x = missing;
    double y = missing;
};

// Tip of the exact arc at M = level * M_full.
Tip arc_tip(double level)
{
    const double kappa = level * full_moment / stiffness;
    return {std::sin(kappa * length) / kappa, (1.0 - std::cos(kappa * length)) / kappa};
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

// Tip positions at the requested load levels (NaN where the solve did not get there) and the
// last load level the solve completed.
struct Run {
    std::vector<Tip> tips;
    double reached = 0.0;
};

// Applies the moment held in the model's force vector (top * M_full) in steps of
// M_full / steps. The lateral DOF is the in-plane deflection of the tip.
//
// Full Newton steps, no line search. The backtracking search of the default profile judges
// a step by ||R||: the linear predictor stretches the rotating chords, so a full step raises
// the axial residual and the search shortens it, although the next Newton step would remove
// the stretch. Tolerances are those of the default profile.
template <typename Solver, typename ModelType>
Run roll_up(ModelType& model, std::size_t lateral, double top, const std::vector<double>& levels)
{
    const auto tip = static_cast<std::size_t>(elements);
    Solver solver{model};
    solver.set_log(fall_n::solve::Trace::off);
    solver.set_profiles({fall_n::solve::Profile::newton_basic()});

    Run run;
    run.tips.assign(levels.size(), Tip{});
    solver.set_step_callback([&](int, double p, const ModelType& state) {
        for (std::size_t k = 0; k < levels.size(); ++k) {
            if (std::abs(p * top - levels[k]) > 1.0e-9)
                continue;
            const auto u = nodal_values(state, tip);
            run.tips[k] = {length + u[0], u[lateral]};
        }
    });
    solver.solve_incremental(
        {.count = static_cast<int>(std::lround(top * steps)), .max_bisections = bisections});
    run.reached = solver.time() * top;
    return run;
}

// Clamped at x = 0, moment about the out-of-plane axis at x = L.
Run run_plane(double top, const std::vector<double>& levels)
{
    using ElementType =
        fall_n::elem::Beam<fall_n::mat::Timoshenko2D, 2, fall_n::kin::beam::Corotational>;
    using ModelType = fall_n::Model<ElementType>;
    using Solver = fall_n::NonlinearAnalysis<ModelType>;

    fall_n::Domain<2> D;
    for (int i = 0; i <= elements; ++i) {
        D.add_node(static_cast<std::size_t>(i), length * i / elements, 0.0);
    }
    for (int e = 0; e < elements; ++e) {
        std::array<PetscInt, 2> conn{e, e + 1};
        // One section point: two would lock in shear under bending.
        D.add_cell<fall_n::mesh::Lagrange<2, 2>>(fall_n::gauss::Legendre<1>{},
                                                 static_cast<std::size_t>(e), conn.data());
    }
    D.build();

    fall_n::mat::TimoshenkoMaterial2D section{
        {.E = young, .G = shear, .A = area, .I = inertia, .k = shear_factor}};
    fall_n::Material<fall_n::mat::Timoshenko2D> material{section, fall_n::mat::ElasticUpdate{}};
    ModelType model{D, material};
    model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();
    model.add_load(static_cast<std::size_t>(elements), 0.0, 0.0, top * full_moment);

    return roll_up<Solver>(model, 1, top, levels);
}

// The same cantilever along x in 3D, bent in the x-z plane by a moment about -y. The
// reference frame of the elements has e2 = y, which stays normal to the bending plane.
Run run_space(double top, const std::vector<double>& levels)
{
    using ElementType =
        fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::Corotational>;
    using ModelType = fall_n::Model<ElementType>;
    using Solver = fall_n::NonlinearAnalysis<ModelType>;

    fall_n::Domain<3> D;
    for (int i = 0; i <= elements; ++i) {
        D.add_node(static_cast<std::size_t>(i), length * i / elements, 0.0, 0.0);
    }
    for (int e = 0; e < elements; ++e) {
        std::array<PetscInt, 2> conn{e, e + 1};
        D.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{},
                                                 static_cast<std::size_t>(e), conn.data());
    }
    D.build();

    fall_n::mat::TimoshenkoMaterial3D section{{.E = young,
                                               .G = shear,
                                               .A = area,
                                               .Iy = inertia,
                                               .Iz = inertia,
                                               .J = torsion,
                                               .ky = shear_factor,
                                               .kz = shear_factor}};
    fall_n::Material<fall_n::mat::Timoshenko3D> material{section, fall_n::mat::ElasticUpdate{}};
    ModelType model{D, material};
    model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();
    model.add_load(static_cast<std::size_t>(elements), 0.0, 0.0, 0.0, 0.0, -top * full_moment, 0.0);

    return roll_up<Solver>(model, 2, top, levels);
}

// Checks and records the tip at every level and the last level reached. The axis names the
// coordinate of the deflection.
void check_run(const std::string& name,
               const char* axis,
               double top,
               const std::vector<double>& levels,
               const Run& run)
{
    // A completed solve ends at the requested level up to rounding of the step sum.
    constexpr double level_tol = 1.0e-9;
    INFO(name << ": last load level reached M / M_full = " << run.reached);
    CHECK(std::abs(run.reached - top) <= level_tol);
    fall_n::test::record({"elem.big_rotation", name + ": load level reached, M / M_full",
                          run.reached, top, level_tol, "requested load level"});

    for (std::size_t k = 0; k < levels.size(); ++k) {
        const Tip arc = arc_tip(levels[k]);
        const Tip& tip = run.tips[k];
        const std::string prefix = std::format("{}, M = {:g} M_full: tip ", name, levels[k]);
        INFO(prefix << "(" << tip.x << ", " << tip.y << "), arc (" << arc.x << ", " << arc.y
                    << ")");
        // NaN (level not reached) fails both checks.
        CHECK(std::abs(tip.x - arc.x) <= tip_tol * length);
        CHECK(std::abs(tip.y - arc.y) <= tip_tol * length);
        fall_n::test::record({"elem.big_rotation", prefix + "x / L", tip.x / length, arc.x / length,
                              tip_tol, arc_source});
        fall_n::test::record({"elem.big_rotation", prefix + axis + " / L", tip.y / length,
                              arc.y / length, tip_tol, arc_source});
    }
}

} // namespace

TEST_CASE("2D corotational cantilever follows the elastica to half a circle")
{
    const std::vector<double> levels{0.25, 0.5};
    check_run("2D corotational beam", "y", 0.5, levels, run_plane(0.5, levels));
}

// The rigid rotation of each chord is continuous past pi, so the cantilever closes.
TEST_CASE("2D corotational cantilever closes into a full circle")
{
    const std::vector<double> levels{1.0};
    check_run("2D corotational beam", "y", 1.0, levels, run_plane(1.0, levels));
}

TEST_CASE("3D corotational cantilever follows the elastica for a moderate rotation")
{
    // M = 0.05 M_full turns the tip by 18 degrees.
    const std::vector<double> levels{0.05};
    check_run("3D corotational beam", "z", 0.05, levels, run_space(0.05, levels));
}

// The nodal rotations are updated incrementally and the deformational rotations are
// logarithms of relative rotations, so the elastica holds up to a full circle.
TEST_CASE("3D corotational cantilever follows the elastica to a full circle")
{
    const std::vector<double> levels{0.25, 0.5, 1.0};
    check_run("3D corotational beam", "z", 1.0, levels, run_space(1.0, levels));
}
