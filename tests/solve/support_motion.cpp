// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The inertia and the damping of an imposed motion, M_fc ü_D + C_fc u̇_D.
//
// A bar whose base moves by u_g(t) is solved in two ways that must agree. In absolute
// displacements the base is prescribed and the mass and the damping that couple it with the
// rest drive the bar with its stiffness. In displacements relative to the base the same motion
// is a uniform base excitation a_g = ü_g, whose load takes the same coupling with the base. The
// difference of the two is the error of the integrator, of second order in the time step,
// whether the pattern gives the velocity and the acceleration of the base, leaves them to be
// derived, or a callable writes the values. The damping is proportional to the stiffness, which
// a rigid motion does not strain.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/ExplicitAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/io/query.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/solve/Damping.hh>
#include <fall_n/solve/capabilities.hh>

namespace {

namespace bc = fall_n::bc;
namespace solve = fall_n::solve;

using SolidModel =
    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>>;
static_assert(solve::detail::StepTimed<SolidModel>);

constexpr double amplitude = 1.0e-3; // of the motion of the base [L]
constexpr double pulse = 40.0;       // frequency of the motion of the base [rad/T]

// The motion of the base starts with zero displacement, velocity and acceleration, so the bar
// starts at rest in both descriptions.
double motion(double t)
{
    return amplitude * (pulse * t - std::sin(pulse * t));
}
double motion_velocity(double t)
{
    return amplitude * pulse * (1.0 - std::cos(pulse * t));
}
double motion_acceleration(double t)
{
    return amplitude * pulse * pulse * std::sin(pulse * t);
}

/// How the motion of the base enters the model.
enum class Drive { excitation, histories, derived, callable };

/// A bar of four cells along z on a base that moves along x.
struct Bar {
    std::pair<fall_n::Domain<3>, fall_n::mesh::BoxGrid> mesh;
    SolidModel model;

    explicit Bar(Drive drive, double beta)
        : mesh{fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                            .height = 1.0,
                                                            .length = 4.0,
                                                            .num_cells_x = 1,
                                                            .num_cells_y = 1,
                                                            .num_cells_z = 4})},
          model{mesh.first, fall_n::mat::LinearElastic3D{2.0e4, 0.2}}
    {
        model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
        model.setup();
        model.set_density(1.0);
        if (beta > 0.0) {
            model.set_damping(solve::Rayleigh{.alpha_M = 0.0, .beta_K = beta});
        }
        bc::Pattern<3> pattern;
        if (drive == Drive::excitation) {
            pattern.add_excitation({.axis = 0, .acceleration = motion_acceleration});
        } else if (drive == Drive::callable) {
            model.set_prescribed_function([this](double t) {
                for (const int i : {0, 1}) {
                    for (const int j : {0, 1}) {
                        model.set_prescribed(node(i, j, 0), 0, motion(t));
                    }
                }
            });
            return;
        } else {
            for (const int i : {0, 1}) {
                for (const int j : {0, 1}) {
                    bc::Prescribed base{.node_id = node(i, j, 0), .dof = 0, .value = motion};
                    if (drive == Drive::histories) {
                        base.velocity = motion_velocity;
                        base.acceleration = motion_acceleration;
                    }
                    pattern.prescribe(base);
                }
            }
        }
        model.set_pattern(pattern);
    }
    [[nodiscard]] std::size_t node(int i, int j, int k) const
    {
        return static_cast<std::size_t>(mesh.second.node_id(i, j, k));
    }
    /// Accepted displacement of the top along the motion of the base [L].
    [[nodiscard]] double top() const
    {
        return fall_n::io::nodal_dof_value(model, model.displacement(), node(0, 0, 4), 0);
    }
};

/// Largest difference of the relative displacement of the top between the two descriptions,
/// over the largest relative displacement.
template <typename Analysis>
double gap(Drive drive, double beta, double dt, int steps)
{
    Bar relative{Drive::excitation, beta};
    Bar absolute{drive, beta};
    Analysis reference{relative.model};
    Analysis moved{absolute.model};
    reference.set_time_step(dt);
    moved.set_time_step(dt);
    double apart = 0.0;
    double largest = 0.0;
    for (int n = 1; n <= steps; ++n) {
        REQUIRE(reference.step());
        REQUIRE(moved.step());
        const double u = relative.top();
        apart = std::max(apart, std::abs(absolute.top() - motion(n * dt) - u));
        largest = std::max(largest, std::abs(u));
    }
    REQUIRE(largest > 0.0);
    return apart / largest;
}

} // namespace

TEST_CASE("a moving base drives a structure as the equivalent base excitation")
{
    using Implicit = fall_n::DynamicAnalysis<SolidModel>;
    constexpr double beta = 2.0e-3;
    constexpr double dt = 2.0 * std::numbers::pi / pulse / 40.0;
    for (const Drive drive : {Drive::histories, Drive::derived, Drive::callable}) {
        CAPTURE(static_cast<int>(drive));
        const double coarse = gap<Implicit>(drive, beta, dt, 60);
        const double fine = gap<Implicit>(drive, beta, 0.5 * dt, 120);
        MESSAGE("drive " << static_cast<int>(drive) << ": relative gaps " << coarse << " and "
                         << fine);
        CHECK(coarse <= 2.0e-2);
        CHECK(coarse / fine >= 3.0); // second order: 4
        CHECK(coarse / fine <= 5.0);
    }
}

TEST_CASE("the explicit analysis takes a base excitation and an imposed motion")
{
    // With its lumped mass no inertia couples the base with the rest, and the stiffness alone
    // carries the motion.
    using Explicit = fall_n::ExplicitAnalysis<SolidModel>;
    Bar bar{Drive::excitation, 0.0};
    Explicit estimate{bar.model};
    const double dt = 0.5 * estimate.critical_time_step();
    const int steps = static_cast<int>(1.5 * 2.0 * std::numbers::pi / pulse / dt);
    const double coarse = gap<Explicit>(Drive::histories, 0.0, dt, steps);
    const double fine = gap<Explicit>(Drive::histories, 0.0, 0.5 * dt, 2 * steps);
    MESSAGE("explicit: relative gaps " << coarse << " and " << fine);
    CHECK(coarse <= 1.0e-2);
    CHECK(coarse / fine >= 3.0);
}

TEST_CASE("a prescribed history derives the rates that it does not give")
{
    const bc::Prescribed plain{.node_id = 0, .dof = 0, .value = [](double t) { return t * t; }};
    CHECK(plain.velocity_at(3.0, 0.1) == doctest::Approx(6.0).epsilon(1.0e-12));
    CHECK(plain.acceleration_at(3.0, 0.1) == doctest::Approx(2.0).epsilon(1.0e-10));
    CHECK(plain.velocity_at(3.0, 0.0) == 0.0);
    CHECK(plain.acceleration_at(3.0, 0.0) == 0.0);

    bc::Prescribed given = plain;
    given.velocity = bc::constant(-1.0);
    given.acceleration = bc::constant(-2.0);
    CHECK(given.velocity_at(3.0, 0.1) == -1.0);
    CHECK(given.acceleration_at(3.0, 0.0) == -2.0);

    const bc::Prescribed still{.node_id = 0, .dof = 0, .value = {}};
    CHECK(still.velocity_at(1.0, 0.1) == 0.0);
    CHECK(still.acceleration_at(1.0, 0.1) == 0.0);
}
