// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// fe2::ConjugateLocal: the anchor shift of the dual operator at face B and the resultants of the
// anchored law on a boundary-reaction local model, the section size that the wrapper needs when
// it reads the local moment itself, and the commit rule in its checkpoint.
//
// The local model is an elastic prism (fe2::ContinuumLocal with an isotropic elastic material of
// Poisson's ratio zero, 27-node hexahedra) driven by two rigid faces. Its face-B resultants are
// linear in the motion of the faces and its condensed tangent is exact, so a first-order shift
// of the resultants is exact up to round-off. Its face-B tangent couples bending with shear,
// D_B(1, 4) ≠ 0, which the affine local model of tests/fe2/conjugate_local.cpp does not.
//
// Units: m, MN, MPa.

#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/fe2/Activation.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/LocalKind.hh>
#include <fall_n/fe2/LocalVariant.hh>
#include <fall_n/fe2/PatchSpec.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/SolveReport.hh>
#include <fall_n/fe2/XfemPatch.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/solve/Steppable.hh>

#include <fall_n/fe2/ConjugateLocal.hh>
#include <fall_n/fe2/AffineLocal.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

using namespace fall_n;

namespace {

using Vector6 = Eigen::Vector<double, 6>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;

constexpr double young = 30000.0;
constexpr double section_width = 0.20;  // along the local z axis of the beam
constexpr double section_height = 0.30; // along the local y axis of the beam
constexpr double span = 0.6;
// EI_y with I_y = h b³ / 12, the integral of z² over the section.
constexpr double bending_stiffness =
    young * section_height * section_width * section_width * section_width / 12.0;

// Silences the monitors of the local solvers, which read the options with the prefix local_;
// PETSc options are global.
struct QuietSolvers {
    QuietSolvers()
    {
        PetscOptionsSetValue(nullptr, "-local_snes_monitor_cancel", "");
        PetscOptionsSetValue(nullptr, "-local_ksp_monitor_cancel", "");
    }
};

// Map from the mid-span strain e to the motion of face B per unit length, q / L = T e.
[[nodiscard]] Matrix6 chord_map(double length)
{
    Matrix6 t = Matrix6::Identity();
    t(3, 2) = 0.5 * length;
    t(4, 1) = -0.5 * length;
    return t;
}

[[nodiscard]] fe2::SectionKinematics fixed_face()
{
    fe2::SectionKinematics kin;
    kin.centroid = Eigen::Vector3d::Zero();
    kin.R = Eigen::Matrix3d::Identity();
    return kin;
}

// Face B of the prism along the global x axis with face A held, moved as the end section of a
// two-node beam with the mid-span strain e.
[[nodiscard]] fe2::SectionKinematics moving_face(const Vector6& strain)
{
    const Vector6 q = span * chord_map(span) * strain;
    fe2::SectionKinematics kin;
    kin.centroid = Eigen::Vector3d{span, 0.0, 0.0};
    kin.R = Eigen::Matrix3d::Identity();
    kin.u_local = Eigen::Vector3d{q[0], q[3], q[4]};
    kin.theta_local = Eigen::Vector3d{q[5], q[1], q[2]};
    return kin;
}

[[nodiscard]] fe2::BeamEnds prism_ends(const Vector6& strain)
{
    fe2::BeamEnds ends;
    ends.element_id = 0;
    ends.point_a = {0.0, 0.0, 0.0};
    ends.point_b = {span, 0.0, 0.0};
    ends.up = {0.0, 1.0, 0.0};
    ends.face_a = fixed_face();
    ends.face_b = moving_face(strain);
    return ends;
}

[[nodiscard]] fe2::ContinuumLocal<> make_prism(fe2::LocalDomain& sub)
{
    mat::LinearElastic3D site{young, 0.0};
    return fe2::ContinuumLocal<>{sub,
                                 fe2::Materials{.concrete = Material<mat::Solid3D>{site}},
                                 {.newton = {.max_iter = 20, .atol = 1.0e-12, .rtol = 1.0e-12},
                                  .first = {.count = 1, .max_bisections = 0},
                                  .tangent = {.mode = fe2::TangentMode::condensed,
                                              .correction = fe2::Correction::none,
                                              .floor = 0.0},
                                  .vtk = {.interval = 0}}};
}

using ConjugatePrism = fe2::ConjugateLocal<fe2::ContinuumLocal<>>;

// What one solve through the wrapper leaves.
struct PrismRun {
    bool converged{false};
    fe2::SectionResponse response{};
    Vector6 resultants{Vector6::Zero()};
    fe2::WorkSample work{};
};

// One solve of the prism through the wrapper, in the order of fe2::Analysis: macro faces,
// macro state, solve, response; then resultants().
[[nodiscard]] PrismRun run_prism(const fe2::ConjugateOptions& options,
                                 const Vector6& strain,
                                 const fe2::SectionState& state)
{
    fe2::Coordinator coordinator;
    coordinator.add(prism_ends(strain));
    coordinator.build(fe2::LocalSpec{.width = section_width,
                                     .height = section_height,
                                     .nx = 2,
                                     .ny = 2,
                                     .nz = 4,
                                     .hex_order = mesh::Hex::hex27});
    ConjugatePrism model{make_prism(coordinator.domains()[0]), options};
    model.set_commit_rule(solve::CommitRule::manual);

    const auto ends = prism_ends(strain);
    model.drive(ends.face_a, ends.face_b);
    model.set_macro_state(state);

    PrismRun out;
    out.converged = model.solve_step(0.0).converged;
    if (out.converged) {
        out.response = model.response(section_width, section_height);
        out.resultants = model.resultants(section_width, section_height);
        out.work = model.work();
    }
    return out;
}

// Bending about y with shear in the same plane.
[[nodiscard]] Vector6 shear_bending_strain()
{
    Vector6 strain = Vector6::Zero();
    strain[1] = 2.0e-3; // κ_y [1/m]
    strain[4] = 5.0e-4; // γ_z [-]
    return strain;
}

[[nodiscard]] fe2::ConjugateOptions anchored_options(fe2::Station station)
{
    fe2::ConjugateOptions options;
    options.downscaling = fe2::Downscaling::dual;
    options.anchor = fe2::DualAnchor::applied_strain;
    options.station = station;
    options.bending_stiffness = bending_stiffness;
    options.width = section_width;
    options.height = section_height;
    return options;
}

// Macro state with the macro strain and resultants whose moment is a fraction of `forces`, so
// that the dual operator imposes a curvature other than the macro one.
[[nodiscard]] fe2::SectionState
macro_state(const Vector6& strain, const Vector6& forces, double moment_fraction)
{
    fe2::SectionState state;
    state.strain = strain;
    state.forces = forces;
    state.forces[1] = moment_fraction * forces[1];
    return state;
}

[[nodiscard]] double relative_gap(double a, double b)
{
    return std::abs(a - b) / std::max(1.0e-300, std::abs(b));
}

// ── Affine wrapped model, for the checks that need no continuum ─────────────────────────────

constexpr double affine_stiffness = 4096.0;

[[nodiscard]] Matrix6 affine_section(double bending)
{
    Vector6 d;
    d << 65536.0, bending, 8192.0, 16384.0, 16384.0, 1024.0;
    return d.asDiagonal();
}

struct Faces {
    fe2::SectionKinematics a{};
    fe2::SectionKinematics b{};
};

// Pure bending about y of a span of length `span`, face A held; the affine model reads the
// sampled curvature of the faces.
[[nodiscard]] Faces bending_faces(double curvature)
{
    Faces faces;
    faces.a.centroid = Eigen::Vector3d::Zero();
    faces.b.centroid = Eigen::Vector3d{span, 0.0, 0.0};
    faces.b.theta_local[1] = curvature * span;
    faces.b.u_local[2] = -0.5 * curvature * span * span;
    faces.a.kappa_y = curvature;
    faces.b.kappa_y = curvature;
    return faces;
}

[[nodiscard]] fe2::SectionState bending_state(double curvature, double moment)
{
    fe2::SectionState state;
    state.strain = Vector6::Zero();
    state.strain[1] = curvature;
    state.forces = Vector6::Zero();
    state.forces[1] = moment;
    return state;
}

using ConjugateAffine = fe2::ConjugateLocal<fe2::AffineLocal>;

[[nodiscard]] fe2::ConjugateOptions incremental_options(int max_solves)
{
    fe2::ConjugateOptions options;
    options.downscaling = fe2::Downscaling::dual;
    options.form = fe2::DualForm::incremental;
    options.max_solves = max_solves;
    options.moment_rtol = 1.0e-12;
    options.bending_stiffness = affine_stiffness;
    return options;
}

// Whether `call` throws a fall_n::Error of kind `kind`.
template <typename Call>
[[nodiscard]] bool throws_kind(Call&& call, ErrorKind kind)
{
    try {
        call();
    } catch (const Error& e) {
        return e.kind() == kind;
    }
    return false;
}

} // namespace

TEST_CASE("the applied-strain anchor at face B hands up the resultants of the macro faces")
{
    const QuietSolvers quiet;
    const Vector6 strain = shear_bending_strain();

    // The kinematic operator solves the prism at the macro faces.
    const auto kinematic = run_prism(fe2::ConjugateOptions{}, strain, fe2::SectionState{});
    REQUIRE(kinematic.converged);
    const Vector6 at_macro_faces = kinematic.response.forces;

    // The dual operator, asked for half the moment, solves it at a remapped face B. The anchor
    // shifts the resultants with the face-B tangent from the remapped faces to the macro ones.
    const auto anchored = run_prism(anchored_options(fe2::Station::face_b), strain,
                                    macro_state(strain, at_macro_faces, 0.5));
    REQUIRE(anchored.converged);
    const auto& work = anchored.work;
    const Matrix6& tangent = anchored.response.tangent;
    const double gap = work.kinematic_curvature - work.applied_curvature;
    MESSAGE("curvature gap " << gap << " 1/m; M_y at the remapped faces " << work.station_forces[1]
                             << ", handed up " << anchored.response.forces[1]
                             << ", at the macro faces " << at_macro_faces[1] << " MN m; V_z "
                             << work.station_forces[4] << ", " << anchored.response.forces[4]
                             << ", " << at_macro_faces[4] << " MN");

    // The remap moved face B, the face-B tangent couples bending with shear, and the local
    // model at the remapped faces gives another moment.
    REQUIRE(std::abs(gap) > 0.1 * std::abs(strain[1]));
    REQUIRE(std::abs(tangent(1, 4)) > 0.1 * std::sqrt(std::abs(tangent(1, 1) * tangent(4, 4))));
    REQUIRE(relative_gap(work.station_forces[1], at_macro_faces[1]) > 1.0e-3);

    // The moment and the shear handed up are those of the macro faces.
    CHECK(relative_gap(anchored.response.forces[1], at_macro_faces[1]) <= 1.0e-10);
    CHECK(relative_gap(anchored.response.forces[4], at_macro_faces[4]) <= 1.0e-10);

    // The shift is the face-B tangent times the face motion the remap took away,
    // (q_B,macro − q_B,applied) / L = gap · [0, 1, 0, 0, −L/2, 0].
    Vector6 face_motion = Vector6::Zero();
    face_motion[1] = gap;
    face_motion[4] = -0.5 * span * gap;
    const Vector6 shift = anchored.response.forces - work.station_forces;
    const Vector6 expected = tangent * face_motion;
    CHECK((shift - expected).norm() <= 1.0e-10 * expected.norm());
}

TEST_CASE("resultants() of the wrapper equal the forces of response() with the applied-strain "
          "anchor")
{
    const QuietSolvers quiet;
    const Vector6 strain = shear_bending_strain();
    const auto kinematic = run_prism(fe2::ConjugateOptions{}, strain, fe2::SectionState{});
    REQUIRE(kinematic.converged);

    for (const auto station : {fe2::Station::face_b, fe2::Station::midspan}) {
        INFO("station " << fe2::to_string(station));
        const auto anchored = run_prism(anchored_options(station), strain,
                                        macro_state(strain, kinematic.response.forces, 0.5));
        REQUIRE(anchored.converged);
        const Vector6& forces = anchored.response.forces;
        // The anchor moved the resultants, and resultants() carries the same shift.
        REQUIRE((forces - anchored.work.station_forces).norm() > 1.0e-6 * forces.norm());
        CHECK((anchored.resultants - forces).norm() <= 1.0e-12 * forces.norm());
    }
}

TEST_CASE("the wrapper does not read the local moment with an unset section size")
{
    const Matrix6 stiffness = affine_section(affine_stiffness);

    // Inner corrections without a section size: a usage error at construction.
    auto options = incremental_options(3);
    const auto build = [&] { ConjugateAffine wrapped{fe2::AffineLocal{0, stiffness}, options}; };
    CHECK(throws_kind(build, ErrorKind::usage));
    options.width = 0.30;
    options.height = 0.30;
    CHECK_NOTHROW(build());

    // One solve per step needs no size at construction. A commit that has to read the moment
    // itself, because no response() followed the solve, is a usage error without one, and
    // leaves the wrapped model uncommitted.
    options = incremental_options(1);
    const auto faces = bending_faces(1.0e-3);
    const auto state = bending_state(1.0e-3, 0.5 * affine_stiffness * 1.0e-3);
    {
        ConjugateAffine wrapped{fe2::AffineLocal{0, stiffness}, options};
        wrapped.set_commit_rule(solve::CommitRule::manual);
        wrapped.drive(faces.a, faces.b);
        wrapped.set_macro_state(state);
        [[maybe_unused]] const auto result = wrapped.solve_step(0.0);
        CHECK(throws_kind([&] { wrapped.commit(); }, ErrorKind::usage));
        CHECK(wrapped.inner().num_commits() == 0);
    }
    // After a response() the commit reads no size.
    {
        ConjugateAffine wrapped{fe2::AffineLocal{0, stiffness}, options};
        wrapped.set_commit_rule(solve::CommitRule::manual);
        wrapped.drive(faces.a, faces.b);
        wrapped.set_macro_state(state);
        [[maybe_unused]] const auto result = wrapped.solve_step(0.0);
        [[maybe_unused]] const auto response = wrapped.response(0.30, 0.30);
        CHECK_NOTHROW(wrapped.commit());
        CHECK(wrapped.inner().num_commits() == 1);
    }
}

TEST_CASE("the commit rule of the wrapper is part of its checkpoint")
{
    // An affine wrapped model of half the reference stiffness: the first solve misses the
    // moment, and the inner corrections restore the wrapped model and apply the commit rule of
    // the wrapper to it again.
    auto options = incremental_options(4);
    options.width = 0.30;
    options.height = 0.30;
    ConjugateAffine wrapped{fe2::AffineLocal{0, affine_section(0.5 * affine_stiffness)}, options};

    wrapped.set_commit_rule(solve::CommitRule::manual);
    const auto checkpoint = wrapped.checkpoint();
    wrapped.set_commit_rule(solve::CommitRule::automatic);
    wrapped.restore(checkpoint);
    CHECK(wrapped.commit_rule() == solve::CommitRule::manual);

    const auto faces = bending_faces(1.0e-3);
    wrapped.drive(faces.a, faces.b);
    wrapped.set_macro_state(bending_state(1.0e-3, affine_stiffness * 1.0e-3));
    [[maybe_unused]] const auto result = wrapped.solve_step(0.0);
    REQUIRE(wrapped.work().num_solves > 1);
    // The restored rule is manual, so no solve committed the wrapped model.
    CHECK(wrapped.inner().num_commits() == 0);

    // A wrapped model whose checkpoint leaves its commit rule out takes the rule of the
    // wrapper's checkpoint on restore.
    const QuietSolvers quiet;
    const Vector6 strain = shear_bending_strain();
    fe2::Coordinator coordinator;
    coordinator.add(prism_ends(strain));
    coordinator.build(fe2::LocalSpec{.width = section_width,
                                     .height = section_height,
                                     .nx = 2,
                                     .ny = 2,
                                     .nz = 4,
                                     .hex_order = mesh::Hex::hex27});
    ConjugatePrism prism{make_prism(coordinator.domains()[0])};
    const auto ends = prism_ends(strain);
    prism.drive(ends.face_a, ends.face_b);
    REQUIRE(prism.solve_step(0.0).converged);

    prism.set_commit_rule(solve::CommitRule::manual);
    const auto prism_checkpoint = prism.checkpoint();
    prism.set_commit_rule(solve::CommitRule::automatic);
    prism.restore(prism_checkpoint);
    CHECK(prism.commit_rule() == solve::CommitRule::manual);
    CHECK(prism.inner().commit_rule() == solve::CommitRule::manual);
}
