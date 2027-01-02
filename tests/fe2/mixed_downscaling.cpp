// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// fe2::Downscaling::mixed of fe2::ConjugateLocal: the macro axial force and shear forces are
// controlled through the translations of face B while its rotations stay the macro ones.
//
// Most cases wrap fe2::AffineLocal, whose section law S(e) = D e is known: the wrapper must
// find the chord strains ε₀, γ_y and γ_z at which N, V_y and V_z equal the macro values, with
// the curvatures left as the macro faces give them. The law couples the axial force with a
// shear force and with a curvature, so one secant per translation does not solve it in one
// move. A stub that reports one chosen solve as not converged checks that such a correction is
// undone and does not fail the step. The last case wraps an elastic prism
// (fe2::ContinuumLocal) whose face B stays rigid only along the shear direction.
//
// Units: m, MN, MPa.

#include <fall_n/fe2/ConjugateLocal.hh>

#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/fe2/AffineLocal.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/ContinuumLocalOptions.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/solve/Steppable.hh>

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <utility>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

using namespace fall_n;

namespace {

using Vector6 = Eigen::Vector<double, 6>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;

constexpr double span_length = 0.25;
constexpr double axial_stiffness = 3600.0; // EA
constexpr double shear_stiffness = 1200.0; // GA_s
constexpr double bending_stiffness = 30.0; // EI
constexpr double width = 0.3;
constexpr double height = 0.4;

// Section law of the affine model: the elastic diagonal with the axial force coupled to V_z
// and to κ_y, as in a section whose neutral axis has left the centroid.
[[nodiscard]] Matrix6 section_tangent()
{
    Matrix6 d = Matrix6::Zero();
    d(0, 0) = axial_stiffness;
    d(1, 1) = bending_stiffness;
    d(2, 2) = 1.5 * bending_stiffness;
    d(3, 3) = shear_stiffness;
    d(4, 4) = 0.8 * shear_stiffness;
    d(5, 5) = 10.0;
    d(0, 4) = d(4, 0) = 300.0;
    d(0, 1) = d(1, 0) = 40.0;
    return d;
}

// Macro faces of a span with the generalized strain e, face A at rest: the faces carry the
// sampled strain, which is what the affine model reads, and the section planes of a two-node
// beam with that strain.
struct Faces {
    fe2::SectionKinematics a{};
    fe2::SectionKinematics b{};
};

[[nodiscard]] Faces faces_at(const Vector6& strain)
{
    Faces faces;
    faces.a.centroid = Eigen::Vector3d::Zero();
    faces.b.centroid = Eigen::Vector3d{span_length, 0.0, 0.0};
    for (fe2::SectionKinematics* face : {&faces.a, &faces.b}) {
        face->eps_0 = strain[0];
        face->kappa_y = strain[1];
        face->kappa_z = strain[2];
        face->gamma_y = strain[3];
        face->gamma_z = strain[4];
        face->twist = strain[5];
    }
    const double l = span_length;
    faces.b.theta_local = Eigen::Vector3d{strain[5] * l, strain[1] * l, strain[2] * l};
    faces.b.u_local = Eigen::Vector3d{strain[0] * l, (strain[3] + 0.5 * strain[2] * l) * l,
                                      (strain[4] - 0.5 * strain[1] * l) * l};
    return faces;
}

[[nodiscard]] fe2::ConjugateOptions mixed_options()
{
    fe2::ConjugateOptions options;
    options.downscaling = fe2::Downscaling::mixed;
    options.width = width;
    options.height = height;
    // References off the true stiffnesses, so that the secants have to be measured.
    options.mixed.axial_stiffness = 2.0 * axial_stiffness;
    options.mixed.shear_stiffness = 0.5 * shear_stiffness;
    options.mixed.force_rtol = 1.0e-6;
    options.mixed.max_solves = 40;
    return options;
}

using MixedAffine = fe2::ConjugateLocal<fe2::AffineLocal>;

[[nodiscard]] MixedAffine make_mixed(const fe2::ConjugateOptions& options = mixed_options())
{
    return MixedAffine{fe2::AffineLocal{0, section_tangent()}, options};
}

// Macro strain of the cases: axial shortening, bending about y and shear in the same plane.
[[nodiscard]] Vector6 macro_strain()
{
    Vector6 strain = Vector6::Zero();
    strain[0] = -2.0e-4;
    strain[1] = 3.0e-3;
    strain[4] = 4.0e-4;
    return strain;
}

[[nodiscard]] fe2::SectionState macro_state(const Vector6& strain, double n, double vy, double vz)
{
    fe2::SectionState state;
    state.strain = strain;
    state.forces[0] = n;
    state.forces[3] = vy;
    state.forces[4] = vz;
    return state;
}

// Drives, hands the state down and solves, in the order of fe2::Analysis.
template <typename Model>
[[nodiscard]] bool run_step(Model& model, const Vector6& strain, const fe2::SectionState& state)
{
    const auto faces = faces_at(strain);
    model.drive(faces.a, faces.b);
    model.set_macro_state(state);
    return model.solve_step(0.0).converged;
}

[[nodiscard]] double largest_defect(const Vector6& forces, const fe2::SectionState& state)
{
    return std::max({std::abs(forces[0] - state.forces[0]), std::abs(forces[3] - state.forces[3]),
                     std::abs(forces[4] - state.forces[4])});
}

template <typename Action>
[[nodiscard]] bool throws_kind(ErrorKind kind, Action&& action)
{
    try {
        std::forward<Action>(action)();
    } catch (const Error& error) {
        return error.kind() == kind;
    }
    return false;
}

// Affine model that also takes interior kinematics, as a model in layers mode does.
struct LayeredAffine : fe2::AffineLocal {
    using fe2::AffineLocal::AffineLocal;
    void drive_profile(std::span<const fe2::SectionKinematics> kins)
    {
        drive(kins.front(), kins.back());
    }
};

// Affine model that reports one chosen solve as not converged. It still evaluates its law at
// the drive of that solve, as a solver that stops part of the way leaves its state away from
// the one it started from. The count of solves is not part of its checkpoint.
struct RefusingAffine : fe2::AffineLocal {
    using fe2::AffineLocal::AffineLocal;

    int num_calls{0};
    int refused_call{0}; // solve to refuse, counted from 1; 0 refuses none

    [[nodiscard]] fe2::AffineReport solve_step(double time)
    {
        auto report = fe2::AffineLocal::solve_step(time);
        ++num_calls;
        if (num_calls == refused_call) {
            report.converged = false;
        }
        return report;
    }
};

using MixedRefusing = fe2::ConjugateLocal<RefusingAffine>;

[[nodiscard]] MixedRefusing make_refusing(int refused_call)
{
    RefusingAffine inner{0, section_tangent()};
    inner.refused_call = refused_call;
    return MixedRefusing{std::move(inner), mixed_options()};
}

// Silences the monitors of the local solvers, which read the options with the prefix local_;
// PETSc options are global.
struct QuietSolvers {
    QuietSolvers()
    {
        PetscOptionsSetValue(nullptr, "-local_snes_monitor_cancel", "");
        PetscOptionsSetValue(nullptr, "-local_ksp_monitor_cancel", "");
    }
};

} // namespace

TEST_CASE("the label table knows the mixed operator")
{
    CHECK(to_string(fe2::Downscaling::mixed) == "mixed");
    CHECK(labels(fe2::Downscaling{}).size() == 3);
}

TEST_CASE("the constructor checks the controls of the mixed operator")
{
    const auto build = [](const fe2::ConjugateOptions& options) {
        return [options] { (void)make_mixed(options); };
    };

    auto options = mixed_options();
    CHECK_NOTHROW(build(options)());

    options.mixed.axial_stiffness = 0.0;
    CHECK(throws_kind(ErrorKind::input, build(options)));
    options = mixed_options();
    options.mixed.shear_stiffness = -1.0;
    CHECK(throws_kind(ErrorKind::input, build(options)));
    options = mixed_options();
    options.mixed.max_solves = 0;
    CHECK(throws_kind(ErrorKind::input, build(options)));
    for (const double floor : {-0.1, std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity()}) {
        options = mixed_options();
        options.mixed.scale_floor = floor;
        CHECK(throws_kind(ErrorKind::input, build(options)));
    }
    options = mixed_options();
    options.height = 0.0;
    CHECK(throws_kind(ErrorKind::usage, build(options)));

    // The controls are read in the mixed operator only.
    fe2::ConjugateOptions kinematic;
    CHECK_NOTHROW((void)MixedAffine{fe2::AffineLocal{0, section_tangent()}, kinematic});
}

TEST_CASE("the mixed operator needs the macro faces, the macro state and a span")
{
    const Vector6 strain = macro_strain();
    const auto faces = faces_at(strain);
    const auto state = macro_state(strain, -0.5, 0.0, 0.3);

    auto model = make_mixed();
    CHECK(throws_kind(ErrorKind::usage, [&] { (void)model.solve_step(0.0); }));
    model.drive(faces.a, faces.b);
    CHECK(throws_kind(ErrorKind::usage, [&] { (void)model.solve_step(0.0); }));
    model.set_macro_state(state);
    CHECK_NOTHROW((void)model.solve_step(0.0));

    auto flat = make_mixed();
    flat.drive(faces.a, faces.a);
    flat.set_macro_state(state);
    CHECK(throws_kind(ErrorKind::usage, [&] { (void)flat.solve_step(0.0); }));
}

TEST_CASE("the forces of the wrapped model reach the macro ones and the rotations stay")
{
    const Matrix6 d = section_tangent();
    const Vector6 strain = macro_strain();
    const Vector6 kinematic_forces = d * strain;
    // Macro forces away from those of the wrapped model at the macro strain.
    const auto state =
        macro_state(strain, 0.6 * kinematic_forces[0], 0.05, 1.4 * kinematic_forces[4]);

    auto model = make_mixed();
    REQUIRE(run_step(model, strain, state));

    const Vector6 forces = model.resultants(width, height);
    const double scale =
        std::max({std::abs(state.forces[0]), std::abs(state.forces[3]), std::abs(state.forces[4])});
    const double tolerance = model.options().mixed.force_rtol * scale;
    CHECK_MESSAGE(largest_defect(forces, state) <= tolerance,
                  "defect " << largest_defect(forces, state) << " against " << tolerance);
    CHECK(largest_defect(kinematic_forces, state) > 1.0e3 * tolerance);

    const auto& work = model.work();
    CHECK(work.num_solves > 2);
    CHECK(work.num_solves <= model.options().mixed.max_solves);
    CHECK(work.force_defect.cwiseAbs().maxCoeff() <= tolerance);

    // Face B keeps the macro rotations; only its translations moved, by the offset.
    const auto faces = faces_at(strain);
    const Vector6 macro_dofs = fe2::face_dofs(faces.b);
    const Eigen::Vector3d offset = model.face_offset();
    CHECK(work.face_b_dofs[1] == macro_dofs[1]);
    CHECK(work.face_b_dofs[2] == macro_dofs[2]);
    CHECK(work.face_b_dofs[5] == macro_dofs[5]);
    CHECK(work.face_b_dofs[0] == doctest::Approx(macro_dofs[0] + offset[0]).epsilon(1.0e-14));
    CHECK(work.face_b_dofs[3] == doctest::Approx(macro_dofs[3] + offset[1]).epsilon(1.0e-14));
    CHECK(work.face_b_dofs[4] == doctest::Approx(macro_dofs[4] + offset[2]).epsilon(1.0e-14));
    CHECK(work.face_a_dofs.norm() == 0.0);
    CHECK(work.applied_curvature == work.kinematic_curvature);
    CHECK(offset.norm() > 0.0);

    // The wrapped model was solved at the macro strain plus the chord strains of the offset,
    // and its moments are those of the law there.
    Vector6 applied = strain;
    applied[0] += offset[0] / span_length;
    applied[3] += offset[1] / span_length;
    applied[4] += offset[2] / span_length;
    CHECK((forces - d * applied).norm() <= 1.0e-12 * forces.norm());

    // The response handed up is that of the wrapped model at the translated faces.
    const auto response = model.response(width, height);
    CHECK((response.forces - forces).norm() == 0.0);
    CHECK((response.tangent - d).norm() == 0.0);
}

TEST_CASE("the scale floor gives a small shear force a tolerance of its own")
{
    // An axial force twenty times the shear forces, of which V_y is zero.
    const Vector6 strain = macro_strain();
    const auto state = macro_state(strain, -0.60, 0.0, 0.03);
    const auto solve = [&](double scale_floor) {
        auto options = mixed_options();
        options.mixed.force_rtol = 1.0e-2;
        options.mixed.scale_floor = scale_floor;
        auto model = make_mixed(options);
        REQUIRE(run_step(model, strain, state));
        REQUIRE(model.work().num_solves < options.mixed.max_solves);
        return model.work();
    };

    // By default the axial force is the scale of the three.
    CHECK(fe2::MixedOptions{}.scale_floor == 1.0);
    const auto common = solve(1.0);
    CHECK(common.force_defect.cwiseAbs().maxCoeff() <= 1.0e-2 * 0.60);

    // Each force to its own scale: V_z is above the floor of 0.01 · 0.60 and V_y is on it.
    const auto own = solve(0.01);
    CHECK(std::abs(own.force_defect[0]) <= 1.0e-2 * 0.60);
    CHECK(std::abs(own.force_defect[1]) <= 1.0e-2 * 0.01 * 0.60);
    CHECK(std::abs(own.force_defect[2]) <= 1.0e-2 * 0.03);
    MESSAGE("V_z defect " << common.force_defect[2] << " after " << common.num_solves << " solves, "
                          << own.force_defect[2] << " after " << own.num_solves);
    CHECK(own.num_solves >= common.num_solves);
}

TEST_CASE("the offset is kept across steps, committed and restored")
{
    const Matrix6 d = section_tangent();
    const Vector6 strain = macro_strain();
    const Vector6 kinematic_forces = d * strain;
    const auto state =
        macro_state(strain, 0.6 * kinematic_forces[0], 0.05, 1.4 * kinematic_forces[4]);

    auto model = make_mixed();
    model.set_commit_rule(solve::CommitRule::manual);
    const auto start = model.checkpoint();
    CHECK(model.face_offset().norm() == 0.0);

    REQUIRE(run_step(model, strain, state));
    const Eigen::Vector3d found = model.face_offset();
    CHECK(found.norm() > 0.0);

    // A reverted trial leaves the translation of the last commit, here none.
    model.revert();
    CHECK(model.face_offset().norm() == 0.0);

    REQUIRE(run_step(model, strain, state));
    model.commit();
    const Eigen::Vector3d accepted = model.face_offset();
    CHECK((accepted - found).norm() <= 1.0e-12 * found.norm());

    // The next step starts from the accepted translation: the same state needs no correction.
    REQUIRE(run_step(model, strain, state));
    CHECK(model.work().num_solves == 1);
    CHECK((model.face_offset() - accepted).norm() == 0.0);
    model.revert();
    CHECK((model.face_offset() - accepted).norm() == 0.0);

    const auto later = model.checkpoint();
    model.restore(start);
    CHECK(model.face_offset().norm() == 0.0);
    model.restore(later);
    CHECK((model.face_offset() - accepted).norm() == 0.0);
}

TEST_CASE("the mixed operator follows the macro forces through a reversal")
{
    const Vector6 base = macro_strain();
    auto model = make_mixed();
    const double rtol = model.options().mixed.force_rtol;

    // Macro shear and axial force that cross zero and change sign while the strain cycles.
    const std::array<double, 9> factors{0.25, 0.6, 1.0, 0.5, 0.0, -0.4, -1.0, -0.3, 0.2};
    double scale = 0.0;
    for (const double factor : factors) {
        const Vector6 strain = factor * base;
        const auto state = macro_state(strain, 0.45 * factor, -0.02 * factor, 0.30 * factor);
        scale = std::max({scale, std::abs(state.forces[0]), std::abs(state.forces[4])});

        REQUIRE(run_step(model, strain, state));
        const Vector6 forces = model.resultants(width, height);
        CHECK_MESSAGE(largest_defect(forces, state) <= rtol * scale,
                      "factor " << factor << ": defect " << largest_defect(forces, state)
                                << " after " << model.work().num_solves << " solves");
        CHECK(model.work().num_solves < model.options().mixed.max_solves);
        model.commit();
    }
}

TEST_CASE("a correction that does not converge is undone and the step stands")
{
    const Matrix6 d = section_tangent();
    const Vector6 strain = macro_strain();
    const Vector6 kinematic_forces = d * strain;
    const auto state =
        macro_state(strain, 0.6 * kinematic_forces[0], 0.05, 1.4 * kinematic_forces[4]);
    const double tolerance = mixed_options().mixed.force_rtol * std::abs(state.forces[4]);

    // The fourth solve of the step, its third correction, is refused. The twin has no refusal
    // and stops after the three solves that converge before it.
    constexpr int refused = 4;
    auto twin_options = mixed_options();
    twin_options.mixed.max_solves = refused - 1;
    auto twin = make_mixed(twin_options);
    REQUIRE(run_step(twin, strain, state));
    REQUIRE(twin.work().force_defect.cwiseAbs().maxCoeff() > tolerance);

    auto model = make_refusing(refused);
    const auto start = model.checkpoint();
    CHECK(run_step(model, strain, state));
    CHECK(model.inner().num_calls == refused);
    CHECK(model.work().num_solves == refused);
    CHECK(model.work().num_undone == 1);
    CHECK(model.num_undone() == 1);

    // The wrapped model, the translation, the recorded faces and the defect are those of the
    // last converged solve, whatever the refused solve left behind.
    CHECK((model.face_offset() - twin.face_offset()).norm() == 0.0);
    CHECK((model.resultants(width, height) - twin.resultants(width, height)).norm() == 0.0);
    CHECK((model.work().face_b_dofs - twin.work().face_b_dofs).norm() == 0.0);
    CHECK((model.work().force_defect - twin.work().force_defect).norm() == 0.0);

    // The next step corrects from the translation put back and closes the defect.
    model.commit();
    REQUIRE(run_step(model, strain, state));
    CHECK(largest_defect(model.resultants(width, height), state) <= tolerance);
    CHECK(model.work().num_undone == 0);
    CHECK(model.num_undone() == 1);

    // The count is part of the checkpoint.
    model.restore(start);
    CHECK(model.num_undone() == 0);
}

TEST_CASE("a guess whose solve does not converge gives way to the translation of the step")
{
    const Matrix6 d = section_tangent();
    const Vector6 strain = macro_strain();
    const Vector6 kinematic_forces = d * strain;
    const auto state =
        macro_state(strain, 0.6 * kinematic_forces[0], 0.05, 1.4 * kinematic_forces[4]);

    auto model = make_refusing(0);
    model.set_commit_rule(solve::CommitRule::manual);
    const auto start = model.checkpoint();
    REQUIRE(run_step(model, strain, state));
    const int num_solves = model.work().num_solves;
    const Vector6 forces = model.resultants(width, height);
    const auto found = model.guess();

    // The solve from the guess is refused, and the step is that of the start without it, which
    // one solve more reaches.
    model.restore(start);
    model.set_guess(found);
    model.inner().refused_call = model.inner().num_calls + 1;
    CHECK(run_step(model, strain, state));
    CHECK(model.work().num_solves == num_solves + 1);
    CHECK((model.resultants(width, height) - forces).norm() == 0.0);
    CHECK((model.face_offset() - found.shift.offset).norm() == 0.0);
}

TEST_CASE("a first solve that does not converge fails the step of the mixed operator")
{
    const Vector6 strain = macro_strain();
    const auto state = macro_state(strain, 0.1, 0.0, 0.1);

    auto model = make_refusing(1);
    CHECK_FALSE(run_step(model, strain, state));
    CHECK(model.inner().num_calls == 1);
    CHECK(model.work().num_solves == 1);
    CHECK(model.work().num_undone == 0);
    CHECK(model.num_undone() == 0);
    CHECK(model.face_offset().norm() == 0.0);
}

TEST_CASE("with one solve the translations are never corrected")
{
    const Vector6 strain = macro_strain();
    const auto state = macro_state(strain, 0.1, 0.0, 0.1);
    auto options = mixed_options();
    options.mixed.max_solves = 1;

    auto model = make_mixed(options);
    REQUIRE(run_step(model, strain, state));
    CHECK(model.work().num_solves == 1);
    CHECK(model.face_offset().norm() == 0.0);
    // The defect of the only solve is still measured.
    const Vector6 kinematic_forces = section_tangent() * strain;
    CHECK(model.work().force_defect[0] == doctest::Approx(kinematic_forces[0] - 0.1));
    CHECK((model.resultants(width, height) - kinematic_forces).norm() == 0.0);
}

TEST_CASE("the mixed operator refuses interior kinematics")
{
    fe2::ConjugateLocal<LayeredAffine> model{LayeredAffine{0, section_tangent()}, mixed_options()};
    const auto faces = faces_at(macro_strain());
    const std::array<fe2::SectionKinematics, 2> kins{faces.a, faces.b};
    CHECK(throws_kind(ErrorKind::unsupported, [&] { model.drive_profile(kins); }));
}

TEST_CASE("offset_faces translates face B and shifts the sampled chord strains")
{
    const auto faces = faces_at(macro_strain());
    const Eigen::Vector3d offset{1.0e-5, -2.0e-5, 3.0e-5};
    const auto moved = fe2::offset_faces(faces.a, faces.b, offset);

    CHECK(moved.length == span_length);
    CHECK((moved.face_b.u_local - faces.b.u_local - offset).norm() <= 1.0e-18);
    CHECK((moved.face_b.theta_local - faces.b.theta_local).norm() == 0.0);
    CHECK((moved.face_a.u_local - faces.a.u_local).norm() == 0.0);
    for (const auto* face : {&moved.face_a, &moved.face_b}) {
        CHECK(face->eps_0 == doctest::Approx(faces.a.eps_0 + offset[0] / span_length));
        CHECK(face->gamma_y == doctest::Approx(faces.a.gamma_y + offset[1] / span_length));
        CHECK(face->gamma_z == doctest::Approx(faces.a.gamma_z + offset[2] / span_length));
        CHECK(face->kappa_y == faces.a.kappa_y);
    }

    // Without a span the faces come back as they went in.
    const auto same = fe2::offset_faces(faces.a, faces.a, offset);
    CHECK((same.face_b.u_local - faces.a.u_local).norm() == 0.0);
    CHECK(same.face_b.eps_0 == faces.a.eps_0);
}

TEST_CASE_FIXTURE(QuietSolvers, "mixed downscaling of an elastic prism rigid along the shear axis")
{
    // Prism along the global x axis, bent about y: face B rotates and the macro section asks
    // for an axial compression and a shear along z that the rotation alone does not give.
    constexpr double young = 30000.0;
    constexpr double poisson = 0.2;
    constexpr double prism_width = 0.20;  // along the local z axis of the beam
    constexpr double prism_height = 0.30; // along the local y axis of the beam
    constexpr double prism_span = 0.25;
    constexpr double area = prism_width * prism_height;

    const auto ends_at = [&](double rotation) {
        fe2::BeamEnds ends;
        ends.element_id = 0;
        ends.point_a = {0.0, 0.0, 0.0};
        ends.point_b = {prism_span, 0.0, 0.0};
        ends.up = {0.0, 1.0, 0.0};
        ends.face_a.centroid = Eigen::Vector3d::Zero();
        ends.face_b.centroid = Eigen::Vector3d{prism_span, 0.0, 0.0};
        ends.face_b.theta_local = Eigen::Vector3d{0.0, rotation, 0.0};
        return ends;
    };

    fe2::Coordinator coordinator;
    coordinator.add(ends_at(0.0));
    coordinator.build(fe2::LocalSpec{.width = prism_width,
                                     .height = prism_height,
                                     .nx = 2,
                                     .ny = 2,
                                     .nz = 2,
                                     .hex_order = mesh::Hex::hex27});
    mat::LinearElastic3D site{young, poisson};
    fe2::ContinuumLocal<> prism{coordinator.domains()[0],
                                fe2::Materials{.concrete = Material<mat::Solid3D>{site}},
                                {.restraint = fe2::FaceRestraint::rigid_z,
                                 .newton = {.max_iter = 20, .atol = 1.0e-12, .rtol = 1.0e-12},
                                 .first = {.count = 1, .max_bisections = 0},
                                 .tangent = {.correction = fe2::Correction::none, .floor = 0.0},
                                 .vtk = {.interval = 0}}};

    fe2::ConjugateOptions options;
    options.downscaling = fe2::Downscaling::mixed;
    options.width = prism_width;
    options.height = prism_height;
    options.mixed.axial_stiffness = young * area;
    options.mixed.shear_stiffness = young / (2.0 * (1.0 + poisson)) * area;
    options.mixed.force_rtol = 1.0e-3;
    fe2::ConjugateLocal<fe2::ContinuumLocal<>> model{std::move(prism), options};

    double scale = 0.0;
    for (const double factor : {0.5, 1.0, -0.5}) {
        const auto ends = ends_at(2.0e-4 * factor);
        fe2::SectionState state;
        state.forces[0] = -0.30;         // N, constant as an axial load
        state.forces[4] = 0.02 * factor; // V_z
        scale = std::max({scale, std::abs(state.forces[0]), std::abs(state.forces[4])});

        model.drive(ends.face_a, ends.face_b);
        model.set_macro_state(state);
        REQUIRE(model.solve_step(0.0).converged);

        const Vector6 forces = model.resultants(prism_width, prism_height);
        const double tolerance = options.mixed.force_rtol * scale;
        MESSAGE("factor " << factor << ": N " << forces[0] << ", V_y " << forces[3] << ", V_z "
                          << forces[4] << ", M_y " << forces[1] << " after "
                          << model.work().num_solves << " solves");
        CHECK(std::abs(forces[0] - state.forces[0]) <= tolerance);
        CHECK(std::abs(forces[3]) <= tolerance);
        CHECK(std::abs(forces[4] - state.forces[4]) <= tolerance);
        CHECK(model.work().num_solves <= options.mixed.max_solves);
        // The rotation is the macro one, and the block answers it with a moment of its sign.
        CHECK(model.work().face_b_dofs[1] == ends.face_b.theta_local[1]);
        CHECK(forces[1] * factor > 0.0);
        model.commit();
    }
    // The axial shortening that carries N went into the offset, which the macro faces lacked.
    CHECK(model.face_offset()[0] < 0.0);
}
