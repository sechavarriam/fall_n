// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// fe2::FaceRestraint of fe2::ContinuumLocal: the transverse components of the face nodes that
// stay prescribed, and what the section forces, the condensed tangent, the finite-difference
// tangent and the checkpoint do with face nodes that are only partly prescribed.
//
// The local model is a short elastic prism (isotropic, Poisson's ratio 0.25, 27-node hexahedra)
// along the global x axis, shortened uniformly by its face B. With faces that only stay plane
// the exact solution is uniaxial stress, N = E A ε, which the quadratic cells reproduce; rigid
// faces hold the lateral expansion at both ends and raise the axial force.
//
// Units: m, MN, MPa.

#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/ContinuumLocalOptions.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/SolveReport.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>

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
constexpr double poisson = 0.25;
constexpr double section_width = 0.20;  // along the local z axis of the beam
constexpr double section_height = 0.30; // along the local y axis of the beam
constexpr double span = 0.10;
constexpr double shortening = 1.0e-4; // axial strain of the prism, compressive
constexpr double area = section_width * section_height;
constexpr double uniaxial_force = -young * area * shortening;

// Silences the monitors of the local solvers, which read the options with the prefix local_;
// PETSc options are global.
struct QuietSolvers {
    QuietSolvers()
    {
        PetscOptionsSetValue(nullptr, "-local_snes_monitor_cancel", "");
        PetscOptionsSetValue(nullptr, "-local_ksp_monitor_cancel", "");
    }
};

// Ends of a prism whose axis makes the angle `turn` with the global x axis, in the global xy
// plane: face A held, face B moved along the axis by `axial` and across it, along local z, by
// `lateral`.
[[nodiscard]] fe2::BeamEnds prism_ends(double axial, double lateral = 0.0, double turn = 0.0)
{
    const double c = std::cos(turn);
    const double s = std::sin(turn);
    Eigen::Matrix3d frame;
    // clang-format off: one local axis per row
    frame <<  c,   s,   0.0,
             -s,   c,   0.0,
              0.0, 0.0, 1.0;
    // clang-format on

    fe2::BeamEnds ends;
    ends.element_id = 0;
    ends.point_a = {0.0, 0.0, 0.0};
    ends.point_b = {span * c, span * s, 0.0};
    ends.up = {-s, c, 0.0};

    ends.face_a.centroid = Eigen::Vector3d::Zero();
    ends.face_a.R = frame;
    ends.face_b.centroid = Eigen::Vector3d{span * c, span * s, 0.0};
    ends.face_b.R = frame;
    ends.face_b.u_local = Eigen::Vector3d{axial, 0.0, lateral};
    return ends;
}

[[nodiscard]] fe2::LocalSpec prism_spec(mesh::Hex hex = mesh::Hex::hex27, int cells_across = 2)
{
    return fe2::LocalSpec{.width = section_width,
                          .height = section_height,
                          .nx = cells_across,
                          .ny = cells_across,
                          .nz = 2,
                          .hex_order = hex};
}

[[nodiscard]] fe2::ContinuumLocalOptions
prism_options(fe2::FaceRestraint restraint, fe2::TangentMode tangent = fe2::TangentMode::condensed)
{
    return {.restraint = restraint,
            .newton = {.max_iter = 20, .atol = 1.0e-12, .rtol = 1.0e-12},
            .first = {.count = 1, .max_bisections = 0},
            .tangent = {.mode = tangent, .correction = fe2::Correction::none, .floor = 0.0},
            .vtk = {.interval = 0}};
}

[[nodiscard]] fe2::ContinuumLocal<> make_prism(fe2::LocalDomain& sub,
                                               const fe2::ContinuumLocalOptions& options)
{
    mat::ElasticMaterial3D site{young, poisson};
    return fe2::ContinuumLocal<>{
        sub, fe2::Materials{.concrete = Material<mat::Solid3D>{site, mat::ElasticUpdate{}}},
        options};
}

// What the shortened prism returns.
struct Shortened {
    bool converged{false};
    Vector6 forces{Vector6::Zero()};
    Vector6 mean_stress{Vector6::Zero()};
    Matrix6 tangent{Matrix6::Zero()};
};

[[nodiscard]] Shortened shorten(const fe2::ContinuumLocalOptions& options)
{
    fe2::Coordinator coordinator;
    coordinator.add(prism_ends(-shortening * span));
    coordinator.build(prism_spec());
    auto prism = make_prism(coordinator.domains()[0], options);

    Shortened out;
    const auto report = prism.solve_step(0.0);
    out.converged = report.converged;
    out.mean_stress = report.avg_stress;
    out.forces = prism.resultants(section_width, section_height);
    out.tangent = prism.tangent(section_width, section_height);
    return out;
}

// Kind of the fall_n::Error that `action` throws; fall_n::ErrorKind::usage stands for none
// here, since no case of this file expects it.
template <typename Action>
[[nodiscard]] ErrorKind thrown_kind(Action&& action)
{
    try {
        std::forward<Action>(action)();
    } catch (const Error& error) {
        return error.kind();
    }
    return ErrorKind::usage;
}

} // namespace

TEST_CASE("the default face restraint is the rigid plane")
{
    CHECK(fe2::ContinuumLocalOptions{}.restraint == fe2::FaceRestraint::rigid);
}

TEST_CASE_FIXTURE(QuietSolvers, "plane faces leave the shortened prism in uniaxial stress")
{
    const auto run = shorten(prism_options(fe2::FaceRestraint::plane));
    REQUIRE(run.converged);

    const double tolerance = 1.0e-8 * std::abs(uniaxial_force);
    CHECK_MESSAGE(std::abs(run.forces[0] - uniaxial_force) <= tolerance,
                  "N = E A eps: " << run.forces[0] << " against " << uniaxial_force);
    // Bending moments against N times the section height, shears and torsion against N.
    CHECK(std::abs(run.forces[1]) <= tolerance * section_height);
    CHECK(std::abs(run.forces[2]) <= tolerance * section_height);
    CHECK(std::abs(run.forces[3]) <= tolerance);
    CHECK(std::abs(run.forces[4]) <= tolerance);
    CHECK(std::abs(run.forces[5]) <= tolerance * section_height);

    const double axial_stress = -young * shortening;
    CHECK(run.mean_stress[0] == doctest::Approx(axial_stress).epsilon(1.0e-8));
    CHECK_MESSAGE(std::abs(run.mean_stress[1]) <= 1.0e-8 * std::abs(axial_stress),
                  "no lateral stress along y: " << run.mean_stress[1]);
    CHECK_MESSAGE(std::abs(run.mean_stress[2]) <= 1.0e-8 * std::abs(axial_stress),
                  "no lateral stress along z: " << run.mean_stress[2]);

    // dN / d(eps) of the uniaxial state is E A, and the forces are those of that column.
    CHECK(run.tangent(0, 0) == doctest::Approx(young * area).epsilon(1.0e-8));
    CHECK((run.forces + shortening * run.tangent.col(0)).norm() <= tolerance);
}

TEST_CASE_FIXTURE(QuietSolvers, "rigid faces confine the prism and one rigid axis lies between")
{
    const auto plane = shorten(prism_options(fe2::FaceRestraint::plane));
    const auto rigid_y = shorten(prism_options(fe2::FaceRestraint::rigid_y));
    const auto rigid_z = shorten(prism_options(fe2::FaceRestraint::rigid_z));
    const auto rigid = shorten(prism_options(fe2::FaceRestraint::rigid));
    REQUIRE(plane.converged);
    REQUIRE(rigid_y.converged);
    REQUIRE(rigid_z.converged);
    REQUIRE(rigid.converged);

    const double n_plane = std::abs(plane.forces[0]);
    const double n_y = std::abs(rigid_y.forces[0]);
    const double n_z = std::abs(rigid_z.forces[0]);
    const double n_rigid = std::abs(rigid.forces[0]);
    MESSAGE("|N| / (E A eps): plane " << n_plane / std::abs(uniaxial_force) << ", rigid along y "
                                      << n_y / std::abs(uniaxial_force) << ", rigid along z "
                                      << n_z / std::abs(uniaxial_force) << ", rigid "
                                      << n_rigid / std::abs(uniaxial_force));

    // The fully confined limit, no lateral strain anywhere, is E (1 − ν) / ((1 + ν)(1 − 2ν)).
    const double confined =
        (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson)) * std::abs(uniaxial_force);
    CHECK(n_rigid > 1.02 * n_plane);
    CHECK(n_rigid < confined);
    CHECK(n_y > 1.005 * n_plane);
    CHECK(n_y < 0.995 * n_rigid);
    CHECK(n_z > 1.005 * n_plane);
    CHECK(n_z < 0.995 * n_rigid);

    // Lateral compression where the faces hold the expansion, and only along the held axis.
    CHECK(rigid.mean_stress[1] < 0.0);
    CHECK(rigid.mean_stress[2] < 0.0);
    CHECK(rigid_y.mean_stress[1] < 0.0);
    CHECK(std::abs(rigid_y.mean_stress[2]) < 0.2 * std::abs(rigid_y.mean_stress[1]));
    CHECK(rigid_z.mean_stress[2] < 0.0);
    CHECK(std::abs(rigid_z.mean_stress[1]) < 0.2 * std::abs(rigid_z.mean_stress[2]));
}

TEST_CASE_FIXTURE(QuietSolvers,
                  "the condensed tangent of released faces equals the finite-difference one")
{
    for (const auto restraint :
         {fe2::FaceRestraint::plane, fe2::FaceRestraint::rigid_y, fe2::FaceRestraint::rigid_z}) {
        const auto condensed = shorten(prism_options(restraint, fe2::TangentMode::condensed));
        const auto differences = shorten(prism_options(restraint, fe2::TangentMode::fd_only));
        REQUIRE(condensed.converged);
        REQUIRE(differences.converged);
        const double gap =
            (condensed.tangent - differences.tangent).norm() / condensed.tangent.norm();
        CHECK_MESSAGE(gap <= 1.0e-6, "relative gap of D: " << gap);
        CHECK((condensed.tangent - condensed.tangent.transpose()).norm() <=
              1.0e-9 * condensed.tangent.norm());
    }
}

TEST_CASE_FIXTURE(QuietSolvers, "the forces of released faces are those of the condensed tangent")
{
    // Face B moves across the axis, along local z, with its rotations held. The shear reacts on
    // the centroidal line and the moment on the axial components.
    fe2::Coordinator coordinator;
    coordinator.add(prism_ends(0.0, 1.0e-5));
    coordinator.build(prism_spec());
    auto prism = make_prism(coordinator.domains()[0], prism_options(fe2::FaceRestraint::plane));
    REQUIRE(prism.solve_step(0.0).converged);

    const Vector6 forces = prism.resultants(section_width, section_height);
    const Matrix6 tangent = prism.tangent(section_width, section_height);
    const double shear_strain = 1.0e-5 / span;
    CHECK(forces[4] > 0.0);
    CHECK(std::abs(forces[1]) > 0.1 * span * forces[4]);
    // The prism is linear, so the reactions of the prescribed components are the column of
    // the condensed tangent over the same components.
    CHECK((forces - shear_strain * tangent.col(4)).norm() <= 1.0e-8 * forces.norm());
}

TEST_CASE_FIXTURE(QuietSolvers, "a checkpoint restores a prism with released faces")
{
    fe2::Coordinator coordinator;
    coordinator.add(prism_ends(-shortening * span));
    coordinator.build(prism_spec());
    auto prism = make_prism(coordinator.domains()[0], prism_options(fe2::FaceRestraint::rigid_z));
    REQUIRE(prism.solve_step(0.0).converged);
    const Vector6 before = prism.resultants(section_width, section_height);
    const auto checkpoint = prism.checkpoint();

    const auto moved = prism_ends(-3.0 * shortening * span, 2.0e-5);
    prism.drive(moved.face_a, moved.face_b);
    REQUIRE(prism.solve_step(1.0).converged);
    const Vector6 later = prism.resultants(section_width, section_height);
    CHECK((later - before).norm() > 0.5 * before.norm());

    prism.restore(checkpoint);
    const Vector6 after = prism.resultants(section_width, section_height);
    CHECK((after - before).norm() <= 1.0e-12 * before.norm());
}

TEST_CASE_FIXTURE(QuietSolvers, "a prism off the global axes takes only rigid faces")
{
    const double turn = 0.5; // rad
    for (const auto restraint :
         {fe2::FaceRestraint::plane, fe2::FaceRestraint::rigid_y, fe2::FaceRestraint::rigid_z}) {
        fe2::Coordinator coordinator;
        coordinator.add(prism_ends(-shortening * span, 0.0, turn));
        coordinator.build(prism_spec());
        auto prism = make_prism(coordinator.domains()[0], prism_options(restraint));
        CHECK(thrown_kind([&] { (void)prism.solve_step(0.0); }) == ErrorKind::unsupported);
        const auto ends = prism_ends(-shortening * span, 0.0, turn);
        CHECK(thrown_kind([&] { prism.drive(ends.face_a, ends.face_b); }) ==
              ErrorKind::unsupported);
    }

    fe2::Coordinator coordinator;
    coordinator.add(prism_ends(-shortening * span, 0.0, turn));
    coordinator.build(prism_spec());
    auto prism = make_prism(coordinator.domains()[0], prism_options(fe2::FaceRestraint::rigid));
    CHECK(prism.solve_step(0.0).converged);
    CHECK(prism.resultants(section_width, section_height)[0] < uniaxial_force);
}

TEST_CASE_FIXTURE(QuietSolvers, "a released axis needs a face node on its centroidal line")
{
    // Three linear cells across leave no node on the centroidal lines.
    fe2::Coordinator coordinator;
    coordinator.add(prism_ends(-shortening * span));
    coordinator.build(prism_spec(mesh::Hex::hex8, 3));
    auto released = make_prism(coordinator.domains()[0], prism_options(fe2::FaceRestraint::plane));
    CHECK(thrown_kind([&] { (void)released.solve_step(0.0); }) == ErrorKind::unsupported);

    auto rigid = make_prism(coordinator.domains()[0], prism_options(fe2::FaceRestraint::rigid));
    CHECK(rigid.solve_step(0.0).converged);
}

TEST_CASE("the layers mode takes only rigid faces")
{
    fe2::Coordinator coordinator;
    coordinator.add(prism_ends(-shortening * span));
    coordinator.build(prism_spec());
    auto& sub = coordinator.domains()[0];

    auto options = prism_options(fe2::FaceRestraint::plane);
    options.interior = fe2::Interior::layers;
    CHECK(thrown_kind([&] { (void)make_prism(sub, options); }) == ErrorKind::unsupported);

    auto prism = make_prism(sub, prism_options(fe2::FaceRestraint::rigid));
    CHECK(thrown_kind([&] { prism.set_options(options); }) == ErrorKind::unsupported);
    CHECK(prism.options().restraint == fe2::FaceRestraint::rigid);
    CHECK(prism.options().interior == fe2::Interior::faces);
}
