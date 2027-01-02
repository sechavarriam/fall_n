// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for ContinuumLocal<>: reinforcement, adaptive sub-stepping and first-solve
// ramps, homogenized responses per load mode, linearization and energy consistency,
// crack summaries, checkpoints, bar files, the Ko-Bathe concrete parameters, and the condensed tangent
// operator with its finite-difference validation and norm family.

#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/ContinuumLocalOptions.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/SolveReport.hh>
#include <fall_n/fe2/VtkReport.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/KoBatheParameters.hh>
#include <fall_n/rc/detail/KoBatheConcrete.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/util/log.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <vtkCellData.h>
#include <vtkDataArray.h>
#include <vtkNew.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLUnstructuredGridReader.h>

#include "doctest.h"
#include "paths.hh"

using namespace fall_n;

namespace {

// Silences the monitors of the local solvers, which read the options with the prefix local_,
// for every test case; PETSc options are global.
struct QuietSolvers {
    QuietSolvers()
    {
        PetscOptionsSetValue(nullptr, "-local_snes_monitor_cancel", "");
        PetscOptionsSetValue(nullptr, "-local_ksp_monitor_cancel", "");
    }
};

[[nodiscard]] double relative_norm(const Eigen::Vector<double, 6>& a,
                                   const Eigen::Vector<double, 6>& b)
{
    const double denom = std::max({1.0, a.norm(), b.norm()});
    return (a - b).norm() / denom;
}

[[nodiscard]] double relative_norm(const Eigen::Matrix<double, 6, 6>& a,
                                   const Eigen::Matrix<double, 6, 6>& b)
{
    const double denom = std::max({1.0, a.norm(), b.norm()});
    return (a - b).norm() / denom;
}

[[nodiscard]] fe2::BeamEnds
make_ek(std::size_t id, const Eigen::Vector3d& u_B, const Eigen::Vector3d& theta_B)
{
    fe2::BeamEnds ek;
    ek.element_id = id;
    ek.point_a = {0.0, 0.0, 0.0};
    ek.point_b = {1.0, 0.0, 0.0};
    ek.up = {0.0, 1.0, 0.0};

    const Eigen::Matrix3d R = Eigen::Matrix3d::Identity();

    ek.face_a.centroid = Eigen::Vector3d{0.0, 0.0, 0.0};
    ek.face_a.R = R;
    ek.face_a.u_local = Eigen::Vector3d::Zero();
    ek.face_a.theta_local = Eigen::Vector3d::Zero();
    ek.face_a.E = 200.0;
    ek.face_a.G = 80.0;
    ek.face_a.nu = 0.25;

    ek.face_b.centroid = Eigen::Vector3d{1.0, 0.0, 0.0};
    ek.face_b.R = R;
    ek.face_b.u_local = u_B;
    ek.face_b.theta_local = theta_B;
    ek.face_b.E = 200.0;
    ek.face_b.G = 80.0;
    ek.face_b.nu = 0.25;

    return ek;
}

// Options of most cases: D without correction, and no VTK output from finish_step.
[[nodiscard]] fe2::ContinuumLocalOptions plain_options()
{
    return {.tangent = {.correction = fe2::Correction::none, .floor = 0.0},
            .vtk = {.interval = 9999}};
}

struct SolvedCase {
    fe2::SolveReport result{};
    fe2::SectionResponse response{};
    Eigen::Vector<double, 6> volume_average{Eigen::Vector<double, 6>::Zero()};
};

[[nodiscard]] SolvedCase solve_case(const Eigen::Vector3d& u_B,
                                    const Eigen::Vector3d& theta_B,
                                    double width,
                                    double height,
                                    double h_pert = 1.0e-6)
{
    fe2::Coordinator coord;
    coord.add(make_ek(0, u_B, theta_B));
    coord.build(fe2::LocalSpec{width, height, 2, 2, 4});

    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, plain_options());

    SolvedCase solved;
    solved.result = ev.solve_step(0.0);
    solved.response = ev.response(width, height, h_pert);
    solved.volume_average = ev.average_resultants(width, height);
    return solved;
}

} // namespace

TEST_CASE_FIXTURE(QuietSolvers, "reinforced local model is stiffer than plain concrete")
{
    const double fc = 30.0;
    const double W = 0.30;
    const double H = 0.40;
    // Elastic amplitude: comparing the apparent stiffness E_eff with and
    // without reinforcement is a property of the elastic composite and loses
    // meaning if the case crosses the cracking onset (~1e-4 with fc=30).
    const double eps = 5.0e-5;

    auto ek = make_ek(0, Eigen::Vector3d{eps, 0.0, 0.0}, Eigen::Vector3d::Zero());

    fe2::Coordinator coord_plain;
    coord_plain.add(fe2::BeamEnds{ek});
    coord_plain.build(fe2::LocalSpec{W, H, 2, 2, 4});

    fe2::ContinuumLocal<> plain_ev(coord_plain.domains()[0], fc, plain_options());
    const auto r_plain = plain_ev.solve_step(0.0);
    // plain local model converges
    CHECK(r_plain.converged);

    fe2::Coordinator coord_rebar;
    coord_rebar.add(fe2::BeamEnds{ek});

    fe2::LocalSpec spec{W, H, 2, 2, 4};
    spec.bars = {
        {-W / 2 + 0.04, -H / 2 + 0.04, 3.14e-4},
        {W / 2 - 0.04, -H / 2 + 0.04, 3.14e-4},
        {-W / 2 + 0.04, H / 2 - 0.04, 3.14e-4},
        {W / 2 - 0.04, H / 2 - 0.04, 3.14e-4},
    };
    coord_rebar.build(spec);

    fe2::ContinuumLocal<> rebar_ev(coord_rebar.domains()[0], fc, plain_options());
    const auto r_rebar = rebar_ev.solve_step(0.0);

    // reinforced local model converges
    CHECK(r_rebar.converged);
    // reinforcement increases the apparent axial stiffness
    CHECK(r_rebar.E_eff > r_plain.E_eff);
    // reinforced axial stiffness stays positive
    CHECK(r_rebar.E_eff > 0.0);
}

TEST_CASE_FIXTURE(QuietSolvers, "the bar files divide the stress by the yield stress of the bars")
{
    fe2::LocalSpec spec{0.20, 0.20, 2, 2, 4};
    spec.bars = {{-0.06, -0.06, 3.14e-4, 0.02}, {0.06, 0.06, 3.14e-4, 0.02}};
    spec.rebar_fy = 500.0;
    fe2::Coordinator coord;
    coord.add(make_ek(0, Eigen::Vector3d{-2.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero()));
    coord.build(spec);

    const auto directory = fall_n::test::out_dir("fe2.bar_yield");
    auto options = plain_options();
    options.vtk = {.directory = directory.string(), .interval = 1};
    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, options);
    REQUIRE(ev.solve_step(0.0).converged);
    ev.finish_step(0.0);
    ev.finalize();

    // The lines and the tubes of a time are two parts of the collection.
    std::ifstream collection(directory / "local_0_rebar.pvd");
    const std::string listed{std::istreambuf_iterator<char>(collection), {}};
    CHECK(listed.find("part=\"0\" file=\"local_0_step_000000_rebar.vtu\"") != std::string::npos);
    CHECK(listed.find("part=\"1\" file=\"local_0_step_000000_rebar_tubes.vtu\"") !=
          std::string::npos);

    for (const std::string name :
         {"local_0_step_000000_rebar.vtu", "local_0_step_000000_rebar_tubes.vtu"}) {
        CAPTURE(name);
        vtkNew<vtkXMLUnstructuredGridReader> reader;
        reader->SetFileName((directory / name).string().c_str());
        reader->Update();
        auto* cells = reader->GetOutput()->GetCellData();
        auto* stress = cells->GetArray("axial_stress");
        auto* ratio = cells->GetArray("steel_stress_ratio");
        REQUIRE(stress != nullptr);
        REQUIRE(ratio != nullptr);
        REQUIRE(ratio->GetNumberOfTuples() > 0);
        CHECK(std::abs(stress->GetTuple1(0)) > 1.0);
        for (vtkIdType i = 0; i < ratio->GetNumberOfTuples(); ++i)
            CHECK(ratio->GetTuple1(i) ==
                  doctest::Approx(std::abs(stress->GetTuple1(i)) / 500.0).epsilon(1.0e-12));
    }
}

TEST_CASE_FIXTURE(QuietSolvers,
                  "the output of a local model creates its folder and never stops a run")
{
    fe2::Coordinator coord;
    coord.add(make_ek(0, Eigen::Vector3d{-2.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero()));
    coord.build(fe2::LocalSpec{0.20, 0.20, 2, 2, 4});
    const auto root = fall_n::test::out_dir("fe2.local_output");
    auto options = plain_options();

    SUBCASE("a folder that does not exist")
    {
        const auto folder = root / "site" / "vtk";
        options.vtk = {.directory = folder.string(), .interval = 1};
        fe2::ContinuumLocal<> local(coord.domains()[0], 30.0, options);
        REQUIRE(local.solve_step(0.0).converged);
        local.finish_step(0.0);
        CHECK(std::filesystem::is_regular_file(folder / "local_0_step_000000_mesh.vtu"));
        const fe2::VtkReport report = local.write_output(1.0, 7);
        CHECK(report.written);
        CHECK(std::filesystem::is_regular_file(report.mesh_path));
    }
    SUBCASE("a folder that cannot exist")
    {
        std::ofstream{root / "taken"} << "a file, not a folder";
        options.vtk = {.directory = (root / "taken").string(), .interval = 1};
        fe2::ContinuumLocal<> local(coord.domains()[0], 30.0, options);
        REQUIRE(local.solve_step(0.0).converged);

        std::vector<std::string> warnings;
        util::set_sink([&warnings](const util::Message& message) {
            if (message.source == "fe2::ContinuumLocal") {
                warnings.emplace_back(message.text);
            }
        });
        local.finish_step(0.0);
        const fe2::VtkReport report = local.write_output(1.0, 7);
        local.finalize();
        util::set_sink({});

        CHECK_FALSE(report.written);
        CHECK(report.status.find("taken") != std::string::npos);
        REQUIRE(warnings.size() == 3);
        CHECK(warnings.front().find("taken") != std::string::npos);
        CHECK(local.solve_step(1.0).converged);
    }
}

TEST_CASE_FIXTURE(QuietSolvers, "both drivers read the tie stiffness that the options hold")
{
    // Curvature with one end fixed: the axial strain of the concrete varies along the bars, so a
    // bar slips inside its host cells and the end moment depends on the tie stiffness α.
    const double W = 0.30;
    const double H = 0.40;
    const auto ends = make_ek(0, Eigen::Vector3d::Zero(), Eigen::Vector3d{0.0, 5.0e-5, 0.0});

    fe2::LocalSpec spec{W, H, 2, 2, 4};
    spec.bars = {
        {-W / 2 + 0.04, -H / 2 + 0.04, 3.14e-4},
        {W / 2 - 0.04, -H / 2 + 0.04, 3.14e-4},
        {-W / 2 + 0.04, H / 2 - 0.04, 3.14e-4},
        {W / 2 - 0.04, H / 2 - 0.04, 3.14e-4},
    };

    // Forces at the same imposed state: solved with the ties of the constructor, and solved again
    // after set_options has replaced their stiffness.
    struct Forces {
        Eigen::Vector<double, 6> stiff;
        Eigen::Vector<double, 6> soft;
    };
    const auto solve_both = [&](fe2::LocalEngine engine) {
        fe2::Coordinator coord;
        coord.add(fe2::BeamEnds{ends});
        coord.build(spec);

        auto options = plain_options();
        options.engine = engine;
        options.newton = {.max_iter = 60, .atol = 1.0e-10, .rtol = 1.0e-10};
        fe2::ContinuumLocal<> local(coord.domains()[0], 30.0, options);
        REQUIRE(local.solve_step(0.0).converged);
        Forces out;
        out.stiff = local.response(W, H, 1.0e-6).forces;

        options.bond.penalty = 1.0e-3;
        local.set_options(options);
        REQUIRE(local.solve_step(1.0).converged);
        out.soft = local.response(W, H, 1.0e-6).forces;
        return out;
    };

    const Forces snes = solve_both(fe2::LocalEngine::snes);
    const Forces regularized = solve_both(fe2::LocalEngine::regularized);

    const double change = (snes.stiff - snes.soft).norm() / snes.stiff.norm();
    INFO("relative change of the forces = " << change);
    // the softer ties change the response of the SNES driver
    CHECK(change > 1.0e-4);
    // the two drivers agree before and after the change
    CHECK((snes.stiff - regularized.stiff).norm() < 1.0e-6 * snes.stiff.norm());
    CHECK((snes.soft - regularized.soft).norm() < 1.0e-6 * snes.stiff.norm());
}

TEST_CASE_FIXTURE(QuietSolvers, "adaptive sub-stepping converges for larger increments")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, plain_options());
    const auto r0 = ev.solve_step(0.0);
    // initial solve converges
    REQUIRE(r0.converged);

    auto substepped = ev.options();
    substepped.substep.when = fe2::Substep::always;
    ev.set_options(substepped);
    // sub-stepping can be switched on after the first solve
    CHECK(ev.is_substepping());

    fe2::SectionKinematics kin_B = coord.domains()[0].face_b;
    kin_B.u_local[0] = 5.0e-4;
    ev.drive(coord.domains()[0].face_a, kin_B);

    const auto r1 = ev.solve_step(0.02);
    // adaptive sub-stepping converges for a larger increment
    CHECK(r1.converged);
    // displacement grows after the larger increment
    CHECK(r1.max_displacement > r0.max_displacement);

    kin_B.u_local[0] = 8.0e-4;
    ev.drive(coord.domains()[0].face_a, kin_B);

    const auto r2 = ev.solve_step(0.04);
    // a second adaptive increment also converges
    CHECK(r2.converged);
    // displacement continues to grow monotonically
    CHECK(r2.max_displacement > r1.max_displacement);
}

TEST_CASE_FIXTURE(QuietSolvers, "adaptive sub-stepping accepts completion exactly at the budget")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, plain_options());
    const auto r0 = ev.solve_step(0.0);
    // initial solve converges
    REQUIRE(r0.converged);

    auto substepped = ev.options();
    substepped.substep.when = fe2::Substep::always;
    substepped.substep.max_steps = 2;
    substepped.substep.max_cuts = 10;
    ev.set_options(substepped);

    fe2::SectionKinematics kin_B = coord.domains()[0].face_b;
    kin_B.u_local[0] = 5.0e-4;
    ev.drive(coord.domains()[0].face_a, kin_B);

    const auto r1 = ev.solve_step(0.02);
    INFO("adaptive_substeps = " << r1.num_substeps << " (budget 2)");
    // adaptive solve that reaches the target at the substep budget stays converged
    CHECK(r1.converged);
    // the budget-completion case exercises the adaptive path
    CHECK(r1.substepped);
    // The exact count depends on the step memory of the adaptive controller.
    // Completion that uses up the budget must not be reported as a failure;
    // converged + fraction == 1 within the budget guards that.
    CHECK((r1.num_substeps >= 1 && r1.num_substeps <= 2));
    // achieved fraction reports full completion
    CHECK(std::abs(r1.progress - 1.0) < 1.0e-12);
}

TEST_CASE_FIXTURE(QuietSolvers, "a step that does not converge whole is repeated in sub-steps")
{
    // Shortens the block by the given amount [m] in one step after a small first one.
    const auto shortened = [](double amount, const fe2::ContinuumLocalOptions& options) {
        fe2::Coordinator coord;
        coord.add(make_ek(0, Eigen::Vector3d{-1.0e-5, 0.0, 0.0}, Eigen::Vector3d::Zero()));
        coord.build(fe2::LocalSpec{0.20, 0.20, 2, 2, 4});
        fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, options);
        REQUIRE(ev.solve_step(0.0).converged);

        fe2::SectionKinematics kin_B = coord.domains()[0].face_b;
        kin_B.u_local[0] = -amount;
        ev.drive(coord.domains()[0].face_a, kin_B);
        return ev.solve_step(0.02);
    };

    auto options = plain_options();
    options.newton.max_iter = 12;
    options.newton.rtol = 1.0e-6;
    auto whole = options;
    whole.substep.when = fe2::Substep::never;

    // The whole step exhausts its iterations.
    CHECK_FALSE(shortened(2.0e-3, whole).converged);
    const auto retried = shortened(2.0e-3, options);
    CHECK(retried.converged);
    CHECK(retried.substepped);
    CHECK(retried.num_substeps > 1);
    CHECK(retried.progress == doctest::Approx(1.0));

    // A step that converges whole is the same with both.
    const auto direct = shortened(5.0e-4, options);
    const auto reference = shortened(5.0e-4, whole);
    CHECK(direct.converged);
    CHECK_FALSE(direct.substepped);
    CHECK(direct.max_displacement == reference.max_displacement);
    CHECK(direct.max_von_mises == reference.max_von_mises);
}

TEST_CASE_FIXTURE(QuietSolvers, "a local solve that stops by the size of its step fails")
{
    fe2::Coordinator coord;
    coord.add(make_ek(0, Eigen::Vector3d{-1.0e-3, 0.0, 0.0}, Eigen::Vector3d::Zero()));
    coord.build(fe2::LocalSpec{0.20, 0.20, 2, 2, 4});
    auto options = plain_options();
    options.first = {.count = 1, .max_bisections = 0};
    options.newton = {.max_iter = 50, .atol = 1.0e-30, .rtol = 1.0e-30, .step_rtol = 1.0e3};
    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, options);

    const auto stopped = ev.solve_step(0.0);
    CHECK_FALSE(stopped.converged);
    CHECK(stopped.reason == static_cast<int>(SNES_CONVERGED_SNORM_RELATIVE));
    CHECK(stopped.failure == fe2::FailureCause::newton_diverged);
}

TEST_CASE_FIXTURE(QuietSolvers, "first solve honours the initial bisection contract")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    auto options = plain_options();
    options.first = {.count = 4, .max_bisections = 3};
    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, options);

    const auto solve = ev.solve_step(0.0);
    // first solve converges under the configured ramp contract
    CHECK(solve.converged);
    // first solve still reports the ramp stage
    CHECK(solve.route == fe2::SolveRoute::first_ramp);
    // first solve reports the number of accepted ramp substeps
    CHECK(solve.num_substeps >= 1);
    // first solve reports the number of ramp bisections
    CHECK(solve.num_cuts >= 0);
    // first solve minimum fraction reflects increments times configured bisections
    CHECK(std::abs(solve.min_step - 1.0 / 32.0) < 1.0e-12);
}

TEST_CASE_FIXTURE(QuietSolvers, "first solve can start in arc-length mode")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    auto options = plain_options();
    options.first = {.count = 2, .max_bisections = 2};
    options.substep.when = fe2::Substep::always;
    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, options);

    const auto solve = ev.solve_step(0.0);
    // first solve converges when adaptive mode is enabled from the start
    CHECK(solve.converged);
    // first solve reports the from-start adaptive mode
    CHECK(solve.substepped);
    // from-start adaptive mode exposes the expected first-ramp minimum fraction
    CHECK(std::abs(solve.min_step - 1.0 / 8.0) < 1.0e-12);
}

TEST_CASE_FIXTURE(QuietSolvers, "tail rescue policy stays dormant on an easy first ramp")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    auto options = plain_options();
    options.first = {.count = 2, .max_bisections = 2};
    options.substep.when = fe2::Substep::always;
    options.rescue = {.max_tries = 2,
                      .min_progress = 0.75,
                      .extra_steps = 8,
                      .extra_cuts = 2,
                      .first_fraction = 0.5};
    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, options);

    const auto solve = ev.solve_step(0.0);
    // easy first ramp still converges when tail rescue policy is enabled
    CHECK(solve.converged);
    // tail rescue metadata stays dormant when the base adaptive ramp already converges
    CHECK(solve.num_rescues == 0);
    // no tail rescue trigger fraction is reported on an easy ramp
    CHECK(solve.rescue_progress == 0.0);
}

TEST_CASE_FIXTURE(QuietSolvers, "mode-specific homogenized responses")
{
    struct LoadCase {
        const char* name;
        Eigen::Vector3d u_B;
        Eigen::Vector3d theta_b;
        int dominant_force;
        int tangent_diag;
        double dominance_ratio;
    };

    const double W = 0.20;
    const double H = 0.20;
    const std::array<LoadCase, 6> cases{{
        {"axial", Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero(), 0, 0, 2.0},
        {"bend_y", Eigen::Vector3d::Zero(), Eigen::Vector3d{0.0, 1.0e-4, 0.0}, 1, 1, 1.05},
        {"bend_z", Eigen::Vector3d::Zero(), Eigen::Vector3d{0.0, 0.0, 1.0e-4}, 2, 2, 1.05},
        // Shear at 5e-5: the octahedral tau_o (Eq. 2b) brings the cracking
        // onset forward in pure shear, and at 1e-4 the case leaves the elastic range.
        {"shear_y", Eigen::Vector3d{0.0, 5.0e-5, 0.0}, Eigen::Vector3d::Zero(), 3, 3, 2.0},
        {"shear_z", Eigen::Vector3d{0.0, 0.0, 5.0e-5}, Eigen::Vector3d::Zero(), 4, 4, 2.0},
        {"torsion", Eigen::Vector3d::Zero(), Eigen::Vector3d{1.0e-4, 0.0, 0.0}, 5, 5, 2.0},
    }};

    for (const auto& load_case : cases) {
        INFO("case: " << load_case.name);
        const auto solved = solve_case(load_case.u_B, load_case.theta_b, W, H, 1.0e-6);

        // local model converges for the pure load case
        CHECK(solved.result.converged);
        // homogenized response is available
        CHECK(solved.response.status != fe2::ResponseStatus::solve_failed);
        // elastic reference cases use the condensed linearized tangent
        CHECK(solved.response.scheme == fe2::TangentScheme::condensed);
        // condensed linearisation leaves perturbation sizes at zero
        CHECK(std::all_of(solved.response.perturbation_sizes.begin(),
                          solved.response.perturbation_sizes.end(),
                          [](double h) { return h == 0.0; }));
        // all tangent columns are valid in the elastic reference cases
        CHECK(std::all_of(solved.response.tangent_column_valid.begin(),
                          solved.response.tangent_column_valid.end(),
                          [](bool valid) { return valid; }));
        // condensed tangent marks every generalized direction as directly resolved
        CHECK(std::all_of(solved.response.column_central.begin(),
                          solved.response.column_central.end(),
                          [](bool central) { return central; }));
        // condensed linearisation requires no perturbation solves
        CHECK(solved.response.failed_perturbations == 0);
        // elastic reference cases expose a force/tangent pair flagged as consistent
        CHECK(solved.response.consistent);
        // the tangent diagonal of the excited mode stays positive
        CHECK(solved.response.tangent(load_case.tangent_diag, load_case.tangent_diag) > 0.0);

        const double dominant = std::abs(solved.response.forces[load_case.dominant_force]);
        double runner_up = 0.0;
        int runner_idx = -1;
        for (int i = 0; i < 6; ++i) {
            if (i == load_case.dominant_force) {
                continue;
            }
            if (std::abs(solved.response.forces[i]) > runner_up) {
                runner_up = std::abs(solved.response.forces[i]);
                runner_idx = i;
            }
        }
        INFO("forces = " << solved.response.forces.transpose() << ", dominant["
                         << load_case.dominant_force << "] = " << dominant << ", runner_up["
                         << runner_idx << "] = " << runner_up
                         << ", ratio = " << (runner_up > 0.0 ? dominant / runner_up : 0.0));

        // the expected resultant is non-zero
        CHECK(dominant > 0.0);
        if (load_case.dominant_force == 1 || load_case.dominant_force == 2) {
            const int cross_bending = (load_case.dominant_force == 1) ? 2 : 1;
            // the expected bending moment exceeds the cross-bending coupling
            CHECK(dominant > std::abs(solved.response.forces[cross_bending]));
        } else if (load_case.dominant_force == 3 || load_case.dominant_force == 4) {
            // By equilibrium the imposed shear carries its coupled bending
            // moment M = Q (L/2), with Q/M ~ 2 set by the statics of the
            // local model (not by the material). Dominance is required over the
            // other components, as in bending.
            const int coupled_moment = (load_case.dominant_force == 3) ? 2 : 1;
            double other = 0.0;
            for (int i = 0; i < 6; ++i) {
                if (i != load_case.dominant_force && i != coupled_moment) {
                    other = std::max(other, std::abs(solved.response.forces[i]));
                }
            }
            // the expected resultant dominates the force vector
            CHECK(dominant > load_case.dominance_ratio * other);
            // the statically coupled moment stays below the imposed shear
            CHECK(std::abs(solved.response.forces[coupled_moment]) < dominant);
        } else {
            // the expected resultant dominates the force vector
            CHECK(dominant > load_case.dominance_ratio * runner_up);
        }
    }
}

TEST_CASE_FIXTURE(QuietSolvers, "linearized consistency, energy and operator comparison")
{
    const double W = 0.20;
    const double H = 0.20;
    const double eps0 = 1.0e-4;
    const double eps1 = 1.2e-4;

    const auto base =
        solve_case(Eigen::Vector3d{eps0, 0.0, 0.0}, Eigen::Vector3d::Zero(), W, H, 1.0e-6);
    const auto perturbed =
        solve_case(Eigen::Vector3d{eps1, 0.0, 0.0}, Eigen::Vector3d::Zero(), W, H, 1.0e-6);

    // base and perturbed axial reference cases converge
    REQUIRE((base.result.converged && perturbed.result.converged));

    Eigen::Vector<double, 6> delta_e = Eigen::Vector<double, 6>::Zero();
    delta_e[0] = eps1 - eps0;

    const Eigen::Vector<double, 6> delta_s_actual =
        perturbed.response.forces - base.response.forces;
    const Eigen::Vector<double, 6> delta_s_pred = base.response.tangent * delta_e;

    const double tangent_error = relative_norm(delta_s_actual, delta_s_pred);
    // boundary-reaction tangent predicts the axial force increment
    CHECK(tangent_error < 0.20);

    const double operator_gap = relative_norm(base.response.forces, base.volume_average);
    // boundary reactions and volume averaging stay close in the elastic axial case
    CHECK(operator_gap < 0.10);

    const double macro_power = base.response.forces[0] * eps0;
    const double micro_power = base.result.avg_stress[0] * base.result.avg_strain[0] * W * H;
    const double power_gap = std::abs(macro_power - micro_power) /
                             std::max({1.0, std::abs(macro_power), std::abs(micro_power)});

    INFO("linearization_error = " << tangent_error << ", operator_gap = " << operator_gap
                                  << ", power_gap = " << power_gap);

    // macro axial power and micro average power remain consistent
    CHECK(power_gap < 0.15);
}

TEST_CASE_FIXTURE(QuietSolvers, "crack summary reports a missing damage scalar as absent")
{
    const double W = 0.20;
    const double H = 0.20;
    auto ek = make_ek(0, Eigen::Vector3d{8.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    auto options = plain_options();
    options.min_opening = 0.0;
    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, options);

    const auto solve = ev.solve_step(0.0);
    const auto attempted = ev.trial_cracks();
    ev.finish_step(0.0);
    const auto cracks = ev.crack_report();

    // cracking reference case converges
    CHECK(solve.converged);
    // last attempted crack summary matches the committed summary after an accepted step
    CHECK(attempted.num_cracks == cracks.num_cracks);
    // attempted crack summary preserves cracked GP counts
    CHECK(attempted.num_cracked_points == cracks.num_cracked_points);
    // crack summary does not invent a scalar damage metric for Ko-Bathe 3D
    CHECK(!cracks.has_damage);
    // missing scalar damage is encoded as NaN rather than zero
    CHECK(std::isnan(cracks.max_damage_scalar));
    if (cracks.num_cracks > 0) {
        // when cracks are recorded, crack summary exposes fracture-history invariants
        CHECK(cracks.has_history);
        // fracture-history shear invariant remains non-negative
        CHECK(cracks.max_peak_shear >= 0.0);
    } else {
        // without recorded cracks, fracture-history aggregates stay absent
        CHECK(!cracks.has_history);
    }
}

TEST_CASE_FIXTURE(QuietSolvers, "local solver unloads from a cracked state")
{
    const double W = 0.20;
    const double H = 0.20;
    auto ek = make_ek(0, Eigen::Vector3d{8.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    auto options = plain_options();
    options.min_opening = 0.0;
    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, options);

    const auto cracked = ev.solve_step(0.0);
    // cracked axial-tension reference step converges
    CHECK(cracked.converged);
    // successful cracked step reports no failure cause
    CHECK(cracked.failure == fe2::FailureCause::none);

    fe2::SectionKinematics unload_kin = coord.domains()[0].face_b;
    unload_kin.u_local[0] = 4.0e-4;
    ev.drive(coord.domains()[0].face_a, unload_kin);

    const auto unloaded = ev.solve_step(0.1);
    // unloading from a cracked state converges in the local solver
    CHECK(unloaded.converged);
    // successful unloading step keeps the failure cause clear
    CHECK(unloaded.failure == fe2::FailureCause::none);
}

TEST_CASE_FIXTURE(QuietSolvers, "local checkpoint restores the path-dependent state")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    auto options = plain_options();
    options.min_opening = 0.0;
    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, options);

    const auto elastic = ev.solve_step(0.0);
    const auto elastic_response = ev.response(W, H, 1.0e-6);
    const auto saved_elastic = ev.checkpoint();

    // elastic reference step converges before checkpoint capture
    REQUIRE(elastic.converged);

    fe2::SectionKinematics cracked_kin = coord.domains()[0].face_b;
    cracked_kin.u_local[0] = 8.0e-4;
    ev.drive(coord.domains()[0].face_a, cracked_kin);

    const auto cracked = ev.solve_step(0.1);
    const auto cracked_response = ev.response(W, H, 1.0e-6);
    // path-dependent cracked step converges before restore
    REQUIRE(cracked.converged);

    ev.restore(saved_elastic);
    const auto reset_response = ev.response(W, H, 1.0e-6);

    const double restored_gap = relative_norm(reset_response.forces, elastic_response.forces);
    const double damaged_gap = relative_norm(cracked_response.forces, elastic_response.forces);

    INFO("restored_gap = " << restored_gap << ", damaged_gap = " << damaged_gap);

    // restored checkpoint recovers the pre-cracking homogenized response
    CHECK(restored_gap < 1.0e-12);
    // post-cracking response differs measurably from the restored elastic state
    CHECK(damaged_gap > restored_gap + 1.0e-8);
}

TEST_CASE_FIXTURE(QuietSolvers, "trial-mode adaptive checkpoint restores the committed state")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, plain_options());

    const auto base = ev.solve_step(0.0);
    const auto base_response = ev.response(W, H, 1.0e-6);
    const auto checkpoint = ev.checkpoint();

    // reference state converges before the trial adaptive rollback check
    REQUIRE(base.converged);

    auto substepped = ev.options();
    substepped.substep.when = fe2::Substep::always;
    substepped.substep.max_steps = 2;
    substepped.substep.max_cuts = 10;
    ev.set_options(substepped);
    ev.set_commit_rule(solve::CommitRule::manual);

    fe2::SectionKinematics kin_B = coord.domains()[0].face_b;
    kin_B.u_local[0] = 5.0e-4;
    ev.drive(coord.domains()[0].face_a, kin_B);

    const auto trial = ev.solve_step(0.02);
    const auto trial_response = ev.response(W, H, 1.0e-6);

    // trial-mode adaptive solve converges without auto-commit
    CHECK(trial.converged);
    // trial-mode solve enters the adaptive sub-stepping path
    CHECK(trial.substepped);

    ev.restore(checkpoint);
    const auto reset_response = ev.response(W, H, 1.0e-6);

    const double restored_gap = relative_norm(reset_response.forces, base_response.forces);
    const double trial_gap = relative_norm(trial_response.forces, base_response.forces);

    INFO("restored_gap = " << restored_gap << ", trial_gap = " << trial_gap);

    // full local checkpoint restores the committed constitutive state after a trial adaptive solve
    CHECK(restored_gap < 1.0e-12);
    // trial adaptive solve produces a measurably different homogenized response before rollback
    CHECK(trial_gap > restored_gap + 1.0e-8);
}

TEST_CASE_FIXTURE(QuietSolvers, "uninitialized checkpoint resets the persistent local model")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, plain_options());

    const auto saved_virgin = ev.checkpoint();
    const auto first = ev.solve_step(0.0);
    // first solve converges before restoring the virgin checkpoint
    REQUIRE(first.converged);

    ev.restore(saved_virgin);
    const auto restored = ev.response(W, H, 1.0e-6);
    // restoring a pre-build checkpoint clears the persistent local model state
    CHECK(restored.status == fe2::ResponseStatus::not_ready);

    const auto rerun = ev.solve_step(0.0);
    // after restoring the virgin checkpoint the local model can be rebuilt and solved again
    CHECK(rerun.converged);
    // restoring a pre-build checkpoint re-enters the first-solve path
    CHECK((rerun.route == fe2::SolveRoute::first_ramp ||
           rerun.route == fe2::SolveRoute::first_single));
}

TEST_CASE_FIXTURE(QuietSolvers, "Ko-Bathe concrete maps fracture energy and length scale")
{
    const auto default_params = rc::detail::parameters({.fc_MPa = 30.0, .lb_mm = 240.0});

    INFO("default Gf = " << default_params.Gf << " N/mm, lb = " << default_params.lb
                         << " mm, tp = " << default_params.tp);

    // the default concrete keeps the Ko-Bathe fracture energy at 0.06 N/mm
    CHECK(std::abs(default_params.Gf - 0.06) < 1.0e-12);
    // the default concrete maps the given crack-band length to lb
    CHECK(std::abs(default_params.lb - 240.0) < 1.0e-12);

    const auto explicit_kb =
        rc::detail::parameters({.fc_MPa = 30.0, .ft_ratio = 0.08, .Gf_Nmm = 0.11, .lb_mm = 180.0});

    // an explicit fracture energy reaches the Ko-Bathe parameters
    CHECK(std::abs(explicit_kb.Gf - 0.11) < 1.0e-12);
    // an explicit crack-band length reaches the Ko-Bathe parameters
    CHECK(std::abs(explicit_kb.lb - 180.0) < 1.0e-12);
    // an explicit tensile-strength ratio reaches the Ko-Bathe parameters
    CHECK(std::abs(explicit_kb.tp - 0.08) < 1.0e-12);

    const rc::detail::KoBatheConcrete paper_like{.fc_MPa = 30.0,
                                                 .ft_ratio = 0.08,
                                                 .Gf_Nmm = 0.11,
                                                 .lb_mm = 180.0,
                                                 .options = mat::KoBathe3DOptions::paper()};
    const auto& paper_stab = paper_like.options.stabilization;
    // the concrete can request the paper-reference normal crack retention
    CHECK(std::abs(paper_stab.eta_N - mat::KoBatheParameters::eta_N) < 1.0e-12);
    // the concrete can request the paper-reference shear crack retention
    CHECK(std::abs(paper_stab.eta_S - mat::KoBatheParameters::eta_S) < 1.0e-12);
    // the concrete keeps the requested hard closure semantics
    CHECK(!paper_stab.smooth_closure);
    // the default material tangent stays the fracture-secant one
    CHECK(paper_like.options.tangent == mat::Tangent::secant);

    const rc::detail::KoBatheConcrete consistent{
        .fc_MPa = 30.0,
        .ft_ratio = 0.08,
        .Gf_Nmm = 0.11,
        .lb_mm = 180.0,
        .options = {.tangent = mat::Tangent::central_fallback}};
    // the concrete can request the adaptive numerical tangent of 3D Ko-Bathe
    CHECK(consistent.options.tangent == mat::Tangent::central_fallback);
    // and builds a material with it
    const auto material = rc::detail::make_concrete(consistent);
    CHECK(material.initial_tangent().norm() > 0.0);

    const double W = 0.20;
    const double H = 0.20;
    fe2::Coordinator coord;
    coord.add(
        fe2::BeamEnds{make_ek(0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero())});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    const double lb_local = fe2::ContinuumLocal<>::band_length_mm(coord.domains()[0]);
    // default local crack-band length follows Ko-Bathe's max-side interpretation
    CHECK(std::abs(lb_local - 250.0) < 1.0e-12);
}

TEST_CASE_FIXTURE(QuietSolvers, "condensed operator matches forced finite differences")
{
    const double W = 0.20;
    const double H = 0.20;
    // The amplitude must stay well inside the elastic domain
    // (eps_cr ~ ft/E ~ 1e-4 with fc=30, and the octahedral tau_o of Eq. 2b
    // brings the onset forward in shear). At the onset the FD probes cross
    // the branch switch and the gap to the condensation does not measure
    // the linearization (0.39 against 9e-15 when elastic).
    const auto ek = make_ek(0, Eigen::Vector3d{5.0e-5, 1.25e-5, -0.75e-5},
                            Eigen::Vector3d{1.0e-5, 0.5e-5, -0.75e-5});

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, plain_options());

    const auto solve = ev.solve_step(0.0);
    // mixed elastic reference case converges before operator comparison
    REQUIRE(solve.converged);

    const auto condensed = ev.response(W, H, 1.0e-6);
    // production path uses linearized condensation in the comparison case
    CHECK(condensed.scheme == fe2::TangentScheme::condensed);
    // production path reports the preferred tangent computation mode
    CHECK(condensed.requested == fe2::TangentMode::condensed);
    // production path reports a successful condensed operator
    CHECK(condensed.condensation.status == fe2::CondensationStatus::success);

    ev.set_tangent_mode(fe2::TangentMode::fd_only);
    const auto forced_fd = ev.response(W, H, 1.0e-6);

    // validation path can force the adaptive finite-difference tangent
    CHECK(forced_fd.scheme == fe2::TangentScheme::adaptive_fd);
    // forced validation path reports the requested tangent mode
    CHECK(forced_fd.requested == fe2::TangentMode::fd_only);
    // forced validation path records that condensation was intentionally skipped
    CHECK(forced_fd.condensation.status == fe2::CondensationStatus::forced_fd);
    // forced FD comparison case resolves all perturbations
    CHECK(forced_fd.failed_perturbations == 0);

    const double tangent_gap = (condensed.tangent - forced_fd.tangent).norm() /
                               std::max({1.0, condensed.tangent.norm(), forced_fd.tangent.norm()});
    const double force_gap = relative_norm(condensed.forces, forced_fd.forces);

    INFO("tangent_gap = " << tangent_gap << ", force_gap = " << force_gap);

    // condensed tangent stays close to forced adaptive FD in the elastic case
    CHECK(tangent_gap < 6.0e-2);
    // condensed and forced FD paths read the same boundary forces
    CHECK(force_gap < 1.0e-12);
}

TEST_CASE_FIXTURE(QuietSolvers, "validated condensed operator accepts the elastic case")
{
    const double W = 0.20;
    const double H = 0.20;
    // Same elastic-domain guard as in the forced comparison.
    const auto ek = make_ek(0, Eigen::Vector3d{5.0e-5, 1.25e-5, -0.75e-5},
                            Eigen::Vector3d{1.0e-5, 0.5e-5, -0.75e-5});

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, plain_options());

    const auto solve = ev.solve_step(0.0);
    // mixed elastic reference case converges before validated acceptance
    REQUIRE(solve.converged);

    auto checked = ev.options();
    checked.tangent.mode = fe2::TangentMode::checked;
    checked.tangent.rtol = 7.5e-2;
    checked.tangent.norm = fe2::Norm::state_weighted;
    ev.set_options(checked);
    const auto validated = ev.response(W, H, 1.0e-6);

    INFO("validation_norm = " << to_string(validated.check.norm) << ", validation_relative_gap = "
                              << validated.check.relative_gap << ", validation_max_column_gap = "
                              << validated.check.max_column_gap);

    // validated path reports the requested runtime check mode
    CHECK(validated.requested == fe2::TangentMode::checked);
    // validated path reports the state-weighted norm
    CHECK(validated.check.norm == fe2::Norm::state_weighted);
    // accepted runtime check keeps the condensed tangent in production
    CHECK(validated.scheme == fe2::TangentScheme::condensed);
    // accepted runtime check preserves the condensed success status
    CHECK(validated.condensation.status == fe2::CondensationStatus::success);
    // accepted runtime check reports a successful FD validation
    CHECK(validated.check.status == fe2::CheckStatus::accepted);
    // accepted runtime check remains a production-quality response
    CHECK(validated.status == fe2::ResponseStatus::ok);
    // validated condensed operator satisfies the matrix-gap tolerance
    CHECK(validated.check.relative_gap <= validated.check.rtol);
    // validated runtime check exposes the worst per-column gap as a diagnostic
    CHECK(validated.check.max_column_gap >= validated.check.relative_gap);
    // state-weighted norm keeps identity output scaling
    CHECK(validated.check.row_scales[1] == 1.0);
    // state-weighted norm downweights less active generalized directions
    CHECK(validated.check.column_scales[1] < 1.0);
}

TEST_CASE_FIXTURE(QuietSolvers, "validated condensed operator rejects with a strict tolerance")
{
    const double W = 0.20;
    const double H = 0.20;
    const auto ek = make_ek(0, Eigen::Vector3d{1.0e-4, 2.5e-5, -1.5e-5},
                            Eigen::Vector3d{2.0e-5, 1.0e-5, -1.5e-5});

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, plain_options());

    const auto solve = ev.solve_step(0.0);
    // mixed elastic reference case converges before validated rejection
    REQUIRE(solve.converged);

    auto checked = ev.options();
    checked.tangent.mode = fe2::TangentMode::checked;
    checked.tangent.rtol = 1.0e-8;
    checked.tangent.norm = fe2::Norm::relative;
    ev.set_options(checked);
    const auto validated = ev.response(W, H, 1.0e-6);

    ev.set_tangent_mode(fe2::TangentMode::fd_only);
    const auto forced_fd = ev.response(W, H, 1.0e-6);

    const double tangent_gap = relative_norm(validated.tangent, forced_fd.tangent);

    INFO("rejected validation_relative_gap = " << validated.check.relative_gap
                                               << ", validation_max_column_gap = "
                                               << validated.check.max_column_gap);

    // rejected runtime check falls back to adaptive finite differences
    CHECK(validated.scheme == fe2::TangentScheme::adaptive_fd);
    // the strict rejection case keeps the relative Frobenius norm available
    CHECK(validated.check.norm == fe2::Norm::relative);
    // rejected runtime check exposes validation rejection explicitly
    CHECK(validated.condensation.status == fe2::CondensationStatus::rejected);
    // rejected runtime check reports the failed validation
    CHECK(validated.check.status == fe2::CheckStatus::rejected);
    // rejected runtime check degrades the response instead of hiding the fallback
    CHECK(validated.status == fe2::ResponseStatus::degraded);
    // strict runtime check rejects because the measured gap exceeds tolerance
    CHECK(validated.check.relative_gap > validated.check.rtol);
    // rejected runtime check returns the same tangent as the forced FD reference
    CHECK(tangent_gap < 1.0e-12);
}

TEST_CASE_FIXTURE(QuietSolvers, "every validation norm sees agreement in an elastic state")
{
    const double W = 0.20;
    const double H = 0.20;
    // A tenth of the motion that cracks the model, so that the condensed tangent and the
    // finite-difference reference are both elastic.
    const auto ek = make_ek(0, Eigen::Vector3d{1.0e-5, 2.5e-6, -1.5e-6},
                            Eigen::Vector3d{2.0e-6, 1.0e-6, -1.5e-6});

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, plain_options());

    const auto solve = ev.solve_step(0.0);
    // mixed elastic reference case converges before norm comparison
    REQUIRE(solve.converged);

    auto checked = ev.options();
    checked.tangent.mode = fe2::TangentMode::checked;
    checked.tangent.rtol = 1.0;

    checked.tangent.norm = fe2::Norm::relative;
    ev.set_options(checked);
    const auto frobenius = ev.response(W, H, 1.0e-6);

    checked.tangent.norm = fe2::Norm::state_weighted;
    ev.set_options(checked);
    const auto state_weighted = ev.response(W, H, 1.0e-6);

    checked.tangent.norm = fe2::Norm::power_scaled;
    ev.set_options(checked);
    const auto section_power = ev.response(W, H, 1.0e-6);

    checked.tangent.norm = fe2::Norm::dual_energy;
    checked.tangent.col_rtol = 1.0;
    ev.set_options(checked);
    const auto dual_energy = ev.response(W, H, 1.0e-6);

    INFO("relative gaps: frobenius = " << frobenius.check.relative_gap
                                       << ", state_weighted = " << state_weighted.check.relative_gap
                                       << ", section_power = " << section_power.check.relative_gap
                                       << ", dual_energy = " << dual_energy.check.relative_gap);
    INFO("max column gaps: frobenius = "
         << frobenius.check.max_column_gap
         << ", state_weighted = " << state_weighted.check.max_column_gap
         << ", section_power = " << section_power.check.max_column_gap
         << ", dual_energy = " << dual_energy.check.max_column_gap);

    // the relative Frobenius path reports its norm kind
    CHECK(frobenius.check.norm == fe2::Norm::relative);
    // state-weighted path reports its norm kind
    CHECK(state_weighted.check.norm == fe2::Norm::state_weighted);
    // section-power path reports its norm kind
    CHECK(section_power.check.norm == fe2::Norm::power_scaled);
    // dual-energy path reports its norm kind
    CHECK(dual_energy.check.norm == fe2::Norm::dual_energy);
    // the relative Frobenius norm keeps identity row scaling
    CHECK(std::all_of(frobenius.check.row_scales.begin(), frobenius.check.row_scales.end(),
                      [](double x) { return std::abs(x - 1.0) < 1.0e-14; }));
    // in an elastic state both tangents agree in every norm
    for (const auto& response : {frobenius, state_weighted, section_power, dual_energy}) {
        CHECK(response.check.relative_gap > 0.0);
        CHECK(response.check.relative_gap < 0.05);
        CHECK(response.check.max_column_gap < 0.20);
    }
    // the section-power norm exposes force-equivalent scaling on bending resultants
    CHECK(section_power.check.row_scales[1] > 1.0);
    // dual-energy norm keeps positive finite row scales
    CHECK((std::all_of(dual_energy.check.row_scales.begin(), dual_energy.check.row_scales.end(),
                       [](double x) { return std::isfinite(x) && x > 0.0; })));
    // dual-energy norm redistributes row weights according to conjugate force-state activity
    CHECK(std::any_of(dual_energy.check.row_scales.begin(), dual_energy.check.row_scales.end(),
                      [](double x) { return std::abs(x - 1.0) > 1.0e-6; }));
}

TEST_CASE_FIXTURE(QuietSolvers, "condensed operator reuses the symbolic pattern")
{
    const double W = 0.20;
    const double H = 0.20;
    const auto ek = make_ek(0, Eigen::Vector3d{8.0e-5, -1.5e-5, 1.0e-5},
                            Eigen::Vector3d{1.0e-5, -2.0e-5, 1.5e-5});

    fe2::Coordinator coord;
    coord.add(fe2::BeamEnds{ek});
    coord.build(fe2::LocalSpec{W, H, 2, 2, 4});

    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, plain_options());

    const auto solve = ev.solve_step(0.0);
    // mixed elastic reference case converges before the pattern reuse check
    REQUIRE(solve.converged);

    const auto first = ev.response(W, H, 1.0e-6);
    const auto second = ev.response(W, H, 1.0e-6);

    // first condensed response is available
    CHECK(first.condensation.status == fe2::CondensationStatus::success);
    // second condensed response is available
    CHECK(second.condensation.status == fe2::CondensationStatus::success);
    // first condensed call performs the initial symbolic analysis
    CHECK(!first.condensation.pattern_reused);
    // second condensed call reuses the symbolic factorization pattern
    CHECK(second.condensation.pattern_reused);
    // first condensed call reports one symbolic factorization
    CHECK(first.condensation.num_symbolic == 1);
    // second condensed call does not trigger a second symbolic factorization
    CHECK(second.condensation.num_symbolic == 1);
    // pattern reuse leaves the condensed tangent unchanged
    CHECK((first.tangent - second.tangent).norm() /
              std::max({1.0, first.tangent.norm(), second.tangent.norm()}) <
          1.0e-14);
}

namespace {

// Reinforced prism with interior rebar nodes.  The persistent-SNES residual
// and Jacobian then read Context::penalty_couplings: a context left at the
// address of a moved-from local model sees an empty coupling list, the interior
// truss nodes lose all transverse stiffness and the subsequent solve fails,
// whether or not the freed memory has been reused.
constexpr double move_width = 0.30;
constexpr double move_height = 0.40;

void build_reinforced_site(fe2::Coordinator& coord)
{
    coord.add(make_ek(0, Eigen::Vector3d{5.0e-5, 0.0, 0.0}, Eigen::Vector3d::Zero()));
    fe2::LocalSpec spec{move_width, move_height, 2, 2, 4};
    spec.bars = {
        {-move_width / 2 + 0.04, -move_height / 2 + 0.04, 3.14e-4},
        {move_width / 2 - 0.04, -move_height / 2 + 0.04, 3.14e-4},
        {-move_width / 2 + 0.04, move_height / 2 - 0.04, 3.14e-4},
        {move_width / 2 - 0.04, move_height / 2 - 0.04, 3.14e-4},
    };
    coord.build(spec);
}

// Subsequent macro step in the elastic range (cracking starts near 1e-4).
[[nodiscard]] fe2::SolveReport
solve_axial_step(fe2::ContinuumLocal<>& ev, fe2::Coordinator& coord, double axial_u, double time)
{
    fe2::SectionKinematics kin_B = coord.domains()[0].face_b;
    kin_B.u_local[0] = axial_u;
    ev.drive(coord.domains()[0].face_a, kin_B);
    return ev.solve_step(time);
}

void check_same_response(fe2::ContinuumLocal<>& moved,
                         const fe2::SolveReport& r_moved,
                         fe2::ContinuumLocal<>& twin,
                         const fe2::SolveReport& r_twin)
{
    // the unmoved twin converges
    REQUIRE(r_twin.converged);
    // the relocated local model converges too
    REQUIRE(r_moved.converged);
    // same Newton path
    CHECK(r_moved.num_iter == r_twin.num_iter);
    // same averaged stress
    CHECK(relative_norm(r_moved.avg_stress, r_twin.avg_stress) < 1.0e-12);
    // same section forces
    CHECK(relative_norm(moved.average_resultants(move_width, move_height),
                        twin.average_resultants(move_width, move_height)) < 1.0e-12);
}

} // namespace

TEST_CASE_FIXTURE(QuietSolvers,
                  "local model relocated by vector growth after its first solve keeps solving")
{
    fe2::Coordinator coord_twin;
    fe2::Coordinator coord_moved;
    fe2::Coordinator coord_filler;
    build_reinforced_site(coord_twin);
    build_reinforced_site(coord_moved);
    build_reinforced_site(coord_filler);

    fe2::ContinuumLocal<> twin(coord_twin.domains()[0], 30.0, plain_options());

    std::vector<fe2::ContinuumLocal<>> pool;
    pool.reserve(1);
    pool.emplace_back(coord_moved.domains()[0], 30.0, plain_options());

    // both first solves converge
    REQUIRE(twin.solve_step(0.0).converged);
    REQUIRE(pool.front().solve_step(0.0).converged);

    // Growing past the reserved capacity move-constructs the solved local model
    // into new storage and destroys the old element, SNES context included.
    const auto capacity_before = pool.capacity();
    pool.emplace_back(coord_filler.domains()[0], 30.0,
                      fe2::ContinuumLocalOptions{.vtk = {.interval = 9999}});
    // the vector reallocated
    REQUIRE(pool.capacity() > capacity_before);

    const auto r_twin = solve_axial_step(twin, coord_twin, 8.0e-5, 0.01);
    const auto r_moved = solve_axial_step(pool.front(), coord_moved, 8.0e-5, 0.01);
    check_same_response(pool.front(), r_moved, twin, r_twin);
}

TEST_CASE_FIXTURE(QuietSolvers,
                  "move-constructed and move-assigned local models solve like an unmoved twin")
{
    fe2::Coordinator coord_twin;
    fe2::Coordinator coord_moved;
    fe2::Coordinator coord_spare;
    build_reinforced_site(coord_twin);
    build_reinforced_site(coord_moved);
    build_reinforced_site(coord_spare);

    fe2::ContinuumLocal<> twin(coord_twin.domains()[0], 30.0, plain_options());
    fe2::ContinuumLocal<> source(coord_moved.domains()[0], 30.0, plain_options());

    // both first solves converge
    REQUIRE(twin.solve_step(0.0).converged);
    REQUIRE(source.solve_step(0.0).converged);

    // The source stays alive, so a context left at its address would still
    // be readable; its coupling list, however, has been moved out.
    fe2::ContinuumLocal<> moved{std::move(source)};
    const auto r_twin_1 = solve_axial_step(twin, coord_twin, 8.0e-5, 0.01);
    const auto r_moved_1 = solve_axial_step(moved, coord_moved, 8.0e-5, 0.01);
    check_same_response(moved, r_moved_1, twin, r_twin_1);

    // Move assignment over a local model that owns a live SNES of its own.
    fe2::ContinuumLocal<> target(coord_spare.domains()[0], 30.0, plain_options());
    // the overwritten local model had solved before
    REQUIRE(target.solve_step(0.0).converged);
    target = std::move(moved);

    const auto r_twin_2 = solve_axial_step(twin, coord_twin, 6.5e-5, 0.02);
    const auto r_target_2 = solve_axial_step(target, coord_moved, 6.5e-5, 0.02);
    check_same_response(target, r_target_2, twin, r_twin_2);
}
