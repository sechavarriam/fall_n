// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// fe2::Upscaling::moments: the macro section takes its moments from a local model that is solved
// at the macro forces, and keeps its own law for the axial and shear forces.
//
// The partial inversion of the section tangent is checked against the affine law solved at given
// forces. A cantilever is statically determinate, so the forces of its sections are known: the
// station under the local model must carry them with the axial and shear strains of its own law and
// the curvature that the local law needs for that moment. With a J2 prism past its yield stress the
// run closes, and one that goes on from its restart file gives the same bits.
//
// Units: m, MN, MPa.

#include <fall_n/fe2/Analysis.hh>

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/fe2/AffineLocal.hh>
#include <fall_n/fe2/BeamBridge.hh>
#include <fall_n/fe2/ConjugateLocal.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/CoupledModel.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/detail/moment_feedback.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/query.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/solve/Steppable.hh>

#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"
#include "paths.hh"

namespace {

using namespace fall_n;

using Vector6 = Eigen::Vector<double, 6>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;
using BeamElement = elem::Beam<mat::Timoshenko3D, 3>;
using Bridge = fe2::BeamBridge<Model<BeamElement>>;
using Block = fe2::ContinuumLocal<>;

constexpr double b = 0.30;            // section width
constexpr double h = 0.50;            // section height
constexpr double E = 30000.0;         // Young's modulus
constexpr std::size_t num_beams = 4;  // macro elements
constexpr double span = 3.0;          // length of the cantilever
constexpr double shear_force = 0.03;  // at the tip, along y
constexpr double axial_force = -0.20; // at the tip
constexpr std::array force{0, 3, 4};  // N, V_y and V_z in the order of the resultants
constexpr std::array moment{1, 2, 5}; // M_y, M_z and T

[[nodiscard]] mat::ElasticSection3D elastic_section()
{
    return mat::ElasticSection3D{{.E = E,
                                  .G = E / 2.0,
                                  .A = b * h,
                                  .Iy = h * b * b * b / 12.0,
                                  .Iz = b * h * h * h / 12.0,
                                  .J = 0.2 * b * b * b * h,
                                  .ky = 5.0 / 6.0,
                                  .kz = 5.0 / 6.0}};
}

// Tangent of the macro section.
[[nodiscard]] Matrix6 section_tangent()
{
    return elastic_section().tangent(mat::Timoshenko3D::strain_type{});
}

// Law of a cracked section: softer than the macro one, with the axial force coupled to both
// curvatures and one shear force to a curvature.
[[nodiscard]] Matrix6 coupled_tangent()
{
    Matrix6 D = 0.6 * section_tangent();
    D(0, 1) = D(1, 0) = -120.0;
    D(0, 2) = D(2, 0) = 260.0;
    D(2, 3) = D(3, 2) = 45.0;
    return D;
}

[[nodiscard]] fe2::ConjugateOptions moment_options()
{
    const Matrix6 K = section_tangent();
    fe2::ConjugateOptions options;
    options.downscaling = fe2::Downscaling::mixed;
    options.upscaling = fe2::Upscaling::moments;
    options.width = b;
    options.height = h;
    options.mixed.axial_stiffness = K(0, 0);
    options.mixed.shear_stiffness = K(3, 3);
    options.mixed.force_rtol = 1.0e-8;
    options.mixed.max_solves = 40;
    return options;
}

[[nodiscard]] bool is_usage_error(const auto& action)
{
    try {
        action();
    } catch (const Error& error) {
        return error.kind() == ErrorKind::usage;
    }
    return false;
}

// A cantilever of elastic beams along x, loaded at its tip.
struct Cantilever {
    Domain<3> domain;
    Model<BeamElement> model;

    Cantilever() : domain{make_domain()}, model{domain, Material{elastic_section()}}
    {
        model.fix(bc::OnPlane{.axis = 0, .at = 0.0});
        model.setup();
        model.add_load(num_beams, axial_force, shear_force, 0.0, 0.0, 0.0, 0.0);
    }

    static Domain<3> make_domain()
    {
        Domain<3> domain;
        for (std::size_t i = 0; i <= num_beams; ++i) {
            domain.add_node(i, static_cast<double>(i) * span / num_beams, 0.0, 0.0);
        }
        for (std::size_t e = 0; e < num_beams; ++e) {
            PetscInt nodes[2] = {static_cast<PetscInt>(e), static_cast<PetscInt>(e + 1)};
            domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<1>{}, e, nodes);
        }
        domain.build();
        return domain;
    }
};

// Displacement of the tip without any local model.
[[nodiscard]] Eigen::Vector3d elastic_tip()
{
    Cantilever frame;
    NonlinearAnalysis solver{frame.model};
    solver.set_log(solve::Trace::off);
    REQUIRE(solver.solve());
    return io::translation(frame.model, num_beams);
}

// The part of the three load steps that a run takes.
struct Leg {
    std::string file{};  // restart file; empty for none
    bool resumes{false}; // it starts from the file instead of writing it
    std::size_t last{3}; // step after which it stops
};

// What a coupled run leaves.
struct CoupledRun {
    bool accepted{true};
    Eigen::Vector3d tip{Eigen::Vector3d::Zero()};
    fe2::SectionState state{};
    fe2::SectionResponse response{};
    int num_iter{0};
};

// The cantilever with a local model at its fixed element. make_local takes the bridge.
template <typename MakeLocal>
[[nodiscard]] CoupledRun run_cantilever(MakeLocal make_local, const Leg& leg = {})
{
    Cantilever frame;
    Bridge bridge{frame.model};
    const auto site = bridge.find_site(0);
    auto local = make_local(bridge);
    fe2::CoupledModel<Bridge, decltype(local)> coupled{bridge};
    coupled.add(site, std::move(local));

    NonlinearAnalysis solver{frame.model};
    solver.set_log(solve::Trace::off);
    fe2::Analysis analysis{solver,
                           std::move(coupled),
                           {.max_iter = 30,
                            .rtol = {.force = 1.0e-6, .tangent = 1.0e-3, .force_scale = 0.01},
                            .section = {.width = b, .height = h}}};
    CoupledRun out;
    out.accepted = analysis.initialize();
    solver.begin_incremental({.count = 3, .max_bisections = 0});
    if (leg.resumes) {
        analysis.resume(leg.file);
    } else if (!leg.file.empty()) {
        analysis.set_restart({.path = leg.file});
    }
    while (out.accepted && analysis.num_steps() < leg.last) {
        out.accepted = analysis.step();
        out.num_iter = analysis.report().num_iter;
    }
    out.tip = io::translation(frame.model, num_beams);
    out.state = bridge.extract(site);
    out.response = analysis.responses().at(0);
    return out;
}

[[nodiscard]] CoupledRun run_affine(const Matrix6& tangent)
{
    return run_cantilever([&](const Bridge&) {
        return fe2::ConjugateLocal{fe2::AffineLocal{0, tangent}, moment_options()};
    });
}

// A J2 prism under the fixed element, whose moment is about twice the one at which it yields.
[[nodiscard]] CoupledRun run_block(const Leg& leg = {})
{
    fe2::Coordinator coordinator;
    return run_cantilever(
        [&](Bridge& bridge) {
            coordinator.add(bridge.extract_ends(0));
            coordinator.build({.width = b, .height = h, .nx = 1, .ny = 2, .nz = 2});
            const Material steel{
                mat::J2Plasticity<mat::Solid3D>{{.E = E, .nu = 0.0, .sigma_y = 3.0, .H = 3000.0}}};
            Block block{coordinator.domains()[0],
                        fe2::Materials{.concrete = steel},
                        {.newton = {.max_iter = 30, .atol = 1.0e-11, .rtol = 1.0e-10},
                         .vtk = {.interval = 0}}};
            auto options = moment_options();
            options.station = fe2::Station::midspan;
            return fe2::ConjugateLocal{std::move(block), options};
        },
        leg);
}

// The station carries the forces of a statically determinate beam, with the axial and shear
// strains of the law of the macro section.
void check_station(const CoupledRun& run)
{
    const Matrix6 K = section_tangent();
    const double arm = span - 0.5 * span / num_beams;
    CHECK(run.state.forces[0] == doctest::Approx(axial_force));
    CHECK(std::abs(run.state.forces[3]) == doctest::Approx(shear_force));
    CHECK(std::abs(run.state.forces[2]) == doctest::Approx(shear_force * arm));
    const Vector6 law = K * run.state.strain;
    for (const int i : force) {
        CHECK(run.state.forces[i] == doctest::Approx(law[i]).epsilon(1.0e-12));
    }
    // The local model was solved at those forces.
    for (const int i : force) {
        CHECK(std::abs(run.response.forces[i] - run.state.forces[i]) <= 1.0e-7);
    }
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

// Affine model that declares by itself that it hands up its moments.
struct MomentAffine : fe2::AffineLocal {
    using fe2::AffineLocal::AffineLocal;

    [[nodiscard]] fe2::SectionResponse response(double width, double height, double h_pert) const
    {
        auto response = fe2::AffineLocal::response(width, height, h_pert);
        response.upscaling = fe2::Upscaling::moments;
        return response;
    }
};

// Beam whose section has no way to keep its own law, and its model.
struct PlainBeam {
    int num_injected{0};

    void override_tangent(std::size_t, const Matrix6&) { ++num_injected; }
    void override_forces(std::size_t, const Vector6&, const Vector6&) {}
    void clear_overrides(std::size_t) {}
};
struct PlainModel {
    using element_type = PlainBeam;
    std::vector<PlainBeam> beams{PlainBeam{}};
    [[nodiscard]] std::vector<PlainBeam>& elements() { return beams; }
};

static_assert(fe2::LawSharing<BeamElement>);
static_assert(fe2::LawSharing<elem::Beam<mat::Timoshenko3D, 3, kin::beam::Corotational>>);
static_assert(fe2::LawSharing<elem::TimoshenkoBeam<2>>);
static_assert(!fe2::LawSharing<PlainBeam>);

} // namespace

TEST_CASE("a section hands up its six resultants by default")
{
    CHECK(fe2::ConjugateOptions{}.upscaling == fe2::Upscaling::section);
    CHECK(fe2::SectionResponse{}.upscaling == fe2::Upscaling::section);
    CHECK(to_string(fe2::Upscaling::section) == "section");
    CHECK(to_string(fe2::Upscaling::moments) == "moments");
}

TEST_CASE("moments alone need a local model solved at the macro forces")
{
    const auto build = [](fe2::Downscaling downscaling) {
        return [downscaling] {
            auto options = moment_options();
            options.downscaling = downscaling;
            (void)fe2::ConjugateLocal{fe2::AffineLocal{0, coupled_tangent()}, options};
        };
    };
    CHECK_NOTHROW(build(fe2::Downscaling::mixed)());
    CHECK(is_usage_error(build(fe2::Downscaling::kinematic)));
    CHECK(is_usage_error(build(fe2::Downscaling::dual)));
}

TEST_CASE("the response says which resultants it hands up")
{
    const auto declared = [](auto inner, fe2::ConjugateOptions options) {
        fe2::ConjugateLocal local{std::move(inner), options};
        fe2::SectionKinematics face_a;
        fe2::SectionKinematics face_b;
        face_b.centroid = Eigen::Vector3d{0.75, 0.0, 0.0};
        local.drive(face_a, face_b);
        local.set_macro_state({});
        REQUIRE(local.solve_step(0.0).converged);
        return local.response(b, h).upscaling;
    };
    for (const auto station : {fe2::Station::face_b, fe2::Station::midspan}) {
        CAPTURE(to_string(station));
        auto options = moment_options();
        options.station = station;
        CHECK(declared(fe2::AffineLocal{0, coupled_tangent()}, options) == fe2::Upscaling::moments);
        options.upscaling = fe2::Upscaling::section;
        CHECK(declared(fe2::AffineLocal{0, coupled_tangent()}, options) == fe2::Upscaling::section);
        // A model of the user that hands up its moments keeps its choice inside the wrapper.
        CHECK(declared(MomentAffine{0, coupled_tangent()}, options) == fe2::Upscaling::moments);
    }
}

TEST_CASE("the moments are those of the affine law at the given forces")
{
    Matrix6 D = coupled_tangent();
    D(1, 0) = -90.0; // a tangent without major symmetry outside its force block
    const auto feedback = fe2::detail::moment_feedback(D, section_tangent());

    // The law s = s₀ + D (e − e₀), solved for the strains that carry the forces F.
    Vector6 s0;
    s0 << -0.20, 0.010, 0.075, 0.030, 0.0, 0.002;
    const Eigen::Vector3d kappa{1.0e-3, -2.0e-3, 5.0e-4}; // e_M − e_M⁰
    const Eigen::Vector3d F{-0.26, 0.035, -0.010};
    const Eigen::Vector3d dF = F - s0(force);
    const Eigen::Matrix3d D_FF = D(force, force);
    const Eigen::Matrix3d D_FM = D(force, moment);
    const Eigen::Matrix3d D_MF = D(moment, force);
    const Eigen::Matrix3d D_MM = D(moment, moment);
    const Eigen::Vector3d axial_shear = D_FF.fullPivLu().solve(dF - D_FM * kappa);
    const Eigen::Vector3d expected = s0(moment) + D_MF * axial_shear + D_MM * kappa;

    Vector6 de = Vector6::Zero();
    de(moment) = kappa;
    de(force) = Eigen::Vector3d{3.0, -4.0, 5.0}; // must not enter
    Vector6 law = Vector6::Constant(7.0);        // nor the moments of the macro law
    law(force) = F;
    const Vector6 s = s0 + feedback.law_share * (law - s0) + feedback.tangent * de;
    CHECK((s(moment) - expected).norm() <= 1.0e-12 * expected.norm());
    CHECK((s(force) - F).norm() <= 1.0e-15);

    // The same law with axial and shear strains that also carry the curvatures, as those measured
    // along the chord of a prism do, gives the same feedback.
    Matrix6 along_chord = Matrix6::Identity();
    along_chord(3, 2) = 0.125;
    along_chord(4, 1) = -0.125;
    const auto chord = fe2::detail::moment_feedback(D * along_chord, section_tangent());
    CHECK((chord.tangent - feedback.tangent).norm() <= 1.0e-12 * feedback.tangent.norm());
    CHECK((chord.law_share - feedback.law_share).norm() <= 1.0e-12 * feedback.law_share.norm());
}

TEST_CASE("a section without coupling keeps its bending tangent")
{
    const Matrix6 K = section_tangent();
    const auto feedback = fe2::detail::moment_feedback(0.5 * K, K);
    const Eigen::Matrix3d S = feedback.tangent(moment, moment);
    const Eigen::Matrix3d K_MM = K(moment, moment);
    CHECK((S - 0.5 * K_MM).norm() == 0.0);
    Matrix6 share = Matrix6::Zero();
    share(0, 0) = share(3, 3) = share(4, 4) = 1.0;
    CHECK(feedback.law_share == share);
}

TEST_CASE("the inverse of the force block is bounded by the floor")
{
    const Matrix6 K = section_tangent();
    // Axial stiffness lost, and then negative: the two are raised to the same floor.
    Matrix6 D = coupled_tangent();
    D(0, 0) = 0.0;
    D(0, 3) = D(3, 0) = 0.0;
    const auto lost = fe2::detail::moment_feedback(D, K);
    D(0, 0) = -0.3 * K(0, 0);
    const auto negative = fe2::detail::moment_feedback(D, K);
    CHECK((lost.law_share - negative.law_share).norm() <= 1.0e-12 * lost.law_share.norm());
    const double bound = std::abs(D(2, 0)) / (fe2::detail::force_block_floor * K(0, 0));
    CHECK(std::abs(lost.law_share(2, 0)) == doctest::Approx(bound));

    // A larger floor gives a smaller share, and none changes the moments at the reference state,
    // where the law carries F₀ and the curvatures are those of the response.
    const auto softer = fe2::detail::moment_feedback(D, K, 0.1);
    CHECK(std::abs(softer.law_share(2, 0)) == doctest::Approx(bound / 100.0));

    // A force without stiffness in the virgin section stays out of the inverse.
    Matrix6 K_axial = K;
    K_axial.row(4).setZero();
    K_axial.col(4).setZero();
    const auto partial = fe2::detail::moment_feedback(coupled_tangent(), K_axial);
    CHECK(partial.law_share.allFinite());
    CHECK(partial.law_share(1, 4) == 0.0);
    CHECK(partial.law_share(2, 4) == 0.0);
}

TEST_CASE("a beam that cannot keep its own law takes the six resultants only")
{
    PlainModel model;
    fe2::BeamBridge bridge{model};
    fe2::SectionResponse response;
    CHECK_NOTHROW(bridge.inject(response));
    CHECK(model.beams[0].num_injected == 1);
    response.upscaling = fe2::Upscaling::moments;
    CHECK(is_usage_error([&] { bridge.inject(response); }));
    CHECK(model.beams[0].num_injected == 1);
}

TEST_CASE("a local model with the law of the section leaves the frame as it was")
{
    const auto run = run_affine(section_tangent());
    REQUIRE(run.accepted);
    check_station(run);
    const Eigen::Vector3d tip = elastic_tip();
    CHECK((run.tip - tip).norm() <= 1.0e-8 * tip.norm());
}

TEST_CASE("the station takes the curvature that the local law needs")
{
    const Matrix6 D = coupled_tangent();
    const auto run = run_affine(D);
    REQUIRE(run.accepted);
    CHECK(run.response.upscaling == fe2::Upscaling::moments);
    check_station(run);

    // Strains of the local law under the six resultants of the station: the curvatures and the
    // twist are those of the macro section, the axial and shear strains are not.
    const Vector6 local_strain = D.fullPivLu().solve(run.state.forces);
    const double curvature = local_strain(moment).norm();
    CHECK((run.state.strain(moment) - local_strain(moment)).norm() <= 1.0e-6 * curvature);
    CHECK(std::abs(run.state.strain[0] - local_strain[0]) > 0.2 * std::abs(run.state.strain[0]));

    // The frame bends more than with the law of the macro section.
    CHECK(std::abs(run.tip[1]) > 1.05 * std::abs(elastic_tip()[1]));
}

TEST_CASE_FIXTURE(QuietSolvers, "a prism past its yield stress closes with the frame")
{
    const auto run = run_block();
    REQUIRE(run.accepted);
    CHECK(run.num_iter < 30);
    check_station(run);
    const Matrix6 K = section_tangent();
    const double elastic_kappa = run.state.forces[2] / K(2, 2);
    MESSAGE("curvature " << run.state.strain[2] << " against " << elastic_kappa
                         << " of the elastic section, after " << run.num_iter << " exchanges");
    CHECK(std::abs(run.state.strain[2]) > 1.5 * std::abs(elastic_kappa));
}

TEST_CASE_FIXTURE(QuietSolvers, "a run goes on from its restart file with the same bits")
{
    const std::string file = (test::out_dir("fe2.moment_feedback") / "frame.ckpt").string();
    const auto whole = run_block();
    REQUIRE(run_block({.file = file, .last = 2}).accepted);
    const auto rest = run_block({.file = file, .resumes = true});
    REQUIRE(rest.accepted);
    CHECK(rest.num_iter == whole.num_iter);
    CHECK(rest.tip == whole.tip);
    CHECK(rest.state.strain == whole.state.strain);
    CHECK(rest.state.forces == whole.state.forces);
    CHECK(rest.response.forces == whole.response.forces);
    CHECK(rest.response.tangent == whole.response.tangent);
    CHECK(rest.response.upscaling == fe2::Upscaling::moments);
}
