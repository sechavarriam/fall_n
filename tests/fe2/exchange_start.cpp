// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// fe2::ExchangeStart and the guess of a local model (fe2::GuessKeeping): where the iterations of
// a local solve start in each exchange of a two-way step.
//
// A guess moves the start of the iterations and not the state from which the material evolves. A
// J2 prism solved again from its own solution gives that solution with fewer iterations, and a
// guess that leads nowhere leaves the bits of the solve without it. In a coupled run the
// two starts reach the same solution. A stub that writes down what it is given shows that the
// guess belongs to one step.
//
// Units: m, MN, MPa.

#include <fall_n/fe2/Analysis.hh>

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/fe2/AffineLocal.hh>
#include <fall_n/fe2/BeamBridge.hh>
#include <fall_n/fe2/ConjugateLocal.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/CoupledModel.hh>
#include <fall_n/fe2/LocalVariant.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Steppable.hh>

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

namespace {

using namespace fall_n;

using Vector6 = Eigen::Vector<double, 6>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;
using Block = fe2::ContinuumLocal<>;

constexpr double b = 0.30;     // section width
constexpr double h = 0.50;     // section height
constexpr double E = 30000.0;  // Young's modulus
constexpr double length = 0.6; // length of the prism

[[nodiscard]] Material<mat::Solid3D> steel()
{
    return Material{
        mat::J2Plasticity<mat::Solid3D>{{.E = E, .nu = 0.2, .sigma_y = 3.0, .H = 3000.0}}};
}

[[nodiscard]] fe2::ContinuumLocalOptions block_options()
{
    return {.newton = {.max_iter = 30, .atol = 1.0e-9, .rtol = 1.0e-9}, .vtk = {.interval = 0}};
}

// Ends of the prism along the global x axis, with face B shortened and turned about y.
[[nodiscard]] fe2::BeamEnds ends_at(double shortening, double rotation)
{
    fe2::BeamEnds ends;
    ends.element_id = 0;
    ends.point_a = {0.0, 0.0, 0.0};
    ends.point_b = {length, 0.0, 0.0};
    ends.up = {0.0, 1.0, 0.0};
    ends.face_a.centroid = Eigen::Vector3d::Zero();
    ends.face_b.centroid = Eigen::Vector3d{length, 0.0, 0.0};
    ends.face_b.u_local = Eigen::Vector3d{-shortening, 0.0, 0.0};
    ends.face_b.theta_local = Eigen::Vector3d{0.0, rotation, 0.0};
    return ends;
}

// Local domain of the prism, built at a small first load.
void build_prism(fe2::Coordinator& coordinator)
{
    coordinator.add(ends_at(1.0e-5, 0.0));
    coordinator.build({.width = b, .height = h, .nx = 1, .ny = 2, .nz = 3});
}

// Drives the block at the state of the step that the cases solve again, past the yield stress,
// and solves it.
template <typename Local>
[[nodiscard]] fe2::SolveReport solve_at(Local& local, double shortening, double rotation)
{
    const auto ends = ends_at(shortening, rotation);
    local.drive(ends.face_a, ends.face_b);
    return local.solve_step(0.0);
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

// Continuum block that adds up the iterations of its solves; the count survives a restore.
struct CountedBlock : Block {
    using Block::Block;

    int num_iter{0};

    fe2::SolveReport solve_step(double time)
    {
        auto report = Block::solve_step(time);
        num_iter += static_cast<int>(report.num_iter);
        return report;
    }
};

// What a coupled run leaves.
struct CoupledRun {
    bool accepted{true};
    Eigen::Vector3d tip{Eigen::Vector3d::Zero()};
    fe2::SectionResponse response{};
    std::vector<int> exchanges;
    int local_iterations{0};
};

// A cantilever of elastic beams with a J2 prism at its fixed element, in three load steps.
[[nodiscard]] CoupledRun run_cantilever(fe2::ExchangeStart start)
{
    using BeamElement = elem::Beam<mat::Timoshenko3D, 3>;
    constexpr std::size_t num_beams = 4;
    constexpr double span = 3.0;

    Domain<3> domain;
    for (std::size_t i = 0; i <= num_beams; ++i) {
        domain.add_node(i, static_cast<double>(i) * span / num_beams, 0.0, 0.0);
    }
    for (std::size_t e = 0; e < num_beams; ++e) {
        PetscInt nodes[2] = {static_cast<PetscInt>(e), static_cast<PetscInt>(e + 1)};
        domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<1>{}, e, nodes);
    }
    domain.build();

    const Material section{mat::ElasticSection3D{{.E = E,
                                                  .G = E / 2.0,
                                                  .A = b * h,
                                                  .Iy = h * b * b * b / 12.0,
                                                  .Iz = b * h * h * h / 12.0,
                                                  .J = 0.2 * b * b * b * h,
                                                  .ky = 5.0 / 6.0,
                                                  .kz = 5.0 / 6.0}}};
    Model<BeamElement> model{domain, section};
    model.fix(bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();
    model.add_load(num_beams, 0.0, 0.03, 0.0, 0.0, 0.0, 0.0);

    fe2::BeamBridge bridge{model};
    fe2::Coordinator coordinator;
    coordinator.add(bridge.extract_ends(0));
    coordinator.build({.width = b, .height = h, .nx = 1, .ny = 2, .nz = 2});

    fe2::CoupledModel<fe2::BeamBridge<Model<BeamElement>>, CountedBlock> coupled{bridge};
    coupled.add(bridge.find_site(0),
                CountedBlock{coordinator.domains()[0], fe2::Materials{.concrete = steel()},
                             block_options()});

    NonlinearAnalysis solver{model};
    solver.set_log(solve::Trace::off);
    fe2::Analysis analysis{solver,
                           std::move(coupled),
                           {.max_iter = 20,
                            .exchange_start = start,
                            .rtol = {.force = 1.0e-6, .tangent = 1.0e-4},
                            .section = {.width = b, .height = h}}};
    CoupledRun out;
    out.accepted = analysis.initialize();
    solver.begin_incremental({.count = 3, .max_bisections = 0});
    while (out.accepted && analysis.num_steps() < 3) {
        out.accepted = analysis.step();
        out.exchanges.push_back(analysis.report().num_iter);
    }
    out.tip = io::translation(model, num_beams);
    out.response = analysis.responses().at(0);
    out.local_iterations = analysis.model().local(0)->num_iter;
    return out;
}

// Macro model whose section carries forces that no local model of these cases returns, so that no
// iterate is accepted.
struct StillBridge {
    [[nodiscard]] fe2::SectionState extract(const fe2::Site& site) const
    {
        fe2::SectionState state{.site = site};
        state.forces[0] = 1.0e6;
        return state;
    }
    [[nodiscard]] fe2::BeamEnds extract_ends(std::size_t) const { return {}; }
    void inject(const fe2::SectionResponse&) {}
    void clear(const fe2::Site&) {}
};

// Macro solver that only counts its steps.
struct StillSolver {
    using checkpoint_type = int;

    bool step()
    {
        ++num_steps_;
        return true;
    }
    solve::StepVerdict step_n(int) { return solve::StepVerdict::proceed; }
    solve::StepVerdict step_until(double) { return solve::StepVerdict::proceed; }
    [[nodiscard]] int checkpoint() const { return num_steps_; }
    void restore(const int& num_steps) { num_steps_ = num_steps; }
    [[nodiscard]] double time() const noexcept { return num_steps_; }
    [[nodiscard]] int num_steps() const noexcept { return num_steps_; }
    void set_commit_rule(solve::CommitRule) {}
    void commit() {}

private:
    int num_steps_{0};
};

// Affine model whose guess is the number of the solve that gave it. It writes down the guess in
// force at each solve, or 0 when there is none.
struct NumberedAffine : fe2::AffineLocal {
    using fe2::AffineLocal::AffineLocal;

    std::shared_ptr<std::vector<int>> taken{std::make_shared<std::vector<int>>()};
    int pending{0};

    fe2::AffineReport solve_step(double time)
    {
        taken->push_back(std::exchange(pending, 0));
        return fe2::AffineLocal::solve_step(time);
    }
    void restore(const checkpoint_type& checkpoint)
    {
        pending = 0;
        fe2::AffineLocal::restore(checkpoint);
    }
    [[nodiscard]] int guess() const { return static_cast<int>(taken->size()); }
    void set_guess(int guess) { pending = guess; }
};

// The guesses in force at each local solve of two steps of three exchanges, none accepted.
[[nodiscard]] std::vector<int> guesses_taken(fe2::ExchangeStart start)
{
    NumberedAffine local{0, Matrix6::Identity()};
    const auto taken = local.taken;
    fe2::CoupledModel<StillBridge, NumberedAffine> model{StillBridge{}};
    model.add(fe2::Site{}, std::move(local));
    StillSolver solver;
    fe2::Analysis analysis{
        solver,
        std::move(model),
        {.max_iter = 3, .exchange_start = start, .force_norm = fe2::Norm::relative}};
    CHECK_FALSE(analysis.step());
    CHECK_FALSE(analysis.step());
    return *taken;
}

} // namespace

TEST_CASE("the start of an exchange has two labels and is the start of the step by default")
{
    CHECK(fe2::AnalysisOptions{}.exchange_start == fe2::ExchangeStart::step_start);
    CHECK(to_string(fe2::ExchangeStart::step_start) == "step_start");
    CHECK(to_string(fe2::ExchangeStart::last_exchange) == "last_exchange");
}

TEST_CASE("a guess belongs to one step of the analysis")
{
    // The second and the third exchange of a step start from the solve before them. The first one
    // of the second step does not, although the step before it left a solution: it was rejected.
    CHECK(guesses_taken(fe2::ExchangeStart::last_exchange) == std::vector<int>{0, 1, 2, 0, 4, 5});
    CHECK(guesses_taken(fe2::ExchangeStart::step_start) == std::vector<int>{0, 0, 0, 0, 0, 0});
}

TEST_CASE_FIXTURE(QuietSolvers, "a block solved from its own solution gives it in fewer iterations")
{
    fe2::Coordinator coordinator;
    build_prism(coordinator);
    Block block{coordinator.domains()[0], fe2::Materials{.concrete = steel()}, block_options()};

    // Before the first solve there is no solution to give, and a guess is not taken.
    CHECK_FALSE(static_cast<bool>(block.guess()));
    REQUIRE(block.solve_step(0.0).converged);
    block.set_commit_rule(solve::CommitRule::manual);
    const auto start = block.checkpoint();

    const auto plain = solve_at(block, 2.0e-4, 6.0e-4);
    REQUIRE(plain.converged);
    REQUIRE(plain.num_iter > 2); // past the yield stress
    const Vector6 forces = block.resultants(b, h);
    auto found = block.guess();
    REQUIRE(static_cast<bool>(found));

    block.restore(start);
    const auto ends = ends_at(2.0e-4, 6.0e-4);
    block.drive(ends.face_a, ends.face_b);
    block.set_guess(std::move(found));
    const auto guessed = block.solve_step(0.0);
    REQUIRE(guessed.converged);
    CHECK(guessed.route == fe2::SolveRoute::full_step);
    CHECK_MESSAGE(guessed.num_iter < plain.num_iter,
                  guessed.num_iter << " iterations against " << plain.num_iter);
    CHECK((block.resultants(b, h) - forces).norm() <= 1.0e-7 * forces.norm());

    // The guess was spent, and the start of the step is still where the step goes back to.
    block.restore(start);
    const auto again = solve_at(block, 2.0e-4, 6.0e-4);
    CHECK(again.num_iter == plain.num_iter);
    CHECK((block.resultants(b, h) - forces).norm() == 0.0);

    // restore() drops a guess that was not used.
    block.set_guess(block.guess());
    block.restore(start);
    CHECK(solve_at(block, 2.0e-4, 6.0e-4).num_iter == plain.num_iter);
}

TEST_CASE_FIXTURE(QuietSolvers, "a guess that leads nowhere leaves the solve without it")
{
    fe2::Coordinator coordinator;
    build_prism(coordinator);
    Block block{coordinator.domains()[0], fe2::Materials{.concrete = steel()}, block_options()};
    REQUIRE(block.solve_step(0.0).converged);
    block.set_commit_rule(solve::CommitRule::manual);
    const auto start = block.checkpoint();

    const auto plain = solve_at(block, 2.0e-4, 6.0e-4);
    REQUIRE(plain.converged);
    const Vector6 forces = block.resultants(b, h);

    // The residual of these displacements is not a number, which no iteration mends.
    auto broken = block.guess();
    VecSet(broken, 1.0e200);
    block.restore(start);
    const auto ends = ends_at(2.0e-4, 6.0e-4);
    block.drive(ends.face_a, ends.face_b);
    block.set_guess(std::move(broken));
    const auto report = block.solve_step(0.0);
    CHECK(report.converged);
    CHECK(report.route == fe2::SolveRoute::full_step);
    CHECK(report.num_iter == plain.num_iter);
    CHECK((block.resultants(b, h) - forces).norm() == 0.0);
}

TEST_CASE_FIXTURE(QuietSolvers, "a local variant passes the guess to the block that it holds")
{
    fe2::Coordinator coordinator;
    build_prism(coordinator);
    fe2::LocalVariant local{
        Block{coordinator.domains()[0], fe2::Materials{.concrete = steel()}, block_options()},
        fe2::LocalFamily::continuum_hex20};
    CHECK_FALSE(static_cast<bool>(local.guess()));
    REQUIRE(local.solve_step(0.0).converged);
    local.set_commit_rule(solve::CommitRule::manual);
    const auto start = local.checkpoint();
    const auto plain = solve_at(local, 2.0e-4, 6.0e-4);
    REQUIRE(plain.converged);

    auto found = local.guess();
    local.restore(start);
    const auto ends = ends_at(2.0e-4, 6.0e-4);
    local.drive(ends.face_a, ends.face_b);
    local.set_guess(std::move(found));
    CHECK(local.solve_step(0.0).num_iter < plain.num_iter);
}

TEST_CASE("the mixed operator starts from the translation of the guess")
{
    Matrix6 tangent = Matrix6::Zero();
    tangent.diagonal() << 3600.0, 30.0, 45.0, 1200.0, 960.0, 10.0;
    fe2::ConjugateOptions options;
    options.downscaling = fe2::Downscaling::mixed;
    options.width = b;
    options.height = h;
    options.mixed.axial_stiffness = 2.0 * tangent(0, 0); // off, so that a secant is measured
    options.mixed.shear_stiffness = tangent(3, 3);
    options.mixed.force_rtol = 1.0e-6;
    options.mixed.max_solves = 40;
    fe2::ConjugateLocal local{fe2::AffineLocal{0, tangent}, options};
    local.set_commit_rule(solve::CommitRule::manual);

    fe2::SectionState state;
    state.forces[0] = -0.4;
    state.forces[4] = 0.1;
    const auto solve = [&] {
        const auto ends = ends_at(0.0, 1.0e-4);
        local.drive(ends.face_a, ends.face_b);
        local.set_macro_state(state);
        return local.solve_step(0.0).converged;
    };

    const auto start = local.checkpoint();
    REQUIRE(solve());
    REQUIRE(local.work().num_solves > 1);
    const Eigen::Vector3d offset = local.face_offset();
    const auto found = local.guess();

    // Without the guess the translation is found again; with it nothing is left to correct.
    local.restore(start);
    CHECK(local.face_offset().norm() == 0.0);
    local.set_guess(found);
    REQUIRE(solve());
    CHECK(local.work().num_solves == 1);
    CHECK((local.face_offset() - offset).norm() == 0.0);

    // The translation of the guess is a trial one until a commit accepts it.
    local.revert();
    CHECK(local.face_offset().norm() == 0.0);
}

TEST_CASE_FIXTURE(QuietSolvers, "a two-way run reaches the same solution from either start")
{
    const auto plain = run_cantilever(fe2::ExchangeStart::step_start);
    const auto warm = run_cantilever(fe2::ExchangeStart::last_exchange);
    REQUIRE(plain.accepted);
    REQUIRE(warm.accepted);
    MESSAGE("local iterations " << plain.local_iterations << " from the start of the step, "
                                << warm.local_iterations << " from the last exchange");
    CHECK(warm.exchanges == plain.exchanges);
    CHECK(warm.local_iterations < plain.local_iterations);
    CHECK((warm.tip - plain.tip).norm() <= 1.0e-7 * plain.tip.norm());
    CHECK((warm.response.forces - plain.response.forces).norm() <=
          1.0e-6 * plain.response.forces.norm());
}
