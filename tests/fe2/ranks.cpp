// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The local models of a two-scale analysis divided among the ranks of a communicator, against the
// run that solves all of them on one rank. With a macro model that every rank repeats the two give
// the same bits, and with a macro model divided too they agree to rounding. A run that goes on from
// its restart file gives the bits of the run without the stop.

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"
#include "ranks.hh"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/fe2/AffineLocal.hh>
#include <fall_n/fe2/Analysis.hh>
#include <fall_n/fe2/BeamBridge.hh>
#include <fall_n/fe2/ConjugateLocal.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/RankExecutor.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mesh/Lagrange.hh>

namespace {

using namespace fall_n;

constexpr double b = 0.30;                             // section width [m]
constexpr double h = 0.50;                             // section height [m]
constexpr double E = 30000.0;                          // Young's modulus [MPa]
constexpr std::size_t num_beams = 4;                   // macro elements
constexpr double span = 3.0;                           // length of the cantilever [m]
constexpr std::array<std::size_t, 3> coupled{0, 1, 3}; // elements with a local model

using BeamElement = elem::Beam<mat::Timoshenko3D, 3>;
using Block = fe2::ContinuumLocal<>;
using Local = fe2::ConjugateLocal<Block>;

/// What a run leaves, the same on every rank.
struct CoupledRun {
    bool accepted{true};
    fe2::StopReason stop_reason{};
    Eigen::Vector3d tip{Eigen::Vector3d::Zero()};
    std::vector<fe2::SectionResponse> responses;
    std::vector<int> iterations;
    std::size_t num_solves{0};
};

/// The part of the three load steps that a run takes.
struct Leg {
    std::string file{};  ///< restart file; empty for none
    bool resumes{false}; ///< it starts from the file instead of writing it
    std::size_t last{3}; ///< step after which it stops
};

/// A cantilever of elastic beams with a J2 prism at three of its sections, in three load steps.
///
/// \param comm      communicator of the macro model
/// \param coupling  mode of the coupling
/// \param make_executor  callable that takes the bridge and the sites and gives the executor
/// \param leg       steps of the run
template <typename MakeExecutor>
CoupledRun
run(MPI_Comm comm, fe2::Coupling coupling, MakeExecutor make_executor, const Leg& leg = {})
{
    Domain<3> domain{comm};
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
    std::vector<fe2::Site> sites;
    for (const std::size_t element : coupled) {
        sites.push_back(bridge.find_site(element));
    }
    const auto executor = make_executor(bridge, sites);
    std::vector<bool> is_here(sites.size(), true);
    if constexpr (fe2::SiteOwning<decltype(executor)>) {
        for (std::size_t i = 0; i < sites.size(); ++i) {
            is_here[i] = executor.owns(i);
        }
    }

    fe2::Coordinator coordinator;
    for (std::size_t i = 0; i < sites.size(); ++i) {
        if (is_here[i]) {
            coordinator.add(bridge.extract_ends(coupled[i]));
        }
    }
    if (std::ranges::contains(is_here, true)) {
        coordinator.build({.width = b, .height = h, .nx = 1, .ny = 2, .nz = 2});
    }

    const Material steel{
        mat::J2Plasticity<mat::Solid3D>{{.E = E, .nu = 0.2, .sigma_y = 3.0, .H = 3000.0}}};
    fe2::CoupledModel<fe2::BeamBridge<Model<BeamElement>>, Local> coupled_model{bridge};
    std::size_t block = 0;
    for (std::size_t i = 0; i < sites.size(); ++i) {
        if (!is_here[i]) {
            coupled_model.add(sites[i]);
            continue;
        }
        Block prism{
            coordinator.domains()[block++],
            fe2::Materials{.concrete = steel},
            {.newton = {.max_iter = 30, .atol = 1.0e-10, .rtol = 1.0e-9}, .vtk = {.interval = 0}}};
        coupled_model.add(sites[i], Local{std::move(prism), {.station = fe2::Station::midspan}});
    }

    NonlinearAnalysis solver{model};
    solver.set_log(solve::Trace::off);
    fe2::Analysis analysis{solver,
                           std::move(coupled_model),
                           {.coupling = coupling,
                            .max_iter = 20,
                            .rtol = {.force = 1.0e-6, .tangent = 1.0e-4},
                            .section = {.width = b, .height = h}},
                           executor};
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
        out.iterations.push_back(analysis.report().num_iter);
        out.num_solves += static_cast<std::size_t>(analysis.report().runtime.num_solves);
    }
    out.stop_reason = analysis.report().stop_reason;
    out.responses = analysis.responses();
    out.tip = io::translation(model, num_beams);
    return out;
}

/// The run of one rank, with all the local models.
CoupledRun run_alone(fe2::Coupling coupling)
{
    return run(PETSC_COMM_SELF, coupling,
               [](const auto&, const auto&) { return fe2::SerialExecutor{}; });
}

void check_equal(const CoupledRun& a, const CoupledRun& b)
{
    CAPTURE(fe2::to_string(a.stop_reason));
    CAPTURE(a.iterations.size());
    CHECK(a.accepted);
    CHECK(b.accepted);
    CHECK(a.tip == b.tip);
    CHECK(a.iterations == b.iterations);
    CHECK(a.num_solves == b.num_solves);
    REQUIRE(a.responses.size() == b.responses.size());
    for (std::size_t i = 0; i < a.responses.size(); ++i) {
        CHECK(a.responses[i].site.element_id == b.responses[i].site.element_id);
        CHECK(a.responses[i].status == b.responses[i].status);
        CHECK(a.responses[i].forces == b.responses[i].forces);
        CHECK(a.responses[i].tangent == b.responses[i].tangent);
        CHECK(a.responses[i].strain_ref == b.responses[i].strain_ref);
        CHECK(a.responses[i].spectrum.lowest == b.responses[i].spectrum.lowest);
    }
}

/// Bridge without a macro model, for the checks of the constructor and of the failures.
struct StillBridge {
    [[nodiscard]] fe2::SectionState extract(const fe2::Site& site) const { return {.site = site}; }
    [[nodiscard]] fe2::BeamEnds extract_ends(std::size_t) const { return {}; }
    void inject(const fe2::SectionResponse&) {}
    void clear(const fe2::Site&) {}
};

/// Macro solver that only counts its steps.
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

/// Local model whose commit fails.
struct FailingLocal : fe2::AffineLocal {
    using fe2::AffineLocal::AffineLocal;
    void commit() { throw std::runtime_error{"the local model cannot commit"}; }
};

} // namespace

TEST_CASE("the executor gives each site to one rank")
{
    const fe2::RankExecutor ranks{PETSC_COMM_WORLD};
    int num_ranks = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &num_ranks);
    std::array<int, 7> visits{};
    ranks.for_each(visits.size(), [&](std::size_t i) { ++visits[i]; });
    for (std::size_t i = 0; i < visits.size(); ++i) {
        CHECK(visits[i] == (ranks.owns(i) ? 1 : 0));
        CHECK(ranks.owner(i) == static_cast<int>(i) % num_ranks);
    }
    MPI_Allreduce(MPI_IN_PLACE, visits.data(), 7, MPI_INT, MPI_SUM, PETSC_COMM_WORLD);
    CHECK(visits == std::array<int, 7>{1, 1, 1, 1, 1, 1, 1});

    const fe2::RankExecutor listed{PETSC_COMM_WORLD, std::vector<int>{0, num_ranks - 1}};
    CHECK(listed.owner(1) == num_ranks - 1);
    CHECK_THROWS_AS((void)listed.owner(2), Error);
    CHECK_THROWS_AS((fe2::RankExecutor{PETSC_COMM_WORLD, std::vector<int>{num_ranks}}), Error);
}

TEST_CASE("sites of unequal cost are balanced")
{
    const std::array<double, 4> costs{1.0, 5.0, 2.0, 4.0};
    const auto ranks = fe2::RankExecutor::by_cost(PETSC_COMM_WORLD, costs);
    int num_ranks = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &num_ranks);
    std::vector<double> loads(static_cast<std::size_t>(num_ranks), 0.0);
    for (std::size_t i = 0; i < costs.size(); ++i) {
        loads[static_cast<std::size_t>(ranks.owner(i))] += costs[i];
    }
    const double largest = std::ranges::max(loads);
    CHECK(largest == (num_ranks == 1 ? 12.0 : num_ranks == 2 ? 6.0 : 5.0));
}

TEST_CASE("divided local models give the bits of one rank")
{
    for (const auto coupling :
         {fe2::Coupling::one_way, fe2::Coupling::lagged, fe2::Coupling::two_way}) {
        CAPTURE(static_cast<int>(coupling));
        const CoupledRun alone = run_alone(coupling);
        const CoupledRun divided = run(PETSC_COMM_SELF, coupling, [](const auto&, const auto&) {
            return fe2::RankExecutor{PETSC_COMM_WORLD};
        });
        check_equal(alone, divided);
        CHECK(alone.num_solves > 0);
    }
}

TEST_CASE("a two-scale run goes on from its restart file with the same bits")
{
    const std::string file = (test::shared_dir("fe2.ranks") / "frame.ckpt").string();
    const auto executor = [](const auto&, const auto&) {
        return fe2::RankExecutor{PETSC_COMM_WORLD};
    };
    for (const auto coupling :
         {fe2::Coupling::one_way, fe2::Coupling::lagged, fe2::Coupling::two_way}) {
        CAPTURE(static_cast<int>(coupling));
        const CoupledRun whole = run(PETSC_COMM_SELF, coupling, executor);
        REQUIRE(run(PETSC_COMM_SELF, coupling, executor, {.file = file, .last = 2}).accepted);
        CoupledRun rest = run(PETSC_COMM_SELF, coupling, executor, {.file = file, .resumes = true});
        REQUIRE(rest.iterations.size() == 1);
        CHECK(rest.iterations.back() == whole.iterations.back());
        rest.iterations = whole.iterations;
        rest.num_solves = whole.num_solves;
        check_equal(rest, whole);
    }
}

TEST_CASE("a divided macro model gives the numbers of one rank")
{
    const CoupledRun alone = run_alone(fe2::Coupling::two_way);
    const CoupledRun divided =
        run(PETSC_COMM_WORLD, fe2::Coupling::two_way,
            [](const auto& bridge, const std::vector<fe2::Site>& sites) {
                return fe2::RankExecutor{PETSC_COMM_WORLD, bridge.owners(sites)};
            });
    CHECK(divided.accepted);
    CHECK(divided.iterations == alone.iterations);
    CHECK((divided.tip - alone.tip).norm() <= 1.0e-8 * alone.tip.norm());
    REQUIRE(divided.responses.size() == alone.responses.size());
    for (std::size_t i = 0; i < alone.responses.size(); ++i) {
        const auto& expected = alone.responses[i];
        CHECK((divided.responses[i].forces - expected.forces).norm() <=
              1.0e-7 * expected.forces.norm());
        CHECK((divided.responses[i].tangent - expected.tangent).norm() <=
              1.0e-6 * expected.tangent.norm());
    }
}

TEST_CASE("every site has its local model where it is solved")
{
    const fe2::RankExecutor ranks{PETSC_COMM_WORLD, std::vector<int>{0, 0}};
    const fe2::AffineLocal local{0, Eigen::Matrix<double, 6, 6>::Identity()};
    StillSolver solver;

    fe2::CoupledModel<StillBridge, fe2::AffineLocal> missing{StillBridge{}};
    missing.add(fe2::Site{});
    missing.add(fe2::Site{});
    CHECK(missing.num_sites() == 2);
    CHECK(missing.local(0) == nullptr);
    CHECK_THROWS_AS((fe2::Analysis{solver, missing, fe2::AnalysisOptions{}, ranks}), Error);
    CHECK_THROWS_AS((fe2::Analysis{solver, missing}), Error);

    fe2::CoupledModel<StillBridge, fe2::AffineLocal> extra{StillBridge{}};
    extra.add(fe2::Site{}, local);
    extra.add(fe2::Site{}, local);
    int num_ranks = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &num_ranks);
    if (num_ranks > 1) { // the ranks after the first solve no site and hold two local models
        CHECK_THROWS_AS((fe2::Analysis{solver, extra, fe2::AnalysisOptions{}, ranks}), Error);
    }
}

TEST_CASE("a local model that fails on one rank stops them all")
{
    const fe2::RankExecutor ranks{PETSC_COMM_WORLD, std::vector<int>{0}};
    fe2::CoupledModel<StillBridge, FailingLocal> model{StillBridge{}};
    if (test::world_rank() == 0) {
        FailingLocal local{0, Eigen::Matrix<double, 6, 6>::Identity()};
        local.set_commit_rule(solve::CommitRule::manual);
        model.add(fe2::Site{}, std::move(local));
    } else {
        model.add(fe2::Site{});
    }
    StillSolver solver;
    fe2::Analysis analysis{solver, std::move(model), {.coupling = fe2::Coupling::one_way}, ranks};
    CHECK_THROWS(analysis.step());
}
