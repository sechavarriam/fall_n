// Tests for AffineSectionSubscaleModel: the requested effective operator, checkpoint
// restore, its use as the local model of a multiscale analysis, and the parallel executor:
// on thread-safe local models OpenMPExecutor gives the serial coupled steps bit for bit.

#include <array>
#include <cmath>
#include <optional>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "doctest.h"

#include "src/analysis/MultiscaleAnalysis.hh"
#include "src/analysis/MultiscaleCoordinator.hh"
#include "src/reconstruction/AffineSectionSubscaleModel.hh"

namespace {

using namespace fall_n;

struct HarnessAnalysisState {
    int step{0};
    double time{0.0};
};

struct HarnessSolverCheckpoint {
    int committed_step{0};
    int trial_step{0};
    double committed_time{0.0};
    double trial_time{0.0};
    bool auto_commit{true};
    double increment_size{1.0};
};

struct HarnessSolver {
    using checkpoint_type = HarnessSolverCheckpoint;

    int committed_step{0};
    int trial_step{0};
    double committed_time{0.0};
    double trial_time{0.0};
    bool auto_commit{true};
    double increment_size{1.0};

    bool step()
    {
        if (auto_commit) {
            ++committed_step;
            committed_time += increment_size;
            trial_step = committed_step;
            trial_time = committed_time;
        } else {
            trial_step = committed_step + 1;
            trial_time = committed_time + increment_size;
        }
        return true;
    }

    [[nodiscard]] solve::StepVerdict step_n(int n)
    {
        for (int i = 0; i < n; ++i) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }
        }
        return solve::StepVerdict::proceed;
    }

    [[nodiscard]] solve::StepVerdict step_to(double target)
    {
        while (time() + 1.0e-12 < target) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }
        }
        return solve::StepVerdict::proceed;
    }

    void set_commit_rule(bool enabled)
    {
        auto_commit = enabled;
        if (enabled) {
            trial_step = committed_step;
            trial_time = committed_time;
        }
    }

    void commit()
    {
        committed_step = trial_step;
        committed_time = trial_time;
    }

    [[nodiscard]] checkpoint_type checkpoint() const
    {
        return {
            committed_step,
            trial_step,
            committed_time,
            trial_time,
            auto_commit,
            increment_size
        };
    }

    void restore(const checkpoint_type& checkpoint)
    {
        committed_step = checkpoint.committed_step;
        trial_step = checkpoint.trial_step;
        committed_time = checkpoint.committed_time;
        trial_time = checkpoint.trial_time;
        auto_commit = checkpoint.auto_commit;
        increment_size = checkpoint.increment_size;
    }

    [[nodiscard]] double time() const noexcept
    {
        return auto_commit ? committed_time : trial_time;
    }

    [[nodiscard]] int num_steps() const noexcept
    {
        return auto_commit ? committed_step : trial_step;
    }

    [[nodiscard]] HarnessAnalysisState handoff() const noexcept
    {
        return {num_steps(), time()};
    }

    [[nodiscard]] int converged_reason() const noexcept { return 4; }
    [[nodiscard]] int num_iter() const noexcept { return 1; }
    [[nodiscard]] double residual_norm() const noexcept { return 0.0; }
};

[[nodiscard]] Eigen::Vector<double, 6>
generalized_vector(double scale)
{
    return (Eigen::Vector<double, 6>() <<
        scale,
        2.0 * scale,
        3.0 * scale,
        4.0 * scale,
        5.0 * scale,
        6.0 * scale).finished();
}

[[nodiscard]] fe2::SectionKinematics
make_section_kinematics(const Eigen::Vector<double, 6>& e)
{
    fe2::SectionKinematics kin;
    kin.eps_0 = e[0];
    kin.kappa_y = e[1];
    kin.kappa_z = e[2];
    kin.gamma_y = e[3];
    kin.gamma_z = e[4];
    kin.twist = e[5];
    return kin;
}

struct AffineBridge {
    HarnessSolver* solver{nullptr};
    Eigen::Matrix<double, 6, 6> tangent{
        Eigen::Matrix<double, 6, 6>::Identity()};
    Eigen::Vector<double, 6> bias{Eigen::Vector<double, 6>::Zero()};
    std::vector<std::optional<fe2::SectionHomogenizedResponse>> injected{};

    explicit AffineBridge(
        HarnessSolver* solver_in = nullptr,
        const Eigen::Matrix<double, 6, 6>& tangent_in =
            Eigen::Matrix<double, 6, 6>::Identity(),
        const Eigen::Vector<double, 6>& bias_in =
            Eigen::Vector<double, 6>::Zero(),
        std::size_t num_sites = 1)
        : solver{solver_in}
        , tangent{tangent_in}
        , bias{bias_in}
        , injected(num_sites)
    {}

    [[nodiscard]] fe2::ElementKinematics
    extract_element_kinematics(std::size_t element_id) const
    {
        fe2::ElementKinematics ek;
        ek.element_id = element_id;
        const auto average = generalized_vector(solver->time());
        ek.kin_A = make_section_kinematics(0.5 * average);
        ek.kin_B = make_section_kinematics(1.5 * average);
        return ek;
    }

    [[nodiscard]] fe2::MacroSectionState
    extract_section_state(const fe2::CouplingSite& site) const
    {
        fe2::MacroSectionState state;
        state.site = site;
        state.strain = generalized_vector(solver->time());
        state.forces = bias + tangent * state.strain;
        return state;
    }

    void inject_response(const fe2::SectionHomogenizedResponse& response)
    {
        injected.at(response.site.section_gp) = response;
    }

    void clear_response(const fe2::CouplingSite& site)
    {
        injected.at(site.section_gp).reset();
    }
};

[[nodiscard]] bool approx_equal(
    const Eigen::Vector<double, 6>& a,
    const Eigen::Vector<double, 6>& b,
    double tol = 1.0e-12)
{
    return (a - b).norm() <= tol;
}

} // namespace

TEST_CASE("affine subscale model exposes the requested operator contract")
{
    const Eigen::Matrix<double, 6, 6> tangent =
        (Eigen::Vector<double, 6>() << 10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
            .finished()
            .asDiagonal();
    const auto bias =
        (Eigen::Vector<double, 6>() << 1.0, -2.0, 3.0, -4.0, 5.0, -6.0)
            .finished();

    fe2::AffineSectionSubscaleModel model{7, tangent, bias};

    fe2::SectionSubproblemDrivingState driving;
    driving.face_a = make_section_kinematics(generalized_vector(0.5));
    driving.face_b = make_section_kinematics(generalized_vector(1.5));
    fall_n::fe2::apply_driving_state(model, driving);

    const auto solve = model.solve_step(0.0);
    const auto response = fall_n::fe2::effective_operator(
        model, fe2::SectionEffectiveOperatorRequest{.width = 0.30, .height = 0.40});

    const auto expected_strain = generalized_vector(1.0);
    const auto expected_forces = bias + tangent * expected_strain;

    CHECK(solve.converged);
    // the driving state reduces to the midpoint generalized strain
    CHECK(approx_equal(response.strain_ref, expected_strain));
    // the forces are the requested effective operator
    CHECK(approx_equal(response.forces, expected_forces));
    // the affine surrogate reports a non-boundary homogenization path
    CHECK(response.operator_used == fe2::HomogenizationOperator::VolumeAverage);
}

TEST_CASE("affine subscale model checkpoint restores the response state")
{
    const Eigen::Matrix<double, 6, 6> tangent =
        (Eigen::Vector<double, 6>() << 11.0, 12.0, 13.0, 14.0, 15.0, 16.0)
            .finished()
            .asDiagonal();
    fe2::AffineSectionSubscaleModel model{3, tangent};

    fe2::SectionSubproblemDrivingState first;
    first.face_a = make_section_kinematics(generalized_vector(1.0));
    first.face_b = make_section_kinematics(generalized_vector(3.0));
    fall_n::fe2::apply_driving_state(model, first);
    [[maybe_unused]] const auto first_solve = model.solve_step(0.0);
    const auto checkpoint = model.capture_checkpoint();
    const auto first_response = model.section_response(0.3, 0.3, 1.0e-6);

    fe2::SectionSubproblemDrivingState second;
    second.face_a = make_section_kinematics(generalized_vector(2.0));
    second.face_b = make_section_kinematics(generalized_vector(6.0));
    fall_n::fe2::apply_driving_state(model, second);
    [[maybe_unused]] const auto second_solve = model.solve_step(0.1);
    const auto second_response = model.section_response(0.3, 0.3, 1.0e-6);

    model.restore_checkpoint(checkpoint);
    const auto restored_response = model.section_response(0.3, 0.3, 1.0e-6);

    // changing the driving state changes the affine effective operator
    CHECK(!approx_equal(first_response.forces, second_response.forces));
    // restoring the checkpoint recovers the committed affine operator
    CHECK(approx_equal(restored_response.forces, first_response.forces));
}

TEST_CASE("multiscale analysis runs with the affine operator subscale model")
{
    using BridgeT = AffineBridge;
    using ModelT = fe2::MultiscaleModel<BridgeT, fe2::AffineSectionSubscaleModel>;
    using AnalysisT =
        fe2::MultiscaleAnalysis<HarnessSolver, BridgeT, fe2::AffineSectionSubscaleModel>;

    HarnessSolver solver;
    const Eigen::Matrix<double, 6, 6> tangent =
        (Eigen::Vector<double, 6>() << 100.0, 90.0, 80.0, 70.0, 60.0, 50.0)
            .finished()
            .asDiagonal();
    const auto bias =
        (Eigen::Vector<double, 6>() << 0.5, 0.4, 0.3, 0.2, 0.1, 0.0)
            .finished();

    ModelT model{BridgeT{&solver, tangent, bias, 1}};
    model.register_local_model(
        fe2::CouplingSite{.macro_element_id = 0, .section_gp = 0, .xi = 0.0},
        fe2::AffineSectionSubscaleModel{0, tangent, bias});

    AnalysisT analysis(
        solver,
        std::move(model),
        std::make_unique<fe2::LaggedFeedbackCoupling>(),
        std::make_unique<fe2::ForceAndTangentConvergence>(1.0e-12, 1.0e-12),
        std::make_unique<fe2::NoRelaxation>());
    analysis.set_coupling_start_step(1);

    const bool ok = analysis.step();
    const auto expected_strain = generalized_vector(1.0);
    const auto expected_forces = bias + tangent * expected_strain;

    CHECK(ok);
    // the accepted affine subscale response is injected into the macro bridge
    REQUIRE(analysis.model().macro_bridge().injected[0].has_value());
    // and matches the expected effective section forces
    CHECK(approx_equal(
        analysis.model().macro_bridge().injected[0]->forces,
        expected_forces));
    // the affine subscale model goes through the standard FE2 lifecycle
    CHECK(analysis.model().local_models()[0].end_of_step_calls() == 1);
}

// OpenMPExecutor runs the local models of a coupled step concurrently. It accepts only local
// models declared thread safe (thread_safe_local), which the affine model is. Eight sites
// with distinct full tangents, three lagged-feedback steps: the injected forces and tangents
// with four threads equal the serial ones bit for bit, so the parallel dispatch changes
// neither the arithmetic of a site nor which site a response lands on.
TEST_CASE("OpenMP executor reproduces the serial coupled steps on thread-safe local models")
{
    static_assert(fe2::thread_safe_local<fe2::AffineSectionSubscaleModel>);
    constexpr std::size_t num_sites = 8;
    constexpr int num_steps = 3;
    const Eigen::Matrix<double, 6, 6> macro_tangent =
        (Eigen::Vector<double, 6>() << 100.0, 90.0, 80.0, 70.0, 60.0, 50.0)
            .finished()
            .asDiagonal();
    const auto bias =
        (Eigen::Vector<double, 6>() << 0.5, -0.4, 0.3, -0.2, 0.1, 0.05)
            .finished();
    const auto local_tangent = [](std::size_t s) {
        Eigen::Matrix<double, 6, 6> T;
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                T(i, j) = (i == j ? 50.0 + 7.0 * static_cast<double>(s) + i : 0.0)
                          + 0.1 * static_cast<double>(s + 1) / (1.0 + i + j);
        return T;
    };

    const auto run = [&]<typename Executor>(Executor executor) {
        using ModelT = fe2::MultiscaleModel<AffineBridge, fe2::AffineSectionSubscaleModel>;
        using AnalysisT = fe2::MultiscaleAnalysis<HarnessSolver, AffineBridge,
                                             fe2::AffineSectionSubscaleModel, Executor>;
        HarnessSolver solver;
        ModelT model{AffineBridge{&solver, macro_tangent, bias, num_sites}};
        for (std::size_t s = 0; s < num_sites; ++s) {
            model.register_local_model(
                fe2::CouplingSite{.macro_element_id = 0, .section_gp = s,
                             .xi = -1.0 + 2.0 * static_cast<double>(s) / (num_sites - 1)},
                fe2::AffineSectionSubscaleModel{0, local_tangent(s), bias});
        }
        AnalysisT analysis(
            solver,
            std::move(model),
            std::make_unique<fe2::LaggedFeedbackCoupling>(),
            std::make_unique<fe2::ForceAndTangentConvergence>(1.0e-12, 1.0e-12),
            std::make_unique<fe2::NoRelaxation>(),
            std::move(executor));
        analysis.set_coupling_start_step(1);

        std::vector<Eigen::Vector<double, 6>> forces;
        std::vector<Eigen::Matrix<double, 6, 6>> tangents;
        for (int step = 0; step < num_steps; ++step) {
            REQUIRE(analysis.step());
            for (std::size_t s = 0; s < num_sites; ++s) {
                const auto& injected = analysis.model().macro_bridge().injected[s];
                REQUIRE(injected.has_value());
                forces.push_back(injected->forces);
                tangents.push_back(injected->tangent);
            }
        }
        return std::pair{forces, tangents};
    };

    const auto [serial_forces, serial_tangents] = run(fe2::SerialExecutor{});
    const auto [parallel_forces, parallel_tangents] = run(fe2::OpenMPExecutor{4});
    REQUIRE(serial_forces.size() == num_sites * num_steps);
    REQUIRE(parallel_forces.size() == serial_forces.size());
    std::size_t differ = 0;
    for (std::size_t k = 0; k < serial_forces.size(); ++k) {
        if (!(serial_forces[k] == parallel_forces[k]) ||
            !(serial_tangents[k] == parallel_tangents[k]))
            ++differ;
    }
    // every site and step: identical bits with 1 and 4 threads
    CHECK(differ == 0);
    // the sites are distinct, so a response landing on the wrong site would show
    CHECK(!(serial_forces[0] == serial_forces[1]));
}
