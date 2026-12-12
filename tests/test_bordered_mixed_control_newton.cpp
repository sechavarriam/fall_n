// Tests the bordered Newton solver for equilibrium augmented with a mixed control constraint.

#include <cmath>

#include <Eigen/Dense>

#include "doctest.h"

#include "src/analysis/BorderedMixedControlNewton.hh"

using namespace fall_n;

TEST_CASE("linear displacement control reaches the consistent load") {
    auto evaluator = [](const BorderedMixedControlState& state) {
        const double u = state.unknowns[0];
        const double lambda = state.load_parameter;

        BorderedMixedControlEvaluation e;
        e.residual = Eigen::VectorXd::Constant(1, 10.0 * u - lambda);
        e.tangent = Eigen::MatrixXd::Constant(1, 1, 10.0);
        e.load_column = Eigen::VectorXd::Constant(1, -1.0);
        e.constraint = u - 2.0;
        e.constraint_gradient = Eigen::VectorXd::Constant(1, 1.0);
        e.constraint_load_derivative = 0.0;
        return e;
    };

    BorderedMixedControlState state;
    state.unknowns = Eigen::VectorXd::Zero(1);
    state.load_parameter = 0.0;

    const auto result = solve_bordered_mixed_control_newton(
        std::move(state),
        evaluator,
        BorderedMixedControlNewtonSettings{
            .line_search_enabled = false});

    REQUIRE(result.converged());
    // The augmented solve enforces u = 2 and recovers lambda = 10 u.
    CHECK(std::abs(result.state.unknowns[0] - 2.0) < 1.0e-12);
    CHECK(std::abs(result.state.load_parameter - 20.0) < 1.0e-12);
}

TEST_CASE("nonlinear mixed arc constraint is closed") {
    constexpr double radius = 0.25;
    auto evaluator = [](const BorderedMixedControlState& state) {
        const double u = state.unknowns[0];
        const double lambda = state.load_parameter;

        BorderedMixedControlEvaluation e;
        e.residual = Eigen::VectorXd::Constant(1, u * u - lambda);
        e.tangent = Eigen::MatrixXd::Constant(1, 1, 2.0 * u);
        e.load_column = Eigen::VectorXd::Constant(1, -1.0);
        e.constraint =
            (u - 1.0) * (u - 1.0) +
            (lambda - 1.0) * (lambda - 1.0) -
            radius * radius;
        e.constraint_gradient =
            Eigen::VectorXd::Constant(1, 2.0 * (u - 1.0));
        e.constraint_load_derivative = 2.0 * (lambda - 1.0);
        return e;
    };

    BorderedMixedControlState state;
    state.unknowns = Eigen::VectorXd::Constant(1, 1.15);
    state.load_parameter = 1.15;

    const auto result = solve_bordered_mixed_control_newton(
        std::move(state),
        evaluator,
        BorderedMixedControlNewtonSettings{
            .residual_tolerance = 1.0e-12,
            .constraint_tolerance = 1.0e-12,
            .line_search_enabled = true});

    REQUIRE(result.converged());
    // Equilibrium residual u^2 - lambda is closed.
    CHECK(std::abs(
              result.state.unknowns[0] * result.state.unknowns[0] -
              result.state.load_parameter) < 1.0e-10);
    // Arc constraint is closed.
    CHECK(std::abs(
              (result.state.unknowns[0] - 1.0) *
                  (result.state.unknowns[0] - 1.0) +
              (result.state.load_parameter - 1.0) *
                  (result.state.load_parameter - 1.0) -
              radius * radius) < 1.0e-10);
}

TEST_CASE("inconsistent callback dimensions are rejected") {
    auto evaluator = [](const BorderedMixedControlState&) {
        BorderedMixedControlEvaluation e;
        e.residual = Eigen::VectorXd::Zero(2);
        e.tangent = Eigen::MatrixXd::Identity(1, 1);
        e.load_column = Eigen::VectorXd::Ones(1);
        e.constraint_gradient = Eigen::VectorXd::Ones(1);
        return e;
    };

    BorderedMixedControlState state;
    state.unknowns = Eigen::VectorXd::Zero(1);

    const auto result = solve_bordered_mixed_control_newton(
        std::move(state),
        evaluator);

    CHECK(result.status ==
          BorderedMixedControlNewtonStatus::invalid_evaluation);
}
