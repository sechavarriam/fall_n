// Tests the bordered Newton solver for equilibrium augmented with a mixed control constraint.

#include <cmath>

#include <Eigen/Dense>

#include "doctest.h"

#include "src/analysis/BorderedMixedControlNewton.hh"

using namespace fall_n;

TEST_CASE("linear displacement control reaches the consistent load") {
    auto evaluator = [](const solve::bordered::detail::BorderedMixedControlState& state) {
        const double u = state.unknowns[0];
        const double lambda = state.load_parameter;

        solve::bordered::detail::BorderedMixedControlEvaluation e;
        e.residual = Eigen::VectorXd::Constant(1, 10.0 * u - lambda);
        e.tangent = Eigen::MatrixXd::Constant(1, 1, 10.0);
        e.load_column = Eigen::VectorXd::Constant(1, -1.0);
        e.constraint = u - 2.0;
        e.constraint_gradient = Eigen::VectorXd::Constant(1, 1.0);
        e.constraint_load_derivative = 0.0;
        return e;
    };

    solve::bordered::detail::BorderedMixedControlState state;
    state.unknowns = Eigen::VectorXd::Zero(1);
    state.load_parameter = 0.0;

    const auto result = solve::bordered::detail::solve_bordered_mixed_control_newton(
        std::move(state),
        evaluator,
        solve::bordered::detail::BorderedMixedControlNewtonSettings{
            .line_search_enabled = false});

    REQUIRE(result.converged());
    // The augmented solve enforces u = 2 and recovers lambda = 10 u.
    CHECK(std::abs(result.state.unknowns[0] - 2.0) < 1.0e-12);
    CHECK(std::abs(result.state.load_parameter - 20.0) < 1.0e-12);
}

TEST_CASE("nonlinear mixed arc constraint is closed") {
    constexpr double radius = 0.25;
    auto evaluator = [](const solve::bordered::detail::BorderedMixedControlState& state) {
        const double u = state.unknowns[0];
        const double lambda = state.load_parameter;

        solve::bordered::detail::BorderedMixedControlEvaluation e;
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

    solve::bordered::detail::BorderedMixedControlState state;
    state.unknowns = Eigen::VectorXd::Constant(1, 1.15);
    state.load_parameter = 1.15;

    const auto result = solve::bordered::detail::solve_bordered_mixed_control_newton(
        std::move(state),
        evaluator,
        solve::bordered::detail::BorderedMixedControlNewtonSettings{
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
    auto evaluator = [](const solve::bordered::detail::BorderedMixedControlState&) {
        solve::bordered::detail::BorderedMixedControlEvaluation e;
        e.residual = Eigen::VectorXd::Zero(2);
        e.tangent = Eigen::MatrixXd::Identity(1, 1);
        e.load_column = Eigen::VectorXd::Ones(1);
        e.constraint_gradient = Eigen::VectorXd::Ones(1);
        return e;
    };

    solve::bordered::detail::BorderedMixedControlState state;
    state.unknowns = Eigen::VectorXd::Zero(1);

    const auto result = solve::bordered::detail::solve_bordered_mixed_control_newton(
        std::move(state),
        evaluator);

    CHECK(result.status ==
          solve::bordered::BorderedMixedControlNewtonStatus::invalid_evaluation);
}

TEST_CASE("line search requires a sufficient decrease of the merit") {
    // R = atan(u) - lambda under the fixed control c = lambda. From u = 1.35
    // the full Newton step lands at u = -1.284, where the merit is still 95 %
    // of its starting value. With merit_decrease = 0.25 the bound at a = 1 is
    // half the starting merit, so the full step is cut back and the half step
    // (u = 0.033) is taken.
    auto evaluator = [](const solve::bordered::detail::BorderedMixedControlState& state) {
        const double u = state.unknowns[0];
        const double lambda = state.load_parameter;

        solve::bordered::detail::BorderedMixedControlEvaluation e;
        e.residual = Eigen::VectorXd::Constant(1, std::atan(u) - lambda);
        e.tangent = Eigen::MatrixXd::Constant(1, 1, 1.0 / (1.0 + u * u));
        e.load_column = Eigen::VectorXd::Constant(1, -1.0);
        e.constraint = lambda;
        e.constraint_gradient = Eigen::VectorXd::Zero(1);
        e.constraint_load_derivative = 1.0;
        return e;
    };

    constexpr double u0 = 1.35;
    constexpr double merit_decrease = 0.25;
    // The full step lowers the merit but misses the sufficient-decrease bound.
    const double u_full = u0 - std::atan(u0) * (1.0 + u0 * u0);
    const double ratio = std::atan(u_full) / std::atan(u0);
    REQUIRE(ratio * ratio < 1.0);
    REQUIRE(ratio * ratio > 1.0 - 2.0 * merit_decrease);

    solve::bordered::detail::BorderedMixedControlState state;
    state.unknowns = Eigen::VectorXd::Constant(1, u0);
    state.load_parameter = 0.0;

    const auto result = solve::bordered::detail::solve_bordered_mixed_control_newton(
        std::move(state),
        evaluator,
        solve::bordered::detail::BorderedMixedControlNewtonSettings{
            .residual_tolerance = 1.0e-12,
            .constraint_tolerance = 1.0e-12,
            .line_search_enabled = true,
            .merit_decrease = merit_decrease});

    REQUIRE(result.converged());
    REQUIRE_FALSE(result.records.empty());
    // The first accepted step is the half step.
    CHECK(std::abs(result.records.front().line_search_alpha - 0.5) < 1.0e-12);
    CHECK(result.iterations == 3);
    CHECK(std::abs(result.state.unknowns[0]) < 1.0e-12);
}
