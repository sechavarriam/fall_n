// Tests the bordered Newton solver for equilibrium augmented with a mixed control constraint.

#include <cmath>

#include <Eigen/Dense>

#include "doctest.h"

#include "src/analysis/BorderedMixedControlNewton.hh"

using namespace fall_n;

TEST_CASE("linear displacement control reaches the consistent load") {
    auto evaluator = [](const solve::bordered::detail::DenseState& state) {
        const double u = state.u[0];
        const double lambda = state.lambda;

        solve::bordered::detail::DenseSystem e;
        e.residual = Eigen::VectorXd::Constant(1, 10.0 * u - lambda);
        e.K_T = Eigen::MatrixXd::Constant(1, 1, 10.0);
        e.dr_dlambda = Eigen::VectorXd::Constant(1, -1.0);
        e.constraint = u - 2.0;
        e.dc_du = Eigen::VectorXd::Constant(1, 1.0);
        e.dc_dlambda = 0.0;
        return e;
    };

    solve::bordered::detail::DenseState state;
    state.u = Eigen::VectorXd::Zero(1);
    state.lambda = 0.0;

    const auto result = solve::bordered::detail::dense_newton(
        std::move(state),
        evaluator,
        solve::bordered::detail::BorderedMixedControlNewtonSettings{
            .line_search_enabled = false});

    REQUIRE(result.is_converged());
    // The augmented solve enforces u = 2 and recovers lambda = 10 u.
    CHECK(std::abs(result.state.u[0] - 2.0) < 1.0e-12);
    CHECK(std::abs(result.state.lambda - 20.0) < 1.0e-12);
}

TEST_CASE("nonlinear mixed arc constraint is closed") {
    constexpr double radius = 0.25;
    auto evaluator = [](const solve::bordered::detail::DenseState& state) {
        const double u = state.u[0];
        const double lambda = state.lambda;

        solve::bordered::detail::DenseSystem e;
        e.residual = Eigen::VectorXd::Constant(1, u * u - lambda);
        e.K_T = Eigen::MatrixXd::Constant(1, 1, 2.0 * u);
        e.dr_dlambda = Eigen::VectorXd::Constant(1, -1.0);
        e.constraint =
            (u - 1.0) * (u - 1.0) +
            (lambda - 1.0) * (lambda - 1.0) -
            radius * radius;
        e.dc_du =
            Eigen::VectorXd::Constant(1, 2.0 * (u - 1.0));
        e.dc_dlambda = 2.0 * (lambda - 1.0);
        return e;
    };

    solve::bordered::detail::DenseState state;
    state.u = Eigen::VectorXd::Constant(1, 1.15);
    state.lambda = 1.15;

    const auto result = solve::bordered::detail::dense_newton(
        std::move(state),
        evaluator,
        solve::bordered::detail::BorderedMixedControlNewtonSettings{
            .atol = 1.0e-12,
            .constraint_atol = 1.0e-12,
            .line_search_enabled = true});

    REQUIRE(result.is_converged());
    // Equilibrium residual u^2 - lambda is closed.
    CHECK(std::abs(
              result.state.u[0] * result.state.u[0] -
              result.state.lambda) < 1.0e-10);
    // Arc constraint is closed.
    CHECK(std::abs(
              (result.state.u[0] - 1.0) *
                  (result.state.u[0] - 1.0) +
              (result.state.lambda - 1.0) *
                  (result.state.lambda - 1.0) -
              radius * radius) < 1.0e-10);
}

TEST_CASE("inconsistent callback dimensions are rejected") {
    auto evaluator = [](const solve::bordered::detail::DenseState&) {
        solve::bordered::detail::DenseSystem e;
        e.residual = Eigen::VectorXd::Zero(2);
        e.K_T = Eigen::MatrixXd::Identity(1, 1);
        e.dr_dlambda = Eigen::VectorXd::Ones(1);
        e.dc_du = Eigen::VectorXd::Ones(1);
        return e;
    };

    solve::bordered::detail::DenseState state;
    state.u = Eigen::VectorXd::Zero(1);

    const auto result = solve::bordered::detail::dense_newton(
        std::move(state),
        evaluator);

    CHECK(result.status ==
          solve::bordered::NewtonStatus::invalid_input);
}

TEST_CASE("line search requires a sufficient decrease of the merit") {
    // R = atan(u) - lambda under the fixed control c = lambda. From u = 1.35
    // the full Newton step lands at u = -1.284, where the merit is still 95 %
    // of its starting value. With merit_decrease = 0.25 the bound at a = 1 is
    // half the starting merit, so the full step is cut back and the half step
    // (u = 0.033) is taken.
    auto evaluator = [](const solve::bordered::detail::DenseState& state) {
        const double u = state.u[0];
        const double lambda = state.lambda;

        solve::bordered::detail::DenseSystem e;
        e.residual = Eigen::VectorXd::Constant(1, std::atan(u) - lambda);
        e.K_T = Eigen::MatrixXd::Constant(1, 1, 1.0 / (1.0 + u * u));
        e.dr_dlambda = Eigen::VectorXd::Constant(1, -1.0);
        e.constraint = lambda;
        e.dc_du = Eigen::VectorXd::Zero(1);
        e.dc_dlambda = 1.0;
        return e;
    };

    constexpr double u0 = 1.35;
    constexpr double merit_decrease = 0.25;
    // The full step lowers the merit but misses the sufficient-decrease bound.
    const double u_full = u0 - std::atan(u0) * (1.0 + u0 * u0);
    const double ratio = std::atan(u_full) / std::atan(u0);
    REQUIRE(ratio * ratio < 1.0);
    REQUIRE(ratio * ratio > 1.0 - 2.0 * merit_decrease);

    solve::bordered::detail::DenseState state;
    state.u = Eigen::VectorXd::Constant(1, u0);
    state.lambda = 0.0;

    const auto result = solve::bordered::detail::dense_newton(
        std::move(state),
        evaluator,
        solve::bordered::detail::BorderedMixedControlNewtonSettings{
            .atol = 1.0e-12,
            .constraint_atol = 1.0e-12,
            .line_search_enabled = true,
            .armijo = merit_decrease});

    REQUIRE(result.is_converged());
    REQUIRE_FALSE(result.history.empty());
    // The first accepted step is the half step.
    CHECK(std::abs(result.history.front().alpha - 0.5) < 1.0e-12);
    CHECK(result.num_iter == 3);
    CHECK(std::abs(result.state.u[0]) < 1.0e-12);
}
