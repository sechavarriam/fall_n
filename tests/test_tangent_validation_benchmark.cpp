// Compares the tangent validation norms by the condensed operators they accept and the projected tangent cost.

#include "header_files.hh"

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <sstream>
#include <string_view>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

using namespace fall_n;

namespace {

/// Linear elastic host for the local model, so that a tangent comparison sees only the
/// coupling law and not the nonlinearity of the concrete.
class ElasticConcreteFactory final : public ConcreteMaterialFactory {
    double E_;   ///< Young's modulus [F/L²]
    double nu_;  ///< Poisson's ratio [-]
public:
    ElasticConcreteFactory(double E, double nu) : E_{E}, nu_{nu} {}

    Material<mat::Solid3D> create() const override
    {
        mat::ContinuumIsotropicElasticMaterial law{E_, nu_};
        return Material<mat::Solid3D>{law, mat::ElasticUpdate{}};
    }

    std::unique_ptr<ConcreteMaterialFactory> clone() const override
    {
        return std::make_unique<ElasticConcreteFactory>(*this);
    }
};

[[nodiscard]] fe2::ElementKinematics make_ek(
    std::size_t id,
    const Eigen::Vector3d& u_B,
    const Eigen::Vector3d& theta_B)
{
    fe2::ElementKinematics ek;
    ek.element_id = id;
    ek.endpoint_A = {0.0, 0.0, 0.0};
    ek.endpoint_B = {1.0, 0.0, 0.0};
    ek.up_direction = {0.0, 1.0, 0.0};

    ek.kin_A.centroid = Eigen::Vector3d{0.0, 0.0, 0.0};
    ek.kin_A.R = Eigen::Matrix3d::Identity();
    ek.kin_A.u_local = Eigen::Vector3d::Zero();
    ek.kin_A.theta_local = Eigen::Vector3d::Zero();
    ek.kin_A.E = 200.0;
    ek.kin_A.G = 80.0;
    ek.kin_A.nu = 0.25;

    ek.kin_B = ek.kin_A;
    ek.kin_B.centroid = Eigen::Vector3d{1.0, 0.0, 0.0};
    ek.kin_B.u_local = u_B;
    ek.kin_B.theta_local = theta_B;
    return ek;
}

struct BenchmarkCase {
    std::string_view name;
    Eigen::Vector3d u_B;
    Eigen::Vector3d theta_B;
};

struct BenchmarkResult {
    std::string_view name;
    double condensed_time_s{0.0};
    double fd_time_s{0.0};
    double frobenius_gap{0.0};
    double state_weighted_gap{0.0};
    double dual_energy_gap{0.0};
    bool frobenius_accepted{false};
    bool state_weighted_accepted{false};
    bool dual_energy_accepted{false};
    double projected_frobenius_time_s{0.0};
    double projected_state_weighted_time_s{0.0};
    double projected_dual_energy_time_s{0.0};
};

template <typename Fn>
[[nodiscard]] double best_of_seconds(int repeats, Fn&& fn)
{
    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < repeats; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        const std::chrono::duration<double> dt = t1 - t0;
        best = std::min(best, dt.count());
    }
    return best;
}

[[nodiscard]] bool accepted_condensed_response(
    const fe2::SectionHomogenizedResponse& response)
{
    return response.tangent_scheme
               == fe2::TangentLinearizationScheme::LinearizedCondensation
        && response.condensed_tangent_status
               == fe2::CondensedTangentStatus::Success
        && response.tangent_validation_status
               == fe2::TangentValidationStatus::Accepted;
}

// A case whose local solve does not converge returns the default result: no norm accepts
// and all times are zero.
[[nodiscard]] BenchmarkResult run_case(const BenchmarkCase& load_case,
                                       double width,
                                       double height,
                                       double tolerance)
{
    fe2::MultiscaleCoordinator coord;
    coord.add_critical_element(make_ek(
        0, load_case.u_B, load_case.theta_B));
    coord.build_sub_models(fe2::SubModelSpec{width, height, 2, 2, 4});

    fe2::NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(fe2::RegularizationPolicyKind::None, 0.0);

    const auto solve = ev.solve_step(0.0);
    if (!solve.converged) {
        return BenchmarkResult{load_case.name};
    }

    ev.set_tangent_computation_mode(
        fe2::TangentComputationMode::PreferLinearizedCondensation);
    const double condensed_time = best_of_seconds(3, [&]() {
        const auto response = ev.section_response(width, height, 1.0e-6);
        (void)response;
    });

    ev.set_tangent_computation_mode(
        fe2::TangentComputationMode::ForceAdaptiveFiniteDifference);
    const double fd_time = best_of_seconds(2, [&]() {
        const auto response = ev.section_response(width, height, 1.0e-6);
        (void)response;
    });

    ev.set_tangent_computation_mode(
        fe2::TangentComputationMode::
            ValidateCondensationAgainstAdaptiveFiniteDifference);
    ev.set_tangent_validation_relative_tolerance(tolerance);

    ev.set_tangent_validation_norm(
        fe2::TangentValidationNormKind::RelativeFrobenius);
    const auto frobenius = ev.section_response(width, height, 1.0e-6);

    ev.set_tangent_validation_norm(
        fe2::TangentValidationNormKind::StateWeightedFrobenius);
    const auto state_weighted = ev.section_response(width, height, 1.0e-6);

    ev.set_tangent_validation_norm(
        fe2::TangentValidationNormKind::DualEnergyScaled);
    ev.set_tangent_validation_max_column_tolerance(0.75);
    const auto dual_energy = ev.section_response(width, height, 1.0e-6);

    BenchmarkResult result;
    result.name = load_case.name;
    result.condensed_time_s = condensed_time;
    result.fd_time_s = fd_time;
    result.frobenius_gap = frobenius.tangent_validation_relative_gap;
    result.state_weighted_gap = state_weighted.tangent_validation_relative_gap;
    result.dual_energy_gap = dual_energy.tangent_validation_relative_gap;
    result.frobenius_accepted = accepted_condensed_response(frobenius);
    result.state_weighted_accepted = accepted_condensed_response(state_weighted);
    result.dual_energy_accepted = accepted_condensed_response(dual_energy);
    result.projected_frobenius_time_s =
        result.frobenius_accepted ? condensed_time : fd_time;
    result.projected_state_weighted_time_s =
        result.state_weighted_accepted ? condensed_time : fd_time;
    result.projected_dual_energy_time_s =
        result.dual_energy_accepted ? condensed_time : fd_time;
    return result;
}

}  // namespace

// With bond slip the rebar-host couplings soften. The condensed tangent must
// linearize the same coupling law as the residual, so switching bond slip on must
// change it about as much as it changes the finite-difference tangent. The host is
// linear elastic: with the Ko-Bathe concrete its secant tangent differs from the
// finite-difference one by more than the bond-slip change, and comparing the
// changes no longer cancels that gap.
TEST_CASE("the condensed tangent follows the bond-slip coupling law")
{
    constexpr double width = 0.30;
    constexpr double height = 0.30;
    fe2::MultiscaleCoordinator coord;
    coord.add_critical_element(make_ek(
        0, Eigen::Vector3d{-2.0e-4, 0.0, 0.0}, Eigen::Vector3d{0.0, 0.0, 1.0e-3}));
    fe2::SubModelSpec spec{width, height, 2, 2, 4};
    for (const double y : {-0.10, 0.10}) {
        for (const double z : {-0.10, 0.10}) {
            spec.rebar_bars.push_back({.y = y, .z = z, .area = 2.0e-4, .diameter = 0.016});
        }
    }
    coord.build_sub_models(spec);

    // A penalty of the order of the bar stiffness, and a slip reference far below
    // the coupling gaps, so every coupling sits on the softened branch, where the
    // tangent of the law is zero.
    auto tangent = [&](bool bond_slip, fe2::TangentComputationMode mode) {
        fe2::NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0,
                                    std::make_unique<ElasticConcreteFactory>(25742.96, 0.2),
                                    make_default_submodel_rebar_factory(), ".", 9999);
        ev.set_regularization_policy(fe2::RegularizationPolicyKind::None, 0.0);
        ev.set_penalty_alpha(1.0e3);
        ev.set_penalty_bond_slip_regularization(bond_slip, 1.0e-12, 0.0);
        REQUIRE(ev.solve_step(0.0).converged);
        ev.set_tangent_computation_mode(mode);
        return Eigen::MatrixXd(ev.section_response(width, height, 1.0e-6).tangent);
    };
    const auto condensed = fe2::TangentComputationMode::PreferLinearizedCondensation;
    const auto fd = fe2::TangentComputationMode::ForceAdaptiveFiniteDifference;
    const Eigen::MatrixXd K_fd = tangent(false, fd);
    const Eigen::MatrixXd d_fd = tangent(true, fd) - K_fd;
    const Eigen::MatrixXd d_cond = tangent(true, condensed) - tangent(false, condensed);

    MESSAGE("change with bond slip: finite difference " << d_fd.norm() / K_fd.norm()
            << " of the tangent, condensed minus finite difference "
            << (d_cond - d_fd).norm() / d_fd.norm() << " of that change");
    REQUIRE(d_fd.norm() > 1.0e-3 * K_fd.norm());
    // With a linear host the two changes agree to the finite-difference error.
    CHECK((d_cond - d_fd).norm() < 1.0e-6 * d_fd.norm());
}

TEST_CASE("state-weighted and dual-energy norms do not degrade on plain Frobenius")
{
    PetscOptionsSetValue(nullptr, "-snes_monitor_cancel", "");
    PetscOptionsSetValue(nullptr, "-ksp_monitor_cancel", "");

    const double W = 0.20;
    const double H = 0.20;
    const double tolerance = 4.5e-2;
    const std::array<BenchmarkCase, 4> cases{{
        {"mixed_a",
         Eigen::Vector3d{1.0e-4, 2.5e-5, -1.5e-5},
         Eigen::Vector3d{2.0e-5, 1.0e-5, -1.5e-5}},
        {"mixed_b",
         Eigen::Vector3d{8.0e-5, -4.0e-5, 2.0e-5},
         Eigen::Vector3d{2.5e-5, 2.0e-5, -1.0e-5}},
        {"mixed_c",
         Eigen::Vector3d{6.0e-5, 3.5e-5, -3.0e-5},
         Eigen::Vector3d{-2.5e-5, 1.5e-5, 2.0e-5}},
        {"mixed_d",
         Eigen::Vector3d{9.0e-5, -2.5e-5, 4.0e-5},
         Eigen::Vector3d{1.0e-5, -2.0e-5, 2.5e-5}},
    }};

    int frobenius_accepts = 0;
    int state_weighted_accepts = 0;
    int dual_energy_accepts = 0;
    double projected_frobenius_time = 0.0;
    double projected_state_weighted_time = 0.0;
    double projected_dual_energy_time = 0.0;

    // Per-case gaps and acceptances, printed only when a check fails.
    std::ostringstream table;
    for (const auto& load_case : cases) {
        const auto result = run_case(load_case, W, H, tolerance);
        frobenius_accepts += result.frobenius_accepted ? 1 : 0;
        state_weighted_accepts += result.state_weighted_accepted ? 1 : 0;
        dual_energy_accepts += result.dual_energy_accepted ? 1 : 0;
        projected_frobenius_time += result.projected_frobenius_time_s;
        projected_state_weighted_time += result.projected_state_weighted_time_s;
        projected_dual_energy_time += result.projected_dual_energy_time_s;

        table << "\n  " << result.name
              << ": gap_F = " << result.frobenius_gap
              << ", gap_SW = " << result.state_weighted_gap
              << ", gap_DE = " << result.dual_energy_gap
              << ", accepted F/SW/DE = " << result.frobenius_accepted << "/"
              << result.state_weighted_accepted << "/"
              << result.dual_energy_accepted
              << ", t_cond = " << result.condensed_time_s
              << " s, t_fd = " << result.fd_time_s << " s";
    }

    const double projected_speedup =
        projected_state_weighted_time > 0.0
            ? projected_frobenius_time / projected_state_weighted_time
            : 1.0;

    INFO("tolerance = " << tolerance << table.str());
    INFO("accepts F/SW/DE = " << frobenius_accepts << "/" << state_weighted_accepts
         << "/" << dual_energy_accepts);
    INFO("projected time F/SW/DE = " << projected_frobenius_time << "/"
         << projected_state_weighted_time << "/" << projected_dual_energy_time
         << " s, projected speedup = " << projected_speedup);

    // The state-weighted norm accepts no fewer condensed operators and does not raise
    // the projected tangent cost.
    CHECK(state_weighted_accepts >= frobenius_accepts);
    CHECK(projected_state_weighted_time
          <= projected_frobenius_time + 1.0e-12);
    // The same holds for the dual-energy norm.
    CHECK(dual_energy_accepts >= frobenius_accepts);
    CHECK(projected_dual_energy_time
          <= projected_frobenius_time + 1.0e-12);
    CHECK(projected_speedup >= 1.0);
}
