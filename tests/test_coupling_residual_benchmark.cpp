// Compares section-operator validation norms for FE2 coupling acceptance: the state-weighted
// and dual-energy norms must accept at least as many states as the relative Frobenius norm
// and must not raise the projected outer-iteration cost.

#include "header_files.hh"

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <string_view>
#include <vector>

#include "doctest.h"

#include "src/reconstruction/SectionOperatorValidationNorm.hh"

using namespace fall_n;

namespace {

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
    double force_gap_f{0.0};
    double force_gap_sw{0.0};
    double force_gap_de{0.0};
    double tangent_gap_f{0.0};
    double tangent_gap_sw{0.0};
    double tangent_gap_de{0.0};
    bool accepted_f{false};
    bool accepted_sw{false};
    bool accepted_de{false};
    double iteration_cost_s{0.0};
    double projected_f_time_s{0.0};
    double projected_sw_time_s{0.0};
    double projected_de_time_s{0.0};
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

[[nodiscard]] Eigen::Vector<double, 6>
reference_generalized_state(const BenchmarkCase& load_case)
{
    Eigen::Vector<double, 6> e_ref = Eigen::Vector<double, 6>::Zero();
    e_ref << load_case.u_B[0],
        load_case.theta_B[1],
        load_case.theta_B[2],
        load_case.u_B[1],
        load_case.u_B[2],
        load_case.theta_B[0];
    return e_ref;
}

[[nodiscard]] BenchmarkResult run_case(const BenchmarkCase& load_case,
                                       double width,
                                       double height,
                                       double force_tol,
                                       double tangent_tol)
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
    const auto current = ev.section_response(width, height, 1.0e-6);

    ev.set_tangent_computation_mode(
        fe2::TangentComputationMode::ForceAdaptiveFiniteDifference);
    const auto previous = ev.section_response(width, height, 1.0e-6);

    const auto e_ref = reference_generalized_state(load_case);
    const auto scales_f = fe2::make_section_operator_validation_scales(
        fe2::TangentValidationNormKind::RelativeFrobenius,
        width,
        height,
        e_ref);
    const auto scales_sw = fe2::make_section_operator_validation_scales(
        fe2::TangentValidationNormKind::StateWeightedFrobenius,
        width,
        height,
        e_ref,
        current.forces);
    const auto scales_de = fe2::make_section_operator_validation_scales(
        fe2::TangentValidationNormKind::DualEnergyScaled,
        width,
        height,
        e_ref,
        current.forces);

    const auto force_metrics_f = fe2::compute_section_vector_validation_metrics(
        current.forces, previous.forces, scales_f);
    const auto force_metrics_sw = fe2::compute_section_vector_validation_metrics(
        current.forces, previous.forces, scales_sw);
    const auto force_metrics_de = fe2::compute_section_vector_validation_metrics(
        current.forces, previous.forces, scales_de);
    const auto tangent_metrics_f = fe2::compute_section_operator_validation_metrics(
        current.tangent, previous.tangent, scales_f);
    const auto tangent_metrics_sw = fe2::compute_section_operator_validation_metrics(
        current.tangent, previous.tangent, scales_sw);
    const auto tangent_metrics_de = fe2::compute_section_operator_validation_metrics(
        current.tangent, previous.tangent, scales_de);

    ev.set_tangent_computation_mode(
        fe2::TangentComputationMode::PreferLinearizedCondensation);
    const double iteration_cost = best_of_seconds(3, [&]() {
        const auto response = ev.section_response(width, height, 1.0e-6);
        (void)response;
    });

    BenchmarkResult result;
    result.name = load_case.name;
    result.force_gap_f = force_metrics_f.relative_gap;
    result.force_gap_sw = force_metrics_sw.relative_gap;
    result.force_gap_de = force_metrics_de.relative_gap;
    result.tangent_gap_f = tangent_metrics_f.relative_gap;
    result.tangent_gap_sw = tangent_metrics_sw.relative_gap;
    result.tangent_gap_de = tangent_metrics_de.relative_gap;
    result.accepted_f =
        result.force_gap_f <= force_tol && result.tangent_gap_f <= tangent_tol;
    result.accepted_sw =
        result.force_gap_sw <= force_tol
        && result.tangent_gap_sw <= tangent_tol;
    result.accepted_de =
        result.force_gap_de <= force_tol
        && result.tangent_gap_de <= tangent_tol;
    result.iteration_cost_s = iteration_cost;
    result.projected_f_time_s =
        result.accepted_f ? iteration_cost : 2.0 * iteration_cost;
    result.projected_sw_time_s =
        result.accepted_sw ? iteration_cost : 2.0 * iteration_cost;
    result.projected_de_time_s =
        result.accepted_de ? iteration_cost : 2.0 * iteration_cost;
    return result;
}

}  // namespace

TEST_CASE("coupling residual norms do not reduce acceptance or raise projected cost")
{
    PetscOptionsSetValue(nullptr, "-snes_monitor_cancel", "");
    PetscOptionsSetValue(nullptr, "-ksp_monitor_cancel", "");

    const double W = 0.20;
    const double H = 0.20;
    const double force_tol = 1.0e-10;
    const double tangent_tol = 4.5e-2;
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

    int accepts_f = 0;
    int accepts_sw = 0;
    int accepts_de = 0;
    double projected_f_time = 0.0;
    double projected_sw_time = 0.0;
    double projected_de_time = 0.0;

    for (const auto& load_case : cases) {
        const auto result = run_case(
            load_case, W, H, force_tol, tangent_tol);
        accepts_f += result.accepted_f ? 1 : 0;
        accepts_sw += result.accepted_sw ? 1 : 0;
        accepts_de += result.accepted_de ? 1 : 0;
        projected_f_time += result.projected_f_time_s;
        projected_sw_time += result.projected_sw_time_s;
        projected_de_time += result.projected_de_time_s;
    }

    const double projected_speedup =
        projected_sw_time > 0.0 ? projected_f_time / projected_sw_time : 1.0;

    INFO("accepts F/SW/DE = " << accepts_f << "/" << accepts_sw << "/" << accepts_de
         << ", projected time F/SW/DE = " << projected_f_time << "/"
         << projected_sw_time << "/" << projected_de_time << " s");

    // State-weighted norm against relative Frobenius.
    CHECK(accepts_sw >= accepts_f);
    CHECK(projected_sw_time <= projected_f_time + 1.0e-12);
    // Dual-energy norm against relative Frobenius.
    CHECK(accepts_de >= accepts_f);
    CHECK(projected_de_time <= projected_f_time + 1.0e-12);
    CHECK(projected_speedup >= 1.0);
}
