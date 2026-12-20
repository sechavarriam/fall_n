// Compares the tangent validation norms by the condensed operators they accept and the projected tangent cost.

#include "tests/support/library.hh"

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
[[nodiscard]] Material<mat::Solid3D> elastic_concrete(double E, double nu)
{
    mat::ElasticMaterial3D law{E, nu};
    return Material<mat::Solid3D>{law, mat::ElasticUpdate{}};
}

[[nodiscard]] fe2::BeamEnds make_ek(
    std::size_t id,
    const Eigen::Vector3d& u_B,
    const Eigen::Vector3d& theta_B)
{
    fe2::BeamEnds ek;
    ek.element_id = id;
    ek.point_a = {0.0, 0.0, 0.0};
    ek.point_b = {1.0, 0.0, 0.0};
    ek.up = {0.0, 1.0, 0.0};

    ek.face_a.centroid = Eigen::Vector3d{0.0, 0.0, 0.0};
    ek.face_a.R = Eigen::Matrix3d::Identity();
    ek.face_a.u_local = Eigen::Vector3d::Zero();
    ek.face_a.theta_local = Eigen::Vector3d::Zero();
    ek.face_a.E = 200.0;
    ek.face_a.G = 80.0;
    ek.face_a.nu = 0.25;

    ek.face_b = ek.face_a;
    ek.face_b.centroid = Eigen::Vector3d{1.0, 0.0, 0.0};
    ek.face_b.u_local = u_B;
    ek.face_b.theta_local = theta_B;
    return ek;
}

struct BenchmarkCase {
    std::string_view name;
    Eigen::Vector3d u_B;
    Eigen::Vector3d theta_b;
};

struct BenchmarkResult {
    std::string_view name;
    double condensed_time_s{0.0};
    double fd_time_s{0.0};
    double frobenius_gap{0.0};
    double state_weighted_gap{0.0};
    double dual_energy_gap{0.0};
    bool accepted_f{false};
    bool accepted_sw{false};
    bool accepted_de{false};
    double projected_f_s{0.0};
    double projected_sw_s{0.0};
    double projected_de_s{0.0};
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

[[nodiscard]] bool is_accepted(
    const fe2::SectionResponse& response)
{
    return response.scheme
               == fe2::TangentScheme::condensed
        && response.condensation.status
               == fe2::CondensationStatus::success
        && response.check.status
               == fe2::CheckStatus::accepted;
}

// A case whose local solve does not converge returns the default result: no norm accepts
// and all times are zero.
[[nodiscard]] BenchmarkResult run_case(const BenchmarkCase& load_case,
                                       double width,
                                       double height,
                                       double tolerance)
{
    fe2::Coordinator coord;
    coord.add(make_ek(
        0, load_case.u_B, load_case.theta_b));
    coord.build(fe2::LocalSpec{width, height, 2, 2, 4});

    fe2::ContinuumLocal<> ev(
        coord.domains()[0], 30.0, ".",
        {.tangent = {.correction = fe2::Correction::none, .floor = 0.0},
         .vtk = {.interval = 9999}});

    const auto solve = ev.solve_step(0.0);
    if (!solve.converged) {
        return BenchmarkResult{load_case.name};
    }

    ev.set_tangent_mode(
        fe2::TangentMode::condensed);
    const double condensed_time = best_of_seconds(3, [&]() {
        const auto response = ev.response(width, height, 1.0e-6);
        (void)response;
    });

    ev.set_tangent_mode(
        fe2::TangentMode::fd_only);
    const double fd_time = best_of_seconds(2, [&]() {
        const auto response = ev.response(width, height, 1.0e-6);
        (void)response;
    });

    auto checked = ev.options();
    checked.tangent.mode = fe2::TangentMode::checked;
    checked.tangent.rtol = tolerance;

    checked.tangent.norm = fe2::Norm::relative;
    ev.set_options(checked);
    const auto frobenius = ev.response(width, height, 1.0e-6);

    checked.tangent.norm = fe2::Norm::state_weighted;
    ev.set_options(checked);
    const auto state_weighted = ev.response(width, height, 1.0e-6);

    checked.tangent.norm = fe2::Norm::dual_energy;
    checked.tangent.col_rtol = 0.75;
    ev.set_options(checked);
    const auto dual_energy = ev.response(width, height, 1.0e-6);

    BenchmarkResult result;
    result.name = load_case.name;
    result.condensed_time_s = condensed_time;
    result.fd_time_s = fd_time;
    result.frobenius_gap = frobenius.check.relative_gap;
    result.state_weighted_gap = state_weighted.check.relative_gap;
    result.dual_energy_gap = dual_energy.check.relative_gap;
    result.accepted_f = is_accepted(frobenius);
    result.accepted_sw = is_accepted(state_weighted);
    result.accepted_de = is_accepted(dual_energy);
    result.projected_f_s =
        result.accepted_f ? condensed_time : fd_time;
    result.projected_sw_s =
        result.accepted_sw ? condensed_time : fd_time;
    result.projected_de_s =
        result.accepted_de ? condensed_time : fd_time;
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
    fe2::Coordinator coord;
    coord.add(make_ek(
        0, Eigen::Vector3d{-2.0e-4, 0.0, 0.0}, Eigen::Vector3d{0.0, 0.0, 1.0e-3}));
    fe2::LocalSpec spec{width, height, 2, 2, 4};
    for (const double y : {-0.10, 0.10}) {
        for (const double z : {-0.10, 0.10}) {
            spec.bars.push_back({.y = y, .z = z, .area = 2.0e-4, .diameter = 0.016});
        }
    }
    coord.build(spec);

    // A penalty of the order of the bar stiffness, and a slip reference far below
    // the coupling gaps, so every coupling sits on the softened branch, where the
    // tangent of the law is zero.
    auto tangent = [&](bool bond_slip, fe2::TangentMode mode) {
        fe2::ContinuumLocal<> ev(coord.domains()[0],
                                    fe2::Materials{.concrete = elastic_concrete(25742.96, 0.2)},
                                    ".",
                                    {.bond = {.penalty = 1.0e3,
                                              .law = {.saturating = bond_slip,
                                                      .slip_scale = 1.0e-12,
                                                      .residual_ratio = 0.0}},
                                     .tangent = {.correction = fe2::Correction::none,
                                                 .floor = 0.0},
                                     .vtk = {.interval = 9999}});
        REQUIRE(ev.solve_step(0.0).converged);
        ev.set_tangent_mode(mode);
        return Eigen::MatrixXd(ev.response(width, height, 1.0e-6).tangent);
    };
    const auto condensed = fe2::TangentMode::condensed;
    const auto fd = fe2::TangentMode::fd_only;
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
    PetscOptionsSetValue(nullptr, "-local_snes_monitor_cancel", "");
    PetscOptionsSetValue(nullptr, "-local_ksp_monitor_cancel", "");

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

    int accepts_f = 0;
    int accepts_sw = 0;
    int accepts_de = 0;
    double projected_f = 0.0;
    double projected_sw = 0.0;
    double projected_de = 0.0;

    // Per-case gaps and acceptances, printed only when a check fails.
    std::ostringstream table;
    for (const auto& load_case : cases) {
        const auto result = run_case(load_case, W, H, tolerance);
        accepts_f += result.accepted_f ? 1 : 0;
        accepts_sw += result.accepted_sw ? 1 : 0;
        accepts_de += result.accepted_de ? 1 : 0;
        projected_f += result.projected_f_s;
        projected_sw += result.projected_sw_s;
        projected_de += result.projected_de_s;

        table << "\n  " << result.name
              << ": gap_F = " << result.frobenius_gap
              << ", gap_SW = " << result.state_weighted_gap
              << ", gap_DE = " << result.dual_energy_gap
              << ", accepted F/SW/DE = " << result.accepted_f << "/"
              << result.accepted_sw << "/"
              << result.accepted_de
              << ", t_cond = " << result.condensed_time_s
              << " s, t_fd = " << result.fd_time_s << " s";
    }

    const double speedup =
        projected_sw > 0.0
            ? projected_f / projected_sw
            : 1.0;

    INFO("tolerance = " << tolerance << table.str());
    INFO("accepts F/SW/DE = " << accepts_f << "/" << accepts_sw
         << "/" << accepts_de);
    INFO("projected time F/SW/DE = " << projected_f << "/"
         << projected_sw << "/" << projected_de
         << " s, projected speedup = " << speedup);

    // The state-weighted norm accepts no fewer condensed operators and does not raise
    // the projected tangent cost.
    CHECK(accepts_sw >= accepts_f);
    CHECK(projected_sw
          <= projected_f + 1.0e-12);
    // The same holds for the dual-energy norm.
    CHECK(accepts_de >= accepts_f);
    CHECK(projected_de
          <= projected_f + 1.0e-12);
    CHECK(speedup >= 1.0);
}
