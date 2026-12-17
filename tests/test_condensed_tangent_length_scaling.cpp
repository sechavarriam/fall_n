// Tests that the homogenized section tangent from linearized condensation matches the
// adaptive finite-difference tangent for several lengths of the local span.
//
// The section tangent returned to the macro scale is the derivative of the stress
// resultants with respect to the generalized strains (axial strain, curvatures). Both
// routes must agree for any span length; the comparison runs at fixed curvature in the
// elastic range.

#include "header_files.hh"

#include <array>
#include <cmath>
#include <string>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

using namespace fall_n;

namespace {

[[nodiscard]] fe2::ElementKinematics make_ek(double length, double curvature)
{
    fe2::ElementKinematics ek;
    ek.element_id = 0;
    ek.endpoint_A = {0.0, 0.0, 0.0};
    ek.endpoint_B = {length, 0.0, 0.0};
    ek.up_direction = {0.0, 1.0, 0.0};

    ek.kin_A.centroid = Eigen::Vector3d{0.0, 0.0, 0.0};
    ek.kin_A.R = Eigen::Matrix3d::Identity();
    ek.kin_A.u_local = Eigen::Vector3d::Zero();
    ek.kin_A.theta_local = Eigen::Vector3d::Zero();
    ek.kin_A.E = 200.0;
    ek.kin_A.G = 80.0;
    ek.kin_A.nu = 0.25;

    ek.kin_B = ek.kin_A;
    ek.kin_B.centroid = Eigen::Vector3d{length, 0.0, 0.0};
    ek.kin_B.u_local = Eigen::Vector3d::Zero();
    // Pure bending: the relative rotation of face B gives the same curvature
    // for any length.
    ek.kin_B.theta_local = Eigen::Vector3d{0.0, 0.0, curvature * length};
    return ek;
}

struct TangentPair {
    bool ok{false};
    Eigen::Matrix<double, 6, 6> condensed =
        Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 6> finite_difference =
        Eigen::Matrix<double, 6, 6>::Zero();
    fe2::TangentLinearizationScheme condensed_scheme{
        fe2::TangentLinearizationScheme::Unknown};
};

[[nodiscard]] TangentPair tangents_for_length(double length)
{
    const double width = 0.20;
    const double height = 0.20;
    const double curvature = 1.0e-4;

    fe2::MultiscaleCoordinator coord;
    coord.add_critical_element(make_ek(length, curvature));
    coord.build_sub_models(fe2::SubModelSpec{width, height, 2, 2, 4});

    fe2::NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(fe2::RegularizationPolicyKind::None, 0.0);

    TangentPair out;
    const auto solve = ev.solve_step(0.0);
    if (!solve.converged) {
        return out;
    }

    ev.set_tangent_computation_mode(
        fe2::TangentComputationMode::PreferLinearizedCondensation);
    const auto condensed = ev.section_response(width, height, 1.0e-6);
    out.condensed = condensed.tangent;
    out.condensed_scheme = condensed.tangent_scheme;

    ev.set_tangent_computation_mode(
        fe2::TangentComputationMode::ForceAdaptiveFiniteDifference);
    const auto fd = ev.section_response(width, height, 1.0e-6);
    out.finite_difference = fd.tangent;
    out.ok = true;
    return out;
}

} // namespace

TEST_CASE("condensed tangent matches finite differences for every span length") {
    PetscOptionsSetValue(nullptr, "-snes_monitor_cancel", "");
    PetscOptionsSetValue(nullptr, "-ksp_monitor_cancel", "");

    // Components: 0 axial, 1 bending about y, 2 bending about z.
    const std::array<const char*, 3> names{"axial", "bending y", "bending z"};
    const std::array<double, 3> lengths{1.0, 0.4, 0.125};
    for (const double length : lengths) {
        const auto pair = tangents_for_length(length);
        INFO("L = " << length << " m");
        // the local model converges
        CHECK(pair.ok);
        if (!pair.ok) {
            continue;
        }
        // the condensed route is the one that answers
        CHECK(pair.condensed_scheme
              == fe2::TangentLinearizationScheme::LinearizedCondensation);
        for (int i = 0; i < 3; ++i) {
            const double fd = pair.finite_difference(i, i);
            const double condensed = pair.condensed(i, i);
            const double ratio = fd / condensed;
            INFO(names[static_cast<std::size_t>(i)] << ": finite differences " << fd
                 << ", condensed " << condensed << ", ratio " << ratio);
            CHECK(std::abs(ratio - 1.0) < 0.02);
        }
    }
}
