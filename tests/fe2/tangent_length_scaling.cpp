// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that the homogenized section tangent from linearized condensation matches the
// adaptive finite-difference tangent for several lengths of the local span.
//
// The section tangent returned to the macro scale is the derivative of the stress
// resultants with respect to the generalized strains (axial strain, curvatures). Both
// routes must agree for any span length; the comparison runs at fixed curvature in the
// elastic range.

#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/SectionResponse.hh>

#include <array>
#include <cmath>
#include <cstddef>
#include <string>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

using namespace fall_n;

namespace {

[[nodiscard]] fe2::BeamEnds make_ek(double length, double curvature)
{
    fe2::BeamEnds ek;
    ek.element_id = 0;
    ek.point_a = {0.0, 0.0, 0.0};
    ek.point_b = {length, 0.0, 0.0};
    ek.up = {0.0, 1.0, 0.0};

    ek.face_a.centroid = Eigen::Vector3d{0.0, 0.0, 0.0};
    ek.face_a.R = Eigen::Matrix3d::Identity();
    ek.face_a.u_local = Eigen::Vector3d::Zero();
    ek.face_a.theta_local = Eigen::Vector3d::Zero();
    ek.face_a.E = 200.0;
    ek.face_a.G = 80.0;
    ek.face_a.nu = 0.25;

    ek.face_b = ek.face_a;
    ek.face_b.centroid = Eigen::Vector3d{length, 0.0, 0.0};
    ek.face_b.u_local = Eigen::Vector3d::Zero();
    // Pure bending: the relative rotation of face B gives the same curvature
    // for any length.
    ek.face_b.theta_local = Eigen::Vector3d{0.0, 0.0, curvature * length};
    return ek;
}

struct TangentPair {
    bool ok{false};
    Eigen::Matrix<double, 6, 6> condensed = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 6> finite_difference = Eigen::Matrix<double, 6, 6>::Zero();
    fe2::TangentScheme condensed_scheme{fe2::TangentScheme::unknown};
};

[[nodiscard]] TangentPair tangents_at(double length)
{
    const double width = 0.20;
    const double height = 0.20;
    const double curvature = 1.0e-4;

    fe2::Coordinator coord;
    coord.add(make_ek(length, curvature));
    coord.build(fe2::LocalSpec{width, height, 2, 2, 4});

    fe2::ContinuumLocal<> ev(coord.domains()[0], 30.0, ".",
                             {.tangent = {.correction = fe2::Correction::none, .floor = 0.0},
                              .vtk = {.interval = 9999}});

    TangentPair out;
    const auto solve = ev.solve_step(0.0);
    if (!solve.converged) {
        return out;
    }

    ev.set_tangent_mode(fe2::TangentMode::condensed);
    const auto condensed = ev.response(width, height, 1.0e-6);
    out.condensed = condensed.tangent;
    out.condensed_scheme = condensed.scheme;

    ev.set_tangent_mode(fe2::TangentMode::fd_only);
    const auto fd = ev.response(width, height, 1.0e-6);
    out.finite_difference = fd.tangent;
    out.ok = true;
    return out;
}

} // namespace

TEST_CASE("condensed tangent matches finite differences for every span length")
{
    PetscOptionsSetValue(nullptr, "-local_snes_monitor_cancel", "");
    PetscOptionsSetValue(nullptr, "-local_ksp_monitor_cancel", "");

    // Components: 0 axial, 1 bending about y, 2 bending about z.
    const std::array<const char*, 3> names{"axial", "bending y", "bending z"};
    const std::array<double, 3> lengths{1.0, 0.4, 0.125};
    for (const double length : lengths) {
        const auto pair = tangents_at(length);
        INFO("L = " << length << " m");
        // the local model converges
        CHECK(pair.ok);
        if (!pair.ok) {
            continue;
        }
        // the condensed route is the one that answers
        CHECK(pair.condensed_scheme == fe2::TangentScheme::condensed);
        for (int i = 0; i < 3; ++i) {
            const double fd = pair.finite_difference(i, i);
            const double condensed = pair.condensed(i, i);
            const double ratio = fd / condensed;
            INFO(names[static_cast<std::size_t>(i)] << ": finite differences " << fd
                                                    << ", condensed " << condensed << ", ratio "
                                                    << ratio);
            CHECK(std::abs(ratio - 1.0) < 0.02);
        }
    }
}
