// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Corotational kinematics of the 2-node beam (beam::Corotational), checked on the policy
// alone with a synthetic local response f_local = A u_local (A fixed, not symmetric), so
// that every check isolates the transformation:
//
//   - the global tangent equals the central difference of the global force with respect
//     to the element DOFs, at large rotations, also after a commit has moved the reference
//     of the incremental nodal rotations;
//   - a rigid motion gives zero local DOFs: in 2D for a rotation of 1.5 pi, and in 3D for a
//     rotation about a skew axis, also beyond pi when reached in two committed steps;
//   - a commit at the current configuration does not change the force there;
//   - superposing a rigid rotation Q rotates the global force by Q (objectivity).
//
// References: M. A. Crisfield, Non-linear Finite Element Analysis of Solids and
// Structures, Vol. 1 (1991), Sec. 7.3 (2D); J.-M. Battini and C. Pacoste, Comput. Methods
// Appl. Mech. Engrg. 191 (2002) 1755-1789 (3D).

#include "doctest.h"

#include <cmath>
#include <numbers>
#include <string_view>

#include <Eigen/Dense>

#include <fall_n/kin/beam/Formulation.hh>
#include <fall_n/kin/beam/Axes.hh>
#include <fall_n/kin/beam/detail/rotation.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/kin/beam/Corotational.hh>

#include "record.hh"

namespace {

using fall_n::kin::beam::Corotational;
using fall_n::kin::beam::detail::exp;
using fall_n::kin::beam::detail::log;

// Tangent against the central difference of the force, relative to the norm of the
// difference matrix: truncation h² ~ 1e-12 and rounding eps/h ~ 2e-10 with h = 1e-6
// (observed 1e-10), so 1e-8 leaves a margin of 100.
constexpr double tangent_rtol = 1.0e-8;
// Local DOFs of a rigid motion: zero up to rounding in exp, log and atan2.
constexpr double rigid_atol = 1.0e-12;

template <std::size_t Dim>
struct Chord {
    static constexpr int n = (Dim == 2) ? 6 : 12;
    Eigen::Vector<double, Dim> x0, x1;
    fall_n::kin::beam::Axes<Dim> frame0;
    Corotational::State<Dim> state{};
    Eigen::Matrix<double, n, n> A; // synthetic local tangent

    Chord(Eigen::Vector<double, Dim> a, Eigen::Vector<double, Dim> b) : x0{a}, x1{b}
    {
        frame0 = Corotational::make_axes<Dim>(x0, x1);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                A(i, j) = std::sin(1.0 + 3.0 * i + 7.0 * j) + (i == j ? 4.0 : 0.0);
    }

    auto kinematics(const Eigen::Vector<double, n>& u) const
    {
        return Corotational::evaluate<Dim>(frame0, state, x0, x1, u);
    }

    Eigen::Vector<double, n> force(const Eigen::Vector<double, n>& u) const
    {
        const auto k = kinematics(u);
        return Corotational::global_force<Dim>(k, (A * k.local).eval());
    }

    Eigen::Matrix<double, n, n> tangent(const Eigen::Vector<double, n>& u) const
    {
        const auto k = kinematics(u);
        return Corotational::global_tangent<Dim>(k, A, (A * k.local).eval());
    }

    Eigen::Matrix<double, n, n> difference(const Eigen::Vector<double, n>& u) const
    {
        constexpr double h = 1.0e-6;
        Eigen::Matrix<double, n, n> K;
        for (int j = 0; j < n; ++j) {
            Eigen::Vector<double, n> up = u, um = u;
            up[j] += h;
            um[j] -= h;
            K.col(j) = (force(up) - force(um)) / (2.0 * h);
        }
        return K;
    }
};

double tangent_error(const auto& e, const auto& u)
{
    const auto K = e.tangent(u);
    const auto K_fd = e.difference(u);
    return (K - K_fd).norm() / K_fd.norm();
}

void record_check(std::string_view quantity, double observed, double tol)
{
    fall_n::test::record({.test = "kin.beam_corotational",
                          .quantity = quantity,
                          .observed = observed,
                          .reference = 0.0,
                          .tol = tol,
                          .source = "exact"});
}

// Element DOFs of the rigid motion x -> Q x + t with nodal rotation vector `theta`
// (3D: theta is log of the rotation relative to the committed one).
Eigen::Vector<double, 12> rigid_3d(const Eigen::Vector3d& x0,
                                   const Eigen::Vector3d& x1,
                                   const Eigen::Matrix3d& Q,
                                   const Eigen::Vector3d& t,
                                   const Eigen::Vector3d& theta)
{
    Eigen::Vector<double, 12> u;
    u.segment<3>(0) = Q * x0 + t - x0;
    u.segment<3>(3) = theta;
    u.segment<3>(6) = Q * x1 + t - x1;
    u.segment<3>(9) = theta;
    return u;
}

} // namespace

TEST_CASE("2D corotational tangent matches the difference of the force at large rotations")
{
    Chord<2> e({0.3, -0.2}, {2.1, 0.5});
    for (double turn : {0.0, 1.0, 2.5, 4.0}) {
        // Rigid rotation by `turn` plus stretch, transverse offset and bending.
        const double c = std::cos(turn), s = std::sin(turn);
        Eigen::Vector<double, 6> u;
        const Eigen::Vector2d d0 =
            Eigen::Vector2d{c * e.x0[0] - s * e.x0[1], s * e.x0[0] + c * e.x0[1]} - e.x0;
        const Eigen::Vector2d d1 =
            Eigen::Vector2d{c * e.x1[0] - s * e.x1[1], s * e.x1[0] + c * e.x1[1]} - e.x1;
        u << d0[0], d0[1], turn + 0.12, d1[0] + 0.03, d1[1] - 0.05, turn - 0.07;
        INFO("rigid turn " << turn);
        const double error = tangent_error(e, u);
        CHECK(error <= tangent_rtol);
        if (turn == 4.0)
            record_check("2D tangent vs difference, rigid turn 4 rad", error, tangent_rtol);
    }
}

TEST_CASE("2D corotational rigid rotation by 1.5 pi gives zero local DOFs")
{
    Chord<2> e({0.0, 0.0}, {2.0, 0.0});
    const double turn = 1.5 * std::numbers::pi;
    Eigen::Vector<double, 6> u;
    u << 0.0, 0.0, turn, 2.0 * std::cos(turn) - 2.0, 2.0 * std::sin(turn), turn;
    const double local = e.kinematics(u).local.cwiseAbs().maxCoeff();
    CHECK(local <= rigid_atol);
    record_check("2D local DOFs of a rigid turn of 1.5 pi", local, rigid_atol);
}

TEST_CASE("3D corotational tangent matches the difference of the force at large rotations")
{
    Chord<3> e({0.1, 0.2, -0.3}, {1.9, 0.6, 0.4});
    const Eigen::Vector3d axis = Eigen::Vector3d{1.0, 2.0, 3.0}.normalized();

    Eigen::Vector<double, 12> u = rigid_3d(e.x0, e.x1, fall_n::kin::beam::detail::exp(1.2 * axis),
                                           {0.2, -0.1, 0.3}, 1.2 * axis);
    u.segment<3>(3) += Eigen::Vector3d{0.05, -0.08, 0.11}; // bending and twist
    u.segment<3>(9) += Eigen::Vector3d{-0.04, 0.09, -0.06};
    u.segment<3>(6) += Eigen::Vector3d{0.02, 0.01, -0.03}; // stretch and offset

    SUBCASE("from the reference configuration")
    {
        CHECK(tangent_error(e, u) <= tangent_rtol);
    }
    SUBCASE("after a commit at a rotated configuration")
    {
        Corotational::commit<3>(e.state, (0.6 * u).eval());
        const double error = tangent_error(e, u);
        CHECK(error <= tangent_rtol);
        record_check("3D tangent vs difference after a commit", error, tangent_rtol);
    }
}

TEST_CASE("3D corotational rigid motion gives zero local DOFs, also beyond pi")
{
    Chord<3> e({0.0, 0.0, 0.0}, {2.0, 0.5, -0.4});
    const Eigen::Vector3d axis = Eigen::Vector3d{-1.0, 2.0, 0.5}.normalized();
    const Eigen::Vector3d t{0.3, -0.2, 0.1};

    SUBCASE("one step")
    {
        const Eigen::Vector<double, 12> u =
            rigid_3d(e.x0, e.x1, fall_n::kin::beam::detail::exp(2.0 * axis), t, 2.0 * axis);
        CHECK(e.kinematics(u).local.cwiseAbs().maxCoeff() <= rigid_atol);
    }
    SUBCASE("1.6 pi in two committed steps")
    {
        const double half = 0.8 * std::numbers::pi;
        Corotational::commit<3>(
            e.state,
            rigid_3d(e.x0, e.x1, fall_n::kin::beam::detail::exp(half * axis), t, half * axis));
        // The DOFs accumulate the two incremental rotation vectors.
        const Eigen::Vector<double, 12> u = rigid_3d(
            e.x0, e.x1, fall_n::kin::beam::detail::exp(2.0 * half * axis), t, 2.0 * half * axis);
        const double local = e.kinematics(u).local.cwiseAbs().maxCoeff();
        CHECK(local <= rigid_atol);
        record_check("3D local DOFs of a rigid rotation of 1.6 pi", local, rigid_atol);
    }
}

TEST_CASE("3D corotational commit at the current configuration keeps the force")
{
    Chord<3> e({0.0, 0.0, 0.0}, {1.5, -0.3, 0.8});
    Eigen::Vector<double, 12> u;
    for (int i = 0; i < 12; ++i)
        u[i] = 0.1 * std::sin(2.0 + 5.0 * i);
    const Eigen::Vector<double, 12> f_before = e.force(u);
    Corotational::commit<3>(e.state, u);
    CHECK((e.force(u) - f_before).norm() <= 1.0e-12 * f_before.norm());
}

TEST_CASE("3D corotational force rotates with a superposed rigid rotation")
{
    Chord<3> e({0.0, 0.0, 0.0}, {1.8, 0.4, -0.2});
    Eigen::Vector<double, 12> u;
    for (int i = 0; i < 12; ++i)
        u[i] = 0.08 * std::cos(1.0 + 4.0 * i);
    const Eigen::Vector<double, 12> f = e.force(u);

    // Rotated configuration: x_I + u_I -> Q (x_I + u_I), R_I -> Q R_I.
    const Eigen::Matrix3d Q = fall_n::kin::beam::detail::exp(Eigen::Vector3d{0.7, -0.4, 0.9});
    Eigen::Vector<double, 12> uq;
    uq.segment<3>(0) = Q * (e.x0 + u.segment<3>(0)) - e.x0;
    uq.segment<3>(6) = Q * (e.x1 + u.segment<3>(6)) - e.x1;
    uq.segment<3>(3) = fall_n::kin::beam::detail::log(Q * exp(u.segment<3>(3)));
    uq.segment<3>(9) = fall_n::kin::beam::detail::log(Q * exp(u.segment<3>(9)));
    const Eigen::Vector<double, 12> fq = e.force(uq);

    Eigen::Vector<double, 12> f_rotated;
    for (int b = 0; b < 4; ++b)
        f_rotated.segment<3>(3 * b) = Q * f.segment<3>(3 * b);
    const double gap = (fq - f_rotated).norm() / f.norm();
    CHECK(gap <= 1.0e-10);
    record_check("3D force under a superposed rotation, relative gap", gap, 1.0e-10);
}
