// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Symmetric part and spectral floor of the 6 x 6 section tangent of the two-scale coupling.
//
// Written as in-place Eigen assignments, both operations would read entries that their lazy
// expressions had already overwritten: the "symmetric" tangent would keep half of its skew
// part in the upper triangle, and the spectral floor would reach only half of the upper
// triangle. A floor on the eigenvalues of a tangent whose entries carry different units
// would also depend on the units. The checks below hold for the functions of
// fe2/tangent_floor.hh: they evaluate into separate matrices, and the floor acts on the
// tangent scaled by the stiffness of each component, so a change of units (resultants and
// strains kept work-conjugate) changes nothing.

#include "doctest.h"

#include <Eigen/Dense>

#include <fall_n/fe2/tangent_floor.hh>

namespace {

using fall_n::fe2::SectionTangent;

fall_n::fe2::SectionTangent sample_tangent()
{
    fall_n::fe2::SectionTangent T;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            T(i, j) = std::sin(1.0 + 2.0 * i + 5.0 * j) * (i == j ? 10.0 : 3.0);
    return T;
}

} // namespace

TEST_CASE("symmetric_part is exactly symmetric and averages each pair of entries")
{
    const fall_n::fe2::SectionTangent T = sample_tangent();
    const fall_n::fe2::SectionTangent S = fall_n::fe2::symmetric_part(T);
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) {
            CHECK(S(i, j) == S(j, i));
            CHECK(S(i, j) == 0.5 * (T(i, j) + T(j, i)));
        }
}

TEST_CASE("floor_spectrum limits the symmetric eigenvalues and keeps the skew part")
{
    // Symmetric part with eigenvalues below, inside and above the floors, plus a skew part.
    const Eigen::Vector<double, 6> eigenvalues{-50.0, -1.0e-3, 0.0, 1.0e-3, 20.0, 100.0};
    const Eigen::Matrix<double, 6, 6> Q =
        Eigen::HouseholderQR<fall_n::fe2::SectionTangent>(sample_tangent()).householderQ();
    const fall_n::fe2::SectionTangent sym = Q * eigenvalues.asDiagonal() * Q.transpose();
    fall_n::fe2::SectionTangent skew = sample_tangent() - sample_tangent().transpose();
    const fall_n::fe2::SectionTangent T = fall_n::fe2::symmetric_part(sym) + skew;
    skew = 0.5 * (T - T.transpose());

    const double negative_ratio = 0.1;
    const double positive_ratio = 0.02;
    const fall_n::fe2::SectionTangent F = fall_n::fe2::floor_spectrum(
        T, fall_n::fe2::StrainScale::Ones(), negative_ratio, positive_ratio);

    // With a unit scale the floors scale with s = max(|λ|max, ‖T‖/6, 1).
    const Eigen::SelfAdjointEigenSolver<fall_n::fe2::SectionTangent> before(
        fall_n::fe2::symmetric_part(T));
    const double s = std::max({before.eigenvalues().cwiseAbs().maxCoeff(), T.norm() / 6.0, 1.0});
    const Eigen::SelfAdjointEigenSolver<fall_n::fe2::SectionTangent> after(
        fall_n::fe2::symmetric_part(F));
    const double tol = 1.0e-10 * s;
    for (int k = 0; k < 6; ++k) {
        const double lambda = after.eigenvalues()[k];
        CHECK(lambda >= -negative_ratio * s - tol);
        CHECK((lambda < -tol || lambda >= positive_ratio * s - tol));
    }
    CHECK((0.5 * (F - F.transpose()) - skew).norm() <= 1.0e-12 * skew.norm());
}

TEST_CASE("floor_spectrum raises a numerically zero eigenvalue of either sign")
{
    // An exact zero of the symmetric part comes out of the eigensolver as ±O(ε s); both signs
    // must reach the positive floor, or a singular tangent survives on some platforms.
    const Eigen::Matrix<double, 6, 6> Q =
        Eigen::HouseholderQR<fall_n::fe2::SectionTangent>(sample_tangent()).householderQ();
    for (const double tiny : {-1.0e-15, 1.0e-15}) {
        const Eigen::Vector<double, 6> eigenvalues{tiny * 100.0, 5.0, 10.0, 20.0, 50.0, 100.0};
        const fall_n::fe2::SectionTangent T = Q * eigenvalues.asDiagonal() * Q.transpose();
        const fall_n::fe2::SectionTangent F =
            fall_n::fe2::floor_spectrum(T, fall_n::fe2::StrainScale::Ones(), 0.1, 0.02);
        const Eigen::SelfAdjointEigenSolver<fall_n::fe2::SectionTangent> after(
            fall_n::fe2::symmetric_part(F));
        CHECK(after.eigenvalues().minCoeff() >= 0.02 * 100.0 - 1.0e-10 * 100.0);
    }
}

TEST_CASE("floor_spectrum leaves a tangent above both floors unchanged")
{
    fall_n::fe2::SectionTangent T = sample_tangent();
    T = fall_n::fe2::symmetric_part(T * T.transpose()) +
        50.0 * fall_n::fe2::SectionTangent::Identity();
    const fall_n::fe2::SectionTangent F =
        fall_n::fe2::floor_spectrum(T, fall_n::fe2::StrainScale::Ones(), 0.1, 0.02);
    CHECK((F - T).norm() <= 1.0e-12 * T.norm());
}

TEST_CASE("floor_spectrum gives the same result in any work-conjugate unit system")
{
    // A unit change multiplies the resultants by c_i and the strains by w / c_i (so that
    // every resultant × strain scales by w): T → C T C / w and the scale → C² d / w.
    const fall_n::fe2::SectionTangent T = sample_tangent();
    const fall_n::fe2::StrainScale d{5.0e3, 5.0e1, 4.0e1, 1.5e3, 1.4e3, 3.0e1};
    const Eigen::Vector<double, 6> c{1.0e3, 1.0e6, 1.0e6, 1.0e3, 1.0e3, 1.0e6};
    const double w = 1.0e3;
    const fall_n::fe2::SectionTangent Tc = c.asDiagonal() * T * c.asDiagonal() / w;
    const fall_n::fe2::StrainScale dc = c.cwiseProduct(c).cwiseProduct(d) / w;

    const fall_n::fe2::SectionTangent F = fall_n::fe2::floor_spectrum(T, d, 0.1, 0.02);
    const fall_n::fe2::SectionTangent Fc = fall_n::fe2::floor_spectrum(Tc, dc, 0.1, 0.02);
    const fall_n::fe2::SectionTangent F_back =
        c.cwiseInverse().asDiagonal() * Fc * c.cwiseInverse().asDiagonal() * w;
    CHECK((F_back - F).norm() <= 1.0e-10 * F.norm());
}

TEST_CASE("floor_spectrum floors a softening component against its own stiffness")
{
    // Axial, bending, shear and torsion stiffnesses of a section (MN and m); the first
    // bending stiffness has dropped to 1e-6 of its reference value.
    const fall_n::fe2::StrainScale d{5.0e3, 5.0e1, 5.0e1, 1.5e3, 1.5e3, 3.0e1};
    fall_n::fe2::SectionTangent T = d.asDiagonal();
    T(1, 1) = 1.0e-6 * d[1];
    const double positive_ratio = 0.02;

    const fall_n::fe2::SectionTangent F = fall_n::fe2::floor_spectrum(T, d, 0.1, positive_ratio);
    // Scaled tangent diag(1, 1e-6, 1, 1, 1, 1): s = 1 and the floor is 2 % of EI.
    CHECK(F(1, 1) == doctest::Approx(positive_ratio * d[1]).epsilon(1.0e-12));
    for (int i : {0, 2, 3, 4, 5})
        CHECK(F(i, i) == doctest::Approx(T(i, i)).epsilon(1.0e-12));

    // The floor of the bending stiffness does not depend on the axial stiffness.
    fall_n::fe2::SectionTangent T_stiff = T;
    fall_n::fe2::StrainScale d_stiffer = d;
    T_stiff(0, 0) *= 1.0e3;
    d_stiffer[0] *= 1.0e3;
    const fall_n::fe2::SectionTangent F_stiff =
        fall_n::fe2::floor_spectrum(T_stiff, d_stiffer, 0.1, positive_ratio);
    CHECK(F_stiff(1, 1) == doctest::Approx(F(1, 1)).epsilon(1.0e-12));
}
