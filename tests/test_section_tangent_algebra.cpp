// Symmetric part and spectral floor of the 6 x 6 section tangent of the two-scale coupling.
//
// Both operations used to be written as in-place Eigen assignments whose lazy expressions
// read entries already overwritten: the "symmetric" tangent kept half of its skew part in
// the upper triangle, and the spectral floor reached only half of the upper triangle. The
// checks below hold for the functions in SectionTangentAlgebra.hh, which evaluate into new
// matrices.

#include "doctest.h"

#include <Eigen/Dense>

#include "src/analysis/SectionTangentAlgebra.hh"

namespace {

using fall_n::SectionTangent;

SectionTangent sample_tangent()
{
    SectionTangent T;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            T(i, j) = std::sin(1.0 + 2.0 * i + 5.0 * j) * (i == j ? 10.0 : 3.0);
    return T;
}

}  // namespace

TEST_CASE("symmetric_part is exactly symmetric and averages each pair of entries")
{
    const SectionTangent T = sample_tangent();
    const SectionTangent S = fall_n::symmetric_part(T);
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
        Eigen::HouseholderQR<SectionTangent>(sample_tangent()).householderQ();
    const SectionTangent sym = Q * eigenvalues.asDiagonal() * Q.transpose();
    SectionTangent skew = sample_tangent() - sample_tangent().transpose();
    const SectionTangent T = fall_n::symmetric_part(sym) + skew;
    skew = 0.5 * (T - T.transpose());

    const double negative_ratio = 0.1;
    const double positive_ratio = 0.02;
    const SectionTangent F = fall_n::floor_spectrum(T, negative_ratio, positive_ratio);

    // The floors scale with s = max(|λ|max, ‖T‖/6, 1).
    const Eigen::SelfAdjointEigenSolver<SectionTangent> before(fall_n::symmetric_part(T));
    const double s = std::max({before.eigenvalues().cwiseAbs().maxCoeff(), T.norm() / 6.0, 1.0});
    const Eigen::SelfAdjointEigenSolver<SectionTangent> after(fall_n::symmetric_part(F));
    const double tol = 1.0e-10 * s;
    for (int k = 0; k < 6; ++k) {
        const double lambda = after.eigenvalues()[k];
        CHECK(lambda >= -negative_ratio * s - tol);
        CHECK((lambda < -tol || lambda >= positive_ratio * s - tol));
    }
    CHECK((0.5 * (F - F.transpose()) - skew).norm() <= 1.0e-12 * skew.norm());
}

TEST_CASE("floor_spectrum leaves a tangent above both floors unchanged")
{
    SectionTangent T = sample_tangent();
    T = fall_n::symmetric_part(T * T.transpose()) + 50.0 * SectionTangent::Identity();
    const SectionTangent F = fall_n::floor_spectrum(T, 0.1, 0.02);
    CHECK((F - T).norm() <= 1.0e-12 * T.norm());
}
