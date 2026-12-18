// Tangent of the plane-stress Ko–Bathe law against central differences of its stress, over a grid
// of compression, tension before cracking and unloading, in the consistent and in the
// central-difference tangent modes.
//
// The grid applies each strain in one step from the virgin state, f'c = 21 and 30 MPa, strains
// from 5e-5 in tension to 4e-3 in compression, past the peak. The law flows plastically from the
// origin, so the grid exercises the plastic return at every point.

#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/KoBathePlaneStress.hh>

#include <Eigen/Dense>

#include "doctest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {

// The consistent tangent is the derivative of the stress. Central differences with h = 1e-8
// leave a truncation and round-off error of a few 1e-9 of |D| on this grid (largest measured
// 2.5e-9); the bound leaves a margin of 40.
constexpr double consistent_tol = 1.0e-7;

// The central-difference mode differences the 3D stress at steps h = 1e-4 max(|eps_j|, 1e-5)
// and h/2, so it carries a truncation error of order h^2 (largest measured 2.0e-8 of |D|).
constexpr double central_fd_tol = 1.0e-6;

[[nodiscard]] Eigen::Matrix3d
finite_difference_tangent(fall_n::mat::KoBathePlaneStress model,
                          const Eigen::Vector3d& eps0,
                          double h)
{
    Eigen::Matrix3d J = Eigen::Matrix3d::Zero();
    for (int j = 0; j < 3; ++j) {
        Eigen::Vector3d ep = eps0; ep(j) += h;
        Eigen::Vector3d em = eps0; em(j) -= h;
        fall_n::mat::Strain<3> sp; sp.set_components(ep);
        fall_n::mat::Strain<3> sm; sm.set_components(em);
        // Use copies of the model so committed state is not advanced.
        auto plus = fall_n::mat::KoBathePlaneStress{model}.stress(sp);
        auto minus = fall_n::mat::KoBathePlaneStress{model}.stress(sm);
        Eigen::Vector3d sigma_plus;
        Eigen::Vector3d sigma_minus;
        sigma_plus << plus[0], plus[1], plus[2];
        sigma_minus << minus[0], minus[1], minus[2];
        J.col(j) = (sigma_plus - sigma_minus) / (2.0 * h);
    }
    return J;
}

[[nodiscard]] double
relative_frobenius_error(const Eigen::Matrix3d& A,
                         const Eigen::Matrix3d& B)
{
    const double num = (A - B).norm();
    const double den = std::max(B.norm(), 1.0e-12);
    return num / den;
}

fall_n::mat::Strain<3> plane_strain(const Eigen::Vector3d& eps)
{
    fall_n::mat::Strain<3> strain;
    strain.set_components(eps);
    return strain;
}

struct GridPoint {
    double fc;
    Eigen::Vector3d eps;
};

std::vector<GridPoint> grid()
{
    std::vector<GridPoint> points;
    for (const double fc : {21.0, 30.0}) {
        for (const double strain : {5.0e-5, -5.0e-5, -3.0e-4, -1.0e-3, -2.0e-3, -4.0e-3}) {
            for (const double ratio : {-0.2, 0.3, 0.8}) {
                points.push_back({fc, Eigen::Vector3d{strain, ratio * strain, 0.2 * strain}});
            }
        }
    }
    return points;
}

}  // namespace

TEST_CASE("the consistent tangent is the derivative of the stress over the grid") {
    double worst = 0.0;
    int flowing = 0;
    for (const GridPoint& p : grid()) {
        fall_n::mat::KoBathePlaneStress model{p.fc};
        model.set_material_tangent_mode(fall_n::mat::Tangent::consistent);
        const Eigen::Matrix3d C = model.tangent(plane_strain(p.eps));
        const Eigen::Matrix3d C_fd = finite_difference_tangent(model, p.eps, 1.0e-8);
        const double error = relative_frobenius_error(C, C_fd);
        worst = std::max(worst, error);
        INFO("fc = " << p.fc << " MPa, strain " << p.eps.transpose() << ", relative error "
             << error);
        CHECK(error <= consistent_tol);

        fall_n::mat::KoBathePlaneStress committed{p.fc};
        committed.commit(plane_strain(p.eps));
        if (committed.state().solid.eps_bar_p() > 0.0) ++flowing;
    }
    MESSAGE("consistent tangent: largest relative error " << worst << " over "
            << grid().size() << " points, " << flowing << " of them flowing");
    CHECK(flowing > 0);
}

TEST_CASE("the central-difference tangent is the condensed symmetric 3D derivative") {
    // The mode differences the 3D stress, takes the symmetric part of the 3D tangent and
    // condenses the normal component: D_pp - D_pz D_zp / D_zz. While the point flows the 3D
    // derivative is not symmetric, so this is not the symmetric part of the plane-stress
    // derivative. The reference is the same condensation of the symmetric part of the 3D
    // consistent tangent, at the normal strain that the plane-stress law solves for.
    constexpr std::array<int, 3> in_plane{0, 1, 5};
    double worst = 0.0;
    for (const GridPoint& p : grid()) {
        fall_n::mat::KoBathePlaneStress model{p.fc};
        model.set_material_tangent_mode(fall_n::mat::Tangent::central_fd);
        const Eigen::Matrix3d C = model.tangent(plane_strain(p.eps));

        fall_n::mat::KoBathePlaneStress committed{p.fc};
        committed.commit(plane_strain(p.eps));
        Eigen::Matrix<double, 6, 1> voigt;
        voigt << p.eps[0], p.eps[1], committed.state().eps_zz, 0.0, 0.0, p.eps[2];
        fall_n::mat::Strain<6> strain;
        strain.set_components(voigt);
        fall_n::mat::KoBathe3D solid{p.fc};
        solid.set_material_tangent_mode(fall_n::mat::Tangent::consistent);
        const Eigen::Matrix<double, 6, 6> D = solid.tangent(strain);
        const Eigen::Matrix<double, 6, 6> S = 0.5 * (D + D.transpose());
        Eigen::Matrix3d reference;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                reference(i, j) = S(in_plane[i], in_plane[j])
                                - S(in_plane[i], 2) * S(2, in_plane[j]) / S(2, 2);
            }
        }

        const double error = relative_frobenius_error(C, reference);
        worst = std::max(worst, error);
        INFO("fc = " << p.fc << " MPa, strain " << p.eps.transpose() << ", relative error "
             << error);
        CHECK(error <= central_fd_tol);
    }
    MESSAGE("central-difference tangent: largest relative error " << worst);
}

TEST_CASE("the secant tangent is symmetric and positive definite") {
    // It leaves out the plastic return and the descent of a crack, which the derivative has.
    const fall_n::mat::KoBathePlaneStress model{30.0};
    for (const double strain : {3.0e-4, 5.0e-5, -3.0e-4, -2.0e-3, -4.0e-3}) {
        const Eigen::Matrix3d C =
            model.tangent(plane_strain({strain, 0.3 * strain, 0.2 * strain}));
        INFO("strain " << strain);
        CHECK((C - C.transpose()).norm() <= 1.0e-10 * C.norm());
        CHECK(Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(C).eigenvalues().minCoeff() > 0.0);
    }
}

TEST_CASE("tangent is the secant slope on unloading and reloading below the peak") {
    // Biaxial compression to 1.5e-3 in 15 committed steps takes sigma_xx
    // past f'c and records the octahedral maxima that fix Ks, Gs and
    // sigma_id. A committed unloading step to half that strain leaves every
    // plastic surface inactive. Below both maxima the stress is
    // C(Ks, Gs) (eps - eps_p) - sigma_id, linear in the strain, so the
    // tangent equals its central difference to round-off, at the unloading
    // state and on reloading below the peak.
    constexpr double fc = 30.0;
    constexpr double peak = 1.5e-3;
    constexpr int n_load = 15;
    Eigen::Vector3d direction;
    direction << -1.0, -0.3, 0.0;
    const auto strain_at = [&direction](double magnitude) {
        const Eigen::Vector3d v = magnitude * direction;
        fall_n::mat::Strain<3> s;
        s.set_components(v);
        return s;
    };

    fall_n::mat::KoBathePlaneStress model{fc};
    double sigma_xx_peak = 0.0;
    for (int i = 1; i <= n_load; ++i) {
        const fall_n::mat::Strain<3> s = strain_at(
            peak * static_cast<double>(i) / static_cast<double>(n_load));
        sigma_xx_peak = model.stress(s)[0];
        model.commit(s);
    }
    REQUIRE(sigma_xx_peak < -0.9 * fc);
    REQUIRE(model.state().solid.eps_bar_p() > 0.0);

    model.commit(strain_at(0.5 * peak));

    for (const double fraction : {0.5, 0.8}) {
        const Eigen::Vector3d eps = fraction * peak * direction;
        const Eigen::Matrix3d C = model.tangent(strain_at(fraction * peak));
        const Eigen::Matrix3d C_fd =
            finite_difference_tangent(model, eps, 1.0e-8);
        const double err = relative_frobenius_error(C, C_fd);
        INFO("strain " << fraction << " of the peak, relative error " << err);
        CHECK(err < 1.0e-6);
    }
}
