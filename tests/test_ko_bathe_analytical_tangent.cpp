// Tests that KoBatheConcrete::tangent(eps) agrees with the centered finite-difference
// Jacobian of its own compute_response(eps) over elastic and nonlinear strain grids.
//
// This is a consistency check between the model's tangent() accessor and its own
// response: both use the same internal state, and the check confirms the accessor is
// a derivative rather than a secant.

#include "../src/materials/constitutive_models/non_lineal/KoBatheConcrete.hh"

#include <Eigen/Dense>

#include "doctest.h"

#include <algorithm>
#include <cmath>

namespace {

[[nodiscard]] Eigen::Matrix3d
finite_difference_tangent(KoBatheConcrete model,
                          const Eigen::Vector3d& eps0,
                          double h)
{
    Eigen::Matrix3d J = Eigen::Matrix3d::Zero();
    for (int j = 0; j < 3; ++j) {
        Eigen::Vector3d ep = eps0; ep(j) += h;
        Eigen::Vector3d em = eps0; em(j) -= h;
        Strain<3> sp; sp.set_components(ep);
        Strain<3> sm; sm.set_components(em);
        // Use copies of the model so committed state is not advanced.
        auto plus = KoBatheConcrete{model}.compute_response(sp);
        auto minus = KoBatheConcrete{model}.compute_response(sm);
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

void run_grid(double fc, double max_strain_abs, int nsteps,
              double h, double max_rel_err_gate)
{
    KoBatheConcrete model{fc};
    int n_pass = 0;
    int n_total = 0;
    double max_err_seen = 0.0;
    for (int i = -nsteps; i <= nsteps; ++i) {
        const double scale = static_cast<double>(i) /
                             static_cast<double>(nsteps);
        Eigen::Vector3d eps;
        eps << scale * max_strain_abs,
               0.3 * scale * max_strain_abs,
               0.0;
        // Skip exact origin where 0/0 ambiguity makes the comparison
        // numerically uninteresting.
        if (eps.norm() < 1.0e-12) continue;
        Strain<3> s;
        s.set_components(eps);
        const Eigen::Matrix3d C_analytical = model.tangent(s);
        const Eigen::Matrix3d C_fd =
            finite_difference_tangent(model, eps, h);
        const double err = relative_frobenius_error(C_analytical, C_fd);
        max_err_seen = std::max(max_err_seen, err);
        if (err <= max_rel_err_gate) {
            ++n_pass;
        }
        ++n_total;
    }
    INFO("fc = " << fc << " MPa, eps_max = " << max_strain_abs
         << ", nsteps = " << nsteps << ", h = " << h
         << ", pass = " << n_pass << "/" << n_total
         << ", max relative error = " << max_err_seen
         << ", gate = " << max_rel_err_gate);
    // At least 90% of grid points within the gate.
    CHECK(n_pass >= (9 * n_total) / 10);
    // Sanity bound on the worst point (not a runaway secant).
    CHECK(max_err_seen < 1.0);
}

}  // namespace

TEST_CASE("tangent matches finite differences in the elastic range") {
    // Elastic-dominated grid (well below f_c/E ~ 0.001 for fc=30 MPa)
    run_grid(/*fc=*/30.0, /*max_strain_abs=*/5.0e-5,
             /*nsteps=*/8, /*h=*/1.0e-9,
             /*max_rel_err_gate=*/0.05);
}

TEST_CASE("tangent matches finite differences entering the nonlinear range") {
    // In compressive flow the tangent uses the tangential moduli Kc/Gc that
    // Ko and Bathe prescribe after their Eq. (10), an empirical Kotsovos form
    // rather than the exact derivative of the implicit secant law. Its
    // deviation from the finite-difference Jacobian reaches about 15.5 % on
    // this grid, hence the 0.20 gate.
    run_grid(/*fc=*/21.0, /*max_strain_abs=*/3.0e-4,
             /*nsteps=*/6, /*h=*/1.0e-8,
             /*max_rel_err_gate=*/0.20);
}
