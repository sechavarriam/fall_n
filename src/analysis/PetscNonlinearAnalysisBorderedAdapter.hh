#ifndef FALL_N_SRC_ANALYSIS_PETSC_NONLINEAR_ANALYSIS_BORDERED_ADAPTER_HH
#define FALL_N_SRC_ANALYSIS_PETSC_NONLINEAR_ANALYSIS_BORDERED_ADAPTER_HH

// =============================================================================
//  PetscNonlinearAnalysisBorderedAdapter
// =============================================================================
//
//  Thin bridge between NonlinearAnalysis and the PETSc bordered mixed-control
//  Newton backend.  The important design choice is that this adapter does not
//  reassemble physics on its own.  It asks NonlinearAnalysis to:
//
//      1. apply the already-registered incremental control law at p,
//      2. evaluate the same residual R(u,p) used by SNES,
//      3. evaluate the same tangent K(u,p) used by SNES,
//      4. approximate r_lambda = dR/dp by a finite-difference perturbation.
//
//  The finite-difference control column is intentionally explicit.  It is the
//  correct validation seam while the XFEM benchmark is being stabilized; a
//  future production implementation can replace only the load/control-column
//  provider with an analytic one without changing the bordered Newton algebra.
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "NLAnalysis.hh"
#include "PetscBorderedMixedControlNewton.hh"

namespace fall_n::solve::bordered {

struct FdOptions {
    double h{1.0e-6};
    double min_h{1.0e-10};
    bool use_central_difference{true};
    // Finite-difference order of the load column dR/dλ:
    //  1 = forward O(h); 2 = central O(h^2); 4 = 5-point central O(h^4).
    //  A higher order gives a more faithful dR/dλ -> a better bordered system
    //  and a better tangent predictor, at the cost of more residual
    //  evaluations per column.
    int order{2};
};

namespace detail {

[[nodiscard]] inline double choose_h(
    double p,
    FdOptions settings)
{
    const double scale = std::max({1.0, std::abs(p), settings.h});
    const double h = std::max(
        std::abs(settings.h) * scale,
        std::abs(settings.min_h));
    if (!std::isfinite(h) || h <= 0.0) {
        throw std::invalid_argument(
            "Invalid finite-difference control perturbation for bordered adapter");
    }
    return h;
}

template <typename AnalysisT>
[[nodiscard]] petsc::OwnedVec estimate_column(
    AnalysisT& analysis,
    Vec unknowns,
    Vec residual_at_p,
    double p,
    FdOptions settings)
{
    const double h = choose_h(p, settings);
    auto column = analysis.make_vector();

    // Effective order: control_column_order wins; if left at the legacy
    //  value (2), use_central_difference is honored (false -> forward order 1).
    int order = settings.order;
    if (order != 1 && order != 2 && order != 4) order = 2;
    if (order == 2 && !settings.use_central_difference) order = 1;

    auto eval_at = [&](double pp, Vec out) {
        analysis.revert();
        analysis.apply_control(pp);
        analysis.assemble_residual(unknowns, out);
    };

    if (order == 4) {
        // Central de 5 puntos O(h^4):
        //  (-R(p+2h) + 8R(p+h) - 8R(p-h) + R(p-2h)) / (12h)
        auto rpp = analysis.make_vector();
        auto rp = analysis.make_vector();
        auto rm = analysis.make_vector();
        auto rmm = analysis.make_vector();
        eval_at(p + 2.0 * h, rpp.get());
        eval_at(p + h, rp.get());
        eval_at(p - h, rm.get());
        eval_at(p - 2.0 * h, rmm.get());
        FALL_N_PETSC_CHECK(VecSet(column.get(), 0.0));
        FALL_N_PETSC_CHECK(VecAXPY(column.get(), -1.0, rpp.get()));
        FALL_N_PETSC_CHECK(VecAXPY(column.get(), 8.0, rp.get()));
        FALL_N_PETSC_CHECK(VecAXPY(column.get(), -8.0, rm.get()));
        FALL_N_PETSC_CHECK(VecAXPY(column.get(), 1.0, rmm.get()));
        FALL_N_PETSC_CHECK(VecScale(column.get(), 1.0 / (12.0 * h)));
    } else if (order == 2) {
        auto r_plus = analysis.make_vector();
        auto r_minus = analysis.make_vector();
        eval_at(p + h, r_plus.get());
        eval_at(p - h, r_minus.get());
        FALL_N_PETSC_CHECK(VecCopy(r_plus.get(), column.get()));
        FALL_N_PETSC_CHECK(VecAXPY(column.get(), -1.0, r_minus.get()));
        FALL_N_PETSC_CHECK(VecScale(column.get(), 0.5 / h));
    } else {  // order == 1, adelantada
        auto r_plus = analysis.make_vector();
        eval_at(p + h, r_plus.get());
        FALL_N_PETSC_CHECK(VecCopy(r_plus.get(), column.get()));
        FALL_N_PETSC_CHECK(VecAXPY(column.get(), -1.0, residual_at_p));
        FALL_N_PETSC_CHECK(VecScale(column.get(), 1.0 / h));
    }

    analysis.revert();
    analysis.apply_control(p);
    return column;
}

} // namespace detail

template <typename AnalysisT>
[[nodiscard]] System
linearize(
    AnalysisT& analysis,
    const State& state,
    double target_control_parameter,
    FdOptions settings = {})
{
    System eval;
    eval.residual = analysis.make_vector();
    eval.K_T = analysis.make_K_T();
    eval.dc_du = analysis.make_vector();

    analysis.revert();
    analysis.apply_control(state.lambda);
    analysis.assemble_residual(state.u, eval.residual.get());
    analysis.assemble_K_T(state.u, eval.K_T.get());
    eval.dr_dlambda = detail::estimate_column(
        analysis,
        state.u,
        eval.residual.get(),
        state.lambda,
        settings);

    // Fixed-control continuation is the minimal integration check for the
    // bordered algebra: c(lambda) = lambda - lambda_target.
    FALL_N_PETSC_CHECK(VecSet(eval.dc_du.get(), 0.0));
    eval.constraint = state.lambda - target_control_parameter;
    eval.dc_dlambda = 1.0;
    return eval;
}

// Spherical (Crisfield) ARC-LENGTH continuation evaluation.
//
//  Unlike fixed-control (which degenerates to standard Newton and stalls at
//  limit points), the arc-length constraint lets the control parameter lambda
//  ADJUST along the equilibrium path, so the continuation traverses limit points
//  and snapbacks while staying on the physical branch.  About the last converged
//  point (u0, lambda0):
//     c      = ||u - u0||^2 + psi^2 (lambda - lambda0)^2 - delta_s^2
//     dc/du  = 2 (u - u0)
//     dc/dl  = 2 psi^2 (lambda - lambda0)
//  psi (load_scaling) weights the load term; psi=0 gives cylindrical arc-length.
template <typename AnalysisT>
[[nodiscard]] System
linearize(
    AnalysisT& analysis,
    const State& state,
    Vec reference_unknowns,
    double reference_load,
    double arc_length,
    double load_scaling,
    FdOptions settings = {},
    double regularization_mu_frac = 0.0)
{
    System eval;
    eval.residual = analysis.make_vector();
    eval.K_T = analysis.make_K_T();
    eval.dc_du = analysis.make_vector();

    analysis.revert();
    analysis.apply_control(state.lambda);
    analysis.assemble_residual(state.u, eval.residual.get());
    analysis.assemble_K_T(state.u, eval.K_T.get());
    // Levenberg-Marquardt regularization of the K block of the bordered
    //  system:  K <- K + mu*I with mu = mu_frac*||diag(K)||.  It makes the
    //  bordered corrector solvable at the limit point (where K is
    //  near-singular and pure arc-length stalls), combining the parametric
    //  arc-length tracing with the regularization that crosses the limit
    //  point.
    if (regularization_mu_frac > 0.0) {
        petsc::OwnedVec diag = analysis.make_vector();
        FALL_N_PETSC_CHECK(MatGetDiagonal(eval.K_T.get(), diag.get()));
        PetscReal dn = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(diag.get(), NORM_2, &dn));
        const double mu =
            regularization_mu_frac * std::max<double>(static_cast<double>(dn),
                                                      1.0e-30);
        FALL_N_PETSC_CHECK(MatShift(eval.K_T.get(), mu));
    }
    eval.dr_dlambda = detail::estimate_column(
        analysis,
        state.u,
        eval.residual.get(),
        state.lambda,
        settings);

    // du = u - u0  (stored in constraint_gradient, then scaled by 2)
    FALL_N_PETSC_CHECK(
        VecWAXPY(eval.dc_du.get(), -1.0,
                 reference_unknowns, state.u));
    PetscReal du_norm = 0.0;
    FALL_N_PETSC_CHECK(
        VecNorm(eval.dc_du.get(), NORM_2, &du_norm));
    const double dl = state.lambda - reference_load;
    eval.constraint = static_cast<double>(du_norm) * static_cast<double>(du_norm)
                      + load_scaling * load_scaling * dl * dl
                      - arc_length * arc_length;
    FALL_N_PETSC_CHECK(VecScale(eval.dc_du.get(), 2.0));
    eval.dc_dlambda = 2.0 * load_scaling * load_scaling * dl;
    return eval;
}

}  // namespace fall_n::solve::bordered

#endif // FALL_N_SRC_ANALYSIS_PETSC_NONLINEAR_ANALYSIS_BORDERED_ADAPTER_HH
