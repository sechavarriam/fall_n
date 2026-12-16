#pragma once

/// \file
/// Linearization of a NonlinearAnalysis about a state (u, λ) for the bordered Newton iteration:
/// FdOptions and the two overloads of bordered::linearize, one with a fixed control value and
/// one with the spherical arc-length constraint of [Crisfield1991_NLFEA_Vol1] (experimental).
/// The residual and K_T are those the analysis hands to its SNES; the column ∂r/∂λ comes from
/// finite differences of the residual in the control parameter.

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/solve/bordered/newton.hh>

namespace fall_n::solve::bordered {

/// Finite-difference options for the column ∂r/∂λ of the bordered system.
///
/// The step is h_fd = max(|h|·max(1, |λ|, h), |min_h|), with λ the control parameter of the
/// state.
struct FdOptions {
    double h{1.0e-6};                    ///< relative step [-]
    double min_h{1.0e-10};               ///< absolute floor of the step [-]
    bool use_central_difference{true};   ///< read only when order is 2: false selects order 1
    /// Order of the difference stencil: 1 forward, error O(h); 2 central, O(h²); 4 five-point
    /// central, O(h⁴). Any other value counts as 2. Order 1 evaluates the residual once besides
    /// r(p), order 2 twice and order 4 four times.
    int order{2};
};

namespace detail {

/// Finite-difference step for the control parameter p.
///
/// \param p         control parameter about which the column is taken [-]
/// \param settings  relative step and floor
/// \return h_fd = max(|h|·max(1, |p|, h), |min_h|) [-]
/// \throws std::invalid_argument when h_fd is not finite or not positive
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

/// Finite-difference estimate of ∂r/∂λ at fixed free unknowns u.
///
/// The control law is an opaque callable that may scale loads and move prescribed degrees of
/// freedom; differencing the residual in p at fixed u captures both. The stencils are
///
///     order 1:  (r(p + h) − r(p)) / h
///     order 2:  (r(p + h) − r(p − h)) / (2h)
///     order 4:  (−r(p + 2h) + 8 r(p + h) − 8 r(p − h) + r(p − 2h)) / (12h)
///
/// Each residual is evaluated after revert() and apply_control at the shifted p, so it starts
/// from the committed material state. At the end the analysis is reverted and the control is
/// applied at p again.
///
/// \tparam AnalysisT NonlinearAnalysis or a type with make_vector, revert, apply_control and
///                   assemble_residual of the same meaning (no concept constrains it)
/// \param analysis       analysis whose control law and residual are differenced
/// \param unknowns       free unknowns u, borrowed and unchanged
/// \param residual_at_p  r(u, p), read by order 1 only [F]
/// \param p              control parameter [-]
/// \param settings       step and stencil order
/// \return owned vector ∂r/∂λ [F]
/// \pre the control law accepts p − 2h (not checked)
/// \throws std::invalid_argument from choose_h; exceptions of the residual assembly propagate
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

    // Effective order: order decides, except that order 2 with use_central_difference false
    // selects the forward difference.
    int order = settings.order;
    if (order != 1 && order != 2 && order != 4) order = 2;
    if (order == 2 && !settings.use_central_difference) order = 1;

    auto eval_at = [&](double pp, Vec out) {
        analysis.revert();
        analysis.apply_control(pp);
        analysis.assemble_residual(unknowns, out);
    };

    if (order == 4) {
        // Five-point central difference, O(h^4):
        //  (-r(p+2h) + 8 r(p+h) - 8 r(p-h) + r(p-2h)) / (12h)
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
    } else {  // order == 1, forward difference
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

/// Linearizes an analysis for the bordered Newton iteration with the fixed-control constraint
/// c = λ − λ_target.
///
/// The residual r and K_T come from the same assembly the analysis uses with SNES, at the
/// control applied at λ = state.lambda; ∂r/∂λ comes from estimate_column. The constraint has
/// ∂c/∂u = 0 and ∂c/∂λ = 1, so the border row gives Δλ = λ_target − λ: a full step moves λ to
/// the target, and the later steps solve K_T Δu = −r, the plain Newton iteration of the
/// control law (load or displacement control, as the law prescribes).
///
/// \tparam AnalysisT NonlinearAnalysis or a type with make_vector, make_K_T, revert,
///                   apply_control, assemble_residual and assemble_K_T of the same meaning
/// \param analysis                  analysis after begin_incremental; its trial material state
///                                  is reverted and its control is changed
/// \param state                     point (u, λ); u is borrowed
/// \param target_control_parameter  control parameter λ_target that the constraint imposes [-]
/// \param settings                  finite-difference options of ∂r/∂λ
/// \return the owned blocks of the bordered system at the state
/// \pre begin_incremental has run on the analysis (checked: apply_control throws
///      std::logic_error otherwise)
/// \post the analysis holds the control at state.lambda and no trial material state (not checked)
/// \throws std::invalid_argument from choose_h; fall_n::util::DomainError from the assembly
///         for a state outside a material's domain, which newton treats as a failed evaluation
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

    // c(lambda) = lambda - lambda_target, independent of u.
    FALL_N_PETSC_CHECK(VecSet(eval.dc_du.get(), 0.0));
    eval.constraint = state.lambda - target_control_parameter;
    eval.dc_dlambda = 1.0;
    return eval;
}

/// Linearizes an analysis for the bordered Newton iteration with a spherical arc-length
/// constraint about the last converged point (u₀, λ₀). Experimental in this release.
///
/// The constraint lets λ adjust along the equilibrium path, so the corrector can pass limit
/// points and snap-backs that a fixed control cannot. With Δs the arc length and ψ the load
/// scaling,
///
///     c = ‖u − u₀‖₂² + ψ² (λ − λ₀)² − Δs²,   ∂c/∂u = 2 (u − u₀),   ∂c/∂λ = 2 ψ² (λ − λ₀),
///
/// the spherical constraint for ψ > 0 and the cylindrical one for ψ = 0
/// [Crisfield1991_NLFEA_Vol1]. Deviation from [Crisfield1991_NLFEA_Vol1]: the load term has no
/// factor ‖f‖², since the adapter does not know the reference load, so ψ carries the unit of u
/// per unit of λ. The corrector does not choose between the two intersections of the sphere with
/// the path; the predictor that supplies the starting state decides.
///
/// With regularization_mu_frac > 0, K_T is shifted to K_T + μ I with
/// μ = regularization_mu_frac·‖diag K_T‖₂ [Levenberg1944_LeastSquares],
/// [Marquardt1963_Algorithm]; the shift of NewtonOptions, when on, is added on top of it.
///
/// \tparam AnalysisT as for the fixed-control overload
/// \param analysis                analysis after begin_incremental; its trial material state is
///                                reverted and its control is changed
/// \param state                   point (u, λ); u is borrowed
/// \param reference_unknowns      u₀ of the last converged point, borrowed [L]
/// \param reference_load          λ₀ of the last converged point [-]
/// \param arc_length              radius Δs of the constraint [L]
/// \param load_scaling            weight ψ of the load term [L]
/// \param settings                finite-difference options of ∂r/∂λ
/// \param regularization_mu_frac  shift of K_T as a fraction of ‖diag K_T‖₂; 0 or less is off [-]
/// \return the owned blocks of the bordered system at the state
/// \pre (u, λ) differs from (u₀, λ₀) (not checked): at the reference point the border row
///      vanishes and the bordered matrix is singular
/// \pre begin_incremental has run on the analysis (checked: apply_control throws
///      std::logic_error otherwise)
/// \post the analysis holds the control at state.lambda and no trial material state (not checked)
/// \throws std::invalid_argument from choose_h; fall_n::util::DomainError from the assembly
///         for a state outside a material's domain, which newton treats as a failed evaluation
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
    // Diagonal shift of the K_T block, K_T <- K_T + mu I with mu = mu_frac ||diag K_T||. It
    // keeps the bordered matrix solvable near a limit point, where K_T is nearly singular.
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

    // u - u0 is stored in dc_du, used for the constraint value, then scaled by 2.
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
