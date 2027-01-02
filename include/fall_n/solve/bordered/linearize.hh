// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Linearization of a NonlinearAnalysis about a state (u, λ) for the bordered Newton iteration:
/// FdOptions, ArcSphere and the two overloads of bordered::linearize, one with a fixed control
/// value and one with the spherical arc-length constraint of [Crisfield1991_NLFEA_Vol1]
/// (experimental).
/// The residual and K_T are those the analysis hands to its SNES; the column ∂r/∂λ comes from
/// finite differences of the residual in the control parameter.

#include <algorithm>
#include <cmath>
#include <limits>

#include <fall_n/Error.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/bordered/newton.hh>

namespace fall_n::solve::bordered {

/// Finite-difference options for the column ∂r/∂λ of the bordered system.
///
/// The step is h_fd = max(|h|·max(1, |λ|, h), |min_h|), with λ the control parameter of the
/// state.
struct FdOptions {
    double h{1.0e-6};      ///< relative step [-]
    double min_h{1.0e-10}; ///< absolute floor of the step [-]
    bool central{true};    ///< read only when order is 2: false selects order 1
    /// Order of the difference stencil: 1 forward, error O(h); 2 central, O(h²); 4 five-point
    /// central, O(h⁴). Any other value counts as 2. Order 1 evaluates the residual once besides
    /// r(p), order 2 twice and order 4 four times.
    int order{2};
};

/// Spherical arc-length constraint of bordered::linearize and the diagonal shift of K_T that
/// goes with it.
///
/// The fields follow the order of use: the center (u₀, λ₀) and the radius Δs of the sphere, the
/// weight ψ of its load term, then the shift of K_T, for example
/// ArcSphere{.center = {.u = u0, .lambda = 0.4}, .radius = 0.01, .load_scaling = 1.0}.
struct ArcSphere {
    /// Last converged point (u₀, λ₀), the center of the sphere: u₀ is borrowed [L] and λ₀ is the
    /// control parameter [-]; a null u₀ and λ₀ = 0 by default, which the caller must replace.
    State center{};
    /// Δs, radius of the sphere [L]; 0 by default.
    double radius{0.0};
    /// ψ, weight of the load term [L]; 0 by default, the cylindrical constraint.
    double load_scaling{0.0};
    /// Shift of K_T as a fraction of ‖diag K_T‖₂ [-]; 0 by default, no shift. A value of 0 or
    /// less leaves K_T unshifted.
    double shift{0.0};
};

namespace detail {

/// Finite-difference step for the control parameter p.
///
/// \param p        control parameter about which the column is taken [-]
/// \param options  relative step and floor
/// \return h_fd = max(|h|·max(1, |p|, h), |min_h|) [-]
/// \throws fall_n::Error of kind input when h_fd is not finite or not positive
[[nodiscard]] inline double choose_h(double p, FdOptions options)
{
    const double scale = std::max({1.0, std::abs(p), options.h});
    const double h = std::max(std::abs(options.h) * scale, std::abs(options.min_h));
    if (!std::isfinite(h) || h <= 0.0) {
        throw Error{ErrorKind::input,
                    "fall_n::solve::bordered::estimate_column: Invalid finite-difference control "
                    "perturbation for bordered adapter"};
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
/// \tparam Analysis NonlinearAnalysis or a type with make_vector, revert, apply_control and
///                   assemble_residual of the same meaning (no concept constrains it)
/// \param analysis       analysis whose control law and residual are differenced
/// \param unknowns       free unknowns u, borrowed and unchanged
/// \param residual_at_p  r(u, p), read by order 1 only [F]
/// \param p              control parameter [-]
/// \param options        step and stencil order
/// \return owned vector ∂r/∂λ [F]
/// \pre the control law accepts p − 2h (not checked)
/// \throws fall_n::Error of kind input from choose_h; exceptions of the residual assembly propagate
template <typename Analysis>
[[nodiscard]] petsc::OwnedUnknowns estimate_column(Analysis& analysis,
                                                   petsc::Unknowns unknowns,
                                                   petsc::Unknowns residual_at_p,
                                                   double p,
                                                   FdOptions options)
{
    const double h = choose_h(p, options);
    auto column = analysis.make_vector();

    // Effective order: order decides, except that order 2 with central false
    // selects the forward difference.
    int order = options.order;
    if (order != 1 && order != 2 && order != 4)
        order = 2;
    if (order == 2 && !options.central)
        order = 1;

    auto eval_at = [&](double pp, petsc::Unknowns out) {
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
        eval_at(p + 2.0 * h, rpp);
        eval_at(p + h, rp);
        eval_at(p - h, rm);
        eval_at(p - 2.0 * h, rmm);
        FALL_N_PETSC_CHECK(VecSet(column, 0.0));
        FALL_N_PETSC_CHECK(VecAXPY(column, -1.0, rpp));
        FALL_N_PETSC_CHECK(VecAXPY(column, 8.0, rp));
        FALL_N_PETSC_CHECK(VecAXPY(column, -8.0, rm));
        FALL_N_PETSC_CHECK(VecAXPY(column, 1.0, rmm));
        FALL_N_PETSC_CHECK(VecScale(column, 1.0 / (12.0 * h)));
    } else if (order == 2) {
        auto r_plus = analysis.make_vector();
        auto r_minus = analysis.make_vector();
        eval_at(p + h, r_plus);
        eval_at(p - h, r_minus);
        FALL_N_PETSC_CHECK(VecCopy(r_plus, column));
        FALL_N_PETSC_CHECK(VecAXPY(column, -1.0, r_minus));
        FALL_N_PETSC_CHECK(VecScale(column, 0.5 / h));
    } else { // order == 1, forward difference
        auto r_plus = analysis.make_vector();
        eval_at(p + h, r_plus);
        FALL_N_PETSC_CHECK(VecCopy(r_plus, column));
        FALL_N_PETSC_CHECK(VecAXPY(column, -1.0, residual_at_p));
        FALL_N_PETSC_CHECK(VecScale(column, 1.0 / h));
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
/// \tparam Analysis NonlinearAnalysis or a type with make_vector, make_K_T, revert,
///                   apply_control, assemble_residual and assemble_K_T of the same meaning
/// \param analysis                  analysis after begin_incremental; its trial material state
///                                  is reverted and its control is changed
/// \param state                     point (u, λ); u is borrowed
/// \param target_control_parameter  control parameter λ_target that the constraint imposes [-]
/// \param options                   finite-difference options of ∂r/∂λ
/// \return the owned blocks of the bordered system at the state
/// \pre begin_incremental has run on the analysis (checked: apply_control throws
///      fall_n::Error of kind usage otherwise)
/// \post the analysis holds the control at state.lambda and no trial material state (not checked)
/// \throws fall_n::Error of kind input from choose_h; fall_n::DomainError from the assembly
///         for a state outside a material's domain, which newton treats as a failed evaluation
template <typename Analysis>
[[nodiscard]] System linearize(Analysis& analysis,
                               const State& state,
                               double target_control_parameter,
                               FdOptions options = {})
{
    System eval;
    eval.residual = analysis.make_vector();
    eval.K_T = analysis.make_K_T();
    eval.dc_du = analysis.make_vector();

    analysis.revert();
    analysis.apply_control(state.lambda);
    analysis.assemble_residual(state.u, eval.residual);
    analysis.assemble_K_T(state.u, eval.K_T.get());
    eval.dr_dlambda =
        detail::estimate_column(analysis, state.u, eval.residual, state.lambda, options);

    // c(lambda) = lambda - target_control_parameter, independent of u.
    FALL_N_PETSC_CHECK(VecSet(eval.dc_du, 0.0));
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
/// With sphere.shift > 0, K_T is shifted to K_T + μ I with μ = sphere.shift·‖diag K_T‖₂
/// [Levenberg1944_LeastSquares], [Marquardt1963_Algorithm]; the shift of NewtonOptions, when on,
/// is added on top of it.
///
/// \tparam Analysis as for the fixed-control overload
/// \param analysis  analysis after begin_incremental; its trial material state is reverted and
///                  its control is changed
/// \param state     point (u, λ); u is borrowed
/// \param sphere    center (u₀, λ₀), radius Δs and load weight ψ of the constraint, and the shift
///                  of K_T; u₀ is borrowed
/// \param options   finite-difference options of ∂r/∂λ
/// \return the owned blocks of the bordered system at the state
/// \pre sphere.center.u is a vector of the analysis (not checked)
/// \pre (u, λ) differs from (u₀, λ₀) (not checked): at the center the border row vanishes and
///      the bordered matrix is singular
/// \pre begin_incremental has run on the analysis (checked: apply_control throws
///      fall_n::Error of kind usage otherwise)
/// \post the analysis holds the control at state.lambda and no trial material state (not checked)
/// \throws fall_n::Error of kind input from choose_h; fall_n::DomainError from the assembly
///         for a state outside a material's domain, which newton treats as a failed evaluation
template <typename Analysis>
[[nodiscard]] System
linearize(Analysis& analysis, const State& state, const ArcSphere& sphere, FdOptions options = {})
{
    System eval;
    eval.residual = analysis.make_vector();
    eval.K_T = analysis.make_K_T();
    eval.dc_du = analysis.make_vector();

    analysis.revert();
    analysis.apply_control(state.lambda);
    analysis.assemble_residual(state.u, eval.residual);
    analysis.assemble_K_T(state.u, eval.K_T.get());
    // Diagonal shift of the K_T block, K_T <- K_T + mu I with mu = shift ||diag K_T||. It
    // keeps the bordered matrix solvable near a limit point, where K_T is nearly singular.
    if (sphere.shift > 0.0) {
        petsc::OwnedUnknowns diag = analysis.make_vector();
        FALL_N_PETSC_CHECK(MatGetDiagonal(eval.K_T.get(), diag));
        PetscReal dn = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(diag, NORM_2, &dn));
        const double mu = sphere.shift * std::max<double>(static_cast<double>(dn), 1.0e-30);
        FALL_N_PETSC_CHECK(MatShift(eval.K_T.get(), mu));
    }
    eval.dr_dlambda =
        detail::estimate_column(analysis, state.u, eval.residual, state.lambda, options);

    // u - u0 is stored in dc_du, used for the constraint value, then scaled by 2.
    FALL_N_PETSC_CHECK(VecWAXPY(eval.dc_du, -1.0, sphere.center.u, state.u));
    PetscReal du_norm = 0.0;
    FALL_N_PETSC_CHECK(VecNorm(eval.dc_du, NORM_2, &du_norm));
    const double dl = state.lambda - sphere.center.lambda;
    eval.constraint = static_cast<double>(du_norm) * static_cast<double>(du_norm) +
                      sphere.load_scaling * sphere.load_scaling * dl * dl -
                      sphere.radius * sphere.radius;
    FALL_N_PETSC_CHECK(VecScale(eval.dc_du, 2.0));
    eval.dc_dlambda = 2.0 * sphere.load_scaling * sphere.load_scaling * dl;
    return eval;
}

} // namespace fall_n::solve::bordered
