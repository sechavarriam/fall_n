// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Options of fe2::Analysis: fe2::AnalysisOptions and its groups, the acceptance test of a
/// two-way iterate (Tolerances), the section size (SectionSize), the safeguards of a coupled step
/// (PredictorFilter, Cutback, AdaptiveRelaxation, Regularization, JumpLimit, GapLimit), the
/// regime of a failed two-way step (Recovery) and the start of the local solves of a two-way step
/// (ExchangeStart) [FeyelChaboche2000_FE2, KuttlerWall2008_FixedPointFSI]. detail::normalize
/// brings out-of-range values into range as the analysis applies them, and detail::is_converged is
/// the acceptance test.

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string_view>

#include <fall_n/fe2/Relaxation.hh>
#include <fall_n/fe2/RuntimeOptions.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/TangentOptions.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::fe2 {

/// Acceptance test of a two-way iterate (the rtol group of AnalysisOptions).
///
/// With the gap g of Norm (scaled, relative with the floor force_scale or tangent_scale) the
/// analysis computes, per site:
/// the force residual g(s_M, s̃) between the macro section forces s_M and the forces s̃ of the
/// processed response, Euclidean, and its largest component gap; the tangent residual g(D̃,
/// D_pred) between the processed tangent and the tangent of the predictor injected for the macro
/// solve, Frobenius, and its largest column gap. The processed response is the local response
/// after relaxation, adaptive relaxation, two-way regularization and limiters. An iterate in
/// which no site failed is accepted when the largest value over the sites of each residual is at
/// most its tolerance:
///   worst.force ≤ force, worst.component ≤ component,
///   worst.tangent ≤ tangent, worst.column ≤ column
/// (detail::is_converged). Acceptance ends the step with StopReason::converged. It is not the
/// only way to accept a step: the hybrid regime of Recovery accepts one that never passed it.
/// Known limitations:
///   - The residuals are measured after relaxation. When the macro section reproduces the
///     injected affine law of the predictor, s_M − s̃ = ω (s_M − s_new) for a relaxation factor
///     ω, with s_new the fresh local forces, so the test sees ω times the defect of the fixed
///     point and accepts unrelaxed defects up to tolerance / ω. The tangent residual carries the
///     same factor.
///   - Without a predictor (first iteration of the first coupled step) the tangent residuals are
///     zero and only the force residuals are tested.
///   - With a GapLimit the component force residual is at most its limit by construction.
///
/// The fields follow the order of use: the two residuals, their largest components, and the
/// quantities below which a residual is absolute.
struct Tolerances {
    /// Tolerance on the force residual [-]; 0.05 by default.
    double force{0.05};
    /// Tolerance on the tangent residual [-]; 0.05 by default.
    double tangent{0.05};
    /// Tolerance on the largest component force residual [-]; empty, the default, takes `force`.
    /// A negative value counts as empty.
    std::optional<double> component{};
    /// Tolerance on the largest column tangent residual [-]; empty, the default, takes
    /// `tangent`. A negative value counts as empty.
    std::optional<double> column{};
    /// Force q₀ below which a force residual is measured in absolute terms, in the units of the
    /// model: a residual is ‖Δs‖ / max(q₀, ‖s_M‖, ‖s̃‖), so forces smaller than q₀ are accepted
    /// with an error of up to force · q₀. The default is 1, whatever the units. In kN it is a small
    /// force; in MN it is 1000 kN, and `force` = 0.05 then accepts 50 kN. Give a small fraction of
    /// the section forces expected at the site. It is the floor of every relative force gap of the
    /// analysis, those of GapLimit, JumpLimit and Recovery included, and with a weighted Norm it
    /// applies to the weighted forces. A value that is not positive and finite counts as 1.
    double force_scale{1.0};
    /// Tangent below which a tangent residual is measured in absolute terms, in the units of the
    /// model, as force_scale is for the forces; 1 by default. A value that is not positive and
    /// finite counts as 1.
    double tangent_scale{1.0};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const Tolerances&) const = default;
};

/// Size of the macro section at the coupling sites.
///
/// It scales the residual norms (make_scales) and goes to LocalModel::response. A size that is
/// not positive and finite leaves the norms unscaled. The fields follow the order of the
/// arguments of make_scales.
struct SectionSize {
    /// Section width b [L]; 0.30 by default.
    double width{0.30};
    /// Section height h [L]; 0.30 by default.
    double height{0.30};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const SectionSize&) const = default;
};

/// Predictor filter of a two-way iteration.
///
/// When some predicted tangent has a symmetric part whose smallest eigenvalue is below
/// `min_eigen`, attempt k = 1, …, max_cuts replaces every predicted response P_i by
/// α P_i + (1 − α) B_i (detail::blend) with α = cut_factorᵏ, B the last predictor with which the
/// macro solve succeeded in the step (a zero law when there is none for every site), and stops at
/// the first admissible set. The fields follow that order of use.
struct PredictorFilter {
    /// Lower bound on the smallest eigenvalue of the symmetric part of every predicted tangent
    /// [units of D]; 0 by default.
    double min_eigen{0.0};
    /// Number of blends [-]; 1 by default. A value of 0 or less turns the filter off.
    int max_cuts{1};
    /// Attempt k blends with α = cut_factorᵏ [-]; 0.5 by default, clamped to [0, 1].
    double cut_factor{0.5};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const PredictorFilter&) const = default;
};

/// Retries with a geometric sequence of factors: the macro cutback, the backtracking of a failed
/// two-way macro solve and the retries of a one-way step after a local failure.
///
/// Attempt k = 1, …, max_cuts uses the factor cut_factorᵏ. The fields follow that order of use.
struct Cutback {
    /// Number of attempts [-]; 0 by default, which turns the retries off. A negative value
    /// counts as 0.
    int max_cuts{0};
    /// Attempt k uses cut_factorᵏ [-]; 0.5 by default, clamped to [0, 1].
    double cut_factor{0.5};
    /// Smallest step of a one-way retry [T or -]; read by AnalysisOptions::local_cutback only.
    /// Empty, the default, sets no bound; a value that is not positive counts as empty.
    std::optional<double> min_dt{};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const Cutback&) const = default;
};

/// Adaptive relaxation of a two-way iteration k > 0.
///
/// When the force residual of a site exceeds growth_limit times its residual of the previous
/// iteration, the analysis retries the relaxed response u with α_a = max(min_alpha,
/// cut_factorᵃ), a = 1, …, max_cuts: trial = blend(u, u_k, α_a), so the effective factor becomes
/// α_a ω. It keeps the trial with the smallest force residual and stops once that residual is
/// within the growth cap or α_a reaches min_alpha. The fields follow that order of use.
struct AdaptiveRelaxation {
    /// Allowed growth of the force residual of a site between iterations [-]; 1.25 by default,
    /// raised to at least 1.
    double growth_limit{1.25};
    /// Largest number of retries [-]; 4 by default. A negative value counts as 0.
    int max_cuts{4};
    /// Factor of the geometric sequence of retry weights [-]; 0.5 by default, clamped to [0, 1].
    double cut_factor{0.5};
    /// Smallest retry weight [-]; 0.05 by default, clamped to [0, 1].
    double min_alpha{0.05};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const AdaptiveRelaxation&) const = default;
};

/// Settings of the two-way tangent regularization (Regularizer).
///
/// The spectral scale of a site is σ = max(max_k |λ̃_k|, ‖D̃‖/6, 1) over the scaled symmetric
/// tangent D̃ (floor_spectrum). The fields follow the order of use of blend_spectral.
struct Regularization {
    /// Requested regularization; Regularizer::none by default.
    Regularizer mode{Regularizer::none};
    /// Weight α of the current tangent in the blend D ← α D + (1 − α) D_ref [-]; 0.35 by
    /// default, clamped to [0, 1].
    double blend_alpha{0.35};
    /// Negative scaled eigenvalues below −negative_floor · σ are raised to that value [-]; 0.25
    /// by default, raised to at least 0.
    double negative_floor{0.25};
    /// Scaled eigenvalues in [0, positive_floor · σ) are raised to positive_floor · σ;
    /// secant_column uses it as a fraction of each component's reference stiffness [-]; 0.02 by
    /// default, raised to at least 0.
    double positive_floor{0.02};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const Regularization&) const = default;
};

/// Limit on the relative force jump of a response against the last accepted response.
///
/// With J = ‖s − s_acc‖ / max(q₀, ‖s‖, ‖s_acc‖) (Euclidean, unscaled, with q₀ =
/// Tolerances::force_scale) above `limit`, the response
/// is blended toward the accepted one with α = clamp(limit / J, min_alpha, 1); there is no limit
/// before the first accepted response. Forces s ← α s + (1 − α) s_acc (both evaluated at the
/// current reference strain when both responses are consistent) and D ← α D + (1 − α) D_acc.
/// The response gets Correction::jump_limiter and consistent = false; `regularized` is left
/// unchanged. The fields follow that order of use.
struct JumpLimit {
    /// Largest relative force jump J allowed [-]; 0.05 by default. Raised to at least 0; 0
    /// leaves every response as it is.
    double limit{0.05};
    /// Lower bound of the blend weight α [-]; 0.01 by default, clamped to [0, 1].
    double min_alpha{0.01};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const JumpLimit&) const = default;
};

/// Limit on the gap between the section forces of a response and the macro section forces.
///
/// The gap is the larger of the Euclidean and the largest component gap between the macro forces
/// s_M and the response forces s, in the force-residual norm of the analysis. Above `limit` the
/// forces move to s ← s_M + α (s − s_M), α = clamp(limit / gap, min_alpha, 1), and then each
/// scaled component is clipped to |W_i (s_i − s_M,i)| ≤ limit · max(q₀, |W_i s_M,i|), with q₀ =
/// Tolerances::force_scale. The response
/// gets Correction::gap_limiter, regularized = true and consistent = false; the tangent is kept.
/// The force residual of the analysis is measured after this limiter, so its component residual
/// is at most `limit` by construction: with limit ≤ the component force tolerance of Tolerances,
/// that part of the acceptance test passes whatever the local response. The fields follow that
/// order of use.
struct GapLimit {
    /// Largest scaled gap to the macro forces allowed [-]; 0.05 by default. A value that is not
    /// positive turns the limiter off.
    double limit{0.05};
    /// Lower bound of the pull factor α [-]; 0 by default, clamped to [0, 1].
    double min_alpha{0.0};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const GapLimit&) const = default;
};

/// Settings of the recovery from a failed two-way step.
///
/// The force jump is J = max over sites of ‖s − s_acc‖ / max(q₀, ‖s‖, ‖s_acc‖), with q₀ =
/// Tolerances::force_scale, Euclidean and
/// unscaled, between the step's section forces s and those of the last accepted step s_acc. The
/// fields follow the order of use: the mode, the bound of the hybrid regime, the return gate,
/// the strict gate and the two switches of the hybrid regime.
struct Recovery {
    /// What a failed two-way step does; Regime::strict by default.
    Regime mode{Regime::strict};
    /// Largest number of hybrid steps over the whole analysis; the counter is never reset [-].
    /// Empty, the default, sets no limit; a value of 0 or less counts as empty.
    std::optional<int> max_hybrid_steps{};
    /// After the first hybrid step, number of consecutive strict steps that must pass the
    /// return gate before CouplingReport::return_ready is set [-]; 5 by default, raised to at
    /// least 1. The gate asks worst.force ≤ residual_rtol, J ≤ jump_rtol and a finite
    /// tangent at every site. The flag is informational: the analysis tries the strict iteration
    /// at every step.
    int return_steps{5};
    /// Tolerance on the force jump J for the return gate and for the strict gate [-]; 0.05 by
    /// default, raised to at least 0.
    double jump_rtol{0.05};
    /// Tolerance on CouplingReport::worst.force for the return gate [-]; 0.05 by
    /// default, raised to at least 0.
    double residual_rtol{0.05};
    /// In the strict mode (Regime::strict), rejects a converged step whose force jump J exceeds jump_rtol or is
    /// not finite. Requires jump_rtol > 0 and an accepted response; the rejected step is rolled
    /// back and reported with StopReason::max_iter. Off by default.
    bool strict_jump{false};
    /// Evolves the local models inside the hybrid window as well. After the macro commit the
    /// local models are solved again under the final macro state; when all of them converge
    /// their history is committed and the last accepted feedback is refreshed from that
    /// response, and when one fails all are restored to the step start. Without it the local
    /// models stay frozen at the last strict step, every hybrid step imposes a growing kinematic
    /// jump on that stale state, and the injected affine law (s₀, ε̄₀) extrapolates from an
    /// outdated reference, which can feed a staggered divergence. Off by default, so that the
    /// window only observes.
    bool evolve_locals{false};
    /// Last resort inside the hybrid window: when the macro solve fails even with the last
    /// accepted feedback injected, the step is retried once with the injection cleared (macro
    /// section law at the coupling sites, reported as Feedback::cleared). A typical case is a
    /// load reversal, where the refreshed condensed tangent of a heavily cracked local model is
    /// too degraded for the macro Newton iteration. The local models still evolve when
    /// evolve_locals is set, so the coupling can resume at the next step. Off by default.
    bool clear_on_failure{false};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const Recovery&) const = default;
};

/// State from which the iterations of a local solve start in each exchange of a two-way step.
///
/// An exchange is one staggered iteration: the macro step, then the local solves. Every exchange
/// puts the local models back to the start of the step, so the history of the material always
/// evolves from there, and the choice changes only where the iterations begin.
enum class ExchangeStart {
    /// The solution at the start of the step.
    step_start,
    /// The solution that the same local model converged to in the last exchange of the step, for a
    /// local model that keeps one (GuessKeeping); the others start as with step_start.
    last_exchange
};

/// Label table of ExchangeStart, found by argument-dependent lookup.
[[nodiscard]] constexpr std::array<util::Label<ExchangeStart>, 2> labels(ExchangeStart) noexcept
{
    using enum ExchangeStart;
    return {{{step_start, "step_start"}, {last_exchange, "last_exchange"}}};
}
static_assert(util::is_complete(labels(ExchangeStart{})));

/// Label of an ExchangeStart value from labels(ExchangeStart).
///
/// \param start  start of the local solves of an exchange
/// \return "step_start" or "last_exchange"; "unknown" for a value outside the enumeration
[[nodiscard]] constexpr std::string_view to_string(ExchangeStart start) noexcept
{
    return util::to_string(start);
}

/// Options of fe2::Analysis, fixed at construction.
///
/// Each group acts in one coupling mode: the two-way options (max_iter, exchange_start, rtol,
/// relaxation, predictor, macro_cutback, backtrack, adaptive, regularization, jump_limit,
/// gap_limit, recovery) are inert in the one-way and lagged modes, local_cutback acts only in
/// one-way steps, and the other fields act in every mode. A group that is off by default is a
/// std::optional; an engaged group is on.
///
/// The fields follow the order of use: the coupling mode, its iteration budget, the start of its
/// local solves, its acceptance test and its relaxation; the first coupled step; the section and
/// the tangent that the local models receive and the norms of the residuals; then the safeguards
/// in the order a two-way iteration meets them, the regime of a failed two-way step, the retries
/// of a one-way step and the runtime of the local models. For example
///     AnalysisOptions{.max_iter = 8, .rtol = {.force = 1e-3, .tangent = 1e-3},
///                     .relaxation = FixedRelaxation{.omega = 0.5}}.
struct AnalysisOptions {
    /// Coupling mode of the coupled steps; Coupling::two_way by default.
    Coupling coupling{Coupling::two_way};
    /// Largest number of staggered iterations of a two-way step [-]; 4 by default, and a value
    /// below 2 is raised to 2. A step ends at its first accepted iterate, which can be that of
    /// its first iteration.
    int max_iter{4};
    /// Where the iterations of the local solves start in each exchange of a two-way step;
    /// ExchangeStart::step_start by default. With ExchangeStart::last_exchange an exchange whose
    /// macro kinematics moved little starts next to its solution. The solution kept belongs to
    /// the step: the first exchange of every step starts from the start of the step, and so does
    /// the solve of Recovery::evolve_locals. A local tolerance relative to the initial residual
    /// becomes stricter with it, since that residual is smaller; NewtonLimits::atol bounds it.
    ExchangeStart exchange_start{ExchangeStart::step_start};
    /// Acceptance test of a two-way iterate; Tolerances{} (0.05 on every residual) by default.
    Tolerances rtol{};
    /// Relaxation of a two-way iterate, one relaxer per site; NoRelaxation by default.
    Relaxation relaxation{};
    /// 1-based index of the first coupled step [-]; the steps before it run the macro solver
    /// alone. 0, the default, and 1 couple from the first step.
    int start_step{0};
    /// Size of the macro section; 0.30 × 0.30 by default.
    SectionSize section{};
    /// Section tangent requested from the local models; TangentOptions{} by default.
    TangentOptions tangent{};
    /// Norm of the force residual between macro section forces and local resultants;
    /// Norm::state_weighted by default.
    Norm force_norm{Norm::state_weighted};
    /// Norm of the tangent residual between two section tangents; Norm::state_weighted by
    /// default.
    Norm tangent_norm{Norm::state_weighted};
    /// Predictor filter of a two-way iteration; off (empty) by default.
    std::optional<PredictorFilter> predictor{};
    /// Macro cutback of a two-way iteration: after a failed macro solve, attempt k reaches the
    /// same target in steps of Δ · cut_factorᵏ. It needs the step-size interface of the macro
    /// solver. With cut_factor = 0 an attempt has a zero increment and takes one step() with the
    /// increment of the stored checkpoint. Off (max_cuts = 0) by default.
    Cutback macro_cutback{};
    /// Backtracking of a failed two-way macro solve: attempt k blends the predicted laws toward
    /// the baseline with α = cut_factorᵏ. Off (max_cuts = 0) by default.
    Cutback backtrack{};
    /// Adaptive relaxation of a two-way iteration; off (empty) by default.
    std::optional<AdaptiveRelaxation> adaptive{};
    /// Regularization of the section tangent of every two-way iterate and of the responses
    /// refreshed in the hybrid regime; Regularizer::none by default.
    Regularization regularization{};
    /// Jump limiter of two-way iterates; off (empty) by default.
    std::optional<JumpLimit> jump_limit{};
    /// Gap limiter of two-way iterates; off (empty) by default.
    std::optional<GapLimit> gap_limit{};
    /// Regime of a two-way step whose iteration fails; strict by default.
    Recovery recovery{};
    /// Retries of a one-way step after a local failure: retry k takes one macro step of
    /// max(min_dt, Δ₀ · cut_factorᵏ) from the start of the step. It needs the step-size interface
    /// of the macro solver. Off (max_cuts = 0) by default.
    Cutback local_cutback{};
    /// Runtime of the local models: adaptive activation of sites, reuse of accepted seed
    /// checkpoints, and timing of the local solves; RuntimeOptions{} by default.
    RuntimeOptions runtime{};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const AnalysisOptions&) const = default;
};

} // namespace fall_n::fe2

namespace fall_n::fe2::detail {

/// Brings the out-of-range values of a Cutback into range: max_cuts to at least 0, cut_factor to
/// [0, 1], and a min_dt that is not positive to empty.
[[nodiscard]] inline Cutback normalize(Cutback cutback)
{
    cutback.max_cuts = std::max(0, cutback.max_cuts);
    cutback.cut_factor = std::clamp(cutback.cut_factor, 0.0, 1.0);
    if (cutback.min_dt && !(*cutback.min_dt > 0.0)) {
        cutback.min_dt.reset();
    }
    return cutback;
}

/// Options with every out-of-range value brought into range, as fe2::Analysis applies them.
///
/// - rtol: a negative (or NaN) component or column tolerance becomes empty;
/// - predictor: max_cuts of 0 or less empties the group; cut_factor clamped to [0, 1];
/// - macro_cutback, backtrack, local_cutback: max_cuts raised to at least 0, cut_factor clamped
///   to [0, 1], a min_dt that is not positive emptied;
/// - adaptive: growth_limit raised to at least 1, max_cuts to at least 0, cut_factor and
///   min_alpha clamped to [0, 1];
/// - regularization: blend_alpha clamped to [0, 1], both floors raised to at least 0;
/// - jump_limit: limit raised to at least 0, min_alpha clamped to [0, 1];
/// - gap_limit: limit raised to at least 0 and the group emptied when it is not positive;
///   min_alpha clamped to [0, 1];
/// - recovery: a max_hybrid_steps of 0 or less emptied, return_steps raised to at least 1,
///   jump_rtol and residual_rtol to at least 0.
/// The other fields are kept. Nothing is checked or rejected.
///
/// \param options  options as given
/// \return the options that the analysis runs with
[[nodiscard]] inline AnalysisOptions normalize(AnalysisOptions options)
{
    auto& rtol = options.rtol;
    if (rtol.component && !(*rtol.component >= 0.0)) {
        rtol.component.reset();
    }
    if (rtol.column && !(*rtol.column >= 0.0)) {
        rtol.column.reset();
    }
    for (double* scale : {&rtol.force_scale, &rtol.tangent_scale}) {
        if (!(*scale > 0.0) || !std::isfinite(*scale)) {
            *scale = 1.0;
        }
    }

    if (options.predictor) {
        if (options.predictor->max_cuts <= 0) {
            options.predictor.reset();
        } else {
            options.predictor->cut_factor = std::clamp(options.predictor->cut_factor, 0.0, 1.0);
        }
    }

    options.macro_cutback = normalize(options.macro_cutback);
    options.backtrack = normalize(options.backtrack);
    options.local_cutback = normalize(options.local_cutback);

    if (options.adaptive) {
        auto& adaptive = *options.adaptive;
        adaptive.growth_limit = std::max(1.0, adaptive.growth_limit);
        adaptive.max_cuts = std::max(0, adaptive.max_cuts);
        adaptive.cut_factor = std::clamp(adaptive.cut_factor, 0.0, 1.0);
        adaptive.min_alpha = std::clamp(adaptive.min_alpha, 0.0, 1.0);
    }

    auto& regularization = options.regularization;
    regularization.blend_alpha = std::clamp(regularization.blend_alpha, 0.0, 1.0);
    regularization.negative_floor = std::max(0.0, regularization.negative_floor);
    regularization.positive_floor = std::max(0.0, regularization.positive_floor);

    if (options.jump_limit) {
        options.jump_limit->limit = std::max(0.0, options.jump_limit->limit);
        options.jump_limit->min_alpha = std::clamp(options.jump_limit->min_alpha, 0.0, 1.0);
    }

    if (options.gap_limit) {
        options.gap_limit->limit = std::max(0.0, options.gap_limit->limit);
        options.gap_limit->min_alpha = std::clamp(options.gap_limit->min_alpha, 0.0, 1.0);
        if (!(options.gap_limit->limit > 0.0)) {
            options.gap_limit.reset();
        }
    }

    auto& recovery = options.recovery;
    if (recovery.max_hybrid_steps && *recovery.max_hybrid_steps <= 0) {
        recovery.max_hybrid_steps.reset();
    }
    recovery.return_steps = std::max(1, recovery.return_steps);
    recovery.jump_rtol = std::max(0.0, recovery.jump_rtol);
    recovery.residual_rtol = std::max(0.0, recovery.residual_rtol);

    return options;
}

/// Acceptance test of a two-way iterate: whether the four residual maxima of `report` are within
/// their tolerances (see Tolerances).
///
/// \param rtol    tolerances; an empty component or column tolerance takes force or tangent
/// \param report  report of the iteration, with its residual maxima
[[nodiscard]] inline bool is_converged(const Tolerances& rtol, const CouplingReport& report)
{
    return report.worst.force <= rtol.force &&
           report.worst.component <= rtol.component.value_or(rtol.force) &&
           report.worst.tangent <= rtol.tangent &&
           report.worst.column <= rtol.column.value_or(rtol.tangent);
}

} // namespace fall_n::fe2::detail
