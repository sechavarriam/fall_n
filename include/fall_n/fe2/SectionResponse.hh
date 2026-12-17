#pragma once

/// \file
/// Data exchanged at an FE² coupling site and the reports of one coupled step: Site, SectionState
/// (macro generalized strain and resultants), SectionResponse (the affine section law returned
/// by a local model, with its diagnostics), SiteRecord and CouplingReport (staggered iteration),
/// UpscalingReport, the enums that classify them with their label tables, and refresh_spectrum
/// [FeyelChaboche2000_FE2, Geers2010_ComputationalHomogenizationTrends].

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <fall_n/util/Label.hh>

namespace fall_n::fe2 {

/// How the macro and local scales exchange information in a coupled step.
///
/// The labels of labels(Coupling) are written to reports and CSV files.
enum class Coupling {
    /// Downscaling only: the macro step runs with the macro section law (any injected response
    /// is cleared), then the local models follow the macro kinematics; nothing returns to the
    /// macro model.
    one_way,
    /// One macro solve per step: the local models follow it and their responses are injected
    /// into the macro sections, where the next step uses them (feedback lagged by one step).
    lagged,
    /// Staggered fixed-point iteration between the macro solve and the local solves inside the
    /// step, until the coupling convergence test passes or the iteration cap is reached.
    two_way
};

/// How a local model turns its state into section resultants.
enum class Homogenization {
    /// Reactions of the constrained end face B (ξ = +1) of the local model, with the moments
    /// taken about the centroid of that face.
    reaction,
    /// Volume average of the local stresses over the local model. The affine local model and
    /// the responses that the runtime builds for inactive sites also carry this label, although
    /// they average nothing.
    volume_average
};

/// Classification of a SectionResponse.
///
/// The coupling analysis counts not_ready, solve_failed and invalid_operator as failed sites.
enum class ResponseStatus {
    /// The operator is usable as returned; for the boundary-reaction homogenizer, a condensed
    /// tangent that no correction changed.
    ok,
    /// Usable but approximate: a finite-difference tangent, a corrected tangent, a condensed
    /// tangent whose check had no reference, or a placeholder for an inactive site.
    degraded,
    /// The local model has no state to homogenize yet (no model, or no solve).
    not_ready,
    /// The local solve did not converge or threw, or the response has zero forces and a zero
    /// tangent.
    solve_failed,
    /// Some tangent column could not be computed.
    invalid_operator
};

/// How the section tangent D of a response was obtained.
enum class TangentScheme {
    /// The producer did not say.
    unknown,
    /// Static condensation of the linearized local stiffness onto the section variables of
    /// face B: D from the Schur complement S = K_cc − K_cf K_ff⁻¹ K_fc applied to the
    /// face-transfer matrix.
    condensed,
    /// Finite differences: column j from local solves with the generalized strain component j
    /// perturbed by ±h_j, central when both signs converge and one-sided otherwise.
    adaptive_fd
};

/// How the caller asks a local model to compute the section tangent.
enum class TangentMode {
    /// Condensed tangent; adaptive finite differences when the condensation fails.
    condensed,
    /// Condensed tangent checked against an adaptive finite-difference tangent; the
    /// finite-difference tangent replaces it when the gap exceeds the tolerances (CheckStatus).
    checked,
    /// Adaptive finite differences only; the condensation is not attempted.
    fd_only
};

/// Outcome of the attempt to build the condensed tangent.
enum class CondensationStatus {
    not_attempted,    ///< no attempt was made
    success,          ///< the condensed tangent was built
    missing_model,    ///< the local model, its sub-domain or its state vector is missing
    assembly_failed,  ///< the sparse local stiffness could not be assembled
    no_constraints,   ///< the local model has no constrained DOFs to condense onto
    zero_transfer,    ///< the face-transfer matrix is empty or zero
    factor_failed,    ///< the factorization of K_ff failed
    missing_tangent,  ///< an element returned no tangent matrix
    size_mismatch,    ///< an element tangent does not match the element's DOF count
    bad_index,        ///< an element DOF index lies outside the local system
    solve_failed,     ///< the solve with the factorized K_ff failed or gave non-finite values
    large_residual,   ///< the relative residual of that solve exceeded its tolerance
    rejected,         ///< built, then rejected by the finite-difference check
    forced_fd         ///< not attempted because the mode is TangentMode::fd_only
};

/// Outcome of the check of a condensed tangent against a finite-difference reference.
enum class CheckStatus {
    /// No check: the mode is not TangentMode::checked, or the condensation failed first.
    not_requested,
    /// The reference is unusable (a column is missing or one-sided, or not finite), or the local
    /// state did not return to its base forces after the probes; the condensed tangent is kept
    /// and the response is degraded.
    no_reference,
    /// Relative gap and largest column gap are both within their tolerances.
    accepted,
    /// A gap exceeded its tolerance; the finite-difference tangent is returned instead.
    rejected
};

/// Scaled norm in which force and tangent gaps are measured (make_scales, measure_gap).
///
/// Every gap is g = ‖W a − W b‖ / max(1, ‖W a‖, ‖W b‖), Frobenius for tangents and Euclidean for
/// force vectors, with W a diagonal weighting of rows and columns. The floor 1 makes g an
/// absolute measure when both scaled norms are below 1, so g then depends on the unit system.
/// Without a positive section width and height every kind falls back to `relative`. With the
/// lever arms r = (1, h/2, b/2, 1, 1, √(b² + h²)/2) (b width, h height), the reference
/// generalized strain ε̄ and the scaled strain q_j = r_j |ε̄_j|, the column weight of strain
/// component j is c_j = max(q_j / max(10⁻⁶, max_k q_k), 10⁻³). The coupling analysis takes the
/// macro strain and resultants of the site as reference.
enum class Norm {
    /// W = I: the plain relative gap.
    relative,
    /// Columns weighted by c_j, rows unscaled; a force vector is weighted by c.
    state_weighted,
    /// Rows scaled by 1/r_i, which turns moments into forces, and columns by c_j; a force vector
    /// is weighted by c_i / r_i.
    power_scaled,
    /// Columns weighted by c_j; row i weighted by m a_i / P, with m = max(10⁻⁶, max_i |s_i|) over
    /// the reference resultants s, a_i = max(q_i, 10⁻³) and the power scale
    /// P = max(Σ_i max(|s_i|, 10⁻³ m) a_i, 10⁻³ m); a force vector is weighted by the row weights.
    dual_energy
};

/// Why a coupled step ended (CouplingReport::stop_reason).
enum class StopReason {
    /// No step has run since the report was reset.
    not_run,
    /// Macro-only step: the coupling has not started yet.
    uncoupled,
    /// One-way step completed: macro and local solves converged.
    one_way,
    /// Lagged step completed: macro and local solves converged.
    lagged_done,
    /// Two-way iteration met the convergence test and the step was committed.
    converged,
    /// Two-way iteration did not meet the convergence test, or a macro or local solve failed,
    /// and the step advanced in the hybrid observation window with the last accepted feedback.
    /// The exchange tolerance was not met.
    hybrid_done,
    /// A macro solve failed and no recovery accepted the step.
    macro_failed,
    /// A local solve failed and no recovery accepted the step.
    local_failed,
    /// The iteration cap was reached without convergence. The same label marks a converged step
    /// rejected by the strict force-jump gate (Recovery::strict_jump).
    max_iter,
    /// The first solve of the local models failed.
    init_failed
};

/// What a two-way step does when its staggered iteration fails.
///
/// The labels of labels(TwoWayFailureRecoveryMode) are written to reports and CSV files.
enum class TwoWayFailureRecoveryMode {
    /// The step is rolled back and reported as failed.
    StrictTwoWay,
    /// The step restarts from its start state and the macro model advances with the last
    /// accepted feedback injected; the local models observe (Recovery).
    HybridObservationWindow,
    /// Two-way steps run as one-way downscaling.
    OneWayOnly
};

/// Regime in which a coupled step ended (CouplingReport::regime).
enum class Regime {
    /// Strict staggered iteration. Also the value of macro-only and lagged steps, which leave the
    /// field at its initial value.
    strict,
    /// Hybrid observation window (TwoWayFailureRecoveryMode::HybridObservationWindow).
    hybrid,
    /// One-way downscaling.
    one_way
};

/// Source of the section responses that a step leaves injected for the macro sections.
enum class Feedback {
    /// The responses of this step's local solves.
    current,
    /// The responses of the last accepted step (hybrid window).
    last_accepted,
    /// No injection: the macro sections use their own law.
    cleared,
    /// The step does not set the field (macro-only and lagged steps).
    none
};

/// Settings of the recovery from a failed two-way step.
///
/// The analysis clamps max_hybrid_steps to ≥ 0, return_steps to ≥ 1 and both tolerances to ≥ 0.
/// The force jump is J = max over sites of ‖s − s_acc‖ / max(1, ‖s‖, ‖s_acc‖), Euclidean and
/// unscaled, between the step's section forces s and those of the last accepted step s_acc.
struct Recovery {
    /// What a failed two-way step does.
    TwoWayFailureRecoveryMode mode{TwoWayFailureRecoveryMode::StrictTwoWay};
    /// Largest number of hybrid steps over the whole analysis; the counter is never reset.
    /// 0 sets no limit [-].
    int max_hybrid_steps{0};
    /// After the first hybrid step, number of consecutive strict steps that must pass the
    /// return gate before CouplingReport::return_ready is set [-]. The gate asks
    /// max_force_residual_rel ≤ residual_rtol, J ≤ jump_rtol and a finite tangent at every site.
    /// The flag is informational: the analysis tries the strict iteration at every step.
    int return_steps{5};
    /// Tolerance on the force jump J for the return gate and for the strict gate [-].
    double jump_rtol{0.05};
    /// Tolerance on CouplingReport::max_force_residual_rel for the return gate [-].
    double residual_rtol{0.05};
    /// In StrictTwoWay mode, rejects a converged step whose force jump J exceeds jump_rtol or is
    /// not finite. Requires jump_rtol > 0 and an accepted response; the rejected step is rolled
    /// back and reported with StopReason::max_iter.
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
};

/// Correction applied to the operator of a SectionResponse (SectionResponse::correction).
///
/// spd_projection and diagonal_floor are policies of the local homogenizer; the other kinds are
/// applied by the coupling analysis.
enum class Correction {
    /// No correction.
    none,
    /// Eigenvalues of the symmetric tangent raised to at least SectionResponse::diagonal_floor.
    spd_projection,
    /// Diagonal entries of the tangent raised to at least SectionResponse::diagonal_floor.
    diagonal_floor,
    /// Tangent blended with the reference tangent (Regularizer::blend).
    blend,
    /// Spectrum of the scaled tangent floored (Regularizer::spectral_floor).
    spectral_floor,
    /// Blend followed by the spectral floor (Regularizer::blend_spectral).
    blend_spectral,
    /// Invalid or weak tangent columns replaced by a diagonal secant floor
    /// (Regularizer::secant_column).
    secant_column,
    /// Response blended toward the last accepted response to bound the relative force jump
    /// (JumpLimit). Bounds a relative force jump; no work is involved.
    jump_limiter,
    /// Section forces pulled toward the macro section forces to bound their scaled gap
    /// (GapLimit).
    gap_limiter
};

/// Regularization of the two-way section tangent requested from the coupling analysis.
///
/// Applied to every site response at every staggered iteration, after the relaxation, and to the
/// responses refreshed in the hybrid window. d_j denotes the reference stiffness |D_jj| of
/// component j, taken at the first regularization of the site (strain_scale). When it changes the
/// tangent, the response gets regularized = true, consistent = false and the matching
/// Correction, and the forces are kept.
enum class Regularizer {
    /// No regularization.
    none,
    /// D ← α D + (1 − α) D_ref, with α = Regularization::blend_alpha and D_ref the tangent of the
    /// predictor; skipped when there is no predictor.
    blend,
    /// floor_spectrum on the tangent scaled by the component stiffnesses of the site.
    spectral_floor,
    /// blend, then spectral_floor.
    blend_spectral,
    /// Each column j that is invalid, not finite or whose diagonal |D_jj| is below
    /// max(positive_floor · d_j, 10⁻¹²) is replaced by a column whose only nonzero entry is the
    /// diagonal max(positive_floor · d_j, 10⁻¹², |D_jj|, |D_ref,jj|, |s_j / ε̄_j|), each term taken
    /// when it is finite (the secant s_j / ε̄_j when |ε̄_j| > 10⁻¹⁴).
    secant_column
};

/// Settings of the two-way tangent regularization (Regularizer).
///
/// The analysis clamps blend_alpha to [0, 1] and both floors to ≥ 0. The spectral scale of a
/// site is σ = max(max_k |λ̃_k|, ‖D̃‖/6, 1) over the scaled symmetric tangent D̃ (floor_spectrum).
struct Regularization {
    /// Requested regularization.
    Regularizer mode{
        Regularizer::none};
    /// Weight α of the current tangent in the blend D ← α D + (1 − α) D_ref [-].
    double blend_alpha{0.35};
    /// Negative scaled eigenvalues below −negative_floor · σ are raised to that value [-].
    double negative_floor{0.25};
    /// Scaled eigenvalues in [0, positive_floor · σ) are raised to positive_floor · σ;
    /// secant_column uses it as a fraction of each component's reference stiffness [-].
    double positive_floor{0.02};
};

/// Limit on the relative force jump of a response against the last accepted response.
///
/// With J = ‖s − s_acc‖ / max(1, ‖s‖, ‖s_acc‖) (Euclidean, unscaled) above `limit`, the response
/// is blended toward the accepted one with α = clamp(limit / J, min_alpha, 1); there is no limit
/// before the first accepted response. Forces
/// s ← α s + (1 − α) s_acc (both evaluated at the current reference strain when both responses
/// are consistent) and D ← α D + (1 − α) D_acc. The response gets Correction::jump_limiter and
/// consistent = false; `regularized` is left unchanged.
struct JumpLimit {
    /// Applies the limit.
    bool enabled{false};
    /// Largest relative force jump J allowed [-]; ≤ 0 disables the limit.
    double limit{0.05};
    /// Lower bound of the blend weight α [-]; the analysis clamps it to [0, 1].
    double min_alpha{0.01};
};

/// Limit on the gap between the section forces of a response and the macro section forces.
///
/// The gap is the larger of the Euclidean and the largest component gap between the macro forces
/// s_M and the response forces s, in the force-residual norm of the analysis. Above `limit` the
/// forces move to s ← s_M + α (s − s_M), α = clamp(limit / gap, min_alpha, 1), and then each
/// scaled component is clipped to |W_i (s_i − s_M,i)| ≤ limit · max(1, |W_i s_M,i|). The response
/// gets Correction::gap_limiter, regularized = true and consistent = false; the tangent is kept.
/// The force residual of the analysis is measured after this limiter, so its component residual
/// is at most `limit` by construction: with limit ≤ the component force tolerance of Tolerances,
/// that part of the convergence test passes whatever the local response.
struct GapLimit {
    /// Applies the limit; the analysis also clears it when limit ≤ 0.
    bool enabled{false};
    /// Largest scaled gap to the macro forces allowed [-].
    double limit{0.05};
    /// Lower bound of the pull factor α [-]; the analysis clamps it to [0, 1].
    double min_alpha{0.0};
};

/// A coupling site: one section integration point of one macro beam element.
struct Site {
    /// Index of the macro beam element in the element list of the macro model.
    std::size_t   element_id{0};
    /// Index of the section integration point of that element whose law the response replaces.
    std::size_t   section_point{0};
    /// Natural coordinate ξ ∈ [−1, 1] of that section point along the element [-].
    double        xi{0.0};
    /// Rotation R of the element local frame, R v_global = v_local [-].
    Eigen::Matrix3d frame{Eigen::Matrix3d::Identity()};
};

/// Macro state at a coupling site: generalized strain and work-conjugate section resultants.
///
/// Both vectors follow one component order, generalized strain
/// ε̄ = (ε₀, κ_y, κ_z, γ_y, γ_z, φ′) [-, 1/L, 1/L, -, -, 1/L] and resultants
/// s = (N, M_y, M_z, V_y, V_z, T) [F, F·L, F·L, F, F, F·L], in the element local frame, so that the
/// section power per unit length is sᵀ ε̄̇.
struct SectionState {
    /// Site the state belongs to; its frame is refreshed from the element at extraction.
    Site site{};
    /// Generalized strain ε̄ of the macro beam at the site.
    Eigen::Vector<double, 6> strain{Eigen::Vector<double, 6>::Zero()};
    /// Section resultants s of the macro beam at the section point.
    Eigen::Vector<double, 6> forces{Eigen::Vector<double, 6>::Zero()};
};

/// Section response of a local model: an affine section law plus the diagnostics of its operator.
///
/// The triple (strain_ref, forces, tangent) defines s(ε̄) = s₀ + D (ε̄ − ε̄₀), with
/// ε̄₀ = strain_ref, s₀ = forces and D = ∂s/∂ε̄ the 6 × 6 section tangent; the component order is
/// that of SectionState. The macro section at the site uses this law once the response is injected.
/// When `consistent` is true, s₀ and D describe the same local state, and relaxation and limiters
/// may move s₀ along D to another reference strain.
struct SectionResponse {
    /// Site the response belongs to.
    Site site{};
    /// Section resultants s₀ at strain_ref [F, F·L, F·L, F, F, F·L].
    Eigen::Vector<double, 6> forces{Eigen::Vector<double, 6>::Zero()};
    /// Section tangent D = ∂s/∂ε̄ at strain_ref; entry (i, j) has the dimension of s_i / ε̄_j.
    Eigen::Matrix<double, 6, 6> tangent{
        Eigen::Matrix<double, 6, 6>::Zero()};
    /// Reference generalized strain ε̄₀, the linearization point of the affine law. The coupling
    /// analysis sets it to the macro strain of the site.
    Eigen::Vector<double, 6> strain_ref{Eigen::Vector<double, 6>::Zero()};

    /// Classification of the response.
    ResponseStatus status{ResponseStatus::not_ready};
    /// How the forces were obtained.
    Homogenization homogenization{
        Homogenization::reaction};
    /// Correction policy in force for the operator; `regularized` tells whether it changed it.
    Correction correction{
        Correction::none};

    /// ‖D − Dᵀ‖ (Frobenius, unscaled) of the tangent before the producer symmetrized it.
    double asymmetry{0.0};
    /// Floor used by Correction::spd_projection and Correction::diagonal_floor, in the units of
    /// the affected tangent entries.
    double diagonal_floor{0.0};
    /// A correction changed the operator (local regularization, two-way regularization or force
    /// gap limiter).
    bool   regularized{false};
    /// s₀ and D describe the same local state, so s(ε̄) is a linearization of the local response
    /// at ε̄₀. False after any correction, limiter or relaxation that mixes inconsistent
    /// responses, and for finite-difference tangents with one-sided columns.
    bool   consistent{true};
    /// How D was obtained.
    TangentScheme scheme{
        TangentScheme::unknown};
    /// How D was requested.
    TangentMode requested{
        TangentMode::condensed};
    /// Outcome of the condensation attempt.
    CondensationStatus condensed_tangent_status{
        CondensationStatus::not_attempted};
    /// Outcome of the finite-difference check of the condensed tangent.
    CheckStatus tangent_validation_status{
        CheckStatus::not_requested};
    /// Norm of that check.
    Norm tangent_validation_norm{
        Norm::state_weighted};
    /// Relative residual ‖K_ff X − K_fc T‖ / max(1, ‖K_fc T‖) of the condensation solve [-].
    double condensed_solve_residual{0.0};
    /// The symbolic factorization of K_ff was reused from an earlier call.
    bool condensed_pattern_reused{false};
    /// Symbolic factorizations of K_ff performed so far by the condensation workspace [-].
    std::size_t condensed_symbolic_factorizations{0};
    /// Tolerance of the check on the relative gap [-].
    double tangent_validation_relative_tolerance{0.0};
    /// Tolerance of the check on the largest column gap [-].
    double tangent_validation_max_column_tolerance{0.0};
    /// Relative gap between the condensed and the finite-difference tangent [-].
    double tangent_validation_relative_gap{0.0};
    /// Largest column gap between them [-].
    double tangent_validation_max_column_gap{0.0};
    /// Gap of each column j between them [-].
    std::array<double, 6> tangent_validation_column_gaps{};
    /// Row weights W of the check, one per resultant component.
    std::array<double, 6> tangent_validation_row_scales{
        {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
    /// Column weights of the check, one per strain component [-].
    std::array<double, 6> tangent_validation_column_scales{
        {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
    /// Finite-difference step h_j of each generalized strain component, in the units of ε̄_j (the
    /// face DOF moves by h_j times the characteristic length of the local model); zero for a
    /// condensed tangent.
    std::array<double, 6> perturbation_sizes{};
    /// Column j of D could be computed.
    std::array<bool, 6> tangent_column_valid{};
    /// Column j of D is a central difference (both perturbations converged).
    std::array<bool, 6> tangent_column_central{};
    /// Number of perturbed local solves that failed [-].
    int failed_perturbations{0};
    /// Smallest eigenvalue of (D + Dᵀ)/2, mixed units (refresh_spectrum).
    double tangent_min_symmetric_eigenvalue{0.0};
    /// Largest eigenvalue of (D + Dᵀ)/2, mixed units (refresh_spectrum).
    double tangent_max_symmetric_eigenvalue{0.0};
    /// Trace of D, mixed units (refresh_spectrum).
    double tangent_trace{0.0};
    /// Number of diagonal entries D_ii ≤ 0 (refresh_spectrum) [-].
    int tangent_nonpositive_diagonal_entries{0};
    /// Smallest eigenvalue of the symmetric tangent before the two-way regularization.
    double tangent_regularization_pre_min_symmetric_eigenvalue{0.0};
    /// Largest eigenvalue of the symmetric tangent before the two-way regularization.
    double tangent_regularization_pre_max_symmetric_eigenvalue{0.0};
    /// Smallest eigenvalue of the symmetric tangent after the two-way regularization.
    double tangent_regularization_post_min_symmetric_eigenvalue{0.0};
    /// Largest eigenvalue of the symmetric tangent after the two-way regularization.
    double tangent_regularization_post_max_symmetric_eigenvalue{0.0};
    /// ‖D_after − D_before‖ / max(1, ‖D_before‖) of the two-way regularization (Frobenius) [-].
    double tangent_regularization_relative_change{0.0};
    /// Euclidean norm of the force change made by the force gap limiter; zero after the
    /// tangent-only regularization, which keeps the forces.
    double tangent_regularization_force_delta_norm{0.0};
};

/// Record of one site in one staggered iteration of a two-way step (one row of the site log).
///
/// Built by detail::append_record from the response, the macro state and the per-site residuals
/// of CouplingReport. Residuals are those of Tolerances, in the norms of CouplingReport.
struct SiteRecord {
    /// Staggered iteration, counted from 1 [-].
    int iteration{0};
    /// Index of the site in the coupled model [-].
    std::size_t site_index{0};
    /// Site of the response.
    Site site{};
    /// Status of the response.
    ResponseStatus status{ResponseStatus::not_ready};
    /// How the forces were obtained.
    Homogenization homogenization{
        Homogenization::reaction};
    /// How the tangent was obtained.
    TangentScheme scheme{
        TangentScheme::unknown};
    /// Outcome of the condensation attempt.
    CondensationStatus condensation{
        CondensationStatus::not_attempted};
    /// Correction in force for the operator.
    Correction correction{
        Correction::none};
    /// A correction changed the operator.
    bool regularized{false};
    /// Force residual of the site (CouplingReport::force_residuals_rel) [-].
    double force_residual_rel{0.0};
    /// Largest component force residual of the site [-].
    double force_component_residual_rel{0.0};
    /// Tangent residual of the site [-].
    double tangent_residual_rel{0.0};
    /// Largest column tangent residual of the site [-].
    double tangent_column_residual_rel{0.0};
    /// Smallest eigenvalue of the symmetric tangent.
    double tangent_min_symmetric_eigenvalue{0.0};
    /// Largest eigenvalue of the symmetric tangent.
    double tangent_max_symmetric_eigenvalue{0.0};
    /// Trace of the tangent.
    double tangent_trace{0.0};
    /// Number of diagonal entries D_ii ≤ 0 [-].
    int tangent_nonpositive_diagonal_entries{0};
    /// Smallest eigenvalue of the symmetric tangent before the two-way regularization.
    double tangent_regularization_pre_min_symmetric_eigenvalue{0.0};
    /// Largest eigenvalue of the symmetric tangent before the two-way regularization.
    double tangent_regularization_pre_max_symmetric_eigenvalue{0.0};
    /// Smallest eigenvalue of the symmetric tangent after the two-way regularization.
    double tangent_regularization_post_min_symmetric_eigenvalue{0.0};
    /// Largest eigenvalue of the symmetric tangent after the two-way regularization.
    double tangent_regularization_post_max_symmetric_eigenvalue{0.0};
    /// Relative change of the tangent made by the two-way regularization [-].
    double tangent_regularization_relative_change{0.0};
    /// Norm of the force change made by the last correction.
    double tangent_regularization_force_delta_norm{0.0};
    /// The site adaptive relaxation (AdaptiveRelaxation) replaced the response.
    bool adaptive_relaxation_applied{false};
    /// Blend attempts of that adaptive relaxation [-].
    int adaptive_relaxation_attempts{0};
    /// Blend weight it kept [-]; 1 when it did not act.
    double adaptive_relaxation_alpha{1.0};
    /// Relaxation factor ω that the site's relaxation policy applied in this iteration: the fixed
    /// value for constant policies, the computed one for dynamic ones [-].
    double omega{0.0};
    /// Force residual of the site in the previous iteration [-]; NaN when there is none.
    double prior_force{0.0};
    /// Macro generalized strain ε̄ of the site.
    Eigen::Vector<double, 6> macro_strain{Eigen::Vector<double, 6>::Zero()};
    /// Macro section resultants of the site.
    Eigen::Vector<double, 6> macro_forces{Eigen::Vector<double, 6>::Zero()};
    /// Reference strain ε̄₀ of the response.
    Eigen::Vector<double, 6> strain_ref{Eigen::Vector<double, 6>::Zero()};
    /// Section resultants s₀ of the response.
    Eigen::Vector<double, 6> resultants{Eigen::Vector<double, 6>::Zero()};
};

/// Report of one coupled step, returned by the coupling analysis after each step.
///
/// `converged` is true for every step the analysis accepted, including hybrid steps that did not
/// meet the convergence test; a step met the exchange tolerance only when
/// stop_reason == StopReason::converged (two-way) and regime == Regime::strict. The residual
/// vectors and maxima are those of the last staggered iteration.
struct CouplingReport {
    /// Coupling mode of the step.
    Coupling coupling{Coupling::one_way};
    /// Why the step ended.
    StopReason stop_reason{
        StopReason::not_run};
    /// Regime in which the step ended.
    Regime regime{Regime::strict};
    /// Source of the feedback the step leaves injected.
    Feedback feedback{Feedback::none};
    /// The step advanced in the hybrid observation window.
    bool hybrid_active{false};
    /// Why the hybrid window was entered or refused, written as a label: one of
    /// "micro_solve_failed_advanced_with_last_feedback",
    /// "staggered_macro_failed_advanced_with_last_feedback",
    /// "max_iterations_advanced_with_last_feedback", "hybrid_max_steps_exhausted",
    /// "hybrid_macro_failed_retried_with_cleared_feedback" (the retry failed too) and
    /// "strict_two_way_force_jump_rejected"; empty otherwise.
    std::string hybrid_reason{};
    /// The macro step of the hybrid window failed with the last accepted feedback and was retried
    /// with the feedback cleared (Recovery::clear_on_failure). hybrid_reason keeps the label of
    /// the outcome; this flag records the retry.
    bool hybrid_retried_with_cleared_feedback{false};
    /// State of the one-way replay, written as a label: "active", "not_needed",
    /// "deferred_after_two_way_failure", "one_way_only_completed", "one_way_only_failed",
    /// "one_way_micro_cutback_recovered" or "one_way_micro_cutback_failed"; empty otherwise.
    std::string replay_status{};
    /// Force jump J of the step against the last accepted step (Recovery) [-]; infinite in a
    /// hybrid step without accepted feedback.
    double force_jump{0.0};
    /// Set by an accepted strict step: the return gate of Recovery has been passed return_steps
    /// times in a row, or no hybrid step has occurred yet. False in every other step.
    bool return_ready{false};
    /// Hybrid steps taken since the analysis started [-].
    int hybrid_window_steps{0};
    /// Consecutive strict steps passing the return gate since the last hybrid step [-].
    int hybrid_success_steps{0};
    /// The analysis accepted the step and advanced. True also for hybrid steps that did not meet
    /// the convergence test; see stop_reason and regime.
    bool converged{true};
    /// Staggered iterations performed (1 for one-way, lagged and macro-only steps) [-].
    int  num_iter{0};
    /// Sites whose last response is not_ready, solve_failed or invalid_operator [-].
    int  num_failed{0};
    /// Sites whose last response was changed by a correction [-].
    int  num_regularized{0};
    /// Norm of the force residuals.
    Norm force_norm{
        Norm::state_weighted};
    /// Norm of the tangent residuals.
    Norm tangent_norm{
        Norm::state_weighted};

    /// Largest force residual over the sites (Tolerances) [-].
    double max_force_residual_rel{0.0};
    /// Largest component force residual over the sites [-].
    double max_force_component_residual_rel{0.0};
    /// Largest tangent residual over the sites [-].
    double max_tangent_residual_rel{0.0};
    /// Largest column tangent residual over the sites [-].
    double max_tangent_column_residual_rel{0.0};
    /// Wall-clock time of the macro solves of the step [s].
    double macro_seconds{0.0};
    /// Wall-clock time of the local solves of the step [s].
    double local_seconds{0.0};
    /// Adaptive activation of the local runtime is on (RuntimeOptions).
    bool local_runtime_adaptive_activation_enabled{false};
    /// Seed reuse of the local runtime is on (RuntimeOptions).
    bool local_runtime_seed_reuse_enabled{false};
    /// RuntimeReport::num_active [-].
    int local_runtime_active_sites{0};
    /// RuntimeReport::num_inactive [-].
    int local_runtime_inactive_sites{0};
    /// RuntimeReport::num_solves [-].
    int local_runtime_solve_attempts{0};
    /// RuntimeReport::num_failed [-].
    int local_runtime_failed_solve_attempts{0};
    /// RuntimeReport::num_skipped [-].
    int local_runtime_skipped_by_activation{0};
    /// RuntimeReport::num_restores [-].
    int local_runtime_seed_restores{0};
    /// RuntimeReport::num_evictions [-].
    int local_runtime_seed_evictions{0};
    /// RuntimeReport::num_saves [-].
    int local_runtime_checkpoint_saves{0};
    /// RuntimeReport::num_seeds [-].
    int local_runtime_cached_seed_states{0};
    /// RuntimeReport::capacity [-]; 0 for no limit.
    int local_runtime_max_cached_seed_states{0};
    /// RuntimeReport::seed_cache_capacity_limited.
    bool local_runtime_seed_cache_capacity_limited{false};
    /// RuntimeReport::total_seconds [s].
    double local_runtime_total_solve_seconds{0.0};
    /// RuntimeReport::mean_seconds [s].
    double local_runtime_mean_site_solve_seconds{0.0};
    /// RuntimeReport::max_seconds [s].
    double local_runtime_max_site_solve_seconds{0.0};
    /// Converged reason of the last macro solve as the macro solver reports it (for a PETSc
    /// solver the SNES reason: positive converged, negative diverged) [-].
    int macro_solver_reason{0};
    /// Nonlinear iterations of the last macro solve [-].
    int macro_solver_iterations{0};
    /// Residual norm of the last macro solve.
    double macro_solver_function_norm{0.0};
    /// The macro and local states were restored to the step start (rejected step, or hybrid step
    /// restarted from the step start).
    bool rolled_back{false};
    /// The relaxation changed some response in some iteration.
    bool relaxed{false};
    /// The site adaptive relaxation acted at some site.
    bool adaptive_relaxation_applied{false};
    /// Blend attempts of the site adaptive relaxation, summed over sites and iterations [-].
    int adaptive_relaxation_attempts{0};
    /// Smallest blend weight it kept [-].
    double adaptive_relaxation_min_alpha{1.0};
    /// The predictor admissibility filter found an inadmissible predictor and acted.
    bool predictor_admissibility_filter_applied{false};
    /// The filtered predictor is admissible (smallest symmetric eigenvalue above the threshold).
    bool predictor_admissibility_satisfied{true};
    /// Backtracking attempts of the filter [-].
    int predictor_admissibility_attempts{0};
    /// Blend weight of its last attempt [-].
    double predictor_admissibility_last_alpha{1.0};
    /// Macro increment cutbacks tried in the two-way iteration [-].
    int macro_step_cutback_attempts{0};
    /// A cutback made the macro solve converge.
    bool macro_step_cutback_succeeded{false};
    /// Factor of the last cutback relative to the initial increment [-].
    double macro_step_cutback_last_factor{1.0};
    /// Macro increment at the step start, in the units of the macro control parameter.
    double macro_step_cutback_initial_increment{0.0};
    /// Macro increment of the last attempt.
    double macro_step_cutback_last_increment{0.0};
    /// Macro increment cutbacks tried in a one-way step after a local failure [-].
    int one_way_micro_cutback_attempts{0};
    /// A cutback let every local solve converge.
    bool one_way_micro_cutback_succeeded{false};
    /// Factor of the last one-way cutback [-].
    double one_way_micro_cutback_last_factor{1.0};
    /// Macro increment at the start of the one-way step.
    double one_way_micro_cutback_initial_increment{0.0};
    /// Macro increment of the last one-way attempt.
    double one_way_micro_cutback_last_increment{0.0};
    /// Largest number of failed local models over the one-way attempts [-].
    int one_way_micro_cutback_failed_submodels{0};
    /// Attempts that blended the predictor toward the baseline after a macro failure [-].
    int macro_backtracking_attempts{0};
    /// One of them made the macro solve converge.
    bool macro_backtracking_succeeded{false};
    /// Blend weight of the last such attempt [-].
    double macro_backtracking_last_alpha{1.0};
    /// Some site response was changed by a correction.
    bool regularized{false};
    /// attempted_macro_step and attempted_macro_time hold the state of the last successful macro
    /// solve of the step, captured before commit or rollback.
    bool attempted_state_valid{false};
    /// Step counter of the macro solver after that solve [-].
    int attempted_macro_step{0};
    /// Control parameter (pseudo-time) of the macro solver after that solve.
    double attempted_macro_time{0.0};

    /// Force residual of each site [-].
    std::vector<double> force_residuals_rel{};
    /// Largest component force residual of each site [-].
    std::vector<double> force_component_residuals_rel{};
    /// Tangent residual of each site [-]; zero when the iteration had no predictor.
    std::vector<double> tangent_residuals_rel{};
    /// Largest column tangent residual of each site [-].
    std::vector<double> tangent_column_residuals_rel{};
    /// Weights of the force components in the force residual of each site.
    std::vector<std::array<double, 6>> force_scales{};
    /// Row weights of the tangent residual of each site.
    std::vector<std::array<double, 6>> row_scales{};
    /// Column weights of the tangent residual of each site [-].
    std::vector<std::array<double, 6>> column_scales{};
    /// Smallest symmetric eigenvalue of the tangent of each site.
    std::vector<double> tangent_min_symmetric_eigenvalues{};
    /// Largest symmetric eigenvalue of the tangent of each site.
    std::vector<double> tangent_max_symmetric_eigenvalues{};
    /// Trace of the tangent of each site.
    std::vector<double> tangent_traces{};
    /// Diagonal entries D_ii ≤ 0 of the tangent of each site [-].
    std::vector<int> tangent_nonpositive_diagonal_counts{};
    /// Sites whose response counted as failed.
    std::vector<Site> failed_sites{};
    /// Message of the exception thrown by each site's local solve in a single local pass
    /// (one-way, lagged, hybrid and initialization); empty when none.
    std::vector<std::string> failure_messages{};
    /// Sites of the predictor that the admissibility filter found inadmissible.
    std::vector<Site> predictor_inadmissible_sites{};
    /// One record per site and staggered iteration.
    std::vector<SiteRecord> records{};
};

}  // namespace fall_n::fe2

namespace fall_n::fe2::detail {

/// Appends to report.records the SiteRecord of site local_site_index at one staggered iteration.
///
/// The residuals come from the per-site vectors of the report; an index beyond a vector reads 0.
///
/// \param report                        report that receives the record
/// \param iteration                     staggered iteration, counted from 1 [-]
/// \param local_site_index              index of the site in the coupled model [-]
/// \param macro_state                   macro strain and resultants of the site
/// \param response                      response of the site after relaxation and corrections
/// \param previous_force_residual_rel   force residual of the previous iteration [-]
/// \param adaptive_relaxation_applied   the site adaptive relaxation acted
/// \param adaptive_relaxation_attempts  its blend attempts [-]
/// \param adaptive_relaxation_alpha     its kept blend weight [-]
/// \param relaxation_omega              relaxation factor ω applied to the site [-]
inline void append_record(
    CouplingReport& report,
    int iteration,
    std::size_t local_site_index,
    const SectionState& macro_state,
    const SectionResponse& response,
    double previous_force_residual_rel = 0.0,
    bool adaptive_relaxation_applied = false,
    int adaptive_relaxation_attempts = 0,
    double adaptive_relaxation_alpha = 1.0,
    double relaxation_omega = 0.0)
{
    auto force_residual = local_site_index < report.force_residuals_rel.size()
        ? report.force_residuals_rel[local_site_index]
        : 0.0;
    auto force_component_residual =
        local_site_index < report.force_component_residuals_rel.size()
            ? report.force_component_residuals_rel[local_site_index]
            : 0.0;
    auto tangent_residual =
        local_site_index < report.tangent_residuals_rel.size()
            ? report.tangent_residuals_rel[local_site_index]
            : 0.0;
    auto tangent_column_residual =
        local_site_index < report.tangent_column_residuals_rel.size()
            ? report.tangent_column_residuals_rel[local_site_index]
            : 0.0;

    report.records.push_back(SiteRecord{
        .iteration = iteration,
        .site_index = local_site_index,
        .site = response.site,
        .status = response.status,
        .homogenization = response.homogenization,
        .scheme = response.scheme,
        .condensation = response.condensed_tangent_status,
        .correction = response.correction,
        .regularized = response.regularized,
        .force_residual_rel = force_residual,
        .force_component_residual_rel = force_component_residual,
        .tangent_residual_rel = tangent_residual,
        .tangent_column_residual_rel = tangent_column_residual,
        .tangent_min_symmetric_eigenvalue =
            response.tangent_min_symmetric_eigenvalue,
        .tangent_max_symmetric_eigenvalue =
            response.tangent_max_symmetric_eigenvalue,
        .tangent_trace = response.tangent_trace,
        .tangent_nonpositive_diagonal_entries =
            response.tangent_nonpositive_diagonal_entries,
        .tangent_regularization_pre_min_symmetric_eigenvalue =
            response.tangent_regularization_pre_min_symmetric_eigenvalue,
        .tangent_regularization_pre_max_symmetric_eigenvalue =
            response.tangent_regularization_pre_max_symmetric_eigenvalue,
        .tangent_regularization_post_min_symmetric_eigenvalue =
            response.tangent_regularization_post_min_symmetric_eigenvalue,
        .tangent_regularization_post_max_symmetric_eigenvalue =
            response.tangent_regularization_post_max_symmetric_eigenvalue,
        .tangent_regularization_relative_change =
            response.tangent_regularization_relative_change,
        .tangent_regularization_force_delta_norm =
            response.tangent_regularization_force_delta_norm,
        .adaptive_relaxation_applied = adaptive_relaxation_applied,
        .adaptive_relaxation_attempts = adaptive_relaxation_attempts,
        .adaptive_relaxation_alpha = adaptive_relaxation_alpha,
        .omega = relaxation_omega,
        .prior_force = previous_force_residual_rel,
        .macro_strain = macro_state.strain,
        .macro_forces = macro_state.forces,
        .strain_ref = response.strain_ref,
        .resultants = response.forces});
}

}  // namespace fall_n::fe2::detail

namespace fall_n::fe2 {

/// Recomputes the spectral diagnostics of response.tangent.
///
/// Sets the smallest and largest eigenvalues of the symmetric part (D + Dᵀ)/2 (both 0 when the
/// eigensolver fails), the trace of D and the number of diagonal entries D_ii ≤ 0.
///
/// \param response  response whose diagnostics are refreshed in place
inline void refresh_spectrum(
    SectionResponse& response)
{
    const auto sym = 0.5 * (response.tangent + response.tangent.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig(sym);
    if (eig.info() == Eigen::Success) {
        response.tangent_min_symmetric_eigenvalue = eig.eigenvalues()[0];
        response.tangent_max_symmetric_eigenvalue = eig.eigenvalues()[5];
    } else {
        response.tangent_min_symmetric_eigenvalue = 0.0;
        response.tangent_max_symmetric_eigenvalue = 0.0;
    }
    response.tangent_trace = response.tangent.trace();
    int nonpositive = 0;
    for (int i = 0; i < 6; ++i) {
        if (response.tangent(i, i) <= 0.0) {
            ++nonpositive;
        }
    }
    response.tangent_nonpositive_diagonal_entries = nonpositive;
}

// Label tables: one per enum written to reports and CSV files. Each table feeds to_string,
// util::from_string and the schema listing checked by tests/test_output_schema.cpp. The strings
// are an output schema and do not follow the enumerator names.

/// Labels of Coupling written to reports and CSV files.
[[nodiscard]] constexpr std::array<util::Label<Coupling>, 3> labels(Coupling) noexcept
{
    using enum Coupling;
    return {{{one_way, "one_way_downscaling"},
             {lagged, "lagged_feedback"},
             {two_way, "iterated_two_way"}}};
}
static_assert(util::is_complete(labels(Coupling{})));

/// Label of `mode` from labels(Coupling).
[[nodiscard]] constexpr std::string_view to_string(Coupling mode) noexcept
{
    return util::to_string(mode);
}

/// Labels of TwoWayFailureRecoveryMode written to reports and CSV files.
[[nodiscard]] constexpr std::array<util::Label<TwoWayFailureRecoveryMode>, 3> labels(TwoWayFailureRecoveryMode) noexcept
{
    using enum TwoWayFailureRecoveryMode;
    return {{{StrictTwoWay, "strict_two_way"},
             {HybridObservationWindow, "hybrid_observation_window"},
             {OneWayOnly, "one_way_only"}}};
}
static_assert(util::is_complete(labels(TwoWayFailureRecoveryMode{})));

/// Label of `mode` from labels(TwoWayFailureRecoveryMode).
[[nodiscard]] constexpr std::string_view to_string(TwoWayFailureRecoveryMode mode) noexcept
{
    return util::to_string(mode);
}

/// Labels of Regime written to reports and CSV files; they coincide with those of
/// TwoWayFailureRecoveryMode.
[[nodiscard]] constexpr std::array<util::Label<Regime>, 3> labels(Regime) noexcept
{
    using enum Regime;
    return {{{strict, "strict_two_way"},
             {hybrid, "hybrid_observation_window"},
             {one_way, "one_way_only"}}};
}
static_assert(util::is_complete(labels(Regime{})));

/// Label of `regime` from labels(Regime).
[[nodiscard]] constexpr std::string_view to_string(Regime regime) noexcept
{
    return util::to_string(regime);
}

/// Labels of Feedback written to reports and CSV files.
[[nodiscard]] constexpr std::array<util::Label<Feedback>, 4> labels(Feedback) noexcept
{
    using enum Feedback;
    return {{{current, "current_homogenized"},
             {last_accepted, "last_converged_homogenized"},
             {cleared, "cleared_one_way"},
             {none, "none"}}};
}
static_assert(util::is_complete(labels(Feedback{})));

/// Label of `source` from labels(Feedback).
[[nodiscard]] constexpr std::string_view to_string(Feedback source) noexcept
{
    return util::to_string(source);
}

/// Labels of Homogenization written to reports and CSV files.
[[nodiscard]] constexpr std::array<util::Label<Homogenization>, 2> labels(Homogenization) noexcept
{
    using enum Homogenization;
    return {{{reaction, "boundary_reaction"},
             {volume_average, "volume_average"}}};
}
static_assert(util::is_complete(labels(Homogenization{})));

/// Label of `op` from labels(Homogenization).
[[nodiscard]] constexpr std::string_view to_string(Homogenization op) noexcept
{
    return util::to_string(op);
}

/// Labels of ResponseStatus written to reports and CSV files.
[[nodiscard]] constexpr std::array<util::Label<ResponseStatus>, 5> labels(ResponseStatus) noexcept
{
    using enum ResponseStatus;
    return {{{ok, "ok"},
             {degraded, "degraded"},
             {not_ready, "not_ready"},
             {solve_failed, "solve_failed"},
             {invalid_operator, "invalid_operator"}}};
}
static_assert(util::is_complete(labels(ResponseStatus{})));

/// Label of `status` from labels(ResponseStatus).
[[nodiscard]] constexpr std::string_view to_string(ResponseStatus status) noexcept
{
    return util::to_string(status);
}

/// Labels of TangentScheme written to reports and CSV files.
[[nodiscard]] constexpr std::array<util::Label<TangentScheme>, 3> labels(TangentScheme) noexcept
{
    using enum TangentScheme;
    return {{{unknown, "unknown"},
             {condensed, "linearized_condensation"},
             {adaptive_fd, "adaptive_finite_difference"}}};
}
static_assert(util::is_complete(labels(TangentScheme{})));

/// Label of `scheme` from labels(TangentScheme).
[[nodiscard]] constexpr std::string_view to_string(TangentScheme scheme) noexcept
{
    return util::to_string(scheme);
}

/// Labels of TangentMode written to reports and CSV files.
[[nodiscard]] constexpr std::array<util::Label<TangentMode>, 3> labels(TangentMode) noexcept
{
    using enum TangentMode;
    return {{{condensed, "prefer_linearized_condensation"},
             {checked, "validate_condensation_against_adaptive_finite_difference"},
             {fd_only, "force_adaptive_finite_difference"}}};
}
static_assert(util::is_complete(labels(TangentMode{})));

/// Label of `mode` from labels(TangentMode).
[[nodiscard]] constexpr std::string_view to_string(TangentMode mode) noexcept
{
    return util::to_string(mode);
}

/// Labels of CondensationStatus written to reports and CSV files.
[[nodiscard]] constexpr std::array<util::Label<CondensationStatus>, 14> labels(CondensationStatus) noexcept
{
    using enum CondensationStatus;
    return {{{not_attempted, "not_attempted"},
             {success, "success"},
             {missing_model, "missing_model"},
             {assembly_failed, "assembly_failed"},
             {no_constraints, "no_constrained_dofs"},
             {zero_transfer, "zero_transfer"},
             {factor_failed, "factorization_failed"},
             {missing_tangent, "missing_element_tangent"},
             {size_mismatch, "element_tangent_size_mismatch"},
             {bad_index, "invalid_element_dof_index"},
             {solve_failed, "solve_failed"},
             {large_residual, "residual_too_large"},
             {rejected, "validation_rejected"},
             {forced_fd, "forced_adaptive_finite_difference"}}};
}
static_assert(util::is_complete(labels(CondensationStatus{})));

/// Label of `status` from labels(CondensationStatus).
[[nodiscard]] constexpr std::string_view to_string(CondensationStatus status) noexcept
{
    return util::to_string(status);
}

/// Labels of CheckStatus written to reports and CSV files.
[[nodiscard]] constexpr std::array<util::Label<CheckStatus>, 4> labels(CheckStatus) noexcept
{
    using enum CheckStatus;
    return {{{not_requested, "not_requested"},
             {no_reference, "reference_unavailable"},
             {accepted, "accepted"},
             {rejected, "rejected"}}};
}
static_assert(util::is_complete(labels(CheckStatus{})));

/// Label of `status` from labels(CheckStatus).
[[nodiscard]] constexpr std::string_view to_string(CheckStatus status) noexcept
{
    return util::to_string(status);
}

/// Labels of Norm written to reports and CSV files.
[[nodiscard]] constexpr std::array<util::Label<Norm>, 4> labels(Norm) noexcept
{
    using enum Norm;
    return {{{relative, "relative_frobenius"},
             {state_weighted, "state_weighted_frobenius"},
             {power_scaled, "section_power_scaled_frobenius"},
             {dual_energy, "dual_energy_scaled"}}};
}
static_assert(util::is_complete(labels(Norm{})));

/// Label of `kind` from labels(Norm).
[[nodiscard]] constexpr std::string_view to_string(Norm kind) noexcept
{
    return util::to_string(kind);
}

/// Labels of StopReason written to reports and CSV files.
[[nodiscard]] constexpr std::array<util::Label<StopReason>, 10> labels(StopReason) noexcept
{
    using enum StopReason;
    return {{{not_run, "not_run"},
             {uncoupled, "uncoupled_macro_step"},
             {one_way, "one_way_step_completed"},
             {lagged_done, "lagged_step_completed"},
             {converged, "converged"},
             {hybrid_done, "hybrid_observation_step_completed"},
             {macro_failed, "macro_solve_failed"},
             {local_failed, "micro_solve_failed"},
             {max_iter, "max_iterations_reached"},
             {init_failed, "initialization_failed"}}};
}
static_assert(util::is_complete(labels(StopReason{})));

/// Label of `reason` from labels(StopReason).
[[nodiscard]] constexpr std::string_view to_string(StopReason reason) noexcept
{
    return util::to_string(reason);
}

/// Labels of Correction written to reports and CSV files.
[[nodiscard]] constexpr std::array<util::Label<Correction>, 9> labels(Correction) noexcept
{
    using enum Correction;
    return {{{none, "none"},
             {spd_projection, "spd_projection"},
             {diagonal_floor, "diagonal_floor"},
             {blend, "two_way_tangent_blend"},
             {spectral_floor, "two_way_tangent_spectral_floor"},
             {blend_spectral, "two_way_tangent_blend_spectral"},
             {secant_column, "two_way_tangent_secant_column_floor"},
             {jump_limiter, "two_way_feedback_force_jump_limiter"},
             {gap_limiter, "two_way_feedback_force_gap_limiter"}}};
}
static_assert(util::is_complete(labels(Correction{})));

/// Label of `kind` from labels(Correction).
[[nodiscard]] constexpr std::string_view to_string(Correction kind) noexcept
{
    return util::to_string(kind);
}

/// Labels of Regularizer written to reports and CSV files.
[[nodiscard]] constexpr std::array<util::Label<Regularizer>, 5> labels(Regularizer) noexcept
{
    using enum Regularizer;
    return {{{none, "none"},
             {blend, "blend"},
             {spectral_floor, "spectral_floor"},
             {blend_spectral, "blend_spectral"},
             {secant_column, "secant_column_floor"}}};
}
static_assert(util::is_complete(labels(Regularizer{})));

/// Label of `mode` from labels(Regularizer).
[[nodiscard]] constexpr std::string_view to_string(Regularizer mode) noexcept
{
    return util::to_string(mode);
}

/// Section response returned by an upscaling producer outside the coupling analysis.
///
/// A plain-data record with dynamic sizes: n resultant components, an n × n tangent ordered like
/// the resultants, and the strain at which they were sampled. The tangent is whatever the producer
/// reports, which may be a diagonal secant s_i / ε̄_i or an elastic section stiffness rather than
/// a consistent tangent; consistent tangents of the coupling travel in SectionResponse.
struct UpscalingReport {
    /// Reference strain at which the response was sampled; may be empty.
    Eigen::VectorXd strain_ref{};
    /// Homogenized section resultants.
    Eigen::VectorXd resultants{};
    /// Homogenized section tangent, square and ordered like `resultants`.
    Eigen::MatrixXd tangent{};

    /// Residual defined by the producer, for a local nonlinear solve the norm of its final
    /// residual; not a Frobenius norm of the tangent.
    double         residual_norm{0.0};
    /// Nonlinear iterations of the local sub-step [-].
    std::size_t    num_iter{0};
    /// The local sub-step converged within its iteration budget.
    bool           converged{false};

    /// Classification of the response.
    ResponseStatus            status{ResponseStatus::not_ready};
    /// How the tangent was obtained.
    TangentScheme scheme{TangentScheme::unknown};
    /// Outcome of the condensation attempt, kept as a diagnostic.
    CondensationStatus    condensation{CondensationStatus::not_attempted};

    /// Whether the sizes agree: n = resultants.size() > 0, strain_ref empty or of size n, and
    /// tangent n × n.
    [[nodiscard]] bool is_valid() const noexcept {
        const auto n = static_cast<Eigen::Index>(resultants.size());
        if (n == 0) return false;
        if (strain_ref.size() != 0 && strain_ref.size() != n) return false;
        return tangent.rows() == n && tangent.cols() == n;
    }

    /// Whether the response is usable: converged, status neither solve_failed nor
    /// invalid_operator, num_iter ≤ max_snes_iters, residual_norm ≤ max_frobenius_residual and
    /// is_valid().
    ///
    /// \param max_frobenius_residual  bound on residual_norm, in the producer's residual units
    /// \param max_snes_iters          bound on num_iter [-]
    [[nodiscard]] bool is_acceptable(
        double max_frobenius_residual = 0.03,
        std::size_t max_snes_iters = 6) const noexcept
    {
        return converged
            && status != ResponseStatus::solve_failed
            && status != ResponseStatus::invalid_operator
            && num_iter <= max_snes_iters
            && residual_norm <= max_frobenius_residual
            && is_valid();
    }
};

}  // namespace fall_n::fe2
