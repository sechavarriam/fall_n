#ifndef FALL_N_SRC_ANALYSIS_MULTISCALE_TYPES_HH
#define FALL_N_SRC_ANALYSIS_MULTISCALE_TYPES_HH

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <fall_n/util/Label.hh>

namespace fall_n::fe2 {

enum class Coupling {
    one_way,
    lagged,
    two_way
};

enum class Homogenization {
    reaction,
    volume_average
};

enum class ResponseStatus {
    ok,
    degraded,
    not_ready,
    solve_failed,
    invalid_operator
};

enum class TangentScheme {
    unknown,
    condensed,
    adaptive_fd
};

enum class TangentMode {
    condensed,
    checked,
    fd_only
};

enum class CondensationStatus {
    not_attempted,
    success,
    missing_model,
    assembly_failed,
    no_constraints,
    zero_transfer,
    factor_failed,
    missing_tangent,
    size_mismatch,
    bad_index,
    solve_failed,
    large_residual,
    rejected,
    forced_fd
};

enum class CheckStatus {
    not_requested,
    no_reference,
    accepted,
    rejected
};

enum class Norm {
    relative,
    state_weighted,
    power_scaled,
    dual_energy
};

enum class StopReason {
    not_run,
    uncoupled,
    one_way,
    lagged_done,
    converged,
    hybrid_done,
    macro_failed,
    local_failed,
    max_iter,
    init_failed
};

enum class TwoWayFailureRecoveryMode {
    StrictTwoWay,
    HybridObservationWindow,
    OneWayOnly
};

enum class Regime {
    strict,
    hybrid,
    one_way
};

enum class Feedback {
    current,
    last_accepted,
    cleared,
    none
};

struct Recovery {
    TwoWayFailureRecoveryMode mode{TwoWayFailureRecoveryMode::StrictTwoWay};
    int max_hybrid_steps{0};
    int return_steps{5};
    double jump_rtol{0.05};
    double residual_rtol{0.05};
    bool strict_jump{false};
    // Evolve the local models inside the hybrid observation window as well:
    //  after the macro commit the locals are re-solved under the FINAL macro
    //  state, their material history is committed, and (when every local
    //  converges) the last-converged feedback is refreshed from that fresh
    //  response. Without this a run that lives in the hybrid window keeps the
    //  RVE frozen at the last strict step, every subsequent step imposes a
    //  growing total-kinematics jump on a stale state, and the injected
    //  affine anchor (f_hom, strain_ref) extrapolates from an ancient
    //  reference — a self-reinforcing staggered-divergence spiral. Opt-in to
    //  preserve the original observational semantics of the building drivers.
    bool evolve_locals{false};
    //  Last-resort fallback inside the hybrid window: when the macro solve
    //  fails even WITH the last-converged feedback injected (typical at a
    //  load reversal where the refreshed condensed tangent of a heavily
    //  cracked RVE is too degraded for the macro Newton), retry the step
    //  once more with the injection CLEARED (pure macro constitutive at the
    //  coupling sites, reported as ClearedOneWay feedback). The locals still
    //  evolve and commit under the final macro state when
    //  evolve_locals_in_hybrid is set, so the coupling can re-engage on the
    //  next step. Opt-in.
    bool clear_on_failure{false};
};

enum class Correction {
    none,
    spd_projection,
    diagonal_floor,
    blend,
    spectral_floor,
    blend_spectral,
    secant_column,
    jump_limiter,
    gap_limiter
};

enum class Regularizer {
    none,
    blend,
    spectral_floor,
    blend_spectral,
    secant_column
};

struct Regularization {
    Regularizer mode{
        Regularizer::none};
    double blend_alpha{0.35};
    double negative_floor{0.25};
    double positive_floor{0.02};
};

struct JumpLimit {
    bool enabled{false};
    double limit{0.05};
    double min_alpha{0.01};
};

struct GapLimit {
    bool enabled{false};
    double limit{0.05};
    double min_alpha{0.0};
};

struct Site {
    std::size_t   element_id{0};
    std::size_t   section_point{0};
    double        xi{0.0};
    Eigen::Matrix3d frame{Eigen::Matrix3d::Identity()};
};

// ── Work-conjugate section carriers ──────────────────────────────────────
//
// MacroSectionState and SectionHomogenizedResponse carry the beam section's
// generalized strain and its work-conjugate generalized force resultants,
// exchanged across the FE² macro↔local boundary.  Both use one fixed Vector6
// component ordering and their power pairing is  P = forcesᵀ · strain_rate.
// In SectionHomogenizedResponse, `tangent` = d(forces)/d(strain) (6×6) and
// `forces` are referenced to `strain_ref` (the affine-operator linearization
// point), so (strain_ref, forces, tangent) defines the affine section law
//   s(e) = forces + tangent · (e − strain_ref).
struct SectionState {
    Site site{};
    Eigen::Vector<double, 6> strain{Eigen::Vector<double, 6>::Zero()};
    Eigen::Vector<double, 6> forces{Eigen::Vector<double, 6>::Zero()};
};

struct SectionResponse {
    Site site{};
    Eigen::Vector<double, 6> forces{Eigen::Vector<double, 6>::Zero()};
    Eigen::Matrix<double, 6, 6> tangent{
        Eigen::Matrix<double, 6, 6>::Zero()};
    Eigen::Vector<double, 6> strain_ref{Eigen::Vector<double, 6>::Zero()};

    ResponseStatus status{ResponseStatus::not_ready};
    Homogenization homogenization{
        Homogenization::reaction};
    Correction correction{
        Correction::none};

    double asymmetry{0.0};
    double diagonal_floor{0.0};
    bool   regularized{false};
    bool   consistent{true};
    TangentScheme scheme{
        TangentScheme::unknown};
    TangentMode requested{
        TangentMode::condensed};
    CondensationStatus condensed_tangent_status{
        CondensationStatus::not_attempted};
    CheckStatus tangent_validation_status{
        CheckStatus::not_requested};
    Norm tangent_validation_norm{
        Norm::state_weighted};
    double condensed_solve_residual{0.0};
    bool condensed_pattern_reused{false};
    std::size_t condensed_symbolic_factorizations{0};
    double tangent_validation_relative_tolerance{0.0};
    double tangent_validation_max_column_tolerance{0.0};
    double tangent_validation_relative_gap{0.0};
    double tangent_validation_max_column_gap{0.0};
    std::array<double, 6> tangent_validation_column_gaps{};
    std::array<double, 6> tangent_validation_row_scales{
        {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
    std::array<double, 6> tangent_validation_column_scales{
        {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
    std::array<double, 6> perturbation_sizes{};
    std::array<bool, 6> tangent_column_valid{};
    std::array<bool, 6> tangent_column_central{};
    int failed_perturbations{0};
    double tangent_min_symmetric_eigenvalue{0.0};
    double tangent_max_symmetric_eigenvalue{0.0};
    double tangent_trace{0.0};
    int tangent_nonpositive_diagonal_entries{0};
    double tangent_regularization_pre_min_symmetric_eigenvalue{0.0};
    double tangent_regularization_pre_max_symmetric_eigenvalue{0.0};
    double tangent_regularization_post_min_symmetric_eigenvalue{0.0};
    double tangent_regularization_post_max_symmetric_eigenvalue{0.0};
    double tangent_regularization_relative_change{0.0};
    double tangent_regularization_force_delta_norm{0.0};
};

struct SiteRecord {
    int iteration{0};
    std::size_t site_index{0};
    Site site{};
    ResponseStatus status{ResponseStatus::not_ready};
    Homogenization homogenization{
        Homogenization::reaction};
    TangentScheme scheme{
        TangentScheme::unknown};
    CondensationStatus condensation{
        CondensationStatus::not_attempted};
    Correction correction{
        Correction::none};
    bool regularized{false};
    double force_residual_rel{0.0};
    double force_component_residual_rel{0.0};
    double tangent_residual_rel{0.0};
    double tangent_column_residual_rel{0.0};
    double tangent_min_symmetric_eigenvalue{0.0};
    double tangent_max_symmetric_eigenvalue{0.0};
    double tangent_trace{0.0};
    int tangent_nonpositive_diagonal_entries{0};
    double tangent_regularization_pre_min_symmetric_eigenvalue{0.0};
    double tangent_regularization_pre_max_symmetric_eigenvalue{0.0};
    double tangent_regularization_post_min_symmetric_eigenvalue{0.0};
    double tangent_regularization_post_max_symmetric_eigenvalue{0.0};
    double tangent_regularization_relative_change{0.0};
    double tangent_regularization_force_delta_norm{0.0};
    bool adaptive_relaxation_applied{false};
    int adaptive_relaxation_attempts{0};
    double adaptive_relaxation_alpha{1.0};
    //  Factor actually applied by the site's relaxation policy in this
    //  iteration (constant policies report their fixed value; dynamic ones
    //  report the value they computed).
    double omega{0.0};
    double prior_force{0.0};
    Eigen::Vector<double, 6> macro_strain{Eigen::Vector<double, 6>::Zero()};
    Eigen::Vector<double, 6> macro_forces{Eigen::Vector<double, 6>::Zero()};
    Eigen::Vector<double, 6> strain_ref{Eigen::Vector<double, 6>::Zero()};
    Eigen::Vector<double, 6> resultants{Eigen::Vector<double, 6>::Zero()};
};

struct CouplingReport {
    Coupling coupling{Coupling::one_way};
    StopReason stop_reason{
        StopReason::not_run};
    Regime regime{Regime::strict};
    Feedback feedback{Feedback::none};
    bool hybrid_active{false};
    std::string hybrid_reason{};
    // The macro step of the hybrid window failed with the last-converged
    // feedback and was retried with the feedback cleared. hybrid_reason keeps
    // the label of the outcome; this flag records the retry.
    bool hybrid_retried_with_cleared_feedback{false};
    std::string replay_status{};
    double force_jump{0.0};
    bool return_ready{false};
    int hybrid_window_steps{0};
    int hybrid_success_steps{0};
    bool converged{true};
    int  num_iter{0};
    int  num_failed{0};
    int  num_regularized{0};
    Norm force_norm{
        Norm::state_weighted};
    Norm tangent_norm{
        Norm::state_weighted};

    double max_force_residual_rel{0.0};
    double max_force_component_residual_rel{0.0};
    double max_tangent_residual_rel{0.0};
    double max_tangent_column_residual_rel{0.0};
    double macro_seconds{0.0};
    double local_seconds{0.0};
    bool local_runtime_adaptive_activation_enabled{false};
    bool local_runtime_seed_reuse_enabled{false};
    int local_runtime_active_sites{0};
    int local_runtime_inactive_sites{0};
    int local_runtime_solve_attempts{0};
    int local_runtime_failed_solve_attempts{0};
    int local_runtime_skipped_by_activation{0};
    int local_runtime_seed_restores{0};
    int local_runtime_seed_evictions{0};
    int local_runtime_checkpoint_saves{0};
    int local_runtime_cached_seed_states{0};
    int local_runtime_max_cached_seed_states{0};
    bool local_runtime_seed_cache_capacity_limited{false};
    double local_runtime_total_solve_seconds{0.0};
    double local_runtime_mean_site_solve_seconds{0.0};
    double local_runtime_max_site_solve_seconds{0.0};
    int macro_solver_reason{0};
    int macro_solver_iterations{0};
    double macro_solver_function_norm{0.0};
    bool rolled_back{false};
    bool relaxed{false};
    bool adaptive_relaxation_applied{false};
    int adaptive_relaxation_attempts{0};
    double adaptive_relaxation_min_alpha{1.0};
    bool predictor_admissibility_filter_applied{false};
    bool predictor_admissibility_satisfied{true};
    int predictor_admissibility_attempts{0};
    double predictor_admissibility_last_alpha{1.0};
    int macro_step_cutback_attempts{0};
    bool macro_step_cutback_succeeded{false};
    double macro_step_cutback_last_factor{1.0};
    double macro_step_cutback_initial_increment{0.0};
    double macro_step_cutback_last_increment{0.0};
    int one_way_micro_cutback_attempts{0};
    bool one_way_micro_cutback_succeeded{false};
    double one_way_micro_cutback_last_factor{1.0};
    double one_way_micro_cutback_initial_increment{0.0};
    double one_way_micro_cutback_last_increment{0.0};
    int one_way_micro_cutback_failed_submodels{0};
    int macro_backtracking_attempts{0};
    bool macro_backtracking_succeeded{false};
    double macro_backtracking_last_alpha{1.0};
    bool regularized{false};
    bool attempted_state_valid{false};
    int attempted_macro_step{0};
    double attempted_macro_time{0.0};

    std::vector<double> force_residuals_rel{};
    std::vector<double> force_component_residuals_rel{};
    std::vector<double> tangent_residuals_rel{};
    std::vector<double> tangent_column_residuals_rel{};
    std::vector<std::array<double, 6>> force_scales{};
    std::vector<std::array<double, 6>> row_scales{};
    std::vector<std::array<double, 6>> column_scales{};
    std::vector<double> tangent_min_symmetric_eigenvalues{};
    std::vector<double> tangent_max_symmetric_eigenvalues{};
    std::vector<double> tangent_traces{};
    std::vector<int> tangent_nonpositive_diagonal_counts{};
    std::vector<Site> failed_sites{};
    std::vector<std::string> failure_messages{};
    std::vector<Site> predictor_inadmissible_sites{};
    std::vector<SiteRecord> records{};
};

}  // namespace fall_n::fe2

namespace fall_n::fe2::detail {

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

// ─── Label tables ────────────────────────────────────────────────────────
//
// One table per enum written to reports and CSV files. The table feeds
// to_string, util::from_string and the schema listing checked by
// tests/test_output_schema.cpp.

[[nodiscard]] constexpr std::array<util::Label<Coupling>, 3> labels(Coupling) noexcept
{
    using enum Coupling;
    return {{{one_way, "one_way_downscaling"},
             {lagged, "lagged_feedback"},
             {two_way, "iterated_two_way"}}};
}
static_assert(util::is_complete(labels(Coupling{})));

[[nodiscard]] constexpr std::string_view to_string(Coupling mode) noexcept
{
    return util::to_string(mode);
}

[[nodiscard]] constexpr std::array<util::Label<TwoWayFailureRecoveryMode>, 3> labels(TwoWayFailureRecoveryMode) noexcept
{
    using enum TwoWayFailureRecoveryMode;
    return {{{StrictTwoWay, "strict_two_way"},
             {HybridObservationWindow, "hybrid_observation_window"},
             {OneWayOnly, "one_way_only"}}};
}
static_assert(util::is_complete(labels(TwoWayFailureRecoveryMode{})));

[[nodiscard]] constexpr std::string_view to_string(TwoWayFailureRecoveryMode mode) noexcept
{
    return util::to_string(mode);
}

[[nodiscard]] constexpr std::array<util::Label<Regime>, 3> labels(Regime) noexcept
{
    using enum Regime;
    return {{{strict, "strict_two_way"},
             {hybrid, "hybrid_observation_window"},
             {one_way, "one_way_only"}}};
}
static_assert(util::is_complete(labels(Regime{})));

[[nodiscard]] constexpr std::string_view to_string(Regime regime) noexcept
{
    return util::to_string(regime);
}

[[nodiscard]] constexpr std::array<util::Label<Feedback>, 4> labels(Feedback) noexcept
{
    using enum Feedback;
    return {{{current, "current_homogenized"},
             {last_accepted, "last_converged_homogenized"},
             {cleared, "cleared_one_way"},
             {none, "none"}}};
}
static_assert(util::is_complete(labels(Feedback{})));

[[nodiscard]] constexpr std::string_view to_string(Feedback source) noexcept
{
    return util::to_string(source);
}

[[nodiscard]] constexpr std::array<util::Label<Homogenization>, 2> labels(Homogenization) noexcept
{
    using enum Homogenization;
    return {{{reaction, "boundary_reaction"},
             {volume_average, "volume_average"}}};
}
static_assert(util::is_complete(labels(Homogenization{})));

[[nodiscard]] constexpr std::string_view to_string(Homogenization op) noexcept
{
    return util::to_string(op);
}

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

[[nodiscard]] constexpr std::string_view to_string(ResponseStatus status) noexcept
{
    return util::to_string(status);
}

[[nodiscard]] constexpr std::array<util::Label<TangentScheme>, 3> labels(TangentScheme) noexcept
{
    using enum TangentScheme;
    return {{{unknown, "unknown"},
             {condensed, "linearized_condensation"},
             {adaptive_fd, "adaptive_finite_difference"}}};
}
static_assert(util::is_complete(labels(TangentScheme{})));

[[nodiscard]] constexpr std::string_view to_string(TangentScheme scheme) noexcept
{
    return util::to_string(scheme);
}

[[nodiscard]] constexpr std::array<util::Label<TangentMode>, 3> labels(TangentMode) noexcept
{
    using enum TangentMode;
    return {{{condensed, "prefer_linearized_condensation"},
             {checked, "validate_condensation_against_adaptive_finite_difference"},
             {fd_only, "force_adaptive_finite_difference"}}};
}
static_assert(util::is_complete(labels(TangentMode{})));

[[nodiscard]] constexpr std::string_view to_string(TangentMode mode) noexcept
{
    return util::to_string(mode);
}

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

[[nodiscard]] constexpr std::string_view to_string(CondensationStatus status) noexcept
{
    return util::to_string(status);
}

[[nodiscard]] constexpr std::array<util::Label<CheckStatus>, 4> labels(CheckStatus) noexcept
{
    using enum CheckStatus;
    return {{{not_requested, "not_requested"},
             {no_reference, "reference_unavailable"},
             {accepted, "accepted"},
             {rejected, "rejected"}}};
}
static_assert(util::is_complete(labels(CheckStatus{})));

[[nodiscard]] constexpr std::string_view to_string(CheckStatus status) noexcept
{
    return util::to_string(status);
}

[[nodiscard]] constexpr std::array<util::Label<Norm>, 4> labels(Norm) noexcept
{
    using enum Norm;
    return {{{relative, "relative_frobenius"},
             {state_weighted, "state_weighted_frobenius"},
             {power_scaled, "section_power_scaled_frobenius"},
             {dual_energy, "dual_energy_scaled"}}};
}
static_assert(util::is_complete(labels(Norm{})));

[[nodiscard]] constexpr std::string_view to_string(Norm kind) noexcept
{
    return util::to_string(kind);
}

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

[[nodiscard]] constexpr std::string_view to_string(StopReason reason) noexcept
{
    return util::to_string(reason);
}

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

[[nodiscard]] constexpr std::string_view to_string(Correction kind) noexcept
{
    return util::to_string(kind);
}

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

[[nodiscard]] constexpr std::string_view to_string(Regularizer mode) noexcept
{
    return util::to_string(mode);
}

// ─── UpscalingResult ─────────────────────────────────────────────────────
//
// Bidirectional plumbing payload returned by an upscaling bridge after
// completing a sub-model homogenisation step. The macro model consumes
// this through a `MaterialSection::set_homogenized_response(eps_ref,
// f_hom, D_hom)` hook, which does not exist yet.
//
// `D_hom` is whatever the producing bridge reports. No producer computes it
// through a bordered mixed-control solve. ReducedRCManagedXfemLocalModelAdapter
// fills a diagonal secant f_hom(i) / eps_ref(i) in top_face_reaction mode
// (default), falling back to the elastic section stiffness when
// |eps_ref(i)| <= 1e-14 or f_hom(i) is not finite, and returns the elastic
// section in elastic_section_proxy mode. main_elastic_fe2_smoke synthesizes
// the elastic diagonal diag(EA, EI) and main_xfem_fe2_guarded_one_step a
// damage-scaled one. Consistent tangents (linearized condensation or
// adaptive finite differences) are built downstream in
// SectionHomogenizedResponse by ManagedXfemSubscaleEvolver. The Schur versus
// probe comparison exists only as the elastic stub test
// test_phase4bis_schur_vs_bordered_diagnostic.
//
// Field semantics:
//   - eps_ref            : reference strain vector at which the
//                          homogenisation was sampled.
//   - f_hom              : homogenised generalised force vector.
//   - D_hom              : homogenised generalised tangent (square,
//                          ordered to match `f_hom`).
//   - frobenius_residual : producer-defined scalar residual. The managed
//                          XFEM adapter stores the local nonlinear residual
//                          norm of the step. The smoke drivers store a
//                          synthetic value. passes_guarded_smoke_gate()
//                          compares it with 0.03 by default.
//   - snes_iters         : SNES iterations consumed by the sub-step.
//   - converged          : true iff the sub-step converged within the
//                          guarded budget.
//   - status             : structured response classification.
//   - tangent_scheme     : how D_hom was obtained.
//   - condensed_status   : Schur condensation status (diagnostic).
//
// This is a plain-data struct — no virtual interfaces, no PETSc
// dependencies. Used as the return type of the upscaling bridge and
// (uncondensed) of the diagnostic Schur route.
struct UpscalingReport {
    Eigen::VectorXd strain_ref{};
    Eigen::VectorXd resultants{};
    Eigen::MatrixXd tangent{};

    double         residual_norm{0.0};
    std::size_t    num_iter{0};
    bool           converged{false};

    ResponseStatus            status{ResponseStatus::not_ready};
    TangentScheme scheme{TangentScheme::unknown};
    CondensationStatus    condensation{CondensationStatus::not_attempted};

    [[nodiscard]] bool is_valid() const noexcept {
        const auto n = static_cast<Eigen::Index>(resultants.size());
        if (n == 0) return false;
        if (strain_ref.size() != 0 && strain_ref.size() != n) return false;
        return tangent.rows() == n && tangent.cols() == n;
    }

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

#endif // FALL_N_SRC_ANALYSIS_MULTISCALE_TYPES_HH
