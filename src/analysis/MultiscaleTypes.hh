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

enum class CouplingMode {
    OneWayDownscaling,
    LaggedFeedbackCoupling,
    IteratedTwoWayFE2
};

enum class HomogenizationOperator {
    BoundaryReaction,
    VolumeAverage
};

enum class ResponseStatus {
    Ok,
    Degraded,
    NotReady,
    SolveFailed,
    InvalidOperator
};

enum class TangentLinearizationScheme {
    Unknown,
    LinearizedCondensation,
    AdaptiveFiniteDifference
};

enum class TangentComputationMode {
    PreferLinearizedCondensation,
    ValidateCondensationAgainstAdaptiveFiniteDifference,
    ForceAdaptiveFiniteDifference
};

enum class CondensedTangentStatus {
    NotAttempted,
    Success,
    MissingModel,
    AssemblyFailed,
    NoConstrainedDofs,
    ZeroTransfer,
    FactorizationFailed,
    MissingElementTangent,
    ElementTangentSizeMismatch,
    InvalidElementDofIndex,
    SolveFailed,
    ResidualTooLarge,
    ValidationRejected,
    ForcedAdaptiveFiniteDifference
};

enum class TangentValidationStatus {
    NotRequested,
    ReferenceUnavailable,
    Accepted,
    Rejected
};

enum class TangentValidationNormKind {
    RelativeFrobenius,
    StateWeightedFrobenius,
    SectionPowerScaledFrobenius,
    DualEnergyScaled
};

enum class CouplingTerminationReason {
    NotRun,
    UncoupledMacroStep,
    OneWayStepCompleted,
    LaggedStepCompleted,
    Converged,
    HybridObservationStepCompleted,
    MacroSolveFailed,
    MicroSolveFailed,
    MaxIterationsReached,
    InitializationFailed
};

enum class TwoWayFailureRecoveryMode {
    StrictTwoWay,
    HybridObservationWindow,
    OneWayOnly
};

enum class CouplingRegime {
    StrictTwoWay,
    HybridObservationWindow,
    OneWayOnly
};

enum class CouplingFeedbackSource {
    CurrentHomogenized,
    LastConvergedHomogenized,
    ClearedOneWay,
    None
};

struct TwoWayFailureRecoveryPolicy {
    TwoWayFailureRecoveryMode mode{TwoWayFailureRecoveryMode::StrictTwoWay};
    int max_hybrid_steps{0};
    int return_success_steps{5};
    double work_gap_tolerance{0.05};
    double force_jump_tolerance{0.05};
    bool strict_work_gap_gate{false};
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
    bool evolve_locals_in_hybrid{false};
    //  Last-resort fallback inside the hybrid window: when the macro solve
    //  fails even WITH the last-converged feedback injected (typical at a
    //  load reversal where the refreshed condensed tangent of a heavily
    //  cracked RVE is too degraded for the macro Newton), retry the step
    //  once more with the injection CLEARED (pure macro constitutive at the
    //  coupling sites, reported as ClearedOneWay feedback). The locals still
    //  evolve and commit under the final macro state when
    //  evolve_locals_in_hybrid is set, so the coupling can re-engage on the
    //  next step. Opt-in.
    bool clear_feedback_on_hybrid_macro_failure{false};
};

enum class RegularizationPolicyKind {
    None,
    SPDProjection,
    DiagonalFloor,
    TwoWayTangentBlend,
    TwoWayTangentSpectralFloor,
    TwoWayTangentBlendSpectral,
    TwoWayTangentSecantColumnFloor,
    TwoWayFeedbackWorkGapLimiter,
    TwoWayFeedbackForceGapLimiter
};

enum class TwoWayTangentRegularizationMode {
    None,
    Blend,
    SpectralFloor,
    BlendSpectral,
    SecantColumnFloor
};

struct TwoWayTangentRegularizationSettings {
    TwoWayTangentRegularizationMode mode{
        TwoWayTangentRegularizationMode::None};
    double blend_alpha{0.35};
    double negative_eigen_floor_ratio{0.25};
    double positive_eigen_floor_ratio{0.02};
};

struct TwoWayFeedbackLimiterSettings {
    bool enabled{false};
    double work_gap_limit{0.05};
    double min_alpha{0.01};
};

struct TwoWayForceFeedbackLimiterSettings {
    bool enabled{false};
    double force_gap_limit{0.05};
    double min_alpha{0.0};
};

struct CouplingSite {
    std::size_t   macro_element_id{0};
    std::size_t   section_gp{0};
    double        xi{0.0};
    Eigen::Matrix3d local_frame{Eigen::Matrix3d::Identity()};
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
struct MacroSectionState {
    CouplingSite site{};
    Eigen::Vector<double, 6> strain{Eigen::Vector<double, 6>::Zero()};
    Eigen::Vector<double, 6> forces{Eigen::Vector<double, 6>::Zero()};
};

struct SectionHomogenizedResponse {
    CouplingSite site{};
    Eigen::Vector<double, 6> forces{Eigen::Vector<double, 6>::Zero()};
    Eigen::Matrix<double, 6, 6> tangent{
        Eigen::Matrix<double, 6, 6>::Zero()};
    Eigen::Vector<double, 6> strain_ref{Eigen::Vector<double, 6>::Zero()};

    ResponseStatus status{ResponseStatus::NotReady};
    HomogenizationOperator operator_used{
        HomogenizationOperator::BoundaryReaction};
    RegularizationPolicyKind regularization{
        RegularizationPolicyKind::None};

    double tangent_symmetry_error{0.0};
    double diagonal_floor{0.0};
    bool   tangent_regularized{false};
    bool   forces_consistent_with_tangent{true};
    TangentLinearizationScheme tangent_scheme{
        TangentLinearizationScheme::Unknown};
    TangentComputationMode tangent_mode_requested{
        TangentComputationMode::PreferLinearizedCondensation};
    CondensedTangentStatus condensed_tangent_status{
        CondensedTangentStatus::NotAttempted};
    TangentValidationStatus tangent_validation_status{
        TangentValidationStatus::NotRequested};
    TangentValidationNormKind tangent_validation_norm{
        TangentValidationNormKind::StateWeightedFrobenius};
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

struct CouplingSiteIterationRecord {
    int iteration{0};
    std::size_t local_site_index{0};
    CouplingSite site{};
    ResponseStatus status{ResponseStatus::NotReady};
    HomogenizationOperator operator_used{
        HomogenizationOperator::BoundaryReaction};
    TangentLinearizationScheme tangent_scheme{
        TangentLinearizationScheme::Unknown};
    CondensedTangentStatus condensed_tangent_status{
        CondensedTangentStatus::NotAttempted};
    RegularizationPolicyKind regularization{
        RegularizationPolicyKind::None};
    bool tangent_regularized{false};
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
    double relaxation_omega{0.0};
    double previous_force_residual_rel{0.0};
    Eigen::Vector<double, 6> macro_strain{Eigen::Vector<double, 6>::Zero()};
    Eigen::Vector<double, 6> macro_forces{Eigen::Vector<double, 6>::Zero()};
    Eigen::Vector<double, 6> response_strain_ref{Eigen::Vector<double, 6>::Zero()};
    Eigen::Vector<double, 6> response_forces{Eigen::Vector<double, 6>::Zero()};
};

struct CouplingIterationReport {
    CouplingMode mode{CouplingMode::OneWayDownscaling};
    CouplingTerminationReason termination_reason{
        CouplingTerminationReason::NotRun};
    CouplingRegime coupling_regime{CouplingRegime::StrictTwoWay};
    CouplingFeedbackSource feedback_source{CouplingFeedbackSource::None};
    bool hybrid_active{false};
    std::string hybrid_reason{};
    // The macro step of the hybrid window failed with the last-converged
    // feedback and was retried with the feedback cleared. hybrid_reason keeps
    // the label of the outcome; this flag records the retry.
    bool hybrid_retried_with_cleared_feedback{false};
    std::string one_way_replay_status{};
    double work_gap{0.0};
    bool return_gate_passed{false};
    int hybrid_window_steps{0};
    int hybrid_success_steps{0};
    bool converged{true};
    int  iterations{0};
    int  failed_submodels{0};
    int  regularized_submodels{0};
    TangentValidationNormKind force_residual_norm{
        TangentValidationNormKind::StateWeightedFrobenius};
    TangentValidationNormKind tangent_residual_norm{
        TangentValidationNormKind::StateWeightedFrobenius};

    double max_force_residual_rel{0.0};
    double max_force_component_residual_rel{0.0};
    double max_tangent_residual_rel{0.0};
    double max_tangent_column_residual_rel{0.0};
    double macro_solve_seconds{0.0};
    double micro_solve_seconds{0.0};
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
    bool rollback_performed{false};
    bool relaxation_applied{false};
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
    bool regularization_detected{false};
    bool attempted_state_valid{false};
    int attempted_macro_step{0};
    double attempted_macro_time{0.0};

    std::vector<double> force_residuals_rel{};
    std::vector<double> force_component_residuals_rel{};
    std::vector<double> tangent_residuals_rel{};
    std::vector<double> tangent_column_residuals_rel{};
    std::vector<std::array<double, 6>> force_residual_component_scales{};
    std::vector<std::array<double, 6>> tangent_residual_row_scales{};
    std::vector<std::array<double, 6>> tangent_residual_column_scales{};
    std::vector<double> tangent_min_symmetric_eigenvalues{};
    std::vector<double> tangent_max_symmetric_eigenvalues{};
    std::vector<double> tangent_traces{};
    std::vector<int> tangent_nonpositive_diagonal_counts{};
    std::vector<CouplingSite> failed_sites{};
    std::vector<std::string> local_failure_messages{};
    std::vector<CouplingSite> predictor_inadmissible_sites{};
    std::vector<CouplingSiteIterationRecord> site_iteration_records{};
};

}  // namespace fall_n::fe2

namespace fall_n::fe2::detail {

inline void append_site_iteration_record(
    CouplingIterationReport& report,
    int iteration,
    std::size_t local_site_index,
    const MacroSectionState& macro_state,
    const SectionHomogenizedResponse& response,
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

    report.site_iteration_records.push_back(CouplingSiteIterationRecord{
        .iteration = iteration,
        .local_site_index = local_site_index,
        .site = response.site,
        .status = response.status,
        .operator_used = response.operator_used,
        .tangent_scheme = response.tangent_scheme,
        .condensed_tangent_status = response.condensed_tangent_status,
        .regularization = response.regularization,
        .tangent_regularized = response.tangent_regularized,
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
        .relaxation_omega = relaxation_omega,
        .previous_force_residual_rel = previous_force_residual_rel,
        .macro_strain = macro_state.strain,
        .macro_forces = macro_state.forces,
        .response_strain_ref = response.strain_ref,
        .response_forces = response.forces});
}

}  // namespace fall_n::fe2::detail

namespace fall_n::fe2 {

inline void refresh_section_operator_diagnostics(
    SectionHomogenizedResponse& response)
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

[[nodiscard]] constexpr std::array<util::Label<CouplingMode>, 3> labels(CouplingMode) noexcept
{
    using enum CouplingMode;
    return {{{OneWayDownscaling, "one_way_downscaling"},
             {LaggedFeedbackCoupling, "lagged_feedback"},
             {IteratedTwoWayFE2, "iterated_two_way"}}};
}
static_assert(util::is_complete(labels(CouplingMode{})));

[[nodiscard]] constexpr std::string_view to_string(CouplingMode mode) noexcept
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

[[nodiscard]] constexpr std::array<util::Label<CouplingRegime>, 3> labels(CouplingRegime) noexcept
{
    using enum CouplingRegime;
    return {{{StrictTwoWay, "strict_two_way"},
             {HybridObservationWindow, "hybrid_observation_window"},
             {OneWayOnly, "one_way_only"}}};
}
static_assert(util::is_complete(labels(CouplingRegime{})));

[[nodiscard]] constexpr std::string_view to_string(CouplingRegime regime) noexcept
{
    return util::to_string(regime);
}

[[nodiscard]] constexpr std::array<util::Label<CouplingFeedbackSource>, 4> labels(CouplingFeedbackSource) noexcept
{
    using enum CouplingFeedbackSource;
    return {{{CurrentHomogenized, "current_homogenized"},
             {LastConvergedHomogenized, "last_converged_homogenized"},
             {ClearedOneWay, "cleared_one_way"},
             {None, "none"}}};
}
static_assert(util::is_complete(labels(CouplingFeedbackSource{})));

[[nodiscard]] constexpr std::string_view to_string(CouplingFeedbackSource source) noexcept
{
    return util::to_string(source);
}

[[nodiscard]] constexpr std::array<util::Label<HomogenizationOperator>, 2> labels(HomogenizationOperator) noexcept
{
    using enum HomogenizationOperator;
    return {{{BoundaryReaction, "boundary_reaction"},
             {VolumeAverage, "volume_average"}}};
}
static_assert(util::is_complete(labels(HomogenizationOperator{})));

[[nodiscard]] constexpr std::string_view to_string(HomogenizationOperator op) noexcept
{
    return util::to_string(op);
}

[[nodiscard]] constexpr std::array<util::Label<ResponseStatus>, 5> labels(ResponseStatus) noexcept
{
    using enum ResponseStatus;
    return {{{Ok, "ok"},
             {Degraded, "degraded"},
             {NotReady, "not_ready"},
             {SolveFailed, "solve_failed"},
             {InvalidOperator, "invalid_operator"}}};
}
static_assert(util::is_complete(labels(ResponseStatus{})));

[[nodiscard]] constexpr std::string_view to_string(ResponseStatus status) noexcept
{
    return util::to_string(status);
}

[[nodiscard]] constexpr std::array<util::Label<TangentLinearizationScheme>, 3> labels(TangentLinearizationScheme) noexcept
{
    using enum TangentLinearizationScheme;
    return {{{Unknown, "unknown"},
             {LinearizedCondensation, "linearized_condensation"},
             {AdaptiveFiniteDifference, "adaptive_finite_difference"}}};
}
static_assert(util::is_complete(labels(TangentLinearizationScheme{})));

[[nodiscard]] constexpr std::string_view to_string(TangentLinearizationScheme scheme) noexcept
{
    return util::to_string(scheme);
}

[[nodiscard]] constexpr std::array<util::Label<TangentComputationMode>, 3> labels(TangentComputationMode) noexcept
{
    using enum TangentComputationMode;
    return {{{PreferLinearizedCondensation, "prefer_linearized_condensation"},
             {ValidateCondensationAgainstAdaptiveFiniteDifference, "validate_condensation_against_adaptive_finite_difference"},
             {ForceAdaptiveFiniteDifference, "force_adaptive_finite_difference"}}};
}
static_assert(util::is_complete(labels(TangentComputationMode{})));

[[nodiscard]] constexpr std::string_view to_string(TangentComputationMode mode) noexcept
{
    return util::to_string(mode);
}

[[nodiscard]] constexpr std::array<util::Label<CondensedTangentStatus>, 14> labels(CondensedTangentStatus) noexcept
{
    using enum CondensedTangentStatus;
    return {{{NotAttempted, "not_attempted"},
             {Success, "success"},
             {MissingModel, "missing_model"},
             {AssemblyFailed, "assembly_failed"},
             {NoConstrainedDofs, "no_constrained_dofs"},
             {ZeroTransfer, "zero_transfer"},
             {FactorizationFailed, "factorization_failed"},
             {MissingElementTangent, "missing_element_tangent"},
             {ElementTangentSizeMismatch, "element_tangent_size_mismatch"},
             {InvalidElementDofIndex, "invalid_element_dof_index"},
             {SolveFailed, "solve_failed"},
             {ResidualTooLarge, "residual_too_large"},
             {ValidationRejected, "validation_rejected"},
             {ForcedAdaptiveFiniteDifference, "forced_adaptive_finite_difference"}}};
}
static_assert(util::is_complete(labels(CondensedTangentStatus{})));

[[nodiscard]] constexpr std::string_view to_string(CondensedTangentStatus status) noexcept
{
    return util::to_string(status);
}

[[nodiscard]] constexpr std::array<util::Label<TangentValidationStatus>, 4> labels(TangentValidationStatus) noexcept
{
    using enum TangentValidationStatus;
    return {{{NotRequested, "not_requested"},
             {ReferenceUnavailable, "reference_unavailable"},
             {Accepted, "accepted"},
             {Rejected, "rejected"}}};
}
static_assert(util::is_complete(labels(TangentValidationStatus{})));

[[nodiscard]] constexpr std::string_view to_string(TangentValidationStatus status) noexcept
{
    return util::to_string(status);
}

[[nodiscard]] constexpr std::array<util::Label<TangentValidationNormKind>, 4> labels(TangentValidationNormKind) noexcept
{
    using enum TangentValidationNormKind;
    return {{{RelativeFrobenius, "relative_frobenius"},
             {StateWeightedFrobenius, "state_weighted_frobenius"},
             {SectionPowerScaledFrobenius, "section_power_scaled_frobenius"},
             {DualEnergyScaled, "dual_energy_scaled"}}};
}
static_assert(util::is_complete(labels(TangentValidationNormKind{})));

[[nodiscard]] constexpr std::string_view to_string(TangentValidationNormKind kind) noexcept
{
    return util::to_string(kind);
}

[[nodiscard]] constexpr std::array<util::Label<CouplingTerminationReason>, 10> labels(CouplingTerminationReason) noexcept
{
    using enum CouplingTerminationReason;
    return {{{NotRun, "not_run"},
             {UncoupledMacroStep, "uncoupled_macro_step"},
             {OneWayStepCompleted, "one_way_step_completed"},
             {LaggedStepCompleted, "lagged_step_completed"},
             {Converged, "converged"},
             {HybridObservationStepCompleted, "hybrid_observation_step_completed"},
             {MacroSolveFailed, "macro_solve_failed"},
             {MicroSolveFailed, "micro_solve_failed"},
             {MaxIterationsReached, "max_iterations_reached"},
             {InitializationFailed, "initialization_failed"}}};
}
static_assert(util::is_complete(labels(CouplingTerminationReason{})));

[[nodiscard]] constexpr std::string_view to_string(CouplingTerminationReason reason) noexcept
{
    return util::to_string(reason);
}

[[nodiscard]] constexpr std::array<util::Label<RegularizationPolicyKind>, 9> labels(RegularizationPolicyKind) noexcept
{
    using enum RegularizationPolicyKind;
    return {{{None, "none"},
             {SPDProjection, "spd_projection"},
             {DiagonalFloor, "diagonal_floor"},
             {TwoWayTangentBlend, "two_way_tangent_blend"},
             {TwoWayTangentSpectralFloor, "two_way_tangent_spectral_floor"},
             {TwoWayTangentBlendSpectral, "two_way_tangent_blend_spectral"},
             {TwoWayTangentSecantColumnFloor, "two_way_tangent_secant_column_floor"},
             {TwoWayFeedbackWorkGapLimiter, "two_way_feedback_force_jump_limiter"},
             {TwoWayFeedbackForceGapLimiter, "two_way_feedback_force_gap_limiter"}}};
}
static_assert(util::is_complete(labels(RegularizationPolicyKind{})));

[[nodiscard]] constexpr std::string_view to_string(RegularizationPolicyKind kind) noexcept
{
    return util::to_string(kind);
}

[[nodiscard]] constexpr std::array<util::Label<TwoWayTangentRegularizationMode>, 5> labels(TwoWayTangentRegularizationMode) noexcept
{
    using enum TwoWayTangentRegularizationMode;
    return {{{None, "none"},
             {Blend, "blend"},
             {SpectralFloor, "spectral_floor"},
             {BlendSpectral, "blend_spectral"},
             {SecantColumnFloor, "secant_column_floor"}}};
}
static_assert(util::is_complete(labels(TwoWayTangentRegularizationMode{})));

[[nodiscard]] constexpr std::string_view to_string(TwoWayTangentRegularizationMode mode) noexcept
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
struct UpscalingResult {
    Eigen::VectorXd eps_ref{};
    Eigen::VectorXd f_hom{};
    Eigen::MatrixXd D_hom{};

    double         frobenius_residual{0.0};
    std::size_t    snes_iters{0};
    bool           converged{false};

    ResponseStatus            status{ResponseStatus::NotReady};
    TangentLinearizationScheme tangent_scheme{TangentLinearizationScheme::Unknown};
    CondensedTangentStatus    condensed_status{CondensedTangentStatus::NotAttempted};

    [[nodiscard]] bool is_well_formed() const noexcept {
        const auto n = static_cast<Eigen::Index>(f_hom.size());
        if (n == 0) return false;
        if (eps_ref.size() != 0 && eps_ref.size() != n) return false;
        return D_hom.rows() == n && D_hom.cols() == n;
    }

    [[nodiscard]] bool passes_guarded_smoke_gate(
        double max_frobenius_residual = 0.03,
        std::size_t max_snes_iters = 6) const noexcept
    {
        return converged
            && status != ResponseStatus::SolveFailed
            && status != ResponseStatus::InvalidOperator
            && snes_iters <= max_snes_iters
            && frobenius_residual <= max_frobenius_residual
            && is_well_formed();
    }
};

}  // namespace fall_n::fe2

#endif // FALL_N_SRC_ANALYSIS_MULTISCALE_TYPES_HH
